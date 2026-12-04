#!/usr/bin/env python3
"""Pack official Qwen/Qwen4-35B-A3B-FP8 safetensors into qwen4_vk binary format:
  - dense_bf16.bin  (~3.73 GiB): GPU-resident BF16/F32 dense weights (+1 folded into zero-centered norms)
  - moe_nvfp4.bin  (~16.87 GiB): GPU-resident NVFP4 (group=16 E2M1 + E4M3 scale + outer scale) routed experts
  - embed_bf16.bin  (~0.95 GiB): CPU-mmap BF16 token embeddings
  - engram_fp8.bin (~20.48 GiB): CPU-mmap FP8 E4M3FN layer-1 n-gram Engram table
  - meta.json                  : exact offsets, shapes, PLE hash constants, and config
"""
import argparse
import json
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ALIGN = 256

# Exact E2M1 magnitudes (codes 0..7)
E2M1_VALS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
# Midpoints between consecutive E2M1 values for nearest-neighbor rounding
E2M1_MIDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def dequant_fp8_block128(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """Dequantize FP8 E4M3FN [R, C] with 128x128 block scale_inv [R//128, C//128] -> float32 [R, C]."""
    w = w_fp8.to(torch.float32)
    s = scale_inv.to(torch.float32)
    R, C = w.shape
    br = (R + 127) // 128
    bc = (C + 127) // 128
    s_exp = s.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:R, :C]
    return w * s_exp


def quantize_nvfp4_matrix(w_f32: torch.Tensor):
    """Quantize [R, C] float32 (C % 16 == 0) to NVFP4:
      - q_bytes: uint8 [R, C // 2] (low nibble = even col, high nibble = odd col)
      - s_bytes: uint8 [R, C // 16] (FP8 E4M3FN block scale)
      - outer:   float32 scalar = amax / (6.0 * 448.0)
    So dequant(val) = e2m1(nibble) * e4m3(s_byte) * outer.
    """
    R, C = w_f32.shape
    assert C % 16 == 0
    amax = float(w_f32.abs().max().item())
    if amax < 1e-12:
        return (
            np.zeros((R, C // 2), dtype=np.uint8),
            np.zeros((R, C // 16), dtype=np.uint8),
            np.float32(1.0),
        )
    outer = amax / (6.0 * 448.0)
    inv_outer = 1.0 / outer

    blocks = w_f32.reshape(R, C // 16, 16)
    b_amax = blocks.abs().amax(dim=-1)  # [R, C//16]
    # Desired E4M3 block scale: b_amax / (6.0 * outer), clamped to [0, 448]
    s_f32 = (b_amax * (inv_outer / 6.0)).clamp(0.0, 448.0)
    s_fp8 = s_f32.to(torch.float8_e4m3fn)
    s_deq = s_fp8.to(torch.float32) * outer  # exact runtime scale
    safe_s = torch.where(s_deq > 1e-12, s_deq, torch.ones_like(s_deq))

    normed = blocks / safe_s.unsqueeze(-1)
    sign_bit = (normed < 0).to(torch.uint8) << 3
    mag = normed.abs()
    # Bucketize into 0..7 using midpoints
    code = torch.bucketize(mag, E2M1_MIDS).to(torch.uint8)
    nib = sign_bit | code  # [R, C//16, 16]
    nib = nib.reshape(R, C // 2, 2)
    packed = (nib[:, :, 0] | (nib[:, :, 1] << 4)).contiguous().numpy()
    s_u8 = s_fp8.view(torch.uint8).contiguous().numpy()
    return packed, s_u8, np.float32(outer)


class ShardCache:
    def __init__(self, src_dir: Path, weight_map: dict):
        self.src_dir = src_dir
        self.weight_map = weight_map
        self._handles = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> torch.Tensor:
        fname = self.weight_map[key]
        with self._lock:
            if fname not in self._handles:
            # Keep at most 4 shards open at once
                if len(self._handles) >= 4:
                    old = next(iter(self._handles))
                    self._handles.pop(old)
                self._handles[fname] = safe_open(str(self.src_dir / fname), framework="pt", device="cpu")
            return self._handles[fname].get_tensor(key)

    def clear(self):
        self._handles.clear()


def to_bf16_bytes(t: torch.Tensor) -> bytes:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()


def to_f32_bytes(t: torch.Tensor) -> bytes:
    return t.to(torch.float32).contiguous().numpy().tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/Projects/qwen4-vk/models/Qwen4-35B-A3B-FP8"))
    ap.add_argument("--dst", default=os.path.expanduser("~/Projects/qwen4-vk/models/qwen4-nvfp4-bf16"))
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    cfg = json.load(open(src / "config.json"))
    tc = cfg["text_config"]
    wm = json.load(open(src / "model.safetensors.index.json"))["weight_map"]
    cache = ShardCache(src, wm)

    n_layers = tc["num_hidden_layers"]
    n_experts = tc["num_experts"]
    layer_types = tc["layer_types"]
    # Find actual 0-based PLE layer index from weight_map
    ple_layers = sorted({
        int(k.split(".")[3])
        for k in wm
        if ".ple.key_proj.weight" in k and k.startswith("model.language_model.layers.")
    })
    assert len(ple_layers) == 1, f"Expected 1 PLE layer, found {ple_layers}"
    ple_layer = ple_layers[0]
    print(f"Config: L={n_layers}, E={n_experts}, H={tc['hidden_size']}, PLE layer={ple_layer}", flush=True)

    # 1. Copy tokenizer & encoding files for server.py
    for rel in ["encoding_qwen4.py", "generation_config.json", "config.json"]:
        if (src / rel).exists():
            (dst / rel).write_bytes((src / rel).read_bytes())
    tok_src = src / "tokenizer-compat" / "tokenizer.json"
    if tok_src.exists():
        (dst / "tokenizer.json").write_bytes(tok_src.read_bytes())
    for rel in ["tokenizer_config.json", "special_tokens_map.json"]:
        p = src / "tokenizer-compat" / rel
        if p.exists():
            (dst / rel).write_bytes(p.read_bytes())

    # 2. Extract embed_bf16.bin (CPU mmap)
    print("[1/4] Writing embed_bf16.bin ...", flush=True)
    emb = cache.get("model.language_model.embed_tokens.weight")
    with open(dst / "embed_bf16.bin", "wb") as f:
        f.write(to_bf16_bytes(emb))
    del emb

    # 3. Extract engram_fp8.bin (CPU mmap, 128 shards concatenated in order)
    print("[2/4] Writing engram_fp8.bin (128 FP8 shards) ...", flush=True)
    n_parts = tc["split_ngram_parts"]
    ple_prefix = f"model.language_model.layers.{ple_layer}.ple"
    ple_scale = float(cache.get(f"{ple_prefix}.ple_embedding.ngram_embedding.weight_scale").float().item())
    ple_mults = [int(x) for x in cache.get(f"{ple_prefix}.ple_embedding.layer_multipliers").tolist()]
    ple_offsets = [int(x) for x in cache.get(f"{ple_prefix}.ple_embedding.ngram_heads_offsets").tolist()]
    ple_vocabs = [int(x) for x in cache.get(f"{ple_prefix}.ple_embedding.ngram_heads_vocab_sizes").tolist()]
    ple_rows = 0
    ple_row_dim = 0
    with open(dst / "engram_fp8.bin", "wb") as f:
        for i in range(n_parts):
            sh = cache.get(f"{ple_prefix}.ple_embedding.ngram_embedding.shard_{i}.weight")
            assert sh.dtype == torch.float8_e4m3fn, f"Unexpected PLE shard dtype {sh.dtype}"
            ple_rows += sh.shape[0]
            ple_row_dim = sh.shape[1]
            f.write(sh.contiguous().view(torch.uint8).numpy().tobytes())
            if (i + 1) % 32 == 0:
                print(f"  engram shards: {i+1}/{n_parts} ({ple_rows} rows x {ple_row_dim})", flush=True)
    cache.clear()

    # 4. Pack dense_bf16.bin (GPU-resident BF16/F32)
    print("[3/4] Writing dense_bf16.bin ...", flush=True)
    dense_map = {}
    with open(dst / "dense_bf16.bin", "wb") as f:
        def write_tensor(name: str, data: bytes):
            pos = f.tell()
            aligned = align_up(pos)
            if aligned > pos:
                f.write(b"\x00" * (aligned - pos))
            dense_map[name] = [aligned, len(data)]
            f.write(data)

        # Global head & final HC mixer
        write_tensor("lm_head", to_bf16_bytes(cache.get("lm_head.weight")))
        write_tensor("hc_head_norm", to_f32_bytes(cache.get("model.language_model.hyper_connection_mixer.hc_norm.weight").float() + 1.0))
        write_tensor("hc_head_down", to_bf16_bytes(cache.get("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")))
        write_tensor("hc_head_up", to_bf16_bytes(cache.get("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")))

        for il in range(n_layers):
            p = f"model.language_model.layers.{il}"
            # Attn HC
            write_tensor(f"L{il}.ahc_norm", to_f32_bytes(cache.get(f"{p}.attn_hyper_connection.hc_norm.weight").float() + 1.0))
            write_tensor(f"L{il}.ahc_down", to_bf16_bytes(cache.get(f"{p}.attn_hyper_connection.input_mix_weight_down.weight")))
            write_tensor(f"L{il}.ahc_up", to_bf16_bytes(cache.get(f"{p}.attn_hyper_connection.input_mix_weight_up.weight")))
            write_tensor(f"L{il}.ahc_inject", to_bf16_bytes(cache.get(f"{p}.attn_hyper_connection.block_inject_weight.weight")))
            # MLP HC
            write_tensor(f"L{il}.mhc_norm", to_f32_bytes(cache.get(f"{p}.mlp_hyper_connection.hc_norm.weight").float() + 1.0))
            write_tensor(f"L{il}.mhc_down", to_bf16_bytes(cache.get(f"{p}.mlp_hyper_connection.input_mix_weight_down.weight")))
            write_tensor(f"L{il}.mhc_up", to_bf16_bytes(cache.get(f"{p}.mlp_hyper_connection.input_mix_weight_up.weight")))
            write_tensor(f"L{il}.mhc_inject", to_bf16_bytes(cache.get(f"{p}.mlp_hyper_connection.block_inject_weight.weight")))

            # PLE (layer 1)
            if il == ple_layer:
                write_tensor(f"L{il}.ple_key", to_bf16_bytes(cache.get(f"{p}.ple.key_proj.weight")))
                write_tensor(f"L{il}.ple_value", to_bf16_bytes(cache.get(f"{p}.ple.value_proj.weight")))
                write_tensor(f"L{il}.ple_norm_key", to_f32_bytes(cache.get(f"{p}.ple.norm_key.weight").float() + 1.0))
                write_tensor(f"L{il}.ple_norm_query", to_f32_bytes(cache.get(f"{p}.ple.norm_query.weight").float() + 1.0))
                write_tensor(f"L{il}.ple_norm_conv", to_f32_bytes(cache.get(f"{p}.ple.norm_conv.weight").float() + 1.0))
                write_tensor(f"L{il}.ple_conv1d", to_f32_bytes(cache.get(f"{p}.ple.conv1d.weight").float().squeeze()))

            if layer_types[il] == "linear_attention":
                write_tensor(f"L{il}.gdn_qkv", to_bf16_bytes(cache.get(f"{p}.linear_attn.in_proj_qkv.weight")))
                write_tensor(f"L{il}.gdn_z", to_bf16_bytes(cache.get(f"{p}.linear_attn.in_proj_z.weight")))
                write_tensor(f"L{il}.gdn_a", to_bf16_bytes(cache.get(f"{p}.linear_attn.in_proj_a.weight")))
                write_tensor(f"L{il}.gdn_b", to_bf16_bytes(cache.get(f"{p}.linear_attn.in_proj_b.weight")))
                write_tensor(f"L{il}.gdn_conv1d", to_f32_bytes(cache.get(f"{p}.linear_attn.conv1d.weight").float().squeeze()))
                write_tensor(f"L{il}.gdn_A_log", to_f32_bytes(cache.get(f"{p}.linear_attn.A_log").float()))
                write_tensor(f"L{il}.gdn_dt_bias", to_f32_bytes(cache.get(f"{p}.linear_attn.dt_bias").float()))
                # NOTE: linear_attn.norm.weight is NOT zero-centered (no +1.0!)
                write_tensor(f"L{il}.gdn_norm", to_f32_bytes(cache.get(f"{p}.linear_attn.norm.weight").float()))
                write_tensor(f"L{il}.gdn_out", to_bf16_bytes(cache.get(f"{p}.linear_attn.out_proj.weight")))
            else:
                write_tensor(f"L{il}.q_proj", to_bf16_bytes(cache.get(f"{p}.self_attn.q_proj.weight")))
                write_tensor(f"L{il}.k_proj", to_bf16_bytes(cache.get(f"{p}.self_attn.k_proj.weight")))
                write_tensor(f"L{il}.v_proj", to_bf16_bytes(cache.get(f"{p}.self_attn.v_proj.weight")))
                write_tensor(f"L{il}.o_proj", to_bf16_bytes(cache.get(f"{p}.self_attn.o_proj.weight")))
                write_tensor(f"L{il}.q_norm", to_f32_bytes(cache.get(f"{p}.self_attn.q_norm.weight").float() + 1.0))
                write_tensor(f"L{il}.k_norm", to_f32_bytes(cache.get(f"{p}.self_attn.k_norm.weight").float() + 1.0))
                iqk = cache.get(f"{p}.self_attn.indexer.index_qk_proj.weight")
                n_iq = tc["indexer_n_heads"] * tc["indexer_head_dim"]
                write_tensor(f"L{il}.idx_q_proj", to_bf16_bytes(iqk[:n_iq]))
                write_tensor(f"L{il}.idx_k_proj", to_bf16_bytes(iqk[n_iq:]))
                write_tensor(f"L{il}.idx_q_norm", to_f32_bytes(cache.get(f"{p}.self_attn.indexer.q_layernorm.weight").float() + 1.0))
                write_tensor(f"L{il}.idx_k_norm", to_f32_bytes(cache.get(f"{p}.self_attn.indexer.k_layernorm.weight").float() + 1.0))

            # MoE router + shared expert
            write_tensor(f"L{il}.moe_gate", to_bf16_bytes(cache.get(f"{p}.mlp.gate.weight")))
            write_tensor(f"L{il}.sh_gate", to_bf16_bytes(cache.get(f"{p}.mlp.shared_expert_gate.weight")))
            sg = cache.get(f"{p}.mlp.shared_expert.gate_proj.weight")
            su = cache.get(f"{p}.mlp.shared_expert.up_proj.weight")
            # Interleave gate/up rows: [gate_0, up_0, gate_1, up_1, ...]
            sh_w13 = torch.stack([sg, su], dim=1).reshape(-1, sg.shape[1])
            write_tensor(f"L{il}.sh_w13", to_bf16_bytes(sh_w13))
            write_tensor(f"L{il}.sh_w2", to_bf16_bytes(cache.get(f"{p}.mlp.shared_expert.down_proj.weight")))

        dense_size = f.tell()
    cache.clear()
    print(f"  dense_bf16.bin: {dense_size / 1024**3:.2f} GiB", flush=True)

    # 5. Pack moe_nvfp4.bin (GPU-resident NVFP4 routed experts, 40 x 256)
    print(f"[4/4] Packing moe_nvfp4.bin ({n_layers} layers x {n_experts} experts, {args.threads} threads) ...", flush=True)
    moe_map = {}
    H = tc["hidden_size"]
    I = tc["moe_intermediate_size"]

    def pack_one_expert(il: int, e: int):
        p = f"model.language_model.layers.{il}.mlp.experts.{e}"
        g = dequant_fp8_block128(cache.get(f"{p}.gate_proj.weight"), cache.get(f"{p}.gate_proj.weight_scale_inv"))
        u = dequant_fp8_block128(cache.get(f"{p}.up_proj.weight"), cache.get(f"{p}.up_proj.weight_scale_inv"))
        # Interleave gate/up rows: [2*I, H]
        w13 = torch.stack([g, u], dim=1).reshape(2 * I, H)
        w2 = dequant_fp8_block128(cache.get(f"{p}.down_proj.weight"), cache.get(f"{p}.down_proj.weight_scale_inv"))
        q13, s13, o13 = quantize_nvfp4_matrix(w13)
        q2, s2, o2 = quantize_nvfp4_matrix(w2)
        return e, q13, s13, o13, q2, s2, o2

    with open(dst / "moe_nvfp4.bin", "wb") as f:
        def write_moe(name: str, arr: np.ndarray):
            pos = f.tell()
            aligned = align_up(pos)
            if aligned > pos:
                f.write(b"\x00" * (aligned - pos))
            raw = arr.tobytes()
            moe_map[name] = [aligned, len(raw)]
            f.write(raw)

        for il in range(n_layers):
            tl = time.time()
            # Pre-allocate layer buffers
            w13_q = np.empty((n_experts, 2 * I, H // 2), dtype=np.uint8)
            w13_s = np.empty((n_experts, 2 * I, H // 16), dtype=np.uint8)
            w13_o = np.empty((n_experts,), dtype=np.float32)
            w2_q = np.empty((n_experts, H, I // 2), dtype=np.uint8)
            w2_s = np.empty((n_experts, H, I // 16), dtype=np.uint8)
            w2_o = np.empty((n_experts,), dtype=np.float32)

            with ThreadPoolExecutor(max_workers=args.threads) as ex:
                for e, q13, s13, o13, q2, s2, o2 in ex.map(lambda idx: pack_one_expert(il, idx), range(n_experts)):
                    w13_q[e] = q13
                    w13_s[e] = s13
                    w13_o[e] = o13
                    w2_q[e] = q2
                    w2_s[e] = s2
                    w2_o[e] = o2

            write_moe(f"L{il}.w13_q", w13_q)
            write_moe(f"L{il}.w13_s", w13_s)
            write_moe(f"L{il}.w13_o", w13_o)
            write_moe(f"L{il}.w2_q", w2_q)
            write_moe(f"L{il}.w2_s", w2_s)
            write_moe(f"L{il}.w2_o", w2_o)
            cache.clear()
            if (il + 1) % 5 == 0 or il == 0:
                print(f"  layer {il+1:2d}/{n_layers} packed in {time.time()-tl:.1f}s", flush=True)
        moe_size = f.tell()

    meta = {
        "format": "qwen4_vk_v1",
        "hidden_size": H,
        "vocab_size": tc["vocab_size"],
        "num_layers": n_layers,
        "layer_types": layer_types,
        "hc_count": tc["hc_count"],
        "hc_lowrank": tc["hc_lowrank"],
        "rms_norm_eps": tc["rms_norm_eps"],
        "eos_token_id": tc["eos_token_id"],
        "num_attention_heads": tc["num_attention_heads"],
        "num_key_value_heads": tc["num_key_value_heads"],
        "head_dim": tc["head_dim"],
        "partial_rotary_factor": tc["partial_rotary_factor"],
        "rope_theta": tc["rope_parameters"]["rope_theta"],
        "indexer_n_heads": tc["indexer_n_heads"],
        "indexer_kv_heads": tc["indexer_kv_heads"],
        "indexer_head_dim": tc["indexer_head_dim"],
        "indexer_compress_ratio": tc["indexer_compress_ratio"],
        "indexer_budget": tc["indexer_budget"],
        "linear_conv_kernel_dim": tc["linear_conv_kernel_dim"],
        "linear_num_key_heads": tc["linear_num_key_heads"],
        "linear_key_head_dim": tc["linear_key_head_dim"],
        "linear_num_value_heads": tc["linear_num_value_heads"],
        "linear_value_head_dim": tc["linear_value_head_dim"],
        "num_experts": n_experts,
        "num_experts_per_tok": tc["num_experts_per_tok"],
        "moe_intermediate_size": I,
        "shared_expert_intermediate_size": tc["shared_expert_intermediate_size"],
        "ple_layer": ple_layer,
        "ple_ngram_size": tc["ngram_size"],
        "ple_heads_per_ngram": tc["heads_per_ngram"],
        "ple_conv_kernel_size": tc["ple_conv_kernel_size"],
        "ple_rows": ple_rows,
        "ple_row_dim": ple_row_dim,
        "ple_scale": ple_scale,
        "ple_multipliers": ple_mults,
        "ple_head_offsets": ple_offsets,
        "ple_head_vocab_sizes": ple_vocabs,
        "dense_size": dense_size,
        "moe_size": moe_size,
        "dense_map": dense_map,
        "moe_map": moe_map,
    }
    with open(dst / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"PACK_COMPLETE in {time.time()-t0:.1f}s | dense={dense_size/1024**3:.2f} GiB | moe={moe_size/1024**3:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
