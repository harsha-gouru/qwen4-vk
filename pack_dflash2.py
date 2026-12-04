#!/usr/bin/env python3
"""Pack RadixArk/Qwen4-35B-A3B-Dflash2 into qwen4-vk binary format.

Outputs in --out-dir (default models/qwen4-nvfp4-bf16):
  - dflash2_gpu.bin    : Per-row FP8 E4M3FN projections + BF16 norms & conv base_kernels
  - dflash2_cb_cpu.bin : BF16 hidden_projection + predecessor/successor codebooks (CPU mmap)
  - dflash2_meta.json  : Offsets, shapes, and DFlash2 hyperparameters
"""
import argparse, json, os, time
import numpy as np
import torch
from safetensors import safe_open

ALIGN = 256
FP8_MAX = 448.0


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def quant_fp8_per_row(w: torch.Tensor):
    """Per-row FP8 E4M3FN matching repack_dense_fp8.py:
    returns (q_u8 [out, in], scale_f32 [out]).
    """
    wf = w.float()
    row_max = wf.abs().amax(dim=-1)
    scale = (row_max / FP8_MAX).clamp(min=1e-12)
    q = (wf / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).contiguous().numpy(), scale.contiguous().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="models/Qwen4-35B-A3B-Dflash2")
    ap.add_argument("--out-dir", default="models/qwen4-nvfp4-bf16")
    args = ap.parse_args()

    t0 = time.time()
    cfg_path = os.path.join(args.src, "config.json")
    st_path = os.path.join(args.src, "model.safetensors")
    with open(cfg_path) as f:
        cfg = json.load(f)

    dcfg = cfg["dflash_config"]
    n_layers = int(cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    I = int(cfg["intermediate_size"])
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    V = int(cfg["vocab_size"])
    rank = int(dcfg["selector_rank"])

    os.makedirs(args.out_dir, exist_ok=True)
    gpu_path = os.path.join(args.out_dir, "dflash2_gpu.bin")
    cpu_path = os.path.join(args.out_dir, "dflash2_cb_cpu.bin")
    meta_path = os.path.join(args.out_dir, "dflash2_meta.json")

    tensors_meta = {}
    gpu_chunks = []
    gpu_off = 0

    def add_gpu_raw(name: str, arr: np.ndarray, dtype_str: str, shape=None):
        nonlocal gpu_off
        pad = align_up(gpu_off) - gpu_off
        if pad:
            gpu_chunks.append(b"\x00" * pad)
            gpu_off += pad
        raw = arr.tobytes()
        tensors_meta[name] = {
            "off": gpu_off,
            "nbytes": len(raw),
            "shape": list(shape if shape is not None else arr.shape),
            "dtype": dtype_str,
        }
        gpu_chunks.append(raw)
        gpu_off += len(raw)

    def add_gpu_bf16(name: str, t: torch.Tensor):
        u16 = t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        add_gpu_raw(name, u16, "bf16", list(t.shape))

    def add_gpu_f32(name: str, t: torch.Tensor):
        f32 = t.float().contiguous().numpy()
        add_gpu_raw(name, f32, "f32", list(t.shape))

    def add_gpu_fp8(name: str, t: torch.Tensor):
        q, sc = quant_fp8_per_row(t)
        add_gpu_raw(name + ".q", q, "fp8_e4m3", list(t.shape))
        add_gpu_raw(name + ".s", sc, "f32", [t.shape[0]])

    max_rel_err = 0.0
    with safe_open(st_path, framework="pt", device="cpu") as f:
        # Top-level target context projection & norms
        add_gpu_fp8("fc", f.get_tensor("fc.weight"))
        add_gpu_f32("hidden_norm", f.get_tensor("hidden_norm.weight"))
        add_gpu_f32("norm", f.get_tensor("norm.weight"))

        for i in range(n_layers):
            p = f"layers.{i}"
            add_gpu_f32(f"{p}.input_layernorm", f.get_tensor(f"{p}.input_layernorm.weight"))
            add_gpu_f32(f"{p}.post_attention_layernorm", f.get_tensor(f"{p}.post_attention_layernorm.weight"))
            add_gpu_f32(f"{p}.q_norm", f.get_tensor(f"{p}.self_attn.q_norm.weight"))
            add_gpu_f32(f"{p}.k_norm", f.get_tensor(f"{p}.self_attn.k_norm.weight"))

            # Fused QKV: [Q (2048), K (256), V (256)] -> [2560, 2048]
            # Row offset 2048 gives contiguous [K, V] of shape [512, 2048] for ctx KV injection!
            wq = f.get_tensor(f"{p}.self_attn.q_proj.weight")
            wk = f.get_tensor(f"{p}.self_attn.k_proj.weight")
            wv = f.get_tensor(f"{p}.self_attn.v_proj.weight")
            wqkv = torch.cat([wq, wk, wv], dim=0)
            add_gpu_fp8(f"{p}.qkv_proj", wqkv)
            add_gpu_fp8(f"{p}.o_proj", f.get_tensor(f"{p}.self_attn.o_proj.weight"))

            # Fused Gate+Up: [gate (6144), up (6144)] -> [12288, 2048]
            wgate = f.get_tensor(f"{p}.mlp.gate_proj.weight")
            wup = f.get_tensor(f"{p}.mlp.up_proj.weight")
            add_gpu_fp8(f"{p}.gate_up_proj", torch.cat([wgate, wup], dim=0))
            add_gpu_fp8(f"{p}.down_proj", f.get_tensor(f"{p}.mlp.down_proj.weight"))

            # Dynamic grouped conv2 (base_kernel [2, 2, 2048] in f32, kernel_projection [512, 2048] in fp8)
            add_gpu_f32(f"{p}.attn_conv_base", f.get_tensor(f"{p}.attention_conv.base_kernel"))
            add_gpu_fp8(f"{p}.attn_conv_proj", f.get_tensor(f"{p}.attention_conv.kernel_projection.weight"))
            add_gpu_f32(f"{p}.mlp_conv_base", f.get_tensor(f"{p}.mlp_conv.base_kernel"))
            add_gpu_fp8(f"{p}.mlp_conv_proj", f.get_tensor(f"{p}.mlp_conv.kernel_projection.weight"))

            # Quick FP8 quantization sanity check on layer 0 q_proj
            if i == 0:
                q_u8, sc = quant_fp8_per_row(wq)
                deq = torch.from_numpy(q_u8).view(torch.float8_e4m3fn).float() * torch.from_numpy(sc)[:, None]
                rel = (wq.float() - deq).norm() / wq.float().norm()
                max_rel_err = float(rel)

        # CPU-mmap selector tables (0 VRAM!)
        cpu_meta = {}
        cpu_off = 0
        with open(cpu_path, "wb") as cf:
            for key, short in [
                ("candidate_selector.hidden_projection.weight", "hidden_projection"),
                ("candidate_selector.predecessor_codebook", "predecessor_codebook"),
                ("candidate_selector.successor_codebook", "successor_codebook"),
            ]:
                t = f.get_tensor(key)
                u16 = t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
                raw = u16.tobytes()
                cpu_meta[short] = {
                    "off": cpu_off,
                    "nbytes": len(raw),
                    "shape": list(t.shape),
                    "dtype": "bf16",
                }
                cf.write(raw)
                cpu_off += len(raw)

    with open(gpu_path, "wb") as gf:
        for ch in gpu_chunks:
            gf.write(ch)

    meta = {
        "n_layers": n_layers,
        "hidden_size": H,
        "intermediate_size": I,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "vocab_size": V,
        "rms_norm_eps": float(cfg["rms_norm_eps"]),
        "rope_theta": float(cfg["rope_theta"]),
        "sliding_window": int(cfg["sliding_window"]),
        "block_size": int(dcfg["block_size"]),
        "mask_token_id": int(dcfg["mask_token_id"]),
        "target_layer_ids": [int(x) for x in dcfg["target_layer_ids"]],
        "conv_kernel_size": int(dcfg["conv_kernel_size"]),
        "conv_group_size": int(dcfg["conv_group_size"]),
        "selector_rank": rank,
        "selector_top_k": int(dcfg["selector_top_k"]),
        "output_multiplier": float(dcfg.get("output_multiplier", 1.0)),
        "gpu_nbytes": gpu_off,
        "cpu_nbytes": cpu_off,
        "gpu_tensors": tensors_meta,
        "cpu_tensors": cpu_meta,
    }
    with open(meta_path, "w") as mf:
        json.dump(meta, mf, indent=2)

    print(
        f"Packed DFlash2 in {time.time()-t0:.2f}s: "
        f"gpu={gpu_off/1048576:.1f} MiB, cpu={cpu_off/1048576:.1f} MiB, "
        f"fp8_rel_err={max_rel_err:.4f}"
    )


if __name__ == "__main__":
    main()
