#!/usr/bin/env python3
"""Pack official 1-layer MTP head (mtp.*) from Qwen/Qwen4-35B-A3B-FP8 into mtp.bin + mtp_meta.json."""
import json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from pack_weights import dequant_fp8_block128, quantize_nvfp4_matrix, align_up, to_bf16_bytes, to_f32_bytes

def quant_fp8_row(t: torch.Tensor):
    f = t.float()
    amax = f.abs().amax(dim=1)
    scale = (amax / 448.0).clamp(min=1e-12)
    q = (f / scale.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).contiguous().numpy().tobytes(), scale.to(torch.float32).contiguous().numpy().tobytes()

def main():
    t0 = time.time()
    src = Path("/home/sri/Projects/qwen4-vk/models/Qwen4-35B-A3B-FP8")
    dst = Path("/home/sri/Projects/qwen4-vk/models/qwen4-nvfp4-bf16")
    wm = json.load(open(src / "model.safetensors.index.json"))["weight_map"]
    meta = json.load(open(dst / "meta.json"))
    H, E, I = meta["hidden_size"], meta["num_experts"], meta["moe_intermediate_size"]

    # Cache open shards for mtp.*
    mtp_files = sorted({wm[k] for k in wm if k.startswith("mtp.")})
    handles = {fn: safe_open(str(src / fn), framework="pt", device="cpu") for fn in mtp_files}
    def get(k): return handles[wm[k]].get_tensor(k)

    print("MTP shapes:",
          "enorm", list(get("mtp.pre_fc_norm_embedding.weight").shape),
          "hnorm", list(get("mtp.pre_fc_norm_hidden.weight").shape),
          "fc_e",  list(get("mtp.fc_embedding.weight").shape),
          "fc_h",  list(get("mtp.fc_hidden.weight").shape), flush=True)

    mtp_map = {}
    with open(dst / "mtp.bin", "wb") as f:
        def write_raw(name: str, data: bytes):
            pos = f.tell()
            al = align_up(pos)
            if al > pos: f.write(b"\x00" * (al - pos))
            mtp_map[name] = [al, len(data)]
            f.write(data)
        def write_fp8(name: str, t: torch.Tensor):
            q, s = quant_fp8_row(t)
            write_raw(name, q)
            write_raw(name + ".scale", s)

        # Pre-FC norms (+1 folded) & projections
        write_raw("enorm", to_f32_bytes(get("mtp.pre_fc_norm_embedding.weight").float() + 1.0))
        write_raw("hnorm", to_f32_bytes(get("mtp.pre_fc_norm_hidden.weight").float() + 1.0))
        write_fp8("fc_emb", get("mtp.fc_embedding.weight"))
        write_fp8("fc_hid", get("mtp.fc_hidden.weight"))

        # MTP final HC head mixer
        write_raw("hc_head_norm", to_f32_bytes(get("mtp.hyper_connection_mixer.hc_norm.weight").float() + 1.0))
        write_fp8("hc_head_down", get("mtp.hyper_connection_mixer.input_mix_weight_down.weight"))
        write_fp8("hc_head_up",   get("mtp.hyper_connection_mixer.input_mix_weight_up.weight"))

        # MTP layer 0 (QSA + HC + MoE + Shared)
        p = "mtp.layers.0"
        write_raw("ahc_norm",   to_f32_bytes(get(f"{p}.attn_hyper_connection.hc_norm.weight").float() + 1.0))
        write_fp8("ahc_down",   get(f"{p}.attn_hyper_connection.input_mix_weight_down.weight"))
        write_fp8("ahc_up",     get(f"{p}.attn_hyper_connection.input_mix_weight_up.weight"))
        write_raw("ahc_inject", to_bf16_bytes(get(f"{p}.attn_hyper_connection.block_inject_weight.weight")))

        write_raw("mhc_norm",   to_f32_bytes(get(f"{p}.mlp_hyper_connection.hc_norm.weight").float() + 1.0))
        write_fp8("mhc_down",   get(f"{p}.mlp_hyper_connection.input_mix_weight_down.weight"))
        write_fp8("mhc_up",     get(f"{p}.mlp_hyper_connection.input_mix_weight_up.weight"))
        write_raw("mhc_inject", to_bf16_bytes(get(f"{p}.mlp_hyper_connection.block_inject_weight.weight")))

        write_fp8("q_proj", get(f"{p}.self_attn.q_proj.weight"))
        write_fp8("k_proj", get(f"{p}.self_attn.k_proj.weight"))
        write_fp8("v_proj", get(f"{p}.self_attn.v_proj.weight"))
        write_fp8("o_proj", get(f"{p}.self_attn.o_proj.weight"))
        write_raw("q_norm", to_f32_bytes(get(f"{p}.self_attn.q_norm.weight").float() + 1.0))
        write_raw("k_norm", to_f32_bytes(get(f"{p}.self_attn.k_norm.weight").float() + 1.0))
        iqk = get(f"{p}.self_attn.indexer.index_qk_proj.weight")
        n_iq = meta["indexer_n_heads"] * meta["indexer_head_dim"]
        write_raw("idx_q_proj", to_bf16_bytes(iqk[:n_iq]))
        write_raw("idx_k_proj", to_bf16_bytes(iqk[n_iq:]))
        write_raw("idx_q_norm", to_f32_bytes(get(f"{p}.self_attn.indexer.q_layernorm.weight").float() + 1.0))
        write_raw("idx_k_norm", to_f32_bytes(get(f"{p}.self_attn.indexer.k_layernorm.weight").float() + 1.0))

        write_raw("moe_gate", to_bf16_bytes(get(f"{p}.mlp.gate.weight")))
        write_raw("sh_gate",  to_bf16_bytes(get(f"{p}.mlp.shared_expert_gate.weight")))
        sg = get(f"{p}.mlp.shared_expert.gate_proj.weight")
        su = get(f"{p}.mlp.shared_expert.up_proj.weight")
        sh_w13 = torch.stack([sg, su], dim=1).reshape(-1, sg.shape[1])
        write_fp8("sh_w13", sh_w13)
        write_fp8("sh_w2",  get(f"{p}.mlp.shared_expert.down_proj.weight"))

        # Pack 256 routed experts to NVFP4
        w13_q = np.empty((E, 2 * I, H // 2), dtype=np.uint8)
        w13_s = np.empty((E, 2 * I, H // 16), dtype=np.uint8)
        w13_o = np.empty((E,), dtype=np.float32)
        w2_q  = np.empty((E, H, I // 2), dtype=np.uint8)
        w2_s  = np.empty((E, H, I // 16), dtype=np.uint8)
        w2_o  = np.empty((E,), dtype=np.float32)

        def pack_e(e):
            ep = f"{p}.mlp.experts.{e}"
            g = dequant_fp8_block128(get(f"{ep}.gate_proj.weight"), get(f"{ep}.gate_proj.weight_scale_inv"))
            u = dequant_fp8_block128(get(f"{ep}.up_proj.weight"), get(f"{ep}.up_proj.weight_scale_inv"))
            w13 = torch.stack([g, u], dim=1).reshape(2 * I, H)
            w2  = dequant_fp8_block128(get(f"{ep}.down_proj.weight"), get(f"{ep}.down_proj.weight_scale_inv"))
            return e, *quantize_nvfp4_matrix(w13), *quantize_nvfp4_matrix(w2)

        with ThreadPoolExecutor(max_workers=16) as ex:
            for e, q13, s13, o13, q2, s2, o2 in ex.map(pack_e, range(E)):
                w13_q[e], w13_s[e], w13_o[e] = q13, s13, o13
                w2_q[e],  w2_s[e],  w2_o[e]  = q2,  s2,  o2

        for name, arr in [("w13_q", w13_q), ("w13_s", w13_s), ("w13_o", w13_o),
                          ("w2_q", w2_q), ("w2_s", w2_s), ("w2_o", w2_o)]:
            write_raw(name, arr.tobytes())
        mtp_size = f.tell()

    json.dump({"mtp_size": mtp_size, "mtp_map": mtp_map}, open(dst / "mtp_meta.json", "w"), indent=2)
    print(f"PACK_MTP_DONE in {time.time()-t0:.1f}s | mtp.bin={mtp_size/1024**3:.3f} GiB")

if __name__ == "__main__":
    main()
