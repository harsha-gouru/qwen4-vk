#!/usr/bin/env python3
"""Convert large dense BF16 matrices in dense_bf16.bin to per-row FP8 E4M3FN (+ F32 row scales),
keeping sensitive/small tensors (norms, conv1d, gdn_a/b, hc_inject, moe_gate, sh_gate, idx_q/k) in BF16/F32.
"""
import json, time
from pathlib import Path
import numpy as np
import torch

ALIGN = 256
FP8_SUFFIXES = (
    "lm_head", "hc_head_down", "hc_head_up",
    ".ahc_down", ".ahc_up", ".mhc_down", ".mhc_up",
    ".gdn_qkv", ".gdn_z", ".gdn_out",
    ".q_proj", ".k_proj", ".v_proj", ".o_proj",
    ".sh_w13", ".sh_w2", ".ple_key", ".ple_value",
)

def align_up(x, a=ALIGN):
    return (x + a - 1) & ~(a - 1)

def get_cols(name: str, meta: dict) -> int:
    H = meta["hidden_size"]
    hc = meta["hc_count"]
    lr = meta["hc_lowrank"]
    if name in ("lm_head",) or name.endswith((".gdn_qkv", ".gdn_z", ".q_proj", ".k_proj", ".v_proj", ".sh_w13", ".ple_key", ".ple_value")):
        return H
    if name in ("hc_head_down",) or name.endswith((".ahc_down", ".mhc_down")):
        return hc * H
    if name in ("hc_head_up",) or name.endswith((".ahc_up", ".mhc_up")):
        return lr
    if name.endswith(".gdn_out"):
        return meta["linear_num_value_heads"] * meta["linear_value_head_dim"]
    if name.endswith(".o_proj"):
        return meta["num_attention_heads"] * meta["head_dim"]
    if name.endswith(".sh_w2"):
        return meta["shared_expert_intermediate_size"]
    raise ValueError(f"Unknown cols for {name}")

def main():
    t0 = time.time()
    mdir = Path("/home/sri/Projects/qwen4-vk/models/qwen4-nvfp4-bf16")
    meta = json.load(open(mdir / "meta.json"))
    src_bytes = (mdir / "dense_bf16.bin").read_bytes()
    dense_map = meta["dense_map"]
    fp8_map = {}

    with open(mdir / "dense_fp8.bin", "wb") as f:
        def write_raw(name: str, data: bytes):
            pos = f.tell()
            aligned = align_up(pos)
            if aligned > pos:
                f.write(b"\x00" * (aligned - pos))
            fp8_map[name] = [aligned, len(data)]
            f.write(data)

        for name, (off, nbytes) in dense_map.items():
            raw = src_bytes[off:off + nbytes]
            if name in FP8_SUFFIXES or name.endswith(FP8_SUFFIXES):
                C = get_cols(name, meta)
                R = (nbytes // 2) // C
                assert R * C * 2 == nbytes, f"Shape mismatch for {name}: {nbytes} vs {R}x{C}"
                t_u16 = torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16).reshape(R, C).float()
                amax = t_u16.abs().amax(dim=1)  # [R]
                scale = (amax / 448.0).clamp(min=1e-12)
                q = (t_u16 / scale.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                write_raw(name, q.view(torch.uint8).contiguous().numpy().tobytes())
                write_raw(name + ".scale", scale.to(torch.float32).contiguous().numpy().tobytes())
            else:
                write_raw(name, raw)

        fp8_size = f.tell()

    meta["dense_fp8_size"] = fp8_size
    meta["dense_fp8_map"] = fp8_map
    json.dump(meta, open(mdir / "meta.json", "w"), indent=2)
    print(f"REPACK_FP8_DONE in {time.time()-t0:.1f}s | dense_bf16={meta['dense_size']/1024**3:.2f} GiB -> dense_fp8={fp8_size/1024**3:.2f} GiB")

if __name__ == "__main__":
    main()
