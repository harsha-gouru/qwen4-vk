# qwen4-vk

I wanted to run Alibaba's **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** with **256k lossless FP16 context** on an **AMD Radeon AI PRO R9700 (32 GB)** without installing ROCm, Triton, or GGUF.

So I wrote a standalone C++17 + Vulkan 1.3 inference engine (`41` GLSL compute shaders in `shaders/` using RDNA4 Wave64 subgroups and `VK_KHR_cooperative_matrix` WMMA) that packs official `Qwen/Qwen4-35B-A3B-FP8` safetensors directly into GPU-native NVFP4/FP8 weights, keeps the 20B Layer-1 Engram n-gram table memory-mapped on CPU (`0 GiB` VRAM), wires both **[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** (5-layer dynamic grouped-conv drafter with CPU-mmap candidate selector, `block_size=8`) and Qwen4's official 1-layer MTP head for lossless speculative decoding, and exposes an OpenAI-compatible SSE server with two-tier RAM/SSD KV persistence.

---

## Architecture & Memory Budget on R9700 (31.86 GiB VRAM)

`Qwen4-35B-A3B` is a 40-layer hybrid MoE (`35B` total / `3B` active, plus a `20.5B` Layer-1 n-gram Engram table and a `2B` 1-layer MTP head):

- **30 Gated DeltaNet (GDN) layers + 10 Qwen Sparse Attention (QSA) layers (3:1):** GDN keeps a fixed `60 MiB` recurrent state regardless of context length; only 10 layers store KV (`2` KV heads × `256` dim) with a 4×-compressed MQA indexer (`budget = 2,048` tokens).
- **4-branch Hyper-Connections (`hc = 4`, `lowrank = 256`):** replaces standard residual layer norms across all 40 layers.
- **Why pure FP8 won't fit in 32 GB VRAM:** the `40 × 256` routed MoE experts alone take `30.0 GiB` in FP8 (`33.5 GiB` with dense weights). Packing **only** the routed experts to **NVFP4 (`group_size = 16`)** and large dense projections + `lm_head` to **per-row FP8 E4M3FN** brings total VRAM to **`26.52 / 31.86 GiB`** with **full 256k lossless FP16 KV + DFlash2** (`5.34 GiB` free).

| Component | Precision / Placement | VRAM |
|---|---|---:|
| Routed MoE (`40 × 256` experts, top-8) | NVFP4 (`group_size=16` E2M1 + E4M3) | 16.88 GiB |
| Dense GDN / QSA / HC / Shared / `lm_head` | Per-row FP8 E4M3FN (norms/routers/indexer BF16/F32) | 2.21 GiB |
| 256k QSA KV + 4×-compressed indexer | Lossless **FP16** (10 layers, 512-tok `idx_raw` ring) | 5.42 GiB |
| DFlash2 5-layer drafter + 2k KV + 8× GDN rollback | Per-row FP8 (`256 MiB`) + FP16 KV (`10 MiB`) + O(1) ring (`505 MiB`) | 0.77 GiB |
| Layer-1 20B Engram (`20.5 GiB`) + `embed_tokens` (`0.95 GiB`) + DFlash2 codebooks (`244 MiB`) | CPU `mmap` (`MADV_RANDOM` + OpenMP) | **0.00 GiB** |
| **Total Resident VRAM (`ctx = 262,144`)** | **100% GPU weights + KV** | **26.52 GiB** |

---

## Apples-to-Apples Benchmark on AMD R9700 (`ctx = 262,144`)

Measured on Omarchy (Arch Linux, RADV Vulkan 1.3, AMD Radeon AI PRO R9700 `gfx1201`, i7-13700KF, 62 GiB RAM) using [`bench_vs_llamacpp.py`](bench_vs_llamacpp.py) against mainline `llama.cpp` Vulkan (`59b7165`, Qwen4 PR #33626) running official `ggml-org/Qwen4-35B-A3B-GGUF` (`Q4_K_M` + `mtp-Q4_K_M`, `temp = 0.0`, identical prompts):

| Engine (`ctx = 262,144`) | VRAM | Cold Load | `code_47` Decode (Wall) | `5.6k` Prefill / Decode | `16k` Prefill / Decode |
|---|---:|---:|---:|---:|---:|
| **`qwen4-vk` (512k FP8 KV + fused HC + DFlash2 K=4)** | **26.38 GiB** | **2.71 s** | **167.9 tok/s (1.01 s)** | 1,332 / **96.9 tok/s** | 1,441 / **100.2 tok/s** |
| `llama.cpp` Vulkan (`Q4_K_M` + MTP K=3) | 30.97 GiB | 6.77 s | 84.7 tok/s (2.60 s) | 1,461 / 75.3 tok/s | 1,619 / 96.6 tok/s |
| `llama.cpp` Vulkan (`Q4_K_M`, no MTP) | 29.33 GiB | 5.38 s | 85.4 tok/s (2.05 s) | **3,727** / 85.8 tok/s | **3,784** / 83.2 tok/s |

- **Exact needle recall** on both `5,662`-token (`COBALT-FALCON-9472`) and `16,064`-token (`TITANIUM-HAWK-3141`) QSA sparse prompts (pure GPU 2-pass radix-select + 512-element bitonic sort, zero CPU syncs).
- **Lossless greedy parity:** DFlash2 matches `K=0` baseline across `200 / 200` tokens (`0`-token divergence) using an 8-slot O(1) GPU GDN/PLE rollback ring (`0.10 ms` rollback).
- **Peak code decode:** **`167.9 tok/s`** wall (`1.01 s` total for 160 tokens — **+98% faster decode / 2.57× faster total wall time** than `llama.cpp` Vulkan's `84.7 tok/s`, `2.60 s`; **`122.5 tok/s`** pure `B=1` wall / **`136.8 tok/s`** GPU at `65.3%` GDDR6 roofline; `0.07 s` SSD `Q4KV` slot restore).

---

![Qwen4-35B-A3B vs llama.cpp Vulkan on AMD R9700](docs/charts/01_qwen4_vs_llamacpp.png)

---

## Key Vulkan Optimizations That Took Decode from `44 → 167.9 tok/s`

![Step-by-Step Optimization Ladder](docs/charts/02_qwen4_optimization_ladder.png)

![VkQueryPool GPU Breakdown](docs/charts/03_qwen4_gpu_breakdown.png)

1. **Per-row FP8 dense + `lm_head` (`matvec_fp8.comp` with `s_lut[256]` LDS):** cut active decode bandwidth from `5.45 → 2.85 GiB/tok` and freed `2.11 GiB` VRAM.
2. **Parallel Wave64 subgroup `moe_router.comp`:** replaced a serial thread-0 `8×256` loop (`5.69 ms`) with 8 Wave64 `subgroupMax`/`subgroupMin` rounds (`0.35 ms`, **16.3× faster**).
3. **Register-resident `gdn_step.comp`:** holds `s_reg[128]` in VGPRs across the batch (1R+1W instead of 2R+2W), cutting GDN decode `2.77 → 0.95 ms` (**2.9× faster**) and prefill GDN VRAM traffic **512×**.
4. **Fused Hyper-Connections (`hc_post_norm`, `hc_down_silu_fp8`, `hc_up_mix_fp8`, 4-WG `hc_inject_bf16`):** cut >280 barriers/tok and fixed a 1-WG tail stall on `hc_inject`.
5. **Single-submit 256k QSA sparse attention:** GPU 2-pass 8-bit MSB radix-select + 512 bitonic sort (`qsa_topk512.comp`) + Split-K decode (`n_splits = 8`) jumped 5.6k decode from `34.2 → 96.1 tok/s`.
6. **RDNA4 WMMA prefill (`VK_KHR_cooperative_matrix`, `MAX_BATCH = 256`):** 64×64×32 FP16→FP32 WMMA for FP8 dense (`mat_fp8_gemm.comp`) and 256-expert grouped NVFP4 MoE (`moe_group_batch.comp` + `moe_nvfp4_gemm.comp`) jumped prefill from `203 → 1,475 tok/s` (**7.2× faster**).

---

## Quick Start (No Weights Included — Pack Directly from Official HF)

Requires `g++`, `glslc` (shaderc), Vulkan 1.3 (`libvulkan`), and Python 3.12+ (`torch`, `safetensors`, `tokenizers`, `numpy`, `huggingface_hub`).

```bash
# 1. Build 28 SPIR-V shaders + qwen4_vk C++ engine
make all

# 2. Download official Qwen/Qwen4-35B-A3B-FP8 (~60 GB)
python3 download_model.py

# 3. Pack NVFP4 MoE + FP8 dense + CPU-mmap FP8 Engram + 1-layer MTP (~2 min total)
python3 pack_weights.py
python3 repack_dense_fp8.py
python3 pack_mtp.py

# 4. Serve OpenAI-compatible HTTP + SSE API with 256k lossless FP16 KV
python3 server.py --model-dir models/qwen4-nvfp4-bf16 --shader-dir shaders --max-ctx 262144 --port 8081
```

## License

MIT
