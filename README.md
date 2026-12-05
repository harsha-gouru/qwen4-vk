# qwen4-vk

I wanted to run Alibaba's **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** with **512k FP8 KV context** on an **AMD Radeon AI PRO R9700 (32 GB)** without installing ROCm, Triton, or GGUF.

So I wrote a standalone C++17 + Vulkan 1.3 inference engine (`41` GLSL compute shaders in `shaders/` using RDNA4 Wave64 subgroups and `VK_KHR_cooperative_matrix` WMMA) that packs official `Qwen/Qwen4-35B-A3B-FP8` safetensors directly into GPU-native NVFP4/FP8 weights, keeps the 20B Layer-1 Engram n-gram table memory-mapped on CPU (`0 GiB` VRAM), wires both **[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** (5-layer dynamic grouped-conv drafter with CPU-mmap candidate selector, `block_size=8`) and Qwen4's official 1-layer MTP head for lossless speculative decoding, and exposes an OpenAI-compatible SSE server with two-tier RAM/SSD KV persistence.

---

## Architecture & Memory Budget on R9700 (31.86 GiB VRAM)

`Qwen4-35B-A3B` is a 40-layer hybrid MoE (`35B` total / `3B` active, plus a `20.5B` Layer-1 n-gram Engram table and a `2B` 1-layer MTP head):

- **30 Gated DeltaNet (GDN) layers + 10 Qwen Sparse Attention (QSA) layers (3:1):** GDN keeps a fixed `60 MiB` recurrent state regardless of context length; only 10 layers store KV (`2` KV heads × `256` dim) with a 4×-compressed MQA indexer (`budget = 2,048` tokens).
- **4-branch Hyper-Connections (`hc = 4`, `lowrank = 256`):** replaces standard residual layer norms across all 40 layers.
- **Why pure FP8 won't fit in 32 GB VRAM:** the `40 × 256` routed MoE experts alone take `30.0 GiB` in FP8 (`33.5 GiB` with dense weights). Packing **only** the routed experts to **NVFP4 (`group_size = 16`)**, large dense projections + `lm_head` to **per-row FP8 E4M3FN**, and QSA KV to **FP8 E4M3** brings total VRAM to **`26.38 / 31.86 GiB`** with **full 512k context + DFlash2** (`5.48 GiB` free).

| Component | Precision / Placement | VRAM |
|---|---|---:|
| Routed MoE (`40 × 256` experts, top-8) | NVFP4 (`group_size=16` E2M1 + E4M3) | 16.88 GiB |
| Dense GDN / QSA / HC / Shared / `lm_head` | Per-row FP8 E4M3FN (norms/routers/indexer BF16/F32) | 2.21 GiB |
| 512k QSA KV + 4×-compressed indexer | **FP8 E4M3** KV + FP16 indexer (10 layers, 512-tok `idx_raw` ring) | 5.42 GiB |
| DFlash2 5-layer drafter + 2k KV + 8× GDN rollback | Per-row FP8 (`256 MiB`) + FP16 KV (`10 MiB`) + O(1) ring (`505 MiB`) | 0.77 GiB |
| Layer-2 20B Engram (`20.5 GiB`) + `embed_tokens` (`0.95 GiB`) + DFlash2 codebooks (`244 MiB`) | CPU `mmap` + async RAM pre-warm (`MADV_RANDOM`, `21 µs` lookup) | **0.00 GiB** |
| **Total Resident VRAM (`ctx = 524,288`)** | **100% GPU weights + KV** | **26.38 GiB** |

---

## Apples-to-Apples Benchmark on AMD R9700 (`ctx = 262,144`)

Measured on Omarchy (Arch Linux, RADV Vulkan 1.3, AMD Radeon AI PRO R9700 `gfx1201`, i7-13700KF, 62 GiB RAM) using [`bench_vs_llamacpp.py`](bench_vs_llamacpp.py) against mainline `llama.cpp` Vulkan (`59b7165`, Qwen4 PR #33626) running official `ggml-org/Qwen4-35B-A3B-GGUF` (`Q4_K_M` + `mtp-Q4_K_M`, `temp = 0.0`, identical prompts):

| Engine (`ctx = 262,144`) | VRAM | Cold Load | `code_47` Decode (Wall) | `5.6k` Prefill / Decode | `16k` Prefill / Decode |
|---|---:|---:|---:|---:|---:|
| **`qwen4-vk` (512k FP8 KV + 4-wave GDN/HC + DFlash2 K=4)** | **26.38 GiB** | **2.71 s** | **173.9 tok/s (1.06 s)** | 1,332 / **96.9 tok/s** | 1,441 / **100.2 tok/s** |
| `llama.cpp` Vulkan (`Q4_K_M` + MTP K=3) | 30.97 GiB | 6.77 s | 84.7 tok/s (2.60 s) | 1,461 / 75.3 tok/s | 1,619 / 96.6 tok/s |
| `llama.cpp` Vulkan (`Q4_K_M`, no MTP) | 29.33 GiB | 5.38 s | 85.4 tok/s (2.05 s) | **3,727** / 85.8 tok/s | **3,784** / 83.2 tok/s |

- **Exact needle recall** on both `5,662`-token (`COBALT-FALCON-9472`) and `16,064`-token (`TITANIUM-HAWK-3141`) QSA sparse prompts (pure GPU 2-pass radix-select + 512-element bitonic sort, zero CPU syncs).
- **Lossless greedy parity:** DFlash2 matches `K=0` baseline across `200 / 200` tokens (`0`-token divergence) using an 8-slot O(1) GPU GDN/PLE rollback ring (`0.10 ms` rollback).
- **Peak code decode:** **`173.9 tok/s`** wall (`1.06 s` total for 160 tokens — **+105% / 2.05× faster decode** than `llama.cpp` Vulkan's `84.7 tok/s`, `2.60 s`; **`130.1 tok/s`** pure `B=1` wall / **`150.5 tok/s`** GPU at **`71.9%`** of R9700's `640 GB/s` GDDR6 roofline; `0.07–0.13 s` SSD `Q4KV` slot restore).
- **Multi-turn prefix reuse:** 12-slot 4-aligned host-RAM GDN/PLE state checkpoints (`~63 MiB` each, `0 GiB` VRAM) keep `98.9%` prefix cache hits even when `<think>` blocks are stripped between turns (`2.92 s → 0.33 s` Turn-2 wall time, lossless). See [docs/PROFILING_AND_BUGS.md](docs/PROFILING_AND_BUGS.md) for the full bug & profiling log.

---

![Qwen4-35B-A3B vs llama.cpp Vulkan on AMD R9700](docs/charts/01_qwen4_vs_llamacpp.png)

---

## Key Vulkan Optimizations That Took Decode from `44 → 173.9 tok/s`

![Step-by-Step Optimization Ladder](docs/charts/02_qwen4_optimization_ladder.png)

![VkQueryPool GPU Breakdown](docs/charts/03_qwen4_gpu_breakdown.png)

1. **Per-row FP8 dense + `lm_head` (`matvec_fp8.comp` with `s_lut[256]` LDS):** cut active decode bandwidth from `5.45 → 2.85 GiB/tok` and freed `2.11 GiB` VRAM.
2. **Parallel Wave64 subgroup `moe_router.comp`:** replaced a serial thread-0 `8×256` loop (`5.69 ms`) with 8 Wave64 `subgroupMax`/`subgroupMin` rounds (`0.29 ms`, **19× faster**).
3. **High-occupancy 4-wave `gdn_step.comp` (`s_reg[32]`):** split the 128 k-rows across 4 waves/WG (256 waves across 64 CUs, eliminating 128-VGPR spilling), collapsing GDN recurrence from `1,023 → 230.5 µs` (**4.44× faster**, `520 GB/s` effective).
4. **Fused Hyper-Connections (`hc_post_norm` on all 78 Attn→MLP & MLP→Attn boundaries + 4-wave `hc_up_mix_fp8` & `hc_post_norm`):** cut `hc_mix` from `2,918 → 1,165 µs` (**2.50× faster**).
5. **Async RAM pre-warm for 20.5 GB CPU-mmap Engram:** eliminates `45.3 ms` cold LUKS-NVMe page-fault spikes (guarded by `MemAvailable >= 28 GiB`), cutting CPU prep from `2,577 → 21 µs` (**~100× faster**).
6. **Single-submit 512k QSA sparse attention:** GPU 2-pass 8-bit MSB radix-select + 512 bitonic sort (`qsa_topk512.comp`) + Split-K decode (`n_splits = 8`) jumped 5.6k–16k decode to `96.9–100.2 tok/s`.
7. **RDNA4 WMMA prefill (`VK_KHR_cooperative_matrix`, `MAX_BATCH = 256`):** 64×64×32 FP16→FP32 WMMA for FP8 dense (`mat_fp8_gemm.comp`) and 256-expert grouped NVFP4 MoE (`moe_group_batch.comp` + `moe_nvfp4_gemm.comp`) jumped prefill from `203 → 1,441+ tok/s` (**7.2× faster**).
8. **4-aligned GDN/PLE multi-turn state checkpoints:** 12-slot host-RAM ring (`0 GiB` VRAM) avoids wiping 30k+ recurrent state when `<think>` is stripped between turns (**8.8× faster** Turn-2 prefill).

Full root-cause log of bugs fixed and reverted experiments: **[docs/PROFILING_AND_BUGS.md](docs/PROFILING_AND_BUGS.md)**.

---

## Quick Start (No Weights Included — Pack Directly from Official HF)

Requires `g++`, `glslc` (shaderc), Vulkan 1.3 (`libvulkan`), and Python 3.12+ (`torch`, `safetensors`, `tokenizers`, `numpy`, `huggingface_hub`).

```bash
# 1. Build 41 SPIR-V shaders + qwen4_vk C++ engine
make all

# 2. Download official Qwen/Qwen4-35B-A3B-FP8 (~60 GB)
python3 download_model.py

# 3. Pack NVFP4 MoE + FP8 dense + CPU-mmap FP8 Engram + DFlash2 / MTP (~2 min total)
python3 pack_weights.py
python3 repack_dense_fp8.py
python3 pack_dflash2.py
python3 pack_mtp.py

# 4. Serve OpenAI-compatible HTTP + SSE API with 512k FP8 KV
python3 server.py --model-dir models/qwen4-nvfp4-bf16 --shader-dir shaders --max-ctx 524288 --port 8081
```

## License

MIT
