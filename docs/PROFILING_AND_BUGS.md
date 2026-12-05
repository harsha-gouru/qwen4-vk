# Profiling Findings, Bugs Fixed & Dead Ends (`qwen4-vk` on AMD R9700)

All measurements taken on Omarchy (Arch Linux, RADV Vulkan 1.3, AMD Radeon AI PRO R9700 `gfx1201`, 31.86 GiB VRAM, 640 GB/s GDDR6, i7-13700KF, 62 GiB RAM) on `2026-12-05`. Every claim below is `measured` via `VkQueryPool` hardware timestamps (`10 ns` period) or live `/v1/chat/completions` runs.

---

## 1. Bugs & Bottlenecks Found and Fixed

### Bug 1: Multi-turn prefix cache wiped on every turn (`cached_tokens = 0`)
- **Symptom:** Multi-turn `pi` sessions at ~30k context took `22–25 s` of full prefill on every single turn (`measured`).
- **Root cause:** `qwen4_vk.cpp` only reused recurrent GDN + QSA state when `state_tokens` was a strict exact prefix of the new prompt. Because Qwen4 chat templates strip `<think>...</think>` blocks from earlier turns (and GDN is recurrent, so you cannot slice it back like a KV cache), `std::equal` failed and `reset_state()` wiped the entire 30k-token state.
- **Fix:** Added a 12-slot host-RAM checkpoint ring (`~63 MiB` each, `0 GiB` VRAM) of `state_buf` snapped at **4-token-aligned** boundaries (right before the `<|im_start|>assistant\n<think>\n` suffix of each turn, plus every 4,096 tokens). Because 4-aligned positions mean QSA KV + pooled 4× indexer blocks `< pos` are already finalized in VRAM, restoring `state_buf` takes ~4 ms and reuses QSA KV in place.
- **Result (`measured`):** 3.7k-token Turn-2 with `<think>` stripped went from `2.92 s` (`cached = 0`) → **`0.33 s` (`cached = 3,664 / 3,706` = 98.9% hit, 8.8× faster)** with exact lossless parity (`ckpt == cold: True`).

### Bug 2: `gdn_step.comp` 128-VGPR pressure / 1-wave occupancy (75% of GPU idle)
- **Symptom:** 30 GDN layers took `1,023.1 µs` (`813 µs` warm clocks) to read + write only `120 MB` of recurrent state (`148 GB/s` — 4× below roofline) (`measured`).
- **Root cause:** `gdn_step.comp` kept `float s_reg[128]` per thread on a 64-WG dispatch (`local_size_x = 64`), consuming 150+ VGPRs/thread and leaving 75% of the R9700's 64 CUs idle with zero latency hiding.
- **Fix:** Split the 128 k-rows across **4 waves per workgroup (`local_size_y = 4`, `float s_reg[32]` per thread)** → 256 active waves across 64 CUs, zero VGPR spilling, same exact 1R+1W VRAM traffic.
- **Result (`measured`):** `gdn_step` dropped **`1,023.1 µs → 230.5 µs` (4.44× faster, -77.5%, `520 GB/s` effective)** with 0-token divergence.

### Bug 3: Unfused MLP→Attn Hyper-Connections + 1-wave `hc_up_mix` / `hc_post_norm`
- **Symptom:** `hc_mix` was the #1 GPU bottleneck at `2,918.2 µs` (`30.0%` of GPU time) despite reading only `320 MB` of FP8 weights (`measured`).
- **Root cause:** `hc_post_norm` was only wired for Attn→MLP (40 layers) and not MLP→next-Attn (38 eligible layers), leaving 38 extra dispatches + 38 full-GPU barriers. `hc_up_mix_fp8.comp` ran 1 wave/WG (256 WGs rebuilding `s_lut[256]` + `s_lo[256]`), and `hc_post_norm.comp` ran 1 wave/WG reading `res` twice.
- **Fix:** Wired MLP→next-Attn `hc_post_norm` for all 38 eligible layers (`-38` dispatches & barriers), vectorized `hc_post_norm.comp` to `vec4` + 4 waves/WG with register-cached `res`, and scaled `hc_up_mix_fp8.comp` to 4 waves/WG (`64` WGs, 256 threads = 1 LUT load/thread).
- **Result (`measured`):** `hc_mix` dropped **`2,918.2 µs → 1,164.9 µs` (2.50× faster, -60.1%)**.

### Bug 4: Cold LUKS-NVMe page faults on CPU-mmap 20.5 GB Engram table
- **Symptom:** Real wall `B=1` decode had `~2.58 ms/tok` of CPU prep overhead (`45.3 ms` worst-case for 16 cold random reads on LUKS-encrypted NVMe vs `11.8 µs` warm in RAM — 3,842× gap) (`measured`).
- **Root cause:** `engram_fp8.bin` (`20.48 GB`) was opened with `mmap(MADV_RANDOM)` and never pre-warmed, so unseen n-grams triggered synchronous encrypted NVMe faults inside decode.
- **Fix:** Added a non-blocking background thread on startup that sequentially `pread`s `embed_bf16.bin`, `dflash2_cb_cpu.bin`, and (only when `MemAvailable >= 28 GiB`) `engram_fp8.bin` into the Linux page cache, then sets `MADV_RANDOM`.
- **Result (`measured`):** `real_prep_us` dropped **`2,577 µs → 21–29 µs` (~100× faster)** with zero startup delay.

---

## 2. Dead Ends Tested & Reverted (Do Not Repeat)

1. **Inline ALU FP8 E4M3FN decode vs. LDS `s_lut[256]` (`measured` regression):**
   - Replacing `s_lut[256]` with branchy inline ALU `decode_e4m3` in `matvec_fp8.comp` **regressed** `gpu_us` by **`+1.12 ms`** (`lm_head` `865 → 1,212 µs`, `gdn_projs` `1,414 → 1,765 µs`). On RDNA4, `ds_read_b32` LDS lookups are hidden behind GDDR6 latency whereas 10+ VALU ops/byte become ALU-bound. **Reverted.**
2. **Unlocking DFlash2 speculative decoding past `2,048` tokens (`measured` regression):**
   - Removing `prompt.size() <= eng.df_W` (`2,048`) and injecting the last 2,048 tokens worked losslessly, **but** at `4,446` tokens decode speed **dropped from `92–130 tok/s` (pure `B=1`) down to `55.9–57.1 tok/s`** (`draft = 32–41%`). Past 2k tokens, `B=5` QSA sparse verification + full `W=2048` 5-layer draft costs ~45 ms/step vs ~7.7 ms/tok for pure `B=1`. **Reverted.**

---

## 3. Summary Impact (`measured`, R9700 `512k` FP8 KV, `26.38 GiB` VRAM)

| Metric | Before | After | Gain |
|---|---:|---:|---:|
| `gdn_step` (30 layers) | `1,023.1 µs` | **`230.5 µs`** | **4.44× faster** |
| `hc_mix` (80 calls) | `2,918.2 µs` | **`1,164.9 µs`** | **2.50× faster** |
| Total GPU time (`gpu_us`) | `9,738.7 µs` | **`6,643.3 µs`** | **-31.8%** |
| Pure GPU decode (`gpu_tok_s`) | `102.7 tok/s` | **`150.5 tok/s`** | **+46.6%** |
| Pure `B=1` wall decode (`real_tok_s`) | `78.9 tok/s` | **`130.1 tok/s`** | **+64.9%** |
| `code_47` (DFlash2 K=4) | `147.4 tok/s` | **`173.9 tok/s`** | **+105% vs llama.cpp** |
| Effective GDDR6 bandwidth | `313.8 GB/s` (`49.0%`) | **`460.0 GB/s` (`71.9%`)** | **+22.9 pp** |
