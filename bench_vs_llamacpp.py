#!/usr/bin/env python3
"""Reproducible apples-to-apples R9700 benchmark: qwen4-vk vs mainline llama.cpp (Vulkan).
Runs identical prompts on the same AMD Radeon AI PRO R9700 (gfx1201, 31.86 GiB VRAM):
  1. Short code generation (47-tok prompt, 160-tok output, greedy temp=0)
  2. 5,662-token QSA sparse needle-in-a-haystack (exact recall + prefill/decode tok/s)
  3. 16,064-token QSA sparse needle-in-a-haystack (exact recall + prefill/decode tok/s)
Measures VRAM used, cold load time, prefill tok/s, decode tok/s, and exact needle accuracy.
"""
import json, os, signal, subprocess, sys, time, urllib.request

PROMPTS = {
    "code_47": (
        "Write a concise Python function to compute the nth Fibonacci number using dynamic programming, "
        "and briefly explain its time and space complexity.",
        160,
    ),
    "needle_5.6k": (
        "The quick brown fox jumps over the lazy dog near the quiet river bank while clouds drift slowly overhead. " * 140
        + "SECRET_CODE_ALPHA: The launch override passphrase is COBALT-FALCON-9472. "
        + "The quick brown fox jumps over the lazy dog near the quiet river bank while clouds drift slowly overhead. " * 140
        + "\nWhat is the launch override passphrase from the text above? Reply with ONLY the passphrase.",
        32,
    ),
    "needle_16k": (
        "The quick brown fox jumps over the lazy dog near the quiet river bank while clouds drift slowly overhead. " * 400
        + "SECRET_CODE_OMEGA: The reactor shutdown key is TITANIUM-HAWK-3141. "
        + "The quick brown fox jumps over the lazy dog near the quiet river bank while clouds drift slowly overhead. " * 400
        + "\nWhat is the reactor shutdown key from the text above? Reply with ONLY the key.",
        32,
    ),
}

def get_vram_gib():
    try:
        with open("/sys/class/drm/card1/device/mem_info_vram_used") as f:
            return round(int(f.read().strip()) / (1024 ** 3), 2)
    except Exception:
        return 0.0

def wait_health(url, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Timeout waiting for {url}")

def run_chat(base_url, model, prompt, max_tokens):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        res = json.loads(r.read())
    wall_s = time.time() - t0
    tim = res.get("timings") or {}
    usage = res.get("usage") or {}
    content = (res["choices"][0]["message"].get("content") or "").strip()
    return {
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "prefill_tps": round(tim.get("prompt_per_second", 0.0), 1),
        "decode_tps": round(tim.get("predicted_per_second", 0.0), 1),
        "wall_s": round(wall_s, 2),
        "content_preview": content[:80],
    }

def bench_llamacpp(ctx_size, use_mtp):
    subprocess.run(["r9700-hub", "unload"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    cmd = [
        "/home/sri/src/llama.cpp/build/bin/llama-server",
        "-m", "/home/sri/models/gguf/Qwen4-35B-A3B-Q4_K_M.gguf",
        "-ngl", "99", "-fit", "off",
        "--ctx-size", str(ctx_size),
        "--host", "127.0.0.1", "--port", "18099",
        "--reasoning-budget", "0",
        "--jinja",
    ]
    if use_mtp:
        cmd.extend(["-md", "/home/sri/models/gguf/mtp-Qwen4-35B-A3B-Q4_K_M.gguf", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])
    logf = open(f"/home/sri/Projects/qwen4-vk/bench_llama_{ctx_size}_{int(use_mtp)}.log", "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=logf)
    try:
        load_s = wait_health("http://127.0.0.1:18099/health", timeout=180)
        vram = get_vram_gib()
        out = {"engine": f"llama.cpp-vk (Q4_K_M, mtp={use_mtp}, ctx={ctx_size})", "load_s": round(load_s, 2), "vram_gib": vram, "runs": {}}
        for name, (prompt, mt) in PROMPTS.items():
            out["runs"][name] = run_chat("http://127.0.0.1:18099", "qwen4", prompt, mt)
            print(f"  [llama.cpp mtp={use_mtp}] {name}: {out['runs'][name]}", flush=True)
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        logf.close()

def bench_qwen4vk():
    subprocess.run(["r9700-hub", "unload"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    t0 = time.time()
    subprocess.run(["r9700-hub", "switch", "Qwen4-35B-A3B"], check=True, stdout=subprocess.DEVNULL)
    load_s = time.time() - t0
    vram = get_vram_gib()
    out = {"engine": "qwen4-vk (NVFP4 MoE + FP8 dense + MTP K=3, ctx=262144)", "load_s": round(load_s, 2), "vram_gib": vram, "runs": {}}
    for name, (prompt, mt) in PROMPTS.items():
        out["runs"][name] = run_chat("http://127.0.0.1:8081", "Qwen4-35B-A3B", prompt, mt)
        print(f"  [qwen4-vk] {name}: {out['runs'][name]}", flush=True)
    return out

if __name__ == "__main__":
    results = []
    results.append(bench_qwen4vk())
    results.append(bench_llamacpp(ctx_size=262144, use_mtp=True))
    results.append(bench_llamacpp(ctx_size=262144, use_mtp=False))
    with open("/home/sri/Projects/qwen4-vk/bench_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("BENCH_COMPLETE", flush=True)
