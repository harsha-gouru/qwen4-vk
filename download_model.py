#!/usr/bin/env python3
import os
from huggingface_hub import snapshot_download

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
target = os.path.expanduser("~/Projects/qwen4-vk/models/Qwen4-35B-A3B-FP8")
print(f"Downloading Qwen/Qwen4-35B-A3B-FP8 -> {target}", flush=True)
snapshot_download(
    repo_id="Qwen/Qwen4-35B-A3B-FP8",
    local_dir=target,
    max_workers=8,
)
print("DOWNLOAD_COMPLETE", flush=True)
