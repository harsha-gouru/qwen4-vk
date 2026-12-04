#!/usr/bin/env python3
"""OpenAI-compatible HTTP server for qwen4_vk, integrated with r9700-model-hub."""
import argparse
import importlib.util
import json
import pathlib
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent


class Qwen4TokWrapper:
    """Adapts HuggingFace `tokenizers.Tokenizer` to `encoding_qwen4.TokenizerProtocol`."""
    def __init__(self, tok: Tokenizer):
        self.tok = tok

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return self.tok.encode(text, add_special_tokens=True).ids
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, token_ids, **kwargs) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return self.tok.decode(list(token_ids), skip_special_tokens=kwargs.get("skip_special_tokens", False))


class EngineClient:
    def __init__(self, model_dir: str, shader_dir: str, max_ctx: int, slot_save_path: str = "/dev/shm/r9700-kv"):
        self.model_dir = pathlib.Path(model_dir)
        self.tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.tok_wrap = Qwen4TokWrapper(self.tok)
        self.slot_save_path = pathlib.Path(slot_save_path)

        # Load official encoding_qwen4.py if present
        self.enc = None
        self.parse_resp = None
        enc_path = self.model_dir / "encoding_qwen4.py"
        if enc_path.exists():
            spec = importlib.util.spec_from_file_location("encoding_qwen4", str(enc_path))
            mod = importlib.util.module_from_spec(spec)
            sys.modules['encoding_qwen4'] = mod
            spec.loader.exec_module(mod)
            self.enc = mod.Qwen4ChatEncoder(self.tok_wrap)
            self.parse_resp = mod.parse_assistant_response_ids

        meta = json.load(open(self.model_dir / "meta.json"))
        self.eos_id = int(meta.get("eos_token_id", 248044))
        # Find <|im_end|> and <|endoftext|> stop IDs
        self.stop_ids = [self.eos_id]
        for s in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tok.token_to_id(s)
            if tid is not None and tid not in self.stop_ids:
                self.stop_ids.append(int(tid))

        cmd = [
            str(ROOT / "qwen4_vk"),
            "--model-dir", str(self.model_dir),
            "--shader-dir", str(shader_dir),
            "--max-ctx", str(max_ctx),
            "--serve-stdio",
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        ready = self.proc.stdout.readline().strip()
        if ready != "READY":
            raise RuntimeError(f"qwen4_vk failed to start cleanly (got {ready!r})")
        self.lock = threading.Lock()

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()

    def _call(self, payload: dict) -> dict:
        req = json.dumps(payload)
        with self.lock:
            self.proc.stdin.write(req + "\n")
            self.proc.stdin.flush()
            resp_line = self.proc.stdout.readline()
        return json.loads(resp_line)

    def generate_stream(self, ids: list[int], max_tokens: int, temperature: float, top_p: float,
                        top_k: int, presence_penalty: float, seed: int):
        if not ids:
            ids = [self.eos_id]
        req = json.dumps({
            "action": "generate",
            "tokens": ids,
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
            "seed": seed,
            "stop_ids": self.stop_ids,
            "stream": True,
        })
        with self.lock:
            self.proc.stdin.write(req + "\n")
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    break
                obj = json.loads(line)
                if "token" in obj:
                    yield ("token", int(obj["token"]))
                else:
                    yield ("done", obj)
                    break

    def generate_ids(self, ids: list[int], max_tokens: int, temperature: float, top_p: float,
                     top_k: int, presence_penalty: float, seed: int) -> dict:
        if not ids:
            ids = [self.eos_id]
        return self._call({
            "action": "generate",
            "tokens": ids,
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
            "seed": seed,
            "stop_ids": self.stop_ids,
        })

    def encode_chat(self, messages: list[dict], tools=None, reasoning_effort: str = "high") -> list[int]:
        clean_msgs = []
        for m in messages:
            cm = dict(m)
            c = cm.get("content")
            if isinstance(c, list):
                parts = []
                for item in c:
                    if isinstance(item, dict):
                        if item.get("type") == "text":
                            parts.append(item.get("text", ""))
                        elif item.get("type") in ("image_url", "image"):
                            parts.append("[image omitted: text-only engine]")
                    elif isinstance(item, str):
                        parts.append(item)
                cm["content"] = "\n".join(p for p in parts if p)
            clean_msgs.append(cm)
        messages = clean_msgs
        if self.enc is not None:
            try:
                return self.enc.render_tokens(
                    messages, tools, add_generation_prompt=True, reasoning_effort=reasoning_effort
                )
            except Exception:
                pass
        # Fallback ChatML
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "") or ""
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return self.tok.encode("".join(parts), add_special_tokens=True).ids

    def parse_assistant(self, gen_ids: list[int]) -> dict:
        trimmed = list(gen_ids)
        while trimmed and trimmed[-1] in self.stop_ids:
            trimmed.pop()
        if self.parse_resp is not None:
            try:
                parsed = self.parse_resp(trimmed, self.tok_wrap)
                return {
                    "content": parsed.get("content") or "",
                    "reasoning_content": parsed.get("reasoning_content") or "",
                    "tool_calls": parsed.get("tool_calls") or [],
                }
            except Exception:
                pass
        return {"content": self.tok.decode(trimmed, skip_special_tokens=True), "reasoning_content": "", "tool_calls": []}

    def save_slot(self, filename: str) -> dict:
        self.slot_save_path.mkdir(parents=True, exist_ok=True)
        fname = pathlib.Path(filename).name
        target = self.slot_save_path / fname
        res = self._call({"action": "save_slot", "path": str(target)})
        res["filename"] = fname
        return res

    def restore_slot(self, filename: str) -> dict:
        fname = pathlib.Path(filename).name
        target = self.slot_save_path / fname
        res = self._call({"action": "restore_slot", "path": str(target)})
        res["filename"] = fname
        return res

    def profile(self, prompt: str = "", steps: int = 16) -> dict:
        ids = self.tok.encode(prompt, add_special_tokens=False).ids if prompt else []
        return self._call({"action": "profile", "tokens": ids, "steps": steps})


def make_handler(engine: EngineClient, model_name: str):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/health":
                self._send_json(200, {"status": "ok", "model": model_name, "backend": "qwen4_vk"})
            elif path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            parsed = urlsplit(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/slots/0":
                action = (qs.get("action") or [""])[0]
                fname = pathlib.Path(str(body.get("filename") or "slot0.kv")).name
                if action == "save":
                    res = engine.save_slot(fname)
                    if not res.get("ok"):
                        self._send_json(500, {"error": "save_slot failed"})
                        return
                    self._send_json(200, {"id_slot": 0, "filename": fname, "n_saved": res.get("n_tokens", 0)})
                    return
                if action == "restore":
                    res = engine.restore_slot(fname)
                    if not res.get("ok"):
                        self._send_json(404, {"error": "restore_slot failed"})
                        return
                    self._send_json(200, {"id_slot": 0, "filename": fname, "n_restored": res.get("n_tokens", 0)})
                    return
                self._send_json(400, {"error": f"unknown slot action: {action}"})
                return

            if path == "/v1/lab/profile":
                prompt = str(body.get("prompt") or "")
                steps = int(body.get("steps", 16))
                self._send_json(200, engine.profile(prompt=prompt, steps=steps))
                return

            max_tokens = int(body.get("max_tokens", body.get("max_completion_tokens", 512)))
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 0.95))
            top_k = int(body.get("top_k", 20))
            presence_penalty = float(body.get("presence_penalty", 0.0))
            seed = int(body.get("seed", 42))

            if path == "/v1/completions":
                prompt = body.get("prompt", "")
                ids = engine.tok.encode(prompt, add_special_tokens=False).ids
                meta = engine.generate_ids(ids, max_tokens, temperature, top_p, top_k, presence_penalty, seed)
                gen_ids = meta["generated"]
                trimmed = [t for t in gen_ids if t not in engine.stop_ids]
                text = engine.tok.decode(trimmed, skip_special_tokens=True)
                p_tps = round(len(ids) / (meta["prefill_ms"] / 1000.0), 1) if meta["prefill_ms"] > 0 else 0.0
                finish = "stop" if (gen_ids and gen_ids[-1] in engine.stop_ids) else "length"
                self._send_json(200, {
                    "id": f"cmpl-{int(time.time())}",
                    "object": "text_completion",
                    "model": model_name,
                    "choices": [{"index": 0, "text": text, "finish_reason": finish}],
                    "usage": {"prompt_tokens": len(ids), "completion_tokens": len(gen_ids), "total_tokens": len(ids) + len(gen_ids)},
                    "timings": {
                        "prompt_per_second": p_tps,
                        "predicted_per_second": round(meta["gen_tps"], 1),
                        "cached_tokens": meta.get("cached_tokens", 0),
                        "draft_n": meta.get("draft_n", 0),
                        "draft_n_accepted": meta.get("draft_n_accepted", 0),
                    },
                })
            elif path == "/v1/chat/completions":
                msgs = body.get("messages", [])
                tools = body.get("tools")
                effort = str(body.get("reasoning_effort", "high"))
                do_stream = bool(body.get("stream", False))
                ids = engine.encode_chat(msgs, tools=tools, reasoning_effort=effort)
                if do_stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    cid = f"chatcmpl-{int(time.time())}"
                    created = int(time.time())
                    think_open_id = engine.tok.token_to_id("<think>")
                    think_close_id = engine.tok.token_to_id("</think>")
                    tool_open_id = engine.tok.token_to_id("<tool_call>")
                    tool_close_id = engine.tok.token_to_id("</tool_call>")
                    in_think = (think_open_id is not None and think_open_id in ids[-4:] and think_close_id not in ids[-4:])
                    in_tool = False
                    tool_ids = []
                    tool_idx = 0
                    emitted_tool_calls = False
                    acc_ids = []
                    prev_text = ""
                    final_meta = None
                    client_gone = False
                    def _sse_send(payload: bytes):
                        nonlocal client_gone
                        if client_gone:
                            return
                        try:
                            self.wfile.write(payload)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            client_gone = True
                    for kind, val in engine.generate_stream(ids, max_tokens, temperature, top_p, top_k, presence_penalty, seed):
                        if kind == "token":
                            if client_gone:
                                continue
                            if val in engine.stop_ids:
                                continue
                            if val == think_open_id:
                                in_think = True; acc_ids.clear(); prev_text = ""; continue
                            if val == think_close_id:
                                in_think = False; acc_ids.clear(); prev_text = ""; continue
                            if tool_open_id is not None and val == tool_open_id:
                                in_tool = True; tool_ids = [val]; acc_ids.clear(); prev_text = ""; continue
                            if in_tool:
                                tool_ids.append(val)
                                if tool_close_id is not None and val == tool_close_id:
                                    in_tool = False
                                    parsed_tc = engine.parse_assistant(tool_ids).get("tool_calls") or []
                                    for tc in parsed_tc:
                                        fn = tc.get("function") or tc
                                        args = fn.get("arguments", "{}")
                                        if not isinstance(args, str):
                                            args = json.dumps(args, ensure_ascii=False)
                                        tc_delta = {
                                            "index": tool_idx,
                                            "id": tc.get("id") or f"call_{cid}_{tool_idx}",
                                            "type": "function",
                                            "function": {"name": fn.get("name", ""), "arguments": args},
                                        }
                                        chunk = {
                                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                            "choices": [{"index": 0, "delta": {"tool_calls": [tc_delta]}, "finish_reason": None}],
                                        }
                                        _sse_send(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                                        tool_idx += 1
                                        emitted_tool_calls = True
                                    tool_ids = []
                                continue
                            acc_ids.append(val)
                            cur_text = engine.tok.decode(acc_ids, skip_special_tokens=True)
                            if cur_text.endswith("\ufffd"):
                                continue
                            piece = cur_text[len(prev_text):]
                            prev_text = cur_text
                            if piece:
                                field = "reasoning_content" if in_think else "content"
                                chunk = {
                                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                    "choices": [{"index": 0, "delta": {field: piece}, "finish_reason": None}],
                                }
                                _sse_send(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        else:
                            final_meta = val
                    gen_ids = (final_meta or {}).get("generated", [])
                    finish = "tool_calls" if emitted_tool_calls else ("stop" if (gen_ids and gen_ids[-1] in engine.stop_ids) else "length")
                    p_ms = (final_meta or {}).get("prefill_ms", 0.0)
                    p_tps = round(len(ids) / (p_ms / 1000.0), 1) if p_ms > 0 else 0.0
                    end_chunk = {
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                        "usage": {"prompt_tokens": len(ids), "completion_tokens": len(gen_ids), "total_tokens": len(ids) + len(gen_ids)},
                        "timings": {
                            "prompt_per_second": p_tps,
                            "predicted_per_second": round((final_meta or {}).get("gen_tps", 0.0), 1),
                            "cached_tokens": (final_meta or {}).get("cached_tokens", 0),
                        },
                    }
                    _sse_send(f"data: {json.dumps(end_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    return
                meta = engine.generate_ids(ids, max_tokens, temperature, top_p, top_k, presence_penalty, seed)
                gen_ids = meta["generated"]
                parsed_out = engine.parse_assistant(gen_ids)
                p_tps = round(len(ids) / (meta["prefill_ms"] / 1000.0), 1) if meta["prefill_ms"] > 0 else 0.0
                finish = "stop" if (gen_ids and gen_ids[-1] in engine.stop_ids) else "length"
                msg = {"role": "assistant", "content": parsed_out["content"]}
                if parsed_out["reasoning_content"]:
                    msg["reasoning_content"] = parsed_out["reasoning_content"]
                if parsed_out["tool_calls"]:
                    norm_tcs = []
                    for ti, tc in enumerate(parsed_out["tool_calls"]):
                        fn = tc.get("function") or tc
                        args = fn.get("arguments", "{}")
                        if not isinstance(args, str):
                            args = json.dumps(args, ensure_ascii=False)
                        norm_tcs.append({
                            "id": tc.get("id") or f"call_{int(time.time())}_{ti}",
                            "type": "function",
                            "function": {"name": fn.get("name", ""), "arguments": args},
                        })
                    msg["tool_calls"] = norm_tcs
                    finish = "tool_calls"
                self._send_json(200, {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion",
                    "model": model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": {"prompt_tokens": len(ids), "completion_tokens": len(gen_ids), "total_tokens": len(ids) + len(gen_ids)},
                    "timings": {
                        "prompt_per_second": p_tps,
                        "predicted_per_second": round(meta["gen_tps"], 1),
                        "cached_tokens": meta.get("cached_tokens", 0),
                        "draft_n": meta.get("draft_n", 0),
                        "draft_n_accepted": meta.get("draft_n_accepted", 0),
                    },
                })
            else:
                self._send_json(404, {"error": "not found"})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "qwen4-nvfp4-bf16"))
    ap.add_argument("--shader-dir", default=str(ROOT / "shaders"))
    ap.add_argument("--slot-save-path", default="/dev/shm/r9700-kv")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--max-ctx", type=int, default=524288)
    ap.add_argument("--model-name", default="Qwen4-35B-A3B")
    args = ap.parse_args()

    eng = EngineClient(args.model_dir, args.shader_dir, args.max_ctx, args.slot_save_path)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(eng, args.model_name))

    def _shutdown(signum, frame):
        eng.close()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print(f"Serving {args.model_name} (max_ctx={args.max_ctx}) on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    finally:
        eng.close()


if __name__ == "__main__":
    main()
