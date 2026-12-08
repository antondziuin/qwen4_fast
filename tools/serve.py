#!/usr/bin/env python3
"""
qwen4_fast OpenAI-compatible HTTP/SSE server (OpenCode / Cursor / OpenAI SDK ready).

Wraps the persistent `--serve-stdin` native C++/CUDA engine (`./qwen4_fast` or `./qwen4_fast_iq`)
using Python's stdlib ThreadingHTTPServer + Qwen4's exact Hugging Face tokenizer & Jinja chat template.
Zero extra dependencies beyond `transformers` / `tokenizers` / `jinja2` already installed by deploy.sh.

Supports:
  - GET  /health
  - GET  /v1/kv-stats
  - GET  /v1/models
  - POST /v1/chat/completions (streaming SSE + non-streaming JSON)
  - Qwen4 <think>...</think> -> OpenAI `reasoning_content`
  - Qwen4 <tool_call><function=...><parameter=...> -> OpenAI `tool_calls` (multi-turn safe)
  - Optional 3-tier ElasticKV (`--dynamic-ctx`) telemetry and `--auto-grow-output` (`max_new=0`)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


STOP_TOKEN_IM_END = 248046      # <|im_end|>
STOP_TOKEN_EOS = 248044         # <|endoftext|>
TOK_TOOL_CALL_START = 248058    # <tool_call>
TOK_TOOL_CALL_END = 248059      # </tool_call>
TOK_THINK_START = 248068        # <think>
TOK_THINK_END = 248069          # </think>

DEFAULT_MODEL_ID = "qwen4-35b-a3b"


def detect_nvidia_gpu() -> Tuple[str, int, int]:
    """Return (gpu_name, vram_mb, sm_major) via nvidia-smi, or ('', 0, 0) if unavailable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        name = parts[0]
        vram_mb = int(float(parts[1]))
        cc_major = int(parts[2].split(".")[0])
        return name, vram_mb, cc_major
    except Exception:
        return "", 0, 0


def _exe(path: Path) -> Path:
    if os.name == "nt":
        win_p = path.with_suffix(".exe")
        if win_p.exists():
            return win_p
    return path


def build_default_engine_cmd(
    repo_root: Path,
    models_dir: Path,
    track: str,
    prec_flag: str,
    max_seq: Optional[int],
    kv_mode: Optional[str],
    expert_profile: Optional[str],
    dynamic_ctx: bool = False,
    kv_vram_mb: int = -1,
    kv_ram_mb: int = -1,
    kv_ssd_dir: str = "",
    kv_ssd_mb: int = 0,
    kv_trim_idle: bool = False,
) -> Tuple[List[str], str]:
    """Auto-detect binary, weights, KV precision, and 12 GB expert profile."""
    gpu_name, vram_mb, cc_major = detect_nvidia_gpu()
    nvfp4_bin = _exe(repo_root / "qwen4_fast")
    iq_bin = _exe(repo_root / "qwen4_fast_iq")

    if track == "auto":
        nvfp4_weights = models_dir / "nvfp4" / "qwen4_gpu.q4b"
        iq_weights = models_dir / "iq3_xxs" / "qwen4_iq.q4iq"
        if cc_major >= 12 and vram_mb >= 28000 and nvfp4_bin.exists() and nvfp4_weights.exists():
            track = "nvfp4"
        elif iq_bin.exists() and iq_weights.exists():
            track = "iq3_xxs"
        elif nvfp4_bin.exists() and nvfp4_weights.exists():
            track = "nvfp4"
        else:
            track = "iq3_xxs"

    if track == "nvfp4":
        binary = nvfp4_bin
        if not binary.exists():
            raise FileNotFoundError(f"Engine binary not found: {binary}. Run deploy.sh / deploy.ps1 first.")
        seq = max_seq or 262144
        kv = kv_mode or "fp8"
        cmd = [
            str(binary),
            "--model", str(models_dir / "nvfp4" / "qwen4_gpu.q4b"),
            "--dflash", str(models_dir / "nvfp4" / "dflash2.q4b"),
            "--ple-dir", str(models_dir / "nvfp4" / "ple_fp8"),
            prec_flag,
            "--max-seq", str(seq),
            "--kv", kv,
            "--serve-stdin",
        ]
        desc = f"nvfp4 ({prec_flag}, kv={kv}, max_seq={seq}, gpu={gpu_name or 'CUDA'})"
        return cmd, desc

    binary = iq_bin
    if not binary.exists():
        raise FileNotFoundError(f"Engine binary not found: {binary}. Run deploy.sh / deploy.ps1 first.")
    if kv_mode:
        kv = kv_mode
    elif vram_mb >= 22000:
        kv = "bf16"
    else:
        kv = "int8"

    cmd = [
        str(binary),
        "--model", str(models_dir / "iq3_xxs" / "qwen4_iq.q4iq"),
        "--ple-gguf", str(models_dir / "iq3_xxs" / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"),
        "--dflash", str(models_dir / "iq3_xxs" / "dflash2_q4.q4iq"),
    ]
    if max_seq is not None:
        cmd.extend(["--max-seq", str(max_seq)])
        seq_label = str(max_seq)
    elif not dynamic_ctx:
        cmd.extend(["--max-seq", "65536"])
        seq_label = "65536"
    else:
        seq_label = "dynamic"

    cmd.extend(["--kv", kv])
    if dynamic_ctx:
        cmd.append("--dynamic-ctx")
        if kv_vram_mb != -1:
            cmd.extend(["--kv-vram-mb", str(kv_vram_mb)])
        if kv_ram_mb != -1:
            cmd.extend(["--kv-ram-mb", str(kv_ram_mb)])
        if kv_ssd_dir:
            cmd.extend(["--kv-ssd-dir", kv_ssd_dir])
        if kv_ssd_mb > 0:
            cmd.extend(["--kv-ssd-mb", str(kv_ssd_mb)])
        if kv_trim_idle:
            cmd.append("--kv-trim-idle")

    cmd.append("--serve-stdin")
    prof = expert_profile
    if not prof and 0 < vram_mb < 15000:
        cand_a = repo_root / "profiles" / "expert_profile_q4ep.bin"
        cand_b = models_dir / "iq3_xxs" / "expert_profile_q4ep.bin"
        if cand_a.exists():
            prof = str(cand_a)
        elif cand_b.exists():
            prof = str(cand_b)
    if prof:
        cmd.extend(["--expert-profile", prof])
    dyn_tag = ", dynamic_ctx=on" if dynamic_ctx else ""
    desc = f"iq3_xxs (kv={kv}, max_seq={seq_label}{dyn_tag}, gpu={gpu_name or 'CUDA'})"
    return cmd, desc


def normalize_messages_for_qwen4(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize OpenAI/OpenCode messages so Qwen4's chat_template.jinja never trips on parts or tool args."""
    out: List[Dict[str, Any]] = []
    for raw in messages:
        msg = dict(raw)
        content = msg.get("content")
        if content is None:
            msg["content"] = ""
        elif isinstance(content, list):
            norm_parts = []
            for part in content:
                if isinstance(part, str):
                    norm_parts.append({"type": "text", "text": part})
                elif isinstance(part, dict):
                    ptype = part.get("type")
                    if ptype in ("text", "input_text", "output_text"):
                        norm_parts.append({"type": "text", "text": str(part.get("text") or "")})
                    elif ptype in ("image", "image_url", "video", "video_url", "audio", "audio_url"):
                        norm_parts.append(part)
                    elif "text" in part:
                        norm_parts.append({"type": "text", "text": str(part.get("text") or "")})
            msg["content"] = norm_parts if norm_parts else ""
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            fixed_calls = []
            for tc in msg["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    s = args.strip()
                    if not s:
                        fn["arguments"] = {}
                    else:
                        try:
                            parsed = json.loads(s)
                            fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                        except Exception:
                            fn["arguments"] = {"raw": s}
                elif args is None:
                    fn["arguments"] = {}
                tc_copy["function"] = fn
                fixed_calls.append(tc_copy)
            msg["tool_calls"] = fixed_calls
        out.append(msg)
    return out


def coerce_param_value(raw_val: str, schema: Optional[Dict[str, Any]]) -> Any:
    """Coerce XML parameter string according to the declared tool JSON schema when present."""
    val = raw_val
    ptype = (schema or {}).get("type")
    if ptype == "string":
        return val
    stripped = val.strip()
    if ptype == "boolean":
        if stripped.lower() == "true":
            return True
        if stripped.lower() == "false":
            return False
    if ptype == "integer":
        try:
            return int(stripped)
        except ValueError:
            pass
    if ptype == "number":
        try:
            return float(stripped)
        except ValueError:
            pass
    if ptype in ("array", "object") or ptype is None:
        if stripped and stripped[0] in "[{\"0123456789-tfn":
            try:
                parsed = json.loads(stripped)
                if ptype is None and isinstance(parsed, (dict, list, bool, int, float)):
                    return parsed
                if ptype == "array" and isinstance(parsed, list):
                    return parsed
                if ptype == "object" and isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
    return val


def parse_qwen4_tool_call(body: str, tools: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """Parse a single Qwen4 <tool_call>...</tool_call> inner body into an OpenAI function call dict."""
    text = body.strip()
    if not text:
        return None

    # Build schema lookup by function name -> property schemas
    prop_schemas: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for t in (tools or []):
        fn = t.get("function") if isinstance(t, dict) and "function" in t else t
        if isinstance(fn, dict) and fn.get("name"):
            params = fn.get("parameters") or {}
            props = params.get("properties") if isinstance(params, dict) else {}
            prop_schemas[fn["name"]] = props if isinstance(props, dict) else {}

    # Primary Qwen4 format: <function=name><parameter=k>v</parameter></function>
    m_fn = re.search(r"<function=([^>\s]+)>([\s\S]*?)(?:</function>|$)", text)
    if m_fn:
        fn_name = m_fn.group(1).strip()
        fn_body = m_fn.group(2)
        fn_props = prop_schemas.get(fn_name, {})
        args: Dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([^>\s]+)>\r?\n?([\s\S]*?)\r?\n?</parameter>", fn_body):
            k = pm.group(1).strip()
            v = pm.group(2)
            args[k] = coerce_param_value(v, fn_props.get(k))
        return {
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": fn_name,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        }

    # Fallback JSON format: {"name": "...", "arguments": {...}}
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments", {})
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            return {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": str(obj["name"]), "arguments": args},
            }
    except Exception:
        pass
    return None


class IncrementalDecoder:
    """Safe streaming BPE decoder that avoids splitting multi-byte UTF-8 characters."""

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.ids: List[int] = []
        self.emitted_text: str = ""

    def reset(self) -> None:
        self.ids.clear()
        self.emitted_text = ""

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        full = self.tokenizer.decode(self.ids, skip_special_tokens=False)
        # Hold back incomplete trailing UTF-8 sequence (replacement char)
        if full.endswith("\ufffd"):
            return ""
        if full.startswith(self.emitted_text):
            delta = full[len(self.emitted_text):]
            self.emitted_text = full
            return delta
        self.emitted_text = full
        return full

    def flush(self) -> str:
        if not self.ids:
            return ""
        full = self.tokenizer.decode(self.ids, skip_special_tokens=False)
        if full.startswith(self.emitted_text):
            delta = full[len(self.emitted_text):]
            self.emitted_text = full
            return delta
        return ""


def default_kv_stats(dynamic_ctx: bool = False) -> Dict[str, Any]:
    return {
        "dynamic_ctx": bool(dynamic_ctx),
        "active_tokens": 0,
        "vram_pages": 0,
        "ram_pages": 0,
        "ssd_pages": 0,
        "vram_evictions": 0,
        "ram_evictions": 0,
        "ssd_reads": 0,
        "ssd_writes": 0,
        "vram_mb": 0.0,
        "ram_mb": 0.0,
        "ssd_mb": 0.0,
        "max_tokens_capacity": 0,
    }


def parse_kv_stats_line(line: str, dynamic_ctx: bool = True) -> Optional[Dict[str, Any]]:
    """Parse an engine `KV ...` telemetry line into the standardized JSON dict."""
    parts = line.strip().split()
    if len(parts) < 13 or parts[0] != "KV":
        return None
    try:
        return {
            "dynamic_ctx": bool(dynamic_ctx),
            "active_tokens": int(parts[1]),
            "vram_pages": int(parts[2]),
            "ram_pages": int(parts[3]),
            "ssd_pages": int(parts[4]),
            "vram_evictions": int(parts[5]),
            "ram_evictions": int(parts[6]),
            "ssd_reads": int(parts[7]),
            "ssd_writes": int(parts[8]),
            "vram_mb": float(parts[9]),
            "ram_mb": float(parts[10]),
            "ssd_mb": float(parts[11]),
            "max_tokens_capacity": int(parts[12]),
        }
    except ValueError:
        return None


class EngineWorker:
    """Thread-safe manager around the persistent `--serve-stdin` CUDA engine process."""

    def __init__(self, cmd: List[str], default_mode: str = "hybrid", dynamic_ctx: Optional[bool] = None):
        self.cmd = cmd
        self.default_mode = default_mode
        self.dynamic_ctx = bool(dynamic_ctx) if dynamic_ctx is not None else ("--dynamic-ctx" in cmd)
        self.last_kv_stats: Dict[str, Any] = default_kv_stats(self.dynamic_ctx)
        self.proc: Optional[subprocess.Popen[str]] = None
        self.lock = threading.Lock()
        self.start()

    def start(self) -> None:
        self.stop()
        print(f"[serve] Starting engine: {' '.join(shlex.quote(c) for c in self.cmd)}", flush=True)
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.wait()
                raise RuntimeError(f"Engine exited before READY (rc={rc})")
            s = line.strip()
            if s == "READY":
                print("[serve] Engine READY (weights resident in VRAM).", flush=True)
                return
            if s:
                print(f"[engine] {s}", flush=True)

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
        self.proc = None

    def query_kv_stats(self) -> Dict[str, Any]:
        """Query live ElasticKV tier stats via `KVSTATS`, or return cached `last_kv_stats` if busy."""
        if not self.lock.acquire(blocking=False):
            return dict(self.last_kv_stats)
        try:
            if self.proc is None or self.proc.poll() is not None:
                return dict(self.last_kv_stats)
            assert self.proc.stdin is not None and self.proc.stdout is not None
            try:
                self.proc.stdin.write("KVSTATS\n")
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError):
                return dict(self.last_kv_stats)
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    return dict(self.last_kv_stats)
                s = line.strip()
                if not s:
                    continue
                if s.startswith("KV "):
                    parsed = parse_kv_stats_line(s, dynamic_ctx=self.dynamic_ctx)
                    if parsed is not None:
                        self.last_kv_stats = parsed
                    return dict(self.last_kv_stats)
                if s.startswith("ERR "):
                    return dict(self.last_kv_stats)
        finally:
            self.lock.release()

    def stream_tokens(
        self,
        prompt_ids: List[int],
        max_new: int,
        stop_ids: List[int],
        mode: Optional[str] = None,
    ) -> Iterable[Tuple[str, Any]]:
        """
        Yield ('tokens', [id, ...]) as each speculative verify step completes,
        ending with ('done', stats_dict) or raising RuntimeError/ValueError on crash/ERR.
        """
        use_mode = mode or self.default_mode
        stops_csv = ",".join(str(x) for x in stop_ids) if stop_ids else "-"
        prompt_csv = ",".join(str(x) for x in prompt_ids)
        req_line = f"GEN {use_mode} {max_new} {stops_csv} {prompt_csv}\n"

        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self.start()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            try:
                self.proc.stdin.write(req_line)
                self.proc.stdin.flush()
            except BrokenPipeError:
                self.start()
                assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
                self.proc.stdin.write(req_line)
                self.proc.stdin.flush()

            while True:
                line = self.proc.stdout.readline()
                if not line:
                    rc = self.proc.wait()
                    self.proc = None
                    raise RuntimeError(f"Engine process crashed mid-generation (rc={rc})")
                s = line.strip()
                if not s:
                    continue
                if s.startswith("T "):
                    ids = [int(x) for x in s[2:].split(",") if x]
                    yield ("tokens", ids)
                elif s.startswith("KV "):
                    parsed = parse_kv_stats_line(s, dynamic_ctx=self.dynamic_ctx)
                    if parsed is not None:
                        self.last_kv_stats = parsed
                elif s.startswith("DONE "):
                    parts = s.split()
                    stats = {
                        "completion_tokens": int(parts[1]) if len(parts) > 1 else 0,
                        "prefill_tps": float(parts[2]) if len(parts) > 2 else 0.0,
                        "decode_tps": float(parts[3]) if len(parts) > 3 else 0.0,
                        "avg_accept": float(parts[4]) if len(parts) > 4 else 1.0,
                    }
                    yield ("done", stats)
                    return
                elif s.startswith("ERR "):
                    raise ValueError(s[4:])


class ServerContext:
    def __init__(
        self,
        worker: EngineWorker,
        tokenizer: Any,
        model_id: str,
        default_reasoning_effort: str,
        default_max_tokens: int,
        backend_desc: str,
        auto_grow_output: bool = False,
        dynamic_ctx: Optional[bool] = None,
    ):
        self.worker = worker
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.default_reasoning_effort = default_reasoning_effort
        self.default_max_tokens = default_max_tokens
        self.backend_desc = backend_desc
        self.auto_grow_output = bool(auto_grow_output)
        self.dynamic_ctx = bool(dynamic_ctx) if dynamic_ctx is not None else bool(getattr(worker, "dynamic_ctx", False))

        # Resolve special token IDs dynamically from tokenizer (with verified Qwen4 fallbacks)
        def tok_id(tok_str: str, fallback: int) -> int:
            v = tokenizer.convert_tokens_to_ids(tok_str)
            return int(v) if isinstance(v, int) and v >= 0 else fallback

        self.id_im_end = tok_id("<|im_end|>", STOP_TOKEN_IM_END)
        self.id_eos = tok_id("<|endoftext|>", STOP_TOKEN_EOS)
        self.id_think_start = tok_id("<think>", TOK_THINK_START)
        self.id_think_end = tok_id("</think>", TOK_THINK_END)
        self.id_tc_start = tok_id("<tool_call>", TOK_TOOL_CALL_START)
        self.id_tc_end = tok_id("</tool_call>", TOK_TOOL_CALL_END)
        self.stop_ids = sorted({self.id_im_end, self.id_eos})

    def encode_chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        body: Dict[str, Any],
    ) -> Tuple[List[int], bool]:
        """Encode OpenAI chat messages using Qwen4's exact Jinja template. Returns (ids, starts_in_think)."""
        norm_msgs = normalize_messages_for_qwen4(messages)
        ctk = body.get("chat_template_kwargs") or {}
        raw_effort = body.get("reasoning_effort") or ctk.get("reasoning_effort")
        if raw_effort is None and isinstance(body.get("reasoning"), dict):
            raw_effort = body["reasoning"].get("effort")
        effort_map = {
            "none": "off",
            "off": "off",
            "minimal": "low",
            "low": "low",
            "medium": "high",
            "high": "high",
            "xhigh": "xhigh",
        }
        effort = effort_map.get(str(raw_effort).lower()) if raw_effort is not None else None
        enable_thinking = ctk.get("enable_thinking")

        kwargs: Dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": True,
        }
        if tools:
            kwargs["tools"] = tools

        if enable_thinking is False or effort == "off":
            kwargs["enable_thinking"] = False
            starts_in_think = False
        elif effort in ("xhigh", "high", "low"):
            kwargs["reasoning_effort"] = effort
            starts_in_think = True
        elif enable_thinking is True:
            kwargs["enable_thinking"] = True
            starts_in_think = True
        else:
            if self.default_reasoning_effort == "off":
                kwargs["enable_thinking"] = False
                starts_in_think = False
            else:
                kwargs["reasoning_effort"] = self.default_reasoning_effort
                starts_in_think = True

        encoded = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)
        # Newer transformers may return BatchEncoding or dict with 'input_ids'
        if hasattr(encoded, "get") and "input_ids" in encoded:
            ids = list(encoded["input_ids"])
        elif isinstance(encoded, dict) and "input_ids" in encoded:
            ids = list(encoded["input_ids"])
        else:
            ids = list(encoded)
        return [int(x) for x in ids], starts_in_think


class LightweightQwen4Tokenizer:
    """Zero-transformers fallback using only `tokenizers` + `jinja2`."""

    def __init__(self, tok_dir: Path):
        from tokenizers import Tokenizer
        import jinja2

        self._tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
        tpl_text = (tok_dir / "chat_template.jinja").read_text(encoding="utf-8")
        # Strip HF training-only {% generation %} markers for inference rendering
        tpl_text = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tpl_text)
        env = jinja2.Environment(
            trim_blocks=False,
            lstrip_blocks=False,
            keep_trailing_newline=True,
        )
        env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
        env.filters["items"] = lambda d: d.items()
        def _raise(msg: str):
            raise ValueError(msg)
        env.globals["raise_exception"] = _raise
        self._tpl = env.from_string(tpl_text)

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        tid = self._tok.token_to_id(tok_str)
        return int(tid) if tid is not None else -1

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        **_extra: Any,
    ) -> Any:
        rendered = self._tpl.render(
            messages=messages,
            tools=tools or [],
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
        if not tokenize:
            return rendered
        return self._tok.encode(rendered, add_special_tokens=False).ids


def load_qwen4_tokenizer(tok_dir: Path) -> Any:
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
    except ImportError:
        return LightweightQwen4Tokenizer(tok_dir)


def make_handler(ctx: ServerContext):
    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Requested-With")

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                ui_path = Path(__file__).resolve().parent / "chat_ui.html"
                if ui_path.exists():
                    raw = ui_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
            if path in ("/health", "/v1/health"):
                self._send_json(200, {
                    "status": "ok",
                    "model": ctx.model_id,
                    "backend": ctx.backend_desc,
                    "dynamic_ctx": ctx.dynamic_ctx,
                    "auto_grow_output": ctx.auto_grow_output,
                    "kv_stats": ctx.worker.query_kv_stats(),
                })
                return
            if path in ("/v1/kv-stats", "/kv-stats"):
                self._send_json(200, ctx.worker.query_kv_stats())
                return
            if path in ("/v1/models", "/models"):
                now = int(time.time())
                self._send_json(200, {
                    "object": "list",
                    "data": [
                        {
                            "id": ctx.model_id,
                            "object": "model",
                            "created": now,
                            "owned_by": "qwen4_fast",
                        },
                        {
                            "id": "Qwen4-35B-A3B",
                            "object": "model",
                            "created": now,
                            "owned_by": "qwen4_fast",
                        },
                    ],
                })
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})
                return

            try:
                clen = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(clen)
                body = json.loads(raw_body.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {e}", "type": "invalid_request_error"}})
                return

            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "`messages` must be a non-empty list", "type": "invalid_request_error"}})
                return

            model_name = body.get("model") or ctx.model_id
            tools = body.get("tools")
            stream = bool(body.get("stream", False))
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
            raw_max_tokens = body.get("max_completion_tokens")
            if raw_max_tokens is None:
                raw_max_tokens = body.get("max_tokens")
            if raw_max_tokens is None:
                max_tokens = 0 if ctx.auto_grow_output else ctx.default_max_tokens
            else:
                try:
                    parsed_mt = int(raw_max_tokens)
                    if parsed_mt == 0 and (ctx.auto_grow_output or ctx.dynamic_ctx):
                        max_tokens = 0
                    else:
                        max_tokens = max(1, parsed_mt)
                except Exception:
                    max_tokens = 0 if ctx.auto_grow_output else ctx.default_max_tokens

            raw_stops = body.get("stop")
            stop_strings: List[str] = []
            if isinstance(raw_stops, str) and raw_stops:
                stop_strings = [raw_stops]
            elif isinstance(raw_stops, list):
                stop_strings = [s for s in raw_stops if isinstance(s, str) and s]

            try:
                prompt_ids, starts_in_think = ctx.encode_chat(messages, tools, body)
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Chat template encoding failed: {e}", "type": "invalid_request_error"}})
                return

            req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            prompt_tok_count = len(prompt_ids)

            if stream:
                self._handle_stream(
                    req_id, created, model_name, prompt_ids, prompt_tok_count,
                    max_tokens, starts_in_think, tools, stop_strings, include_usage,
                )
            else:
                self._handle_non_stream(
                    req_id, created, model_name, prompt_ids, prompt_tok_count,
                    max_tokens, starts_in_think, tools, stop_strings,
                )

        def _send_sse(self, obj: Dict[str, Any]) -> bool:
            chunk = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError):
                return False

        def _handle_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            starts_in_think: bool,
            tools: Optional[List[Dict[str, Any]]],
            stop_strings: List[str],
            include_usage: bool,
        ) -> None:
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            # Initial role chunk
            client_alive = self._send_sse({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
            })

            in_think = starts_in_think
            in_tool = False
            just_left_think = False
            think_dec = IncrementalDecoder(ctx.tokenizer)
            content_dec = IncrementalDecoder(ctx.tokenizer)
            tool_ids: List[int] = []
            tool_calls_out: List[Dict[str, Any]] = []
            emitted_content_so_far = ""
            hit_stop_string = False
            hit_eos_token = False
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}

            def emit_delta(delta: Dict[str, Any]) -> None:
                nonlocal client_alive
                if not client_alive or not delta:
                    return
                client_alive = self._send_sse({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                })

            try:
                for ev_type, payload in ctx.worker.stream_tokens(prompt_ids, max_tokens, ctx.stop_ids):
                    if ev_type == "done":
                        stats = payload
                        break
                    if hit_stop_string:
                        # Drain remaining engine tokens cleanly so pipe stays synced
                        continue
                    for tid in payload:
                        if tid in ctx.stop_ids:
                            hit_eos_token = True
                            continue
                        if in_tool:
                            if tid == ctx.id_tc_end:
                                tc_text = ctx.tokenizer.decode(tool_ids, skip_special_tokens=False)
                                tool_ids.clear()
                                in_tool = False
                                parsed = parse_qwen4_tool_call(tc_text, tools)
                                if parsed:
                                    idx = len(tool_calls_out)
                                    tool_calls_out.append(parsed)
                                    emit_delta({
                                        "tool_calls": [{
                                            "index": idx,
                                            "id": parsed["id"],
                                            "type": "function",
                                            "function": parsed["function"],
                                        }]
                                    })
                            else:
                                tool_ids.append(tid)
                            continue

                        if tid == ctx.id_think_start:
                            in_think = True
                            continue
                        if tid == ctx.id_think_end and in_think:
                            rem = think_dec.flush()
                            if rem:
                                emit_delta({"reasoning_content": rem})
                            think_dec.reset()
                            in_think = False
                            just_left_think = True
                            continue
                        if tid == ctx.id_tc_start:
                            rem = content_dec.flush()
                            if rem:
                                emit_delta({"content": rem})
                            content_dec.reset()
                            in_tool = True
                            tool_ids.clear()
                            continue

                        if in_think:
                            piece = think_dec.push(tid)
                            if piece:
                                emit_delta({"reasoning_content": piece})
                        else:
                            piece = content_dec.push(tid)
                            if just_left_think and piece:
                                piece = piece.lstrip("\n")
                                if piece:
                                    just_left_think = False
                            if piece:
                                if stop_strings:
                                    cand = emitted_content_so_far + piece
                                    cut_at = None
                                    for ss in stop_strings:
                                        pos = cand.find(ss)
                                        if pos != -1 and (cut_at is None or pos < cut_at):
                                            cut_at = pos
                                    if cut_at is not None:
                                        safe_tail = cand[len(emitted_content_so_far):cut_at]
                                        if safe_tail:
                                            emit_delta({"content": safe_tail})
                                        hit_stop_string = True
                                        break
                                emitted_content_so_far += piece
                                emit_delta({"content": piece})

                # Flush decoders & unclosed tool call if any
                if in_think:
                    rem = think_dec.flush()
                    if rem:
                        emit_delta({"reasoning_content": rem})
                elif in_tool and tool_ids:
                    tc_text = ctx.tokenizer.decode(tool_ids, skip_special_tokens=False)
                    parsed = parse_qwen4_tool_call(tc_text, tools)
                    if parsed:
                        idx = len(tool_calls_out)
                        tool_calls_out.append(parsed)
                        emit_delta({
                            "tool_calls": [{
                                "index": idx,
                                "id": parsed["id"],
                                "type": "function",
                                "function": parsed["function"],
                            }]
                        })
                elif not hit_stop_string:
                    rem = content_dec.flush()
                    if rem:
                        emit_delta({"content": rem})

                comp_tokens = stats.get("completion_tokens", 0)
                if tool_calls_out:
                    finish_reason = "tool_calls"
                elif hit_eos_token or hit_stop_string:
                    finish_reason = "stop"
                elif max_tokens > 0 and comp_tokens < max_tokens:
                    finish_reason = "stop"
                else:
                    finish_reason = "length"

                if client_alive:
                    final_chunk: Dict[str, Any] = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    }
                    if include_usage:
                        final_chunk["usage"] = {
                            "prompt_tokens": prompt_tok_count,
                            "completion_tokens": comp_tokens,
                            "total_tokens": prompt_tok_count + comp_tokens,
                        }
                    self._send_sse(final_chunk)
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass

                sys.stderr.write(
                    f"[gen] stream prompt={prompt_tok_count} comp={comp_tokens} "
                    f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                    f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason}\n"
                )
            except ValueError as e:
                sys.stderr.write(f"[error] stream invalid request: {e}\n")
                if client_alive:
                    self._send_sse({"error": {"message": str(e), "type": "invalid_request_error"}})
            except Exception as e:
                sys.stderr.write(f"[error] stream failed: {e}\n")
                if client_alive:
                    self._send_sse({"error": {"message": str(e), "type": "server_error"}})

        def _handle_non_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            starts_in_think: bool,
            tools: Optional[List[Dict[str, Any]]],
            stop_strings: List[str],
        ) -> None:
            in_think = starts_in_think
            in_tool = False
            think_ids: List[int] = []
            content_ids: List[int] = []
            tool_blocks: List[List[int]] = []
            cur_tool: List[int] = []
            hit_eos_token = False
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0}

            try:
                for ev_type, payload in ctx.worker.stream_tokens(prompt_ids, max_tokens, ctx.stop_ids):
                    if ev_type == "done":
                        stats = payload
                        break
                    for tid in payload:
                        if tid in ctx.stop_ids:
                            hit_eos_token = True
                            continue
                        if in_tool:
                            if tid == ctx.id_tc_end:
                                tool_blocks.append(list(cur_tool))
                                cur_tool.clear()
                                in_tool = False
                            else:
                                cur_tool.append(tid)
                            continue
                        if tid == ctx.id_think_start:
                            in_think = True
                            continue
                        if tid == ctx.id_think_end and in_think:
                            in_think = False
                            continue
                        if tid == ctx.id_tc_start:
                            in_tool = True
                            cur_tool.clear()
                            continue
                        if in_think:
                            think_ids.append(tid)
                        else:
                            content_ids.append(tid)
            except ValueError as e:
                self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                return
            except Exception as e:
                self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})
                return

            if cur_tool:
                tool_blocks.append(cur_tool)

            reasoning_text = ctx.tokenizer.decode(think_ids, skip_special_tokens=False).strip() if think_ids else ""
            content_text = ctx.tokenizer.decode(content_ids, skip_special_tokens=False) if content_ids else ""
            if reasoning_text:
                content_text = content_text.lstrip("\n")

            hit_stop_string = False
            for ss in stop_strings:
                idx = content_text.find(ss)
                if idx != -1:
                    content_text = content_text[:idx]
                    hit_stop_string = True

            tool_calls = []
            for blk in tool_blocks:
                parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(blk, skip_special_tokens=False), tools)
                if parsed:
                    tool_calls.append(parsed)

            comp_tokens = stats.get("completion_tokens", 0)
            if tool_calls:
                finish_reason = "tool_calls"
            elif hit_eos_token or hit_stop_string:
                finish_reason = "stop"
            elif max_tokens > 0 and comp_tokens < max_tokens:
                finish_reason = "stop"
            else:
                finish_reason = "length"

            msg: Dict[str, Any] = {
                "role": "assistant",
                "content": content_text if (content_text or not tool_calls) else None,
            }
            if reasoning_text:
                msg["reasoning_content"] = reasoning_text
            if tool_calls:
                msg["tool_calls"] = tool_calls

            resp = {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tok_count,
                    "completion_tokens": comp_tokens,
                    "total_tokens": prompt_tok_count + comp_tokens,
                },
                "timings": {
                    "prefill_tokens_per_second": stats.get("prefill_tps", 0.0),
                    "decode_tokens_per_second": stats.get("decode_tps", 0.0),
                    "spec_avg_accept": stats.get("avg_accept", 1.0),
                },
            }
            self._send_json(200, resp)
            sys.stderr.write(
                f"[gen] sync prompt={prompt_tok_count} comp={comp_tokens} "
                f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason}\n"
            )

    return OpenAIHandler


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="qwen4_fast OpenAI-compatible HTTP/SSE server (OpenCode ready)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    ap.add_argument("--models-dir", default=str(repo_root / "models"), help="Directory containing downloaded weights & tokenizer-compat")
    ap.add_argument("--tokenizer", default=None, help="Override tokenizer path (default: <models-dir>/tokenizer-compat)")
    ap.add_argument("--track", choices=["auto", "nvfp4", "iq3_xxs"], default="auto", help="Weight track")
    ap.add_argument("--fp6", action="store_true", help="Use --fp6 (Zero-Loss default on Blackwell)")
    ap.add_argument("--fp4", action="store_true", help="Use --fp4 (Max Speed on Blackwell)")
    ap.add_argument("--max-seq", type=int, default=None, help="Context window limit (e.g. 65536, 262144)")
    ap.add_argument("--kv", choices=["bf16", "fp8", "int8", "int4"], default=None, help="KV cache precision")
    ap.add_argument("--dynamic-ctx", action="store_true", help="Enable 3-tier ElasticKV dynamic context (VRAM + Pinned RAM + NVMe SSD)")
    ap.add_argument("--kv-vram-mb", type=int, default=-1, help="Tier 0 VRAM KV budget in MiB (-1 = auto)")
    ap.add_argument("--kv-ram-mb", type=int, default=-1, help="Tier 1 Pinned UVA RAM KV budget in MiB (-1 = auto, 0 = off)")
    ap.add_argument("--kv-ssd-dir", default="", help="Tier 2 NVMe SSD KV swap directory (empty = off)")
    ap.add_argument("--kv-ssd-mb", type=int, default=0, help="Tier 2 NVMe SSD KV swap limit in MiB (default: 32768 when dir set)")
    ap.add_argument("--kv-trim-idle", action="store_true", help="Trim idle Tier 1/2 KV slabs between requests")
    ap.add_argument("--auto-grow-output", action="store_true", help="When client omits max_tokens, send max_new=0 so output grows dynamically until EOS")
    ap.add_argument("--expert-profile", default=None, help="Optional 12 GB expert profile (.bin)")
    ap.add_argument("--mode", choices=["hybrid", "dflash2", "nospec"], default="hybrid", help="Decode mode (default: hybrid)")
    ap.add_argument("--reasoning-effort", choices=["xhigh", "high", "low", "off"], default="high", help="Default Qwen4 reasoning effort")
    ap.add_argument("--max-tokens", type=int, default=4096, help="Default max_tokens when omitted by client")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Served OpenAI model ID")
    ap.add_argument("--open", action="store_true", help="Open local browser chat UI automatically")
    ap.add_argument("--engine-cmd", default=None, help="Advanced: override exact engine command (must support --serve-stdin protocol)")
    args = ap.parse_args()

    models_dir = Path(args.models_dir)
    tok_dir = Path(args.tokenizer) if args.tokenizer else (models_dir / "tokenizer-compat")
    if not tok_dir.exists():
        sys.exit(f"ERROR: Tokenizer directory not found: {tok_dir}. Run `bash deploy.sh` first.")

    print(f"[serve] Loading tokenizer from {tok_dir}...", flush=True)
    tokenizer = load_qwen4_tokenizer(tok_dir)

    if args.engine_cmd:
        if os.name == "nt":
            raw_parts = shlex.split(args.engine_cmd, posix=False)
            cmd = [a[1:-1] if len(a) >= 2 and a[0] == a[-1] and a[0] in ('"', "'") else a for a in raw_parts]
        else:
            cmd = shlex.split(args.engine_cmd)
        backend_desc = f"custom ({cmd[0]})"
    else:
        prec_flag = "--fp4" if args.fp4 else "--fp6"
        cmd, backend_desc = build_default_engine_cmd(
            repo_root=repo_root,
            models_dir=models_dir,
            track=args.track,
            prec_flag=prec_flag,
            max_seq=args.max_seq,
            kv_mode=args.kv,
            expert_profile=args.expert_profile,
            dynamic_ctx=args.dynamic_ctx,
            kv_vram_mb=args.kv_vram_mb,
            kv_ram_mb=args.kv_ram_mb,
            kv_ssd_dir=args.kv_ssd_dir,
            kv_ssd_mb=args.kv_ssd_mb,
            kv_trim_idle=args.kv_trim_idle,
        )

    effective_dynamic_ctx = bool(args.dynamic_ctx or ("--dynamic-ctx" in cmd))
    worker = EngineWorker(cmd, default_mode=args.mode, dynamic_ctx=effective_dynamic_ctx)
    ctx = ServerContext(
        worker=worker,
        tokenizer=tokenizer,
        model_id=args.model_id,
        default_reasoning_effort=args.reasoning_effort,
        default_max_tokens=args.max_tokens,
        backend_desc=backend_desc,
        auto_grow_output=args.auto_grow_output,
        dynamic_ctx=effective_dynamic_ctx,
    )

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(ctx))
    httpd.daemon_threads = True

    def handle_sig(signum: int, _frame: Any) -> None:
        print(f"\n[serve] Shutting down (signal {signum})...", flush=True)
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    ui_url = f"http://{args.host}:{args.port}"
    base_url = f"{ui_url}/v1"
    print(
        f"\n=== qwen4_fast ready ===\n"
        f"  Chat UI  : {ui_url}\n"
        f"  API / v1 : {base_url}\n"
        f"  Model ID : {args.model_id}\n"
        f"  Backend  : {backend_desc}\n"
        f"  Mode     : {args.mode} · reasoning={args.reasoning_effort}\n",
        flush=True,
    )
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(ui_url)).start()
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        worker.stop()


if __name__ == "__main__":
    main()
