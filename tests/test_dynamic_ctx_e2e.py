"""Unit and live E2E tests for ElasticKV (`--dynamic-ctx`) in tools/serve.py and qwen4_fast_iq."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import serve as srv  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers for fast deterministic mock engine & HTTP server tests
# ---------------------------------------------------------------------------

MOCK_ENGINE_SCRIPT = r"""
import sys

mode_flag = "--dynamic-ctx" in sys.argv
last_kv = "KV 0 0 0 0 0 0 0 0 0.0 0.0 0.0 65536"
log_path = None
for i, a in enumerate(sys.argv):
    if a == "--log-file" and i + 1 < len(sys.argv):
        log_path = sys.argv[i + 1]

def record(line: str) -> None:
    if log_path:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

print("READY", flush=True)

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    record(line)
    if line == "QUIT":
        break
    if line == "KVSTATS":
        if mode_flag:
            print(last_kv, flush=True)
        else:
            print("ERR not_dynamic", flush=True)
        continue
    parts = line.split()
    if len(parts) != 5 or parts[0] != "GEN":
        print("ERR bad_request", flush=True)
        continue
    _, req_mode, req_max_new_s, req_stops, req_prompt = parts
    req_max_new = int(req_max_new_s)
    prompt_ids = [int(x) for x in req_prompt.split(",") if x]

    # Trigger prompt_too_long on sentinel token 999999
    if 999999 in prompt_ids:
        print(f"ERR prompt_too_long {len(prompt_ids)} 65536", flush=True)
        continue

    # Trigger no-EOS ceiling cutoff on sentinel token 888888
    if 888888 in prompt_ids:
        print("T 100,101,102", flush=True)
        if mode_flag:
            last_kv = f"KV {len(prompt_ids) + 3} 4 2 1 3 1 5 2 16.0 32.0 64.0 131072"
            print(last_kv, flush=True)
        print("DONE 3 2500.0 110.5 3.000", flush=True)
        continue

    # Normal response ending with <|im_end|> (248046)
    print("T 100,101", flush=True)
    print("T 248046", flush=True)
    if mode_flag:
        active = len(prompt_ids) + 3
        last_kv = f"KV {active} 10 4 2 6 2 12 4 32.5 64.0 128.0 262144"
        print(last_kv, flush=True)
    print("DONE 3 3200.0 145.2 2.500", flush=True)
"""


class DummyTokenizer:
    """Minimal deterministic tokenizer for serve.py HTTP unit tests."""

    _SPECIAL = {
        "<|im_end|>": srv.STOP_TOKEN_IM_END,
        "<|endoftext|>": srv.STOP_TOKEN_EOS,
        "<think>": srv.TOK_THINK_START,
        "</think>": srv.TOK_THINK_END,
        "<tool_call>": srv.TOK_TOOL_CALL_START,
        "</tool_call>": srv.TOK_TOOL_CALL_END,
    }
    _VOCAB = {
        100: "Hello",
        101: " world",
        102: "!",
    }

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return self._SPECIAL.get(tok_str, -1)

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._VOCAB.get(i, "") for i in ids)

    def apply_chat_template(self, messages: List[Dict[str, Any]], **_kwargs: Any) -> List[int]:
        text = " ".join(str(m.get("content", "")) for m in messages)
        if "TOO_LONG" in text:
            return [1, 2, 999999]
        if "NO_EOS" in text:
            return [1, 2, 888888]
        return [10, 20, 30]


def _http_json(url: str, body: Optional[Dict[str, Any]] = None, timeout: float = 30.0) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _http_sse(url: str, body: Dict[str, Any]) -> Tuple[int, List[Dict[str, Any]]]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    events: List[Dict[str, Any]] = []
    with urllib.request.urlopen(req, timeout=10) as resp:
        status = resp.status
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            events.append(json.loads(payload))
    return status, events


def _start_mock_server(
    tmp_path: Path,
    dynamic_ctx: bool = True,
    auto_grow_output: bool = True,
    default_max_tokens: int = 256,
) -> Tuple[str, Path, srv.EngineWorker, ThreadingHTTPServer]:
    script_path = tmp_path / "mock_engine.py"
    script_path.write_text(MOCK_ENGINE_SCRIPT, encoding="utf-8")
    log_path = tmp_path / "engine_stdin.log"
    cmd = [sys.executable, "-u", str(script_path), "--log-file", str(log_path)]
    if dynamic_ctx:
        cmd.append("--dynamic-ctx")

    worker = srv.EngineWorker(cmd, default_mode="hybrid", dynamic_ctx=dynamic_ctx)
    ctx = srv.ServerContext(
        worker=worker,
        tokenizer=DummyTokenizer(),
        model_id="qwen4-test",
        default_reasoning_effort="off",
        default_max_tokens=default_max_tokens,
        backend_desc="mock-engine",
        auto_grow_output=auto_grow_output,
        dynamic_ctx=dynamic_ctx,
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(ctx))
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return f"http://127.0.0.1:{port}", log_path, worker, httpd


# ---------------------------------------------------------------------------
# 1. Fast Unit Tests (mock subprocess, always run)
# ---------------------------------------------------------------------------

EXPECTED_KV_STATS_KEYS = {
    "dynamic_ctx",
    "active_tokens",
    "vram_pages",
    "ram_pages",
    "ssd_pages",
    "vram_evictions",
    "ram_evictions",
    "ssd_reads",
    "ssd_writes",
    "vram_mb",
    "ram_mb",
    "ssd_mb",
    "max_tokens_capacity",
}


def test_parse_kv_stats_line() -> None:
    parsed = srv.parse_kv_stats_line("KV 4096 32 16 8 12 4 20 8 128.5 256.0 512.25 1048576", dynamic_ctx=True)
    assert parsed is not None
    assert set(parsed.keys()) == EXPECTED_KV_STATS_KEYS
    assert parsed["dynamic_ctx"] is True
    assert parsed["active_tokens"] == 4096
    assert parsed["vram_pages"] == 32
    assert parsed["ram_pages"] == 16
    assert parsed["ssd_pages"] == 8
    assert parsed["vram_evictions"] == 12
    assert parsed["ram_evictions"] == 4
    assert parsed["ssd_reads"] == 20
    assert parsed["ssd_writes"] == 8
    assert parsed["vram_mb"] == pytest.approx(128.5)
    assert parsed["ram_mb"] == pytest.approx(256.0)
    assert parsed["ssd_mb"] == pytest.approx(512.25)
    assert parsed["max_tokens_capacity"] == 1048576
    assert srv.parse_kv_stats_line("KV 1 2 3") is None
    assert srv.parse_kv_stats_line("DONE 1 2 3") is None


def test_mock_worker_kv_telemetry_and_busy_fallback(tmp_path: Path) -> None:
    base_url, log_path, worker, httpd = _start_mock_server(tmp_path, dynamic_ctx=True, auto_grow_output=True)
    try:
        # Initial /v1/kv-stats queries KVSTATS live
        code, kv0 = _http_json(f"{base_url}/v1/kv-stats")
        assert code == 200
        assert set(kv0.keys()) == EXPECTED_KV_STATS_KEYS
        assert kv0["dynamic_ctx"] is True
        assert kv0["max_tokens_capacity"] == 65536

        # Run a chat completion omitting max_tokens -> auto-grow forwards max_new=0
        code, resp = _http_json(
            f"{base_url}/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
        )
        assert code == 200
        assert resp["choices"][0]["message"]["content"] == "Hello world"
        assert resp["choices"][0]["finish_reason"] == "stop"

        # Verify KV line emitted before DONE was parsed into last_kv_stats and exposed via /v1/kv-stats and /health
        code, kv1 = _http_json(f"{base_url}/v1/kv-stats")
        assert code == 200
        assert kv1["active_tokens"] == 6
        assert kv1["vram_pages"] == 10
        assert kv1["ram_pages"] == 4
        assert kv1["ssd_pages"] == 2
        assert kv1["vram_evictions"] == 6
        assert kv1["ram_evictions"] == 2
        assert kv1["ssd_reads"] == 12
        assert kv1["ssd_writes"] == 4
        assert kv1["vram_mb"] == pytest.approx(32.5)
        assert kv1["ram_mb"] == pytest.approx(64.0)
        assert kv1["ssd_mb"] == pytest.approx(128.0)
        assert kv1["max_tokens_capacity"] == 262144

        code, health = _http_json(f"{base_url}/health")
        assert code == 200
        assert health["status"] == "ok"
        assert health["dynamic_ctx"] is True
        assert health["auto_grow_output"] is True
        assert set(health["kv_stats"].keys()) == EXPECTED_KV_STATS_KEYS
        assert health["kv_stats"]["active_tokens"] == 6

        # Verify query_kv_stats returns cached last_kv_stats without blocking when lock is held
        with worker.lock:
            cached = worker.query_kv_stats()
            assert cached["active_tokens"] == 6
            assert cached["max_tokens_capacity"] == 262144

        # Verify GEN line had max_new == 0
        lines = log_path.read_text(encoding="utf-8").splitlines()
        gen_lines = [l for l in lines if l.startswith("GEN ")]
        assert gen_lines[0].startswith("GEN hybrid 0 ")
    finally:
        httpd.shutdown()
        httpd.server_close()
        worker.stop()


def test_auto_grow_finish_reason_and_explicit_max_tokens(tmp_path: Path) -> None:
    base_url, log_path, worker, httpd = _start_mock_server(tmp_path, dynamic_ctx=True, auto_grow_output=True)
    try:
        # 1. Auto-grow stops before EOS (memory ceiling) -> finish_reason == "length" (non-stream)
        code, resp = _http_json(
            f"{base_url}/v1/chat/completions",
            {"messages": [{"role": "user", "content": "NO_EOS"}]},
        )
        assert code == 200
        assert resp["choices"][0]["message"]["content"] == "Hello world!"
        assert resp["choices"][0]["finish_reason"] == "length"

        # 2. Auto-grow stops before EOS -> finish_reason == "length" (SSE stream)
        code, events = _http_sse(
            f"{base_url}/v1/chat/completions",
            {"messages": [{"role": "user", "content": "NO_EOS"}], "stream": True},
        )
        assert code == 200
        assert events[-1]["choices"][0]["finish_reason"] == "length"

        # 3. Auto-grow hits EOS -> finish_reason == "stop" (SSE stream)
        code, events_eos = _http_sse(
            f"{base_url}/v1/chat/completions",
            {"messages": [{"role": "user", "content": "normal"}], "stream": True},
        )
        assert code == 200
        assert events_eos[-1]["choices"][0]["finish_reason"] == "stop"

        # 4. Explicit max_tokens is preserved (not overwritten with 0)
        code, _ = _http_json(
            f"{base_url}/v1/chat/completions",
            {"messages": [{"role": "user", "content": "normal"}], "max_tokens": 42},
        )
        assert code == 200
        gen_lines = [l for l in log_path.read_text(encoding="utf-8").splitlines() if l.startswith("GEN ")]
        assert gen_lines[-1].startswith("GEN hybrid 42 ")
    finally:
        httpd.shutdown()
        httpd.server_close()
        worker.stop()


def test_err_prompt_too_long_and_static_kvstats_fallback(tmp_path: Path) -> None:
    base_url, log_path, worker, httpd = _start_mock_server(
        tmp_path, dynamic_ctx=False, auto_grow_output=False, default_max_tokens=128
    )
    try:
        # Static mode: KVSTATS returns ERR not_dynamic -> /v1/kv-stats still returns valid zero schema
        code, kv = _http_json(f"{base_url}/v1/kv-stats")
        assert code == 200
        assert kv["dynamic_ctx"] is False
        assert set(kv.keys()) == EXPECTED_KV_STATS_KEYS

        # Non-streaming ERR prompt_too_long -> HTTP 400 invalid_request_error
        code, err = _http_json(
            f"{base_url}/v1/chat/completions",
            {"messages": [{"role": "user", "content": "TOO_LONG"}]},
        )
        assert code == 400
        assert err["error"]["type"] == "invalid_request_error"
        assert "prompt_too_long" in err["error"]["message"]

        # Streaming ERR prompt_too_long -> SSE error chunk with invalid_request_error
        code, events = _http_sse(
            f"{base_url}/v1/chat/completions",
            {"messages": [{"role": "user", "content": "TOO_LONG"}], "stream": True},
        )
        assert code == 200
        assert any("error" in ev and "prompt_too_long" in ev["error"]["message"] for ev in events)

        # Worker remains healthy after ERR and uses default_max_tokens (128) when auto_grow_output=False
        code, ok_resp = _http_json(
            f"{base_url}/v1/chat/completions",
            {"messages": [{"role": "user", "content": "recover"}]},
        )
        assert code == 200
        assert ok_resp["choices"][0]["message"]["content"] == "Hello world"
        gen_lines = [l for l in log_path.read_text(encoding="utf-8").splitlines() if l.startswith("GEN ")]
        assert gen_lines[-1].startswith("GEN hybrid 128 ")
    finally:
        httpd.shutdown()
        httpd.server_close()
        worker.stop()


# ---------------------------------------------------------------------------
# 2. Live GPU Integration Tests (auto-skipped until binary & local weights exist)
# ---------------------------------------------------------------------------

def _resolve_live_assets() -> Tuple[Optional[Dict[str, Path]], str]:
    exe = REPO_ROOT / ("qwen4_fast_iq.exe" if os.name == "nt" else "qwen4_fast_iq")
    if not exe.is_file():
        return None, f"Compiled binary not found: {exe}"
    try:
        blob = exe.read_bytes()
    except OSError as e:
        return None, f"Cannot read binary {exe}: {e}"
    if b"--dynamic-ctx" not in blob:
        return None, f"{exe.name} does not contain --dynamic-ctx support yet (rebuild needed)"

    cfg_path = REPO_ROOT / "local_config.json"
    if not cfg_path.is_file():
        return None, f"local_config.json not found at {cfg_path}"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    v2 = (cfg.get("presets") or {}).get("v2") or {}
    q4iq = Path(v2.get("q4iq", ""))
    ple = Path(v2.get("ple_gguf") or cfg.get("ple_gguf", ""))
    dflash = Path(cfg.get("dflash_q4iq", ""))
    tok_dir = Path(cfg.get("tokenizer_dir", ""))
    for label, p in [("q4iq", q4iq), ("ple", ple), ("dflash", dflash), ("tokenizer_dir", tok_dir)]:
        if not p.exists():
            return None, f"Missing local asset {label}: {p}"
    return {
        "exe": exe,
        "q4iq": q4iq,
        "ple": ple,
        "dflash": dflash,
        "tok_dir": tok_dir,
    }, ""


def _build_live_cmd(assets: Dict[str, Path], extra_args: List[str]) -> List[str]:
    cmd = [
        str(assets["exe"]),
        "--model", str(assets["q4iq"]),
        "--ple-gguf", str(assets["ple"]),
        "--dflash", str(assets["dflash"]),
    ]
    prof = REPO_ROOT / "profiles" / "expert_profile_q4ep.bin"
    if prof.is_file():
        cmd.extend(["--expert-profile", str(prof)])
    cmd.extend(extra_args)
    cmd.append("--serve-stdin")
    return cmd


def _run_single_stdin_gen(
    cmd: List[str],
    prompt_ids: List[int],
    max_new: int,
    stop_ids: List[int],
    mode: str = "hybrid",
) -> Tuple[List[int], Dict[str, Any], Dict[str, Any]]:
    worker = srv.EngineWorker(cmd, default_mode=mode)
    try:
        out_ids: List[int] = []
        done_stats: Dict[str, Any] = {}
        for ev_type, payload in worker.stream_tokens(prompt_ids, max_new, stop_ids, mode=mode):
            if ev_type == "tokens":
                out_ids.extend(payload)
            elif ev_type == "done":
                done_stats = payload
        kv_stats = worker.query_kv_stats()
        return out_ids, done_stats, kv_stats
    finally:
        worker.stop()


def _estimate_unit_tokens(tokenizer: Any, text: str) -> int:
    if hasattr(tokenizer, "encode"):
        return max(1, len(tokenizer.encode(text, add_special_tokens=False)))
    if hasattr(tokenizer, "_tok"):
        return max(1, len(tokenizer._tok.encode(text, add_special_tokens=False).ids))
    return max(1, len(text.split()))


def _make_needle_prompt_ids(tokenizer: Any, target_tokens: int, needle_code: str) -> List[int]:
    """Build a Qwen4 chat prompt of at least `target_tokens` tokens containing a unique needle."""
    filler_unit = (
        "The quick brown fox archived ledger entry 4821 in warehouse sector B "
        "while auditing quarterly logistics manifests across northern depots.\n"
    )
    unit_toks = _estimate_unit_tokens(tokenizer, filler_unit)
    # Place needle near the middle of the prompt
    total_units = max(4, (target_tokens // unit_toks) + 4)
    half = total_units // 2
    content = (
        (filler_unit * half)
        + f"\nIMPORTANT SECRET RECORD: The vault passkey is {needle_code}. Remember this exact passkey.\n"
        + (filler_unit * (total_units - half))
        + "\nQuestion: What is the exact vault passkey stated in the IMPORTANT SECRET RECORD above? Reply with only the passkey."
    )
    messages = [{"role": "user", "content": content}]
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=False,
    )
    if hasattr(encoded, "get") and "input_ids" in encoded:
        ids = list(encoded["input_ids"])
    elif isinstance(encoded, dict) and "input_ids" in encoded:
        ids = list(encoded["input_ids"])
    else:
        ids = list(encoded)
    return [int(x) for x in ids]


def test_live_zero_diff_parity_static_vs_all_tiers(tmp_path: Path) -> None:
    assets, skip_reason = _resolve_live_assets()
    if assets is None:
        pytest.skip(skip_reason)

    tokenizer = srv.load_qwen4_tokenizer(assets["tok_dir"])
    stop_ids = [srv.STOP_TOKEN_EOS, srv.STOP_TOKEN_IM_END]
    # ~4600 tokens (~72 logical pages = ~51 MiB KV across 10 layers in INT8):
    # - Exercises BOTH dense & sparse attention (>2051 tokens)
    # - Fits in Tier 0 with 512 MiB VRAM
    # - Spills into Tier 1 RAM with 16 MiB VRAM + 256 MiB RAM
    # - Spills into Tier 2 SSD with 16 MiB VRAM + 32 MiB RAM + 512 MiB SSD
    prompt_ids = _make_needle_prompt_ids(tokenizer, target_tokens=4600, needle_code="ALPHA-7749")
    assert len(prompt_ids) >= 4400
    max_new = 32

    # 1. Static baseline
    static_ids, _, _ = _run_single_stdin_gen(
        _build_live_cmd(assets, ["--max-seq", "32768", "--kv", "int8"]),
        prompt_ids, max_new, stop_ids, mode="hybrid",
    )
    assert len(static_ids) > 0

    # 2. Tier 0 VRAM dynamic
    t0_ids, _, t0_kv = _run_single_stdin_gen(
        _build_live_cmd(assets, ["--dynamic-ctx", "--kv-vram-mb", "512", "--kv-ram-mb", "4096", "--kv", "int8"]),
        prompt_ids, max_new, stop_ids, mode="hybrid",
    )
    assert t0_ids == static_ids, f"Tier 0 mismatch vs static: {t0_ids[:16]} != {static_ids[:16]}"
    assert t0_kv["active_tokens"] >= len(prompt_ids)
    assert t0_kv["vram_pages"] > 0

    # 3. Tier 1 Pinned UVA RAM spill
    t1_ids, _, t1_kv = _run_single_stdin_gen(
        _build_live_cmd(assets, ["--dynamic-ctx", "--kv-vram-mb", "16", "--kv-ram-mb", "256", "--kv", "int8"]),
        prompt_ids, max_new, stop_ids, mode="hybrid",
    )
    assert t1_ids == static_ids, f"Tier 1 RAM mismatch vs static: {t1_ids[:16]} != {static_ids[:16]}"
    assert t1_kv["ram_pages"] > 0, f"Expected Tier 1 RAM pages > 0, got {t1_kv}"
    assert t1_kv["vram_evictions"] > 0, f"Expected VRAM evictions > 0, got {t1_kv}"

    # 4. Tier 2 NVMe SSD spill
    ssd_dir = tmp_path / "kv_swap_parity"
    ssd_dir.mkdir(parents=True, exist_ok=True)
    t2_ids, _, t2_kv = _run_single_stdin_gen(
        _build_live_cmd(
            assets,
            [
                "--dynamic-ctx",
                "--kv-vram-mb", "16",
                "--kv-ram-mb", "32",
                "--kv-ssd-dir", str(ssd_dir),
                "--kv-ssd-mb", "512",
                "--kv", "int8",
            ],
        ),
        prompt_ids, max_new, stop_ids, mode="hybrid",
    )
    assert t2_ids == static_ids, f"Tier 2 SSD mismatch vs static: {t2_ids[:16]} != {static_ids[:16]}"
    assert t2_kv["ssd_pages"] > 0, f"Expected Tier 2 SSD pages > 0, got {t2_kv}"
    assert t2_kv["ssd_writes"] > 0, f"Expected SSD writes > 0, got {t2_kv}"


def test_live_dynamic_growth_4k_to_32k_to_64k_plus() -> None:
    assets, skip_reason = _resolve_live_assets()
    if assets is None:
        pytest.skip(skip_reason)

    tokenizer = srv.load_qwen4_tokenizer(assets["tok_dir"])
    # 256 MiB VRAM holds ~23K INT8 tokens; 4096 MiB RAM holds ~360K+ INT8 tokens.
    # Growing 4K -> 32K -> 66K+ proves dynamic growth well past 64K with live VRAM -> RAM spillover.
    cmd = _build_live_cmd(
        assets,
        [
            "--dynamic-ctx",
            "--kv-vram-mb", "256",
            "--kv-ram-mb", "4096",
            "--kv", "int8",
        ],
    )
    worker = srv.EngineWorker(cmd, default_mode="hybrid", dynamic_ctx=True)
    ctx = srv.ServerContext(
        worker=worker,
        tokenizer=tokenizer,
        model_id="qwen4-dynamic-test",
        default_reasoning_effort="off",
        default_max_tokens=128,
        backend_desc="qwen4_fast_iq dynamic",
        auto_grow_output=True,
        dynamic_ctx=True,
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(ctx))
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    try:
        prev_active = 0
        for target_toks, needle in [(4096, "NEEDLE-4K-9182"), (32768, "NEEDLE-32K-5541"), (66000, "NEEDLE-66K-3029")]:
            filler_unit = (
                "The quick brown fox archived ledger entry 4821 in warehouse sector B "
                "while auditing quarterly logistics manifests across northern depots.\n"
            )
            unit_toks = _estimate_unit_tokens(tokenizer, filler_unit)
            total_units = max(4, (target_toks // unit_toks) + 4)
            half = total_units // 2
            prompt_text = (
                (filler_unit * half)
                + f"\nIMPORTANT SECRET RECORD: The vault passkey is {needle}. Remember this exact passkey.\n"
                + (filler_unit * (total_units - half))
                + "\nQuestion: What is the exact vault passkey stated in the IMPORTANT SECRET RECORD above? Reply with ONLY the passkey."
            )

            # Omit max_tokens on 4K to exercise auto-grow (max_new=0) until EOS; cap on 32K/66K for fast CI timing
            req_body: Dict[str, Any] = {
                "messages": [{"role": "user", "content": prompt_text}],
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if target_toks > 4096:
                req_body["max_tokens"] = 48

            code, resp = _http_json(f"{base_url}/v1/chat/completions", req_body, timeout=300.0)
            assert code == 200, f"HTTP {code} at {target_toks} tokens: {resp}"
            prompt_tokens = resp["usage"]["prompt_tokens"]
            assert prompt_tokens >= target_toks, f"Expected prompt >= {target_toks}, got {prompt_tokens}"
            reply = resp["choices"][0]["message"]["content"] or ""
            assert len(reply.strip()) > 0
            if target_toks == 4096:
                assert resp["choices"][0]["finish_reason"] == "stop"

            code_kv, kv = _http_json(f"{base_url}/v1/kv-stats")
            assert code_kv == 200
            assert set(kv.keys()) == EXPECTED_KV_STATS_KEYS
            assert kv["dynamic_ctx"] is True
            assert kv["active_tokens"] >= target_toks
            assert kv["active_tokens"] > prev_active
            assert kv["vram_pages"] > 0
            if target_toks >= 32768:
                assert kv["ram_pages"] > 0, f"Expected Tier 1 RAM spillover at {target_toks} tokens: {kv}"
                assert kv["vram_evictions"] > 0
                assert kv["ram_mb"] > 0
            prev_active = kv["active_tokens"]

        code_h, health = _http_json(f"{base_url}/health")
        assert code_h == 200
        assert health["status"] == "ok"
        assert health["dynamic_ctx"] is True
        assert health["kv_stats"]["active_tokens"] >= 66000
    finally:
        httpd.shutdown()
        httpd.server_close()
        worker.stop()
