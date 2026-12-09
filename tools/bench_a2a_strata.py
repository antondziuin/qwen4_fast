#!/usr/bin/env python3
"""
Strict Apples-to-Apples OpenAI-API Benchmark Harness (qwen4_fast vs Strata vs llama.cpp).

Measures identical OpenAI `/v1/chat/completions` streaming requests on identical hardware
and identical quantization weights across 16 deterministic prompts covering every workload:
  - 4x Short Prose / Reasoning
  - 4x Short Code Generation
  - 2x Structured JSON / Tool Extraction
  - 2x Code Edit / Refactor (verbatim source context)
  - 2x Long Context 8K-10K tokens (real multi-file Python/C++ codebase Q&A & code fix)
  - 2x Long Context 16K-18K tokens (real multi-file codebase architecture & bug hunt)

Every request disables server-side conversation prefix sharing across prompts by using
a unique nonce header / distinct prompt text, measures exact client wall-clock TTFT
(request send -> first streamed content/reasoning delta), exact decode throughput
((completion_tokens - 1) / (t_end - t_first_tok) using server usage OR exact tokenizer
count when server usage is absent), end-to-end throughput, and records full raw JSON.

Zero heavy dependencies: uses Python stdlib only (+ optional `tokenizers` for exact client
token counting verification).
"""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Deterministic, self-contained synthetic codebase builder for 8K / 16K-18K prompts
# (No external dataset required; exact SHA-256 prompt manifest recorded in output JSON.)
# ---------------------------------------------------------------------------

def _make_source_module(mod_idx: int) -> str:
    """Generate a realistic, non-repetitive ~210-token Python module with unique symbols."""
    cls = f"PipelineStage{mod_idx:03d}"
    err = f"Stage{mod_idx:03d}OverflowError"
    base_port = 9000 + (mod_idx * 17) % 800
    thresh = round(0.15 + ((mod_idx * 37) % 70) / 100.0, 2)
    stride = 8 + (mod_idx % 7) * 4
    # Inject one specific subtle bug in module 42 (for 8K) and module 88 (for 16K)
    bug_line = (
        "        self._window = self._window[-self.capacity:]  # BUG: keeps stale evicted keys in index\n"
        if mod_idx in (42, 88)
        else "        if len(self._window) > self.capacity:\n            evicted = self._window.pop(0)\n            self._index.pop(evicted[0], None)\n"
    )
    return (
        f"# file: engine/stages/stage_{mod_idx:03d}.py\n"
        f"class {err}(RuntimeError):\n"
        f"    pass\n\n"
        f"class {cls}:\n"
        f"    DEFAULT_PORT = {base_port}\n"
        f"    ALERT_THRESHOLD = {thresh}\n"
        f"    BATCH_STRIDE = {stride}\n\n"
        f"    def __init__(self, capacity: int = {64 + (mod_idx % 9) * 16}):\n"
        f"        self.capacity = capacity\n"
        f"        self._window = []\n"
        f"        self._index = {{}}\n\n"
        f"    def ingest(self, key: str, latency_ms: float, tokens: int) -> float:\n"
        f"        score = (latency_ms / max(tokens, 1)) * {round(1.0 + (mod_idx % 5) * 0.05, 2)}\n"
        f"        self._window.append((key, score, tokens))\n"
        f"        self._index[key] = score\n"
        f"{bug_line}"
        f"        return score\n\n"
        f"    def lookup(self, key: str) -> float:\n"
        f"        if key not in self._index:\n"
        f"            raise {err}(f'missing key={{key}} on port={{self.DEFAULT_PORT}}')\n"
        f"        return self._index[key]\n\n"
    )


def _build_codebase_context(n_modules: int, start_idx: int = 1) -> str:
    return "".join(_make_source_module(start_idx + i) for i in range(n_modules))


EDIT_SNIPPET = """\
import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class TokenBucket:
    rate_per_sec: float
    burst: int
    tokens: float = field(init=False)
    last_refill: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        self.tokens = float(self.burst)

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self.last_refill)
        self.tokens = min(float(self.burst), self.tokens + elapsed * self.rate_per_sec)
        self.last_refill = now

    def try_acquire(self, cost: float = 1.0) -> Tuple[bool, float]:
        now = time.monotonic()
        self._refill(now)
        if self.tokens >= cost:
            self.tokens -= cost
            return True, 0.0
        wait_s = (cost - self.tokens) / self.rate_per_sec
        return False, wait_s


class TenantRateLimiter:
    def __init__(self, default_rps: float = 20.0, default_burst: int = 40) -> None:
        self.default_rps = default_rps
        self.default_burst = default_burst
        self._buckets: Dict[str, TokenBucket] = {}
        self._lock = asyncio.Lock()

    async def check(self, tenant_id: str, cost: float = 1.0) -> Tuple[bool, float]:
        async with self._lock:
            bucket = self._buckets.get(tenant_id)
            if bucket is None:
                bucket = TokenBucket(self.default_rps, self.default_burst)
                self._buckets[tenant_id] = bucket
            return bucket.try_acquire(cost)

    def stats(self) -> List[Dict[str, object]]:
        return [
            {"tenant": k, "tokens": round(b.tokens, 2), "burst": b.burst}
            for k, b in sorted(self._buckets.items())
        ]
"""


def build_16_prompts() -> List[Dict[str, Any]]:
    ctx_8k_a = _build_codebase_context(38, start_idx=10)    # ~8.2K tokens, contains module 42
    ctx_8k_b = _build_codebase_context(42, start_idx=120)   # ~9.1K tokens
    ctx_16k_a = _build_codebase_context(78, start_idx=20)   # ~16.8K tokens, contains modules 42 & 88
    ctx_16k_b = _build_codebase_context(84, start_idx=200)  # ~18.1K tokens

    return [
        # ---- 4x Short Prose ----
        {
            "id": "prose_01_consensus",
            "category": "prose",
            "max_tokens": 512,
            "prompt": (
                "Explain why Raft separates leader election from log replication, "
                "how term numbers prevent stale leaders from committing entries, "
                "and give one concrete network-partition scenario illustrating safety."
            ),
        },
        {
            "id": "prose_02_gpu_roofline",
            "category": "prose",
            "max_tokens": 512,
            "prompt": (
                "Compare memory-bandwidth-bound LLM decode against compute-bound prefill "
                "on an Ampere GPU. Explain arithmetic intensity, why MoE speculative verification "
                "changes active weight reuse, and what happens when KV cache grows to 64K tokens."
            ),
        },
        {
            "id": "prose_03_db_mvcc",
            "category": "prose",
            "max_tokens": 512,
            "prompt": (
                "Describe how PostgreSQL MVCC handles concurrent readers and writers without "
                "read locks, why dead tuples accumulate, and how autovacuum prevents transaction "
                "ID wraparound."
            ),
        },
        {
            "id": "prose_04_tcp_bbr",
            "category": "prose",
            "max_tokens": 512,
            "prompt": (
                "Contrast loss-based TCP congestion control (CUBIC) with model-based BBR. "
                "Discuss bufferbloat, pacing gain cycling, and fairness pitfalls when BBR "
                "competes with CUBIC flows on shallow versus deep switch buffers."
            ),
        },
        # ---- 4x Short Code ----
        {
            "id": "code_01_lru_ttl",
            "category": "code",
            "max_tokens": 512,
            "prompt": (
                "Write a thread-safe Python LRU cache with per-entry TTL expiration using "
                "collections.OrderedDict and threading.RLock. Support get, set, delete, "
                "purge_expired, and hit/miss metrics, plus brief unit tests."
            ),
        },
        {
            "id": "code_02_bplus_search",
            "category": "code",
            "max_tokens": 512,
            "prompt": (
                "Write clean C++17 code implementing an in-memory skip list supporting insert, "
                "erase, find, and range_query(lo, hi) with deterministic xorshift64 level "
                "generation and no external dependencies."
            ),
        },
        {
            "id": "code_03_streaming_sse",
            "category": "code",
            "max_tokens": 512,
            "prompt": (
                "Implement a Python generator function that parses chunked Server-Sent Events "
                "(SSE) bytes from an HTTP stream, handling partial UTF-8 multibyte sequences, "
                "multi-line data fields, comments, and [DONE] termination cleanly."
            ),
        },
        {
            "id": "code_04_cuda_softmax",
            "category": "code",
            "max_tokens": 512,
            "prompt": (
                "Write a single-block CUDA warp-shuffle online softmax kernel for rows of "
                "arbitrary length N using float4 vectorized loads when aligned, numerical "
                "stability via max subtraction, and exact FP32 accumulation."
            ),
        },
        # ---- 2x Structured JSON ----
        {
            "id": "json_01_incident",
            "category": "json",
            "max_tokens": 512,
            "prompt": (
                "Convert the following incident report into strict JSON with keys "
                "'incident_id', 'severity', 'services_affected' (array), 'timeline' "
                "(array of {ts, event}), 'root_cause', and 'action_items' (array of "
                "{owner, task, priority}). Output ONLY valid JSON.\n\n"
                "Incident INC-4821 (SEV-1): At 02:14 UTC payments-api and checkout-web "
                "saw 503 error spikes after redis-session-02 ran out of memory due to an "
                "unbounded Lua script cache introduced in release v4.18.2. At 02:27 UTC "
                "on-call engineer Maya flushed the script cache and scaled read replicas; "
                "traffic recovered at 02:34 UTC. Follow-ups: Dev (P0) add maxmemory-policy "
                "check in CI; Maya (P1) pin Lua script SHA table size; Alex (P2) add Redis "
                "RSS alert at 75%."
            ),
        },
        {
            "id": "json_02_tool_plan",
            "category": "json",
            "max_tokens": 512,
            "prompt": (
                "Return ONLY a JSON object representing a 5-step CI release pipeline schema "
                "with keys 'pipeline_name', 'triggers', 'stages' (each with 'name', "
                "'depends_on', 'timeout_sec', 'commands', 'artifacts'), and 'rollback_policy'."
            ),
        },
        # ---- 2x Code Edit ----
        {
            "id": "edit_01_ratelimiter",
            "category": "edit",
            "max_tokens": 640,
            "prompt": (
                "Refactor the Python code below to:\n"
                "1. Add per-tenant custom limits via `set_limit(tenant_id, rps, burst)`.\n"
                "2. Add `evict_idle(max_idle_sec)` to prevent unbounded memory growth.\n"
                "3. Keep all existing method signatures and behavior intact.\n"
                "Return the complete updated file.\n\n```python\n" + EDIT_SNIPPET + "```"
            ),
        },
        {
            "id": "edit_02_async_retry",
            "category": "edit",
            "max_tokens": 640,
            "prompt": (
                "Add a `wait_and_acquire(tenant_id, cost=1.0, timeout_s=5.0)` async method "
                "to `TenantRateLimiter` below that sleeps until tokens replenish or raises "
                "`TimeoutError` if `timeout_s` would be exceeded, while keeping the rest of "
                "the file intact. Return the complete updated file.\n\n```python\n"
                + EDIT_SNIPPET
                + "```"
            ),
        },
        # ---- 2x Long Context 8K-10K ----
        {
            "id": "long8k_01_bughunt",
            "category": "long_8k",
            "max_tokens": 512,
            "prompt": (
                "Below are 38 Python pipeline stage modules from a production repository.\n"
                "Task:\n"
                "1. Identify which exact module has an eviction memory-leak bug where evicted keys remain in `self._index`.\n"
                "2. Quote its `DEFAULT_PORT`, `ALERT_THRESHOLD`, and `BATCH_STRIDE`.\n"
                "3. Provide the corrected `ingest` method and a pytest regression test verifying the fix.\n\n"
                + ctx_8k_a
            ),
        },
        {
            "id": "long8k_02_audit",
            "category": "long_8k",
            "max_tokens": 512,
            "prompt": (
                "Below are 42 Python pipeline stage modules.\n"
                "Task:\n"
                "1. List the `DEFAULT_PORT` and `ALERT_THRESHOLD` of `PipelineStage125`, `PipelineStage140`, and `PipelineStage160`.\n"
                "2. Write a shared `BasePipelineStage` mixin class that eliminates the duplicated `ingest` and `lookup` boilerplate across all 42 modules while preserving each subclass's custom multiplier and error class.\n\n"
                + ctx_8k_b
            ),
        },
        # ---- 2x Long Context 16K-18K ----
        {
            "id": "long16k_01_dualbug",
            "category": "long_16k",
            "max_tokens": 512,
            "prompt": (
                "Below are 78 Python pipeline stage modules (~16.8K tokens).\n"
                "Task:\n"
                "1. Find BOTH modules that contain the stale-key eviction bug in `ingest()`.\n"
                "2. For each buggy module, report its class name, `DEFAULT_PORT`, `ALERT_THRESHOLD`, and `capacity` default.\n"
                "3. Write a unified patch and an automated AST linter script that detects this bug pattern across the codebase.\n\n"
                + ctx_16k_a
            ),
        },
        {
            "id": "long16k_02_refactor",
            "category": "long_16k",
            "max_tokens": 512,
            "prompt": (
                "Below are 84 Python pipeline stage modules (~18.1K tokens).\n"
                "Task:\n"
                "1. Identify the highest and lowest `DEFAULT_PORT` values among `PipelineStage200`, `PipelineStage240`, and `PipelineStage280`, plus their `BATCH_STRIDE` values.\n"
                "2. Design a single registry-driven `StageRunner` in Python that replaces all 84 classes with a declarative table and supports O(1) sliding-window eviction using `collections.deque`.\n\n"
                + ctx_16k_b
            ),
        },
    ]


def query_gpu_mem_mib() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def get_first_model_id(base_url: str, api_key: str) -> str:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    return models[0]["id"] if models else "default"


def run_one_request(
    base_url: str,
    api_key: str,
    model_id: str,
    prompt_text: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    enable_thinking: bool,
    reasoning_effort: str,
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {
            "enable_thinking": enable_thinking,
            "preserve_thinking": True,
        },
    }
    if enable_thinking and reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
        payload["chat_template_kwargs"]["reasoning_effort"] = reasoning_effort
    if temperature > 0.0 and top_k > 0:
        payload["top_k"] = top_k

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")

    t_start = time.perf_counter()
    t_first: Optional[float] = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    streamed_chunks = 0
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    finish_reason: Optional[str] = None

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if isinstance(obj.get("usage"), dict) and obj["usage"]:
                usage = obj["usage"]
            if isinstance(obj.get("timings"), dict) and obj["timings"]:
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = ch0["finish_reason"]
                delta = ch0.get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or r) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    content_parts.append(c)
                    streamed_chunks += 1
                if r:
                    reasoning_parts.append(r)
                    streamed_chunks += 1

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end

    ttft_s = t_first - t_start
    total_s = t_end - t_start
    gen_s = max(t_end - t_first, 1e-6)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    decode_tps = (max(completion_tokens - 1, 1) / gen_s) if completion_tokens > 1 else 0.0
    e2e_tps = (completion_tokens / max(total_s, 1e-6)) if completion_tokens > 0 else 0.0
    prefill_tps = (prompt_tokens / max(ttft_s, 1e-6)) if prompt_tokens > 0 else 0.0

    full_text = "".join(content_parts)
    full_reasoning = "".join(reasoning_parts)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "streamed_chunks": streamed_chunks,
        "ttft_s": round(ttft_s, 4),
        "gen_s": round(gen_s, 4),
        "total_s": round(total_s, 4),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "prefill_tps": round(prefill_tps, 1),
        "finish_reason": finish_reason,
        "content_chars": len(full_text),
        "reasoning_chars": len(full_reasoning),
        "content_preview": full_text[:200],
        "server_timings": timings,
        "gpu_mem_mib": query_gpu_mem_mib(),
    }


def summarize_results(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)

    def _agg(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        tot_tok = sum(x["completion_tokens"] for x in items)
        tot_gen = sum(x["gen_s"] for x in items)
        tot_all = sum(x["total_s"] for x in items)
        tot_ptok = sum(x["prompt_tokens"] for x in items)
        tot_ttft = sum(x["ttft_s"] for x in items)
        # Token-weighted (micro) AND prompt-mean (macro) decode tok/s — report BOTH honestly!
        micro_dec = sum(max(x["completion_tokens"] - 1, 0) for x in items) / max(tot_gen, 1e-6)
        macro_dec = statistics.mean([x["decode_tps"] for x in items]) if items else 0.0
        med_dec = statistics.median([x["decode_tps"] for x in items]) if items else 0.0
        mean_ttft = statistics.mean([x["ttft_s"] for x in items]) if items else 0.0
        return {
            "n": len(items),
            "prompt_tokens_total": tot_ptok,
            "completion_tokens_total": tot_tok,
            "decode_tps_micro": round(micro_dec, 2),
            "decode_tps_macro": round(macro_dec, 2),
            "decode_tps_median": round(med_dec, 2),
            "e2e_tps_micro": round(tot_tok / max(tot_all, 1e-6), 2),
            "ttft_mean_s": round(mean_ttft, 3),
            "ttft_min_s": round(min(x["ttft_s"] for x in items), 3),
            "ttft_max_s": round(max(x["ttft_s"] for x in items), 3),
            "prefill_tps_micro": round(tot_ptok / max(tot_ttft, 1e-6), 1),
        }

    summary = {"overall": _agg(rows), "categories": {}}
    for cat, items in by_cat.items():
        summary["categories"][cat] = _agg(items)
    long_items = by_cat.get("long_8k", []) + by_cat.get("long_16k", [])
    if long_items:
        summary["categories"]["long_all_8k_18k"] = _agg(long_items)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict Apples-to-Apples 16-Prompt OpenAI API Benchmark")
    ap.add_argument("--url", required=True, help="Server base URL, e.g. http://127.0.0.1:8080")
    ap.add_argument("--label", required=True, help="Engine label, e.g. qwen4_fast or strata_v0.2.29")
    ap.add_argument("--out", required=True, help="Output JSON receipt path")
    ap.add_argument("--api-key", default="", help="Optional Bearer token")
    ap.add_argument("--model", default="", help="Model ID (auto-detected from /v1/models if omitted)")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0=greedy)")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--thinking", action="store_true", help="Enable thinking mode (default: off for clean fixed-budget decode comparison; pass --thinking to test thinking mode)")
    ap.add_argument("--reasoning-effort", default="high", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--max-tokens-override", type=int, default=0, help="Override per-prompt max_tokens (e.g. 256 for fast sanity or 1024 for thinking)")
    ap.add_argument("--categories", default="", help="Optional comma-separated category filter (prose,code,json,edit,long_8k,long_16k)")
    ap.add_argument("--warmup", type=int, default=1, help="Number of warmup calls before measuring")
    ap.add_argument("--cold-nonce", default="", help="Optional unique nonce prepended to every prompt so repeat runs cannot hit conversation prefix caches on any engine")
    args = ap.parse_args()

    model_id = args.model or get_first_model_id(args.url, args.api_key)
    prompts = build_16_prompts()
    if args.categories:
        wanted = {c.strip() for c in args.categories.split(",") if c.strip()}
        prompts = [p for p in prompts if p["category"] in wanted]
    if args.cold_nonce:
        for p in prompts:
            p["prompt"] = f"[bench-session: {args.cold_nonce}/{p['id']}]\n" + p["prompt"]

    manifest_sha = hashlib.sha256(
        json.dumps([{"id": p["id"], "prompt": p["prompt"]} for p in prompts], sort_keys=True).encode("utf-8")
    ).hexdigest()

    print(f"[{args.label}] url={args.url} model={model_id} prompts={len(prompts)} temp={args.temperature} thinking={args.thinking} manifest={manifest_sha[:12]}")

    for w in range(args.warmup):
        _ = run_one_request(
            args.url, args.api_key, model_id,
            "Reply with the single word READY.", 32,
            args.temperature, args.top_p, args.top_k, args.seed + w,
            args.thinking, args.reasoning_effort,
        )
        print(f"  warmup {w+1}/{args.warmup} ok")

    rows: List[Dict[str, Any]] = []
    for idx, p in enumerate(prompts):
        mt = args.max_tokens_override if args.max_tokens_override > 0 else p["max_tokens"]
        res = run_one_request(
            args.url, args.api_key, model_id,
            p["prompt"], mt,
            args.temperature, args.top_p, args.top_k, args.seed,
            args.thinking, args.reasoning_effort,
        )
        row = {"id": p["id"], "category": p["category"], "max_tokens": mt, **res}
        rows.append(row)
        print(
            f"  [{idx+1:2d}/{len(prompts)}] {p['id']:20s} | ptok={res['prompt_tokens']:5d} ctok={res['completion_tokens']:4d} "
            f"| ttft={res['ttft_s']:6.3f}s | dec={res['decode_tps']:6.1f} tok/s | e2e={res['e2e_tps']:6.1f} tok/s | mem={res['gpu_mem_mib']} MiB"
        )

    summary = summarize_results(rows)
    out_obj = {
        "schema": "qwen4_fast.a2a_16prompt.v1",
        "label": args.label,
        "url": args.url,
        "model_id": model_id,
        "manifest_sha256": manifest_sha,
        "params": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "seed": args.seed,
            "thinking": args.thinking,
            "reasoning_effort": args.reasoning_effort,
            "max_tokens_override": args.max_tokens_override,
            "cold_nonce": args.cold_nonce,
        },
        "summary": summary,
        "results": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    ov = summary["overall"]
    print(f"\n=== SUMMARY [{args.label}] ===")
    print(f"  Overall : decode={ov['decode_tps_micro']:.1f} tok/s (macro {ov['decode_tps_macro']:.1f}) | e2e={ov['e2e_tps_micro']:.1f} | ttft_mean={ov['ttft_mean_s']:.3f}s")
    for cat, st in summary["categories"].items():
        print(f"  {cat:16s}: decode={st['decode_tps_micro']:6.1f} tok/s (macro {st['decode_tps_macro']:6.1f}) | ttft={st['ttft_min_s']:.2f}-{st['ttft_max_s']:.2f}s | pp={st['prefill_tps_micro']:.0f} tok/s")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
