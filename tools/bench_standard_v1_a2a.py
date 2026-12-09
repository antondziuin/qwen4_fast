#!/usr/bin/env python3
"""
Open, zero-spoofing Apples-to-Apples runner for the frozen `standard-v1` benchmark corpus
(SHA-256 verified against `MANIFEST.sha256` from Strata's benchmark protocol).

Works identically against ANY OpenAI `/v1/chat/completions` server (Strata, qwen4_fast,
llama.cpp, vLLM, etc.) without touching server health/identity checks.

Protocol order (exact match to Strata `standard-v1`):
  1. warmup (1 request, excluded from summary)
  2. performance: short, prompt-4k, prompt-16k (3 repetitions each, median reported)
  3. sanity: 12 strict checks (I1-I4 instruction/JSON, R1-R4 reasoning, T1-T4 tool calls)

Records BOTH:
  - Client monotonic wall-clock TTFT, first-answer time, total time, prompt_tps, decode_tps
  - Engine-reported `timings` (supports both Strata/llama.cpp `prompt_ms`/`predicted_per_second`
    and qwen4_fast `prefill_tokens_per_second`/`decode_tokens_per_second`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


HEX64 = re.compile(r"^[0-9a-f]{64}$")
SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
    "reasoning_effort": "xhigh",
}
TEMPLATE_KWARGS = {"enable_thinking": True, "preserve_thinking": True}
PERFORMANCE_CASES = ("short", "prompt-4k", "prompt-16k")


def load_verified_corpus(corpus_dir: Path) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    manifest_bytes = (corpus_dir / "MANIFEST.sha256").read_bytes()
    entries: Dict[str, str] = {}
    for line in manifest_bytes.decode("utf-8").splitlines():
        digest, _, name = line.partition("  ")
        if not HEX64.match(digest) or not name or name.startswith(("/", "\\")) or ".." in Path(name).parts:
            raise ValueError(f"Malformed manifest line: {line!r}")
        entries[name] = digest
    for name, digest in entries.items():
        data = (corpus_dir / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for fixture {name}")
    build = json.loads((corpus_dir / "build.json").read_text(encoding="utf-8"))
    specs = [
        json.loads((corpus_dir / "requests" / f"{row['id']}.json").read_text(encoding="utf-8"))
        for row in build["requests"]
    ]
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    return manifest_sha, specs, build


def strict_json(text: str) -> Any:
    def pairs(items: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in items:
            if k in out:
                raise ValueError(f"duplicate key {k!r}")
            out[k] = v
        return out

    def constant(name: str) -> None:
        raise ValueError(f"{name} is not JSON")

    return json.loads(text.strip(" \t\r\n\x0b\x0c"), object_pairs_hook=pairs, parse_constant=constant)


def same_json(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_json(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_json(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def evaluate_sanity(spec: Dict[str, Any], status: str, answer: str, calls: List[Dict[str, Any]]) -> Dict[str, Any]:
    expected = spec["expected"]
    category = spec["category"]
    if status != "completed":
        return {"category": category, "passed": False, "reason": f"status={status}"}
    kind = expected["kind"]
    if kind == "tool_call":
        if len(calls) != 1:
            return {"category": category, "passed": False, "reason": f"expected 1 tool call, got {len(calls)}"}
        call = calls[0]
        if call["name"] != expected["name"]:
            return {"category": category, "passed": False, "reason": f"wrong fn {call['name']!r}"}
        try:
            args = strict_json(call["arguments"] or "{}")
        except ValueError as exc:
            return {"category": category, "passed": False, "reason": f"invalid tool args JSON: {exc}"}
        ok = isinstance(args, dict) and same_json(args, expected["arguments"])
        return {"category": category, "passed": ok, "reason": "ok" if ok else "tool args mismatch"}
    if kind == "text":
        ok = answer.strip(" \t\r\n\x0b\x0c") == expected["value"]
        return {"category": category, "passed": ok, "reason": "ok" if ok else f"got {answer.strip()[:80]!r}"}
    try:
        val = strict_json(answer)
    except ValueError as exc:
        return {"category": category, "passed": False, "reason": f"not strict JSON: {exc}"}
    ok = same_json(val, expected["value"])
    return {"category": category, "passed": ok, "reason": "ok" if ok else "JSON mismatch"}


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


def run_spec(base_url: str, api_key: str, model_id: str, spec: Dict[str, Any], timeout_s: float = 600.0) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": model_id,
        "messages": spec["messages"],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": spec["max_output_tokens"],
        "seed": spec["seed"],
        **SAMPLING,
        "reasoning_budget_tokens": 0,
        "chat_template_kwargs": dict(TEMPLATE_KWARGS),
    }
    if spec.get("tools"):
        body["tools"] = spec["tools"]
        body["tool_choice"] = spec.get("tool_choice") or "auto"

    raw_body = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=raw_body,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")

    t0 = time.monotonic()
    t_first: Optional[float] = None
    t_answer: Optional[float] = None
    reasoning_parts: List[str] = []
    content_parts: List[str] = []
    tool_calls: Dict[int, Dict[str, str]] = {}
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    finish_reason: Optional[str] = None
    error: Optional[str] = None
    done = False

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                if not raw_line.startswith(b"data:"):
                    continue
                data = raw_line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                ev = json.loads(data.decode("utf-8", errors="replace"))
                if isinstance(ev.get("usage"), dict) and ev["usage"]:
                    usage = ev["usage"]
                if isinstance(ev.get("timings"), dict) and ev["timings"]:
                    timings = ev["timings"]
                for ch in ev.get("choices") or []:
                    if not isinstance(ch, dict):
                        continue
                    delta = ch.get("delta") or {}
                    r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    c = delta.get("content") or ""
                    now = time.monotonic()
                    if r:
                        reasoning_parts.append(r)
                        if t_first is None:
                            t_first = now
                    if c:
                        content_parts.append(c)
                        if t_first is None:
                            t_first = now
                        if t_answer is None:
                            t_answer = now
                    tcs = delta.get("tool_calls")
                    if isinstance(tcs, list):
                        for tc in tcs:
                            if not isinstance(tc, dict):
                                continue
                            idx = int(tc.get("index", len(tool_calls)))
                            slot = tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                            fn = tc.get("function") or {}
                            if isinstance(tc.get("id"), str) and tc["id"]:
                                slot["id"] += tc["id"]
                            if isinstance(fn.get("name"), str) and fn["name"]:
                                slot["name"] += fn["name"]
                            if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                                slot["arguments"] += fn["arguments"]
                        if t_first is None:
                            t_first = now
                        if t_answer is None:
                            t_answer = now
                    if ch.get("finish_reason"):
                        finish_reason = str(ch["finish_reason"])
    except Exception as exc:
        error = str(exc)

    t_end = time.monotonic()
    total_s = t_end - t0
    ttft_s = (t_first - t0) if t_first is not None else total_s
    first_answer_s = (t_answer - t0) if t_answer is not None else None
    gen_s = max(t_end - (t_first if t_first is not None else t0), 1e-6)

    ptok = int(usage.get("prompt_tokens") or 0)
    ctok = int(usage.get("completion_tokens") or 0)
    client_decode_tps = (max(ctok - 1, 1) / gen_s) if ctok > 1 else 0.0
    client_prompt_tps = (ptok / max(ttft_s, 1e-6)) if ptok > 0 else 0.0

    # Extract engine-reported timings (works for BOTH Strata/llama.cpp AND qwen4_fast!)
    eng_prompt_tps: Optional[float] = None
    eng_decode_tps: Optional[float] = None
    if timings:
        if "prefill_tokens_per_second" in timings:
            eng_prompt_tps = float(timings["prefill_tokens_per_second"])
        elif timings.get("prompt_n") and timings.get("prompt_ms"):
            eng_prompt_tps = float(timings["prompt_n"]) / (float(timings["prompt_ms"]) / 1000.0)
        if "decode_tokens_per_second" in timings:
            eng_decode_tps = float(timings["decode_tokens_per_second"])
        elif timings.get("predicted_per_second"):
            eng_decode_tps = float(timings["predicted_per_second"])

    if error:
        status = "failed"
    elif finish_reason == "length":
        status = "truncated"
    elif finish_reason in ("stop", "tool_calls") and done:
        status = "completed"
    else:
        status = "failed"

    calls = [tool_calls[k] for k in sorted(tool_calls)]
    answer = "".join(content_parts)
    rec: Dict[str, Any] = {
        "id": spec["id"],
        "phase": spec["phase"],
        "case_id": spec["case_id"],
        "repetition": spec.get("repetition"),
        "seed": spec["seed"],
        "status": status,
        "finish_reason": finish_reason,
        "error": error,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_s": round(ttft_s, 4),
        "first_answer_s": round(first_answer_s, 4) if first_answer_s is not None else None,
        "total_s": round(total_s, 4),
        "client_prompt_tps": round(client_prompt_tps, 1),
        "client_decode_tps": round(client_decode_tps, 2),
        "engine_prompt_tps": round(eng_prompt_tps, 1) if eng_prompt_tps is not None else None,
        "engine_decode_tps": round(eng_decode_tps, 2) if eng_decode_tps is not None else None,
        "server_timings": timings,
        "gpu_mem_mib": query_gpu_mem_mib(),
    }
    if spec["phase"] == "sanity":
        rec["check"] = evaluate_sanity(spec, status, answer, calls)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="Open Apples-to-Apples Runner for Frozen standard-v1 Corpus")
    ap.add_argument("--url", required=True)
    ap.add_argument("--corpus-dir", required=True, help="Path to bench/prompts/standard-v1 directory")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--skip-sanity", action="store_true")
    args = ap.parse_args()

    manifest_sha, specs, build = load_verified_corpus(Path(args.corpus_dir))
    model_id = args.model or get_first_model_id(args.url, args.api_key)
    print(f"[{args.label}] standard-v1 url={args.url} model={model_id} manifest={manifest_sha[:12]}")

    phases = ("warmup", "performance") if args.skip_sanity else ("warmup", "performance", "sanity")
    records: List[Dict[str, Any]] = []
    for phase in phases:
        for spec in [s for s in specs if s["phase"] == phase]:
            rec = run_spec(args.url, args.api_key, model_id, spec)
            records.append(rec)
            chk = ""
            if "check" in rec:
                chk = f" | check={'PASS' if rec['check']['passed'] else 'FAIL(' + rec['check']['reason'] + ')'}"
            print(
                f"  [{phase:11s}] {spec['id']:16s} | ptok={rec['prompt_tokens']:5d} ctok={rec['completion_tokens']:4d} "
                f"| ttft={rec['ttft_s']:6.3f}s | dec={rec['client_decode_tps']:6.1f} (eng={rec['engine_decode_tps']}) "
                f"| pp={rec['client_prompt_tps']:6.0f} (eng={rec['engine_prompt_tps']}){chk}",
                flush=True,
            )

    perf_summary: Dict[str, Any] = {}
    for case in PERFORMANCE_CASES:
        rows = [r for r in records if r["phase"] == "performance" and r["case_id"] == case and r["status"] in ("completed", "truncated")]
        if not rows:
            continue
        eng_dec = [r["engine_decode_tps"] for r in rows if r["engine_decode_tps"] is not None]
        eng_pp = [r["engine_prompt_tps"] for r in rows if r["engine_prompt_tps"] is not None]
        perf_summary[case] = {
            "n": len(rows),
            "client_decode_tps_median": round(statistics.median([r["client_decode_tps"] for r in rows]), 2),
            "engine_decode_tps_median": round(statistics.median(eng_dec), 2) if eng_dec else None,
            "client_prompt_tps_median": round(statistics.median([r["client_prompt_tps"] for r in rows]), 1),
            "engine_prompt_tps_median": round(statistics.median(eng_pp), 1) if eng_pp else None,
            "ttft_s_median": round(statistics.median([r["ttft_s"] for r in rows]), 3),
            "total_s_median": round(statistics.median([r["total_s"] for r in rows]), 3),
        }

    sanity_rows = [r for r in records if r["phase"] == "sanity"]
    sanity_passed = sum(1 for r in sanity_rows if r.get("check", {}).get("passed"))

    out = {
        "schema": "qwen4_fast.standard_v1_open_a2a.v1",
        "label": args.label,
        "url": args.url,
        "model_id": model_id,
        "protocol_id": build.get("protocol_id"),
        "manifest_sha256": manifest_sha,
        "performance": perf_summary,
        "sanity": {
            "passed": sanity_passed,
            "total": len(sanity_rows),
            "failures": [
                {"id": r["id"], "category": r["check"]["category"], "reason": r["check"]["reason"]}
                for r in sanity_rows if not r.get("check", {}).get("passed")
            ],
        },
        "records": records,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n=== STANDARD-V1 SUMMARY [{args.label}] ===")
    for case, st in perf_summary.items():
        print(
            f"  {case:12s}: dec_client={st['client_decode_tps_median']:6.1f} (eng={st['engine_decode_tps_median']}) tok/s "
            f"| pp_client={st['client_prompt_tps_median']:6.0f} (eng={st['engine_prompt_tps_median']}) "
            f"| ttft={st['ttft_s_median']:.3f}s | total={st['total_s_median']:.2f}s"
        )
    if sanity_rows:
        print(f"  sanity      : {sanity_passed}/{len(sanity_rows)}")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
