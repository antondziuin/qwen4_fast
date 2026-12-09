#!/usr/bin/env python3
"""
Apples-to-Apples Accuracy Evaluation Harness over OpenAI `/v1/chat/completions`.

Runs identical deterministic greedy (`temperature=0.0`) prompts against ANY
OpenAI-compatible server (qwen4_fast, Strata, llama.cpp, vLLM) with zero
PyTorch / transformers / datasets dependencies:
  - HumanEval-164 (`pass@1`, sandboxed execution)
  - GSM8K-200 (exact numeric match on first 200 test questions)

Records accuracy, per-problem results, exact match rate, and client wall-clock decode tok/s.
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DATA_CACHE = Path("/root/eval_cache") if os.access("/root", os.W_OK) else (Path.home() / ".cache" / "qwen4_eval")


def load_humaneval() -> List[Dict[str, Any]]:
    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = DATA_CACHE / "humaneval_164.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    url = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
    raw = gzip.decompress(urllib.request.urlopen(url, timeout=60).read()).decode("utf-8")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    cache_file.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def load_gsm8k(limit: int = 200) -> List[Dict[str, Any]]:
    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = DATA_CACHE / f"gsm8k_{limit}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    raw = urllib.request.urlopen(url, timeout=60).read().decode("utf-8")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()][:limit]
    cache_file.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def get_first_model_id(base_url: str, api_key: str) -> str:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    return models[0]["id"] if models else "default"


def chat_complete(
    base_url: str,
    api_key: str,
    model_id: str,
    user_msg: str,
    max_tokens: int,
    temperature: float = 0.0,
    timeout_s: float = 180.0,
) -> Tuple[str, int, float, float]:
    body: Dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": user_msg}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")

    t0 = time.monotonic()
    t_first: Optional[float] = None
    chunks: List[str] = []
    ctok = 0
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                break
            ev = json.loads(data.decode("utf-8", errors="replace"))
            u = ev.get("usage")
            if isinstance(u, dict) and u.get("completion_tokens"):
                ctok = int(u["completion_tokens"])
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                c = d.get("content") or ""
                r = d.get("reasoning_content") or d.get("reasoning") or ""
                if (c or r) and t_first is None:
                    t_first = time.monotonic()
                if c:
                    chunks.append(c)
    t_end = time.monotonic()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    gen_s = max(t_end - (t_first if t_first is not None else t0), 1e-6)
    return "".join(chunks), ctok, ttft, gen_s


def _exec_worker(code_str: str, result_q: Any) -> None:
    try:
        ns: Dict[str, Any] = {}
        exec(code_str, ns, ns)
        result_q.put((True, ""))
    except Exception as exc:
        result_q.put((False, f"{type(exc).__name__}: {exc}"))


def check_humaneval_solution(prompt_code: str, completion_text: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> Tuple[bool, str]:
    text = completion_text
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    body = m.group(1) if m else text.split("```")[0]
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", body, re.MULTILINE):
        full_prog = prompt_code + "\n" + body + "\n\n" + test_code + f"\n\ncheck({entry_point})\n"
    else:
        lines = body.splitlines()
        while lines and not lines[0].strip():
            lines.pop(0)
        if lines and not lines[0].startswith((" ", "\t")):
            lines = ["    " + ln if ln.strip() else ln for ln in lines]
        full_prog = prompt_code + "\n".join(lines) + "\n\n" + test_code + f"\n\ncheck({entry_point})\n"

    q: Any = multiprocessing.Queue()
    proc = multiprocessing.Process(target=_exec_worker, args=(full_prog, q))
    proc.start()
    proc.join(timeout_s)
    if proc.is_alive():
        proc.terminate()
        proc.join(1.0)
        return False, "Timeout"
    if not q.empty():
        return q.get()
    return False, "NoResult"


def extract_gsm8k_number(text: str) -> Optional[str]:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    m = re.findall(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "").replace("$", "").strip()
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", m[-1])
        if nums:
            return nums[-1].replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").strip()
    return None


def norm_num(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.6g}"
    except Exception:
        return s.strip()


def run_humaneval(base_url: str, api_key: str, model_id: str, limit: int, max_tokens: int) -> Dict[str, Any]:
    rows = load_humaneval()[:limit]
    passed = 0
    tot_tok = 0
    tot_gen_s = 0.0
    details = []
    t0 = time.monotonic()
    for idx, r in enumerate(rows):
        user_msg = (
            "Complete the following Python function. Output ONLY valid Python code "
            "(either the full function or its body) inside a ```python code block, with no explanations.\n\n"
            f"```python\n{r['prompt']}```"
        )
        text, ctok, ttft, gen_s = chat_complete(base_url, api_key, model_id, user_msg, max_tokens=max_tokens)
        ok, err = check_humaneval_solution(r["prompt"], text, r["test"], r["entry_point"])
        if ok:
            passed += 1
        tot_tok += max(ctok - 1, 0)
        tot_gen_s += gen_s
        details.append({"task_id": r["task_id"], "passed": ok, "error": err, "tokens": ctok, "ttft_s": round(ttft, 3)})
        if (idx + 1) % 20 == 0 or (idx + 1) == len(rows):
            print(
                f"  [HumanEval {idx + 1:3d}/{len(rows)}] pass@1={passed}/{idx + 1} "
                f"({100.0 * passed / (idx + 1):.2f}%) | dec={tot_tok / max(tot_gen_s, 1e-6):.1f} tok/s",
                flush=True,
            )
    return {
        "suite": "humaneval",
        "passed": passed,
        "total": len(rows),
        "pass@1_pct": round(100.0 * passed / max(1, len(rows)), 2),
        "decode_tps": round(tot_tok / max(tot_gen_s, 1e-6), 1),
        "wall_s": round(time.monotonic() - t0, 1),
        "details": details,
    }


def run_gsm8k(base_url: str, api_key: str, model_id: str, limit: int, max_tokens: int) -> Dict[str, Any]:
    rows = load_gsm8k(limit)
    passed = 0
    tot_tok = 0
    tot_gen_s = 0.0
    details = []
    t0 = time.monotonic()
    for idx, r in enumerate(rows):
        gold = norm_num(extract_gsm8k_number(r["answer"]))
        user_msg = (
            "Solve the following math problem step by step. Put ONLY the final numeric answer "
            "after `#### ` on the last line.\n\n"
            f"{r['question']}"
        )
        text, ctok, ttft, gen_s = chat_complete(base_url, api_key, model_id, user_msg, max_tokens=max_tokens)
        pred = norm_num(extract_gsm8k_number(text))
        ok = (pred is not None and pred == gold)
        if ok:
            passed += 1
        tot_tok += max(ctok - 1, 0)
        tot_gen_s += gen_s
        details.append({"idx": idx, "passed": ok, "gold": gold, "pred": pred, "tokens": ctok})
        if (idx + 1) % 25 == 0 or (idx + 1) == len(rows):
            print(
                f"  [GSM8K {idx + 1:3d}/{len(rows)}] acc={passed}/{idx + 1} "
                f"({100.0 * passed / (idx + 1):.2f}%) | dec={tot_tok / max(tot_gen_s, 1e-6):.1f} tok/s",
                flush=True,
            )
    return {
        "suite": "gsm8k",
        "passed": passed,
        "total": len(rows),
        "accuracy_pct": round(100.0 * passed / max(1, len(rows)), 2),
        "decode_tps": round(tot_tok / max(tot_gen_s, 1e-6), 1),
        "wall_s": round(time.monotonic() - t0, 1),
        "details": details,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenAI-API Apples-to-Apples Accuracy Evaluator")
    ap.add_argument("--url", required=True, help="Server base URL (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--label", required=True)
    ap.add_argument("--suite", choices=["humaneval", "gsm8k", "both"], default="humaneval")
    ap.add_argument("--he-limit", type=int, default=164)
    ap.add_argument("--gsm-limit", type=int, default=200)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model_id = get_first_model_id(args.url, args.api_key)
    print(f"[{args.label}] url={args.url} model={model_id} suite={args.suite} temp=0.0", flush=True)
    res: Dict[str, Any] = {
        "schema": "qwen4_fast.accuracy_a2a.v1",
        "label": args.label,
        "url": args.url,
        "model_id": model_id,
        "temperature": 0.0,
        "enable_thinking": False,
    }
    if args.suite in ("humaneval", "both"):
        res["humaneval"] = run_humaneval(args.url, args.api_key, model_id, args.he_limit, args.max_tokens)
    if args.suite in ("gsm8k", "both"):
        res["gsm8k"] = run_gsm8k(args.url, args.api_key, model_id, args.gsm_limit, args.max_tokens)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
