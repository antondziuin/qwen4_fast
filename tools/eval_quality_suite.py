#!/usr/bin/env python3
"""
Production quality evaluation suite for qwen4_fast OpenAI-compatible server (/v1/chat/completions).

Runs three high-signal, non-saturated benchmarks directly against any running OpenAI API server
(default: http://127.0.0.1:8080/v1 from `tools/serve.py`):
  1. GPQA Diamond (198 graduate-level science questions; direct vs Qwen4 official BF16 86.9%)
  2. LiveCodeBench v6 (175 unseen 2025 competitive coding problems; full public + private test execution)
  3. BFCL v3 Tool Calling (1,240 prompts across simple, multiple, parallel, parallel_multiple, irrelevance)

Usage:
  python3 tools/eval_quality_suite.py \
      --base-url http://127.0.0.1:8080/v1 \
      --label "RTX5090_NVFP4_MXFP6_fp6" \
      --benchmarks gpqa,lcb,bfcl \
      --out benchmarks/quality/rtx5090_fp6_quality.json
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from huggingface_hub import hf_hub_download


# ============================================================================
# Streaming OpenAI /v1/chat/completions client (zero timeout on long CoT!)
# ============================================================================
def chat_completion_stream(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: int = 32768,
    reasoning_effort: str = "high",
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: Optional[int] = None,
    timeout: float = 900.0,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": reasoning_effort,
        "chat_template_kwargs": {
            "enable_thinking": (reasoning_effort != "off"),
            "preserve_thinking": True,
        },
    }
    if seed is not None:
        payload["seed"] = seed
    if tools is not None:
        payload["tools"] = tools

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    t0 = time.perf_counter()
    t_first: Optional[float] = None
    reasoning_parts: List[str] = []
    content_parts: List[str] = []
    tool_calls_by_idx: Dict[int, Dict[str, Any]] = {}
    usage: Dict[str, Any] = {}
    finish_reason = "stop"

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            r_delta = delta.get("reasoning_content") or delta.get("reasoning")
            if r_delta:
                if t_first is None:
                    t_first = time.perf_counter()
                reasoning_parts.append(r_delta)
            if delta.get("content"):
                if t_first is None:
                    t_first = time.perf_counter()
                content_parts.append(delta["content"])
            if delta.get("tool_calls"):
                if t_first is None:
                    t_first = time.perf_counter()
                for tc in delta["tool_calls"]:
                    idx = int(tc.get("index", 0))
                    slot = tool_calls_by_idx.setdefault(
                        idx, {"id": tc.get("id", f"call_{idx}"), "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]

    t1 = time.perf_counter()
    wall = max(1e-6, t1 - t0)
    gen_sec = max(1e-6, t1 - (t_first or t0))
    comp_toks = int(usage.get("completion_tokens") or 0)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    tool_calls = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
    return {
        "reasoning": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "wall_sec": wall,
        "gen_sec": gen_sec,
        "tps": (comp_toks / gen_sec) if comp_toks > 0 else 0.0,
    }


# ============================================================================
# 1. GPQA Diamond (198 questions)
# ============================================================================
def extract_gpqa_choice(text: str) -> Optional[str]:
    if not text:
        return None
    # Priority 1: \boxed{A} or \boxed{\text{A}}
    m_all = re.findall(r"\\boxed\{\s*(?:\\text\{)?\s*([A-D])\s*\}?\s*\}", text, re.I)
    if m_all:
        return m_all[-1].upper()
    # Priority 2: explicit "Answer: X" / "final answer is X"
    m_all = re.findall(
        r"(?:final\s+answer\s*(?:is|:)|answer\s*(?:is|:))\s*\*{0,2}\s*\(?([A-D])\)?\b",
        text,
        re.I,
    )
    if m_all:
        return m_all[-1].upper()
    # Priority 3: bold letter or standalone final line like "(D)" or "D."
    tail = text.strip().splitlines()[-3:]
    for ln in reversed(tail):
        m = re.search(r"(?:^|\s)\*{0,2}\(?([A-D])\)?\.?\*{0,2}\s*$", ln.strip())
        if m:
            return m.group(1).upper()
    return None


def run_gpqa(
    base_url: str,
    model: str,
    max_tokens: int,
    reasoning_effort: str,
    limit: int = 0,
    n_samples: int = 1,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    base_seed: int = 42,
    checkpoint_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    import pyarrow.parquet as pq

    p = hf_hub_download("fingertap/GPQA-Diamond", "test/gpqa_diamond.parquet", repo_type="dataset")
    tbl = pq.read_table(p)
    qs = tbl["question"].to_pylist()
    ans = tbl["answer"].to_pylist()
    if limit > 0:
        qs, ans = qs[:limit], ans[:limit]

    sys_prompt = (
        "You are an expert scientist. Solve the multiple-choice question carefully step by step. "
        "Conclude with your final choice formatted strictly as \\boxed{X} where X is one of A, B, C, or D."
    )
    n_samples = max(1, int(n_samples))
    seed_passed = [0] * n_samples
    pass_at_k = 0
    truncated = 0
    total_runs = 0
    total_passed = 0
    total_toks = 0
    total_gen_sec = 0.0
    details = []
    t_start = time.perf_counter()

    for idx, (q, gold) in enumerate(zip(qs, ans)):
        gold = gold.strip().upper()
        q_samples = []
        any_ok = False
        for s_i in range(n_samples):
            seed_val = base_seed + s_i * 1000 + idx
            res = chat_completion_stream(
                base_url,
                model,
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": q}],
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed_val,
            )
            pred = extract_gpqa_choice(res["content"]) or extract_gpqa_choice(res["reasoning"])
            ok = (pred == gold)
            if ok:
                seed_passed[s_i] += 1
                total_passed += 1
                any_ok = True
            if res["finish_reason"] == "length":
                truncated += 1
            total_runs += 1
            total_toks += res["completion_tokens"]
            total_gen_sec += res["gen_sec"]
            q_samples.append({
                "seed": seed_val, "pred": pred, "ok": ok,
                "tokens": res["completion_tokens"], "tps": round(res["tps"], 1),
                "finish": res["finish_reason"],
            })
        if any_ok:
            pass_at_k += 1
        details.append({
            "idx": idx, "gold": gold,
            "ok_count": sum(1 for x in q_samples if x["ok"]),
            "samples": q_samples,
        })
        if (idx + 1) % 5 == 0 or idx + 1 == len(qs):
            avg_tps = total_toks / max(1e-6, total_gen_sec)
            avg_acc = 100.0 * total_passed / max(1, total_runs)
            last_s = q_samples[-1]
            print(
                f"  [GPQA avg@{n_samples}] {idx+1:3d}/{len(qs)} | avg@{n_samples}={avg_acc:.2f}% ({total_passed}/{total_runs}) "
                f"| pass@{n_samples}={pass_at_k}/{idx+1} | trunc={truncated} | avg={avg_tps:.0f} tok/s "
                f"| last={last_s['tokens']} tok ({[x['pred'] for x in q_samples]}/{gold})",
                flush=True,
            )
            if checkpoint_fn is not None:
                checkpoint_fn({
                    "benchmark": "GPQA-Diamond",
                    "n_samples": n_samples,
                    "completed_questions": idx + 1,
                    "total": len(qs),
                    "passed": total_passed,
                    "total_runs": total_runs,
                    "accuracy_pct": round(avg_acc, 2),
                    "per_seed_pct": [round(100.0 * sp / (idx + 1), 2) for sp in seed_passed],
                    "pass_at_k_pct": round(100.0 * pass_at_k / (idx + 1), 2),
                    "truncated_runs": truncated,
                    "avg_tps": round(avg_tps, 1),
                    "total_completion_tokens": total_toks,
                    "wall_sec": round(time.perf_counter() - t_start, 1),
                    "details": details,
                })

    wall = time.perf_counter() - t_start
    return {
        "benchmark": "GPQA-Diamond",
        "n_samples": n_samples,
        "passed": total_passed,
        "total_runs": total_runs,
        "total": len(qs),
        "accuracy_pct": round(100.0 * total_passed / max(1, total_runs), 2),
        "per_seed_pct": [round(100.0 * sp / max(1, len(qs)), 2) for sp in seed_passed],
        "pass_at_k_pct": round(100.0 * pass_at_k / max(1, len(qs)), 2),
        "truncated_runs": truncated,
        "avg_tps": round(total_toks / max(1e-6, total_gen_sec), 1),
        "total_completion_tokens": total_toks,
        "wall_sec": round(wall, 1),
        "details": details,
    }


# ============================================================================
# 2. LiveCodeBench v6 (175 unseen 2025 problems — full public + private tests!)
# ============================================================================
def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def decode_lcb_tests(raw: str) -> List[Dict[str, Any]]:
    if not raw:
        return []
    try:
        return json.loads(raw)
    except Exception:
        decoded = pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8"))))
        return json.loads(decoded) if isinstance(decoded, str) else decoded


def _norm_out(s: str) -> List[str]:
    return [ln.strip() for ln in s.strip().splitlines() if ln.strip() != ""]


def grade_lcb_problem(code: str, tests: List[Dict[str, Any]], starter_code: str, metadata: Dict[str, Any]) -> Tuple[bool, str]:
    if not code:
        return False, "empty_code"
    if not tests:
        return False, "no_tests"
    is_func = bool(starter_code.strip()) or (tests[0].get("testtype") == "functional")
    with tempfile.TemporaryDirectory(prefix="lcb_") as td:
        if not is_func:
            sol_p = os.path.join(td, "sol.py")
            with open(sol_p, "w", encoding="utf-8") as f:
                f.write(code + "\n")
            for ti, tc in enumerate(tests):
                inp = str(tc.get("input", ""))
                exp = str(tc.get("output", ""))
                try:
                    r = subprocess.run(
                        [sys.executable, sol_p],
                        input=inp,
                        capture_output=True,
                        text=True,
                        timeout=4.0,
                        cwd=td,
                    )
                except subprocess.TimeoutExpired:
                    return False, f"timeout_tc{ti}"
                if r.returncode != 0:
                    return False, f"rte_tc{ti}"
                if _norm_out(r.stdout) != _norm_out(exp):
                    return False, f"wa_tc{ti}"
            return True, "pass"
        else:
            # Functional (LeetCode-style) harness
            fn_name = metadata.get("func_name", "")
            runner_p = os.path.join(td, "run_func.py")
            harness = (
                "import json, sys\n"
                "from typing import *\n"
                "from collections import *\n"
                "from itertools import *\n"
                "from functools import *\n"
                "from bisect import *\n"
                "from heapq import *\n"
                "import math\n\n"
                + code
                + "\n\n"
                "tests = json.load(open(sys.argv[1]))\n"
                f"fn_name = {json.dumps(fn_name)}\n"
                "for ti, tc in enumerate(tests):\n"
                "    args = [json.loads(line) for line in tc['input'].strip().splitlines() if line.strip()]\n"
                "    exp = json.loads(tc['output'].strip())\n"
                "    if 'Solution' in globals():\n"
                "        obj = Solution()\n"
                "        fn = getattr(obj, fn_name)\n"
                "    else:\n"
                "        fn = globals()[fn_name]\n"
                "    got = fn(*args)\n"
                "    if isinstance(got, tuple): got = list(got)\n"
                "    if got != exp:\n"
                "        print(f'WA {ti}')\n"
                "        sys.exit(2)\n"
                "print('OK')\n"
            )
            tc_p = os.path.join(td, "tests.json")
            with open(tc_p, "w", encoding="utf-8") as f:
                json.dump(tests, f)
            with open(runner_p, "w", encoding="utf-8") as f:
                f.write(harness)
            try:
                r = subprocess.run([sys.executable, runner_p, tc_p], capture_output=True, text=True, timeout=15.0, cwd=td)
            except subprocess.TimeoutExpired:
                return False, "timeout_func"
            if r.returncode == 0 and "OK" in r.stdout:
                return True, "pass"
            return False, f"fail_func_rc{r.returncode}"


def run_lcb(
    base_url: str,
    model: str,
    max_tokens: int,
    reasoning_effort: str,
    limit: int = 0,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    base_seed: int = 42,
    checkpoint_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    p = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl", repo_type="dataset")
    rows = [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
    if limit > 0:
        rows = rows[:limit]

    passed = 0
    truncated = 0
    by_diff: Dict[str, List[int]] = {}
    total_toks = 0
    total_gen_sec = 0.0
    details = []
    t_start = time.perf_counter()

    for idx, row in enumerate(rows):
        starter = row.get("starter_code") or ""
        meta = json.loads(row.get("metadata") or "{}") if isinstance(row.get("metadata"), str) else (row.get("metadata") or {})
        if starter.strip():
            prompt = (
                "Solve the following Python programming problem. Return your final solution inside a single ```python``` code block "
                "implementing the required starter signature.\n\n"
                f"{row['question_content']}\n\nStarter code:\n```python\n{starter}\n```"
            )
        else:
            prompt = (
                "Solve the following competitive programming problem in Python 3. Read input from stdin and print the answer to stdout. "
                "Return your complete runnable solution inside a single ```python``` code block.\n\n"
                f"{row['question_content']}"
            )
        res = chat_completion_stream(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=base_seed + idx,
        )
        code = extract_python_code(res["content"])
        pub = decode_lcb_tests(row.get("public_test_cases", ""))
        priv = decode_lcb_tests(row.get("private_test_cases", ""))
        all_tests = pub + priv
        ok, reason = grade_lcb_problem(code, all_tests, starter, meta)
        diff = row.get("difficulty", "unknown")
        by_diff.setdefault(diff, [0, 0])
        by_diff[diff][1] += 1
        if ok:
            passed += 1
            by_diff[diff][0] += 1
        if res["finish_reason"] == "length":
            truncated += 1
        total_toks += res["completion_tokens"]
        total_gen_sec += res["gen_sec"]
        details.append({
            "idx": idx, "id": row["question_id"], "difficulty": diff,
            "ok": ok, "reason": reason, "n_tests": len(all_tests),
            "tokens": res["completion_tokens"], "tps": round(res["tps"], 1),
            "finish": res["finish_reason"],
        })
        if (idx + 1) % 5 == 0 or idx + 1 == len(rows):
            avg_tps = total_toks / max(1e-6, total_gen_sec)
            print(
                f"  [LCB-v6] {idx+1:3d}/{len(rows)} | pass@1={passed}/{idx+1} ({100.0*passed/(idx+1):.1f}%) "
                f"| trunc={truncated} | avg={avg_tps:.0f} tok/s | last={row['question_id']} ({diff}: {reason}, {res['completion_tokens']} tok)",
                flush=True,
            )
            if checkpoint_fn is not None:
                checkpoint_fn({
                    "benchmark": "LiveCodeBench-v6",
                    "completed_questions": idx + 1,
                    "passed": passed,
                    "total": len(rows),
                    "pass1_pct": round(100.0 * passed / (idx + 1), 2),
                    "truncated_runs": truncated,
                    "by_difficulty": {k: {"passed": v[0], "total": v[1], "pct": round(100.0 * v[0] / max(1, v[1]), 1)} for k, v in by_diff.items()},
                    "avg_tps": round(avg_tps, 1),
                    "total_completion_tokens": total_toks,
                    "wall_sec": round(time.perf_counter() - t_start, 1),
                    "details": details,
                })

    wall = time.perf_counter() - t_start
    return {
        "benchmark": "LiveCodeBench-v6",
        "passed": passed,
        "total": len(rows),
        "pass1_pct": round(100.0 * passed / max(1, len(rows)), 2),
        "truncated_runs": truncated,
        "by_difficulty": {k: {"passed": v[0], "total": v[1], "pct": round(100.0 * v[0] / max(1, v[1]), 1)} for k, v in by_diff.items()},
        "avg_tps": round(total_toks / max(1e-6, total_gen_sec), 1),
        "total_completion_tokens": total_toks,
        "wall_sec": round(wall, 1),
        "details": details,
    }


# ============================================================================
# 3. BFCL v3 Tool Calling (simple + multiple + parallel + parallel_multiple + irrelevance)
# ============================================================================
BFCL_TYPE_MAP = {
    "dict": "object",
    "float": "number",
    "tuple": "array",
    "any": "string",
}


def _convert_bfcl_schema(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_convert_bfcl_schema(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
    for k, v in obj.items():
        if k == "type" and isinstance(v, str):
            out[k] = BFCL_TYPE_MAP.get(v.lower(), v.lower())
        else:
            out[k] = _convert_bfcl_schema(v)
    return out


def bfcl_funcs_to_openai_tools(funcs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    tools = []
    for fn in funcs:
        f = dict(fn)
        params = _convert_bfcl_schema(f.get("parameters") or {"type": "object", "properties": {}})
        tools.append({
            "type": "function",
            "function": {
                "name": f["name"],
                "description": f.get("description", ""),
                "parameters": params,
            },
        })
    return tools


def _norm_str(s: str) -> str:
    return re.sub(r"[\s,._/'\"-]+", "", s.lower())


def _val_matches(pred: Any, allowed_list: List[Any]) -> bool:
    for exp in allowed_list:
        if pred == exp:
            return True
        # Numeric float/int tolerance
        if isinstance(pred, (int, float)) and isinstance(exp, (int, float)) and not isinstance(pred, bool) and not isinstance(exp, bool):
            if math.isclose(float(pred), float(exp), rel_tol=1e-4, abs_tol=1e-4):
                return True
        # String normalization (standard BFCL AST standardization)
        if isinstance(pred, str) and isinstance(exp, str):
            if _norm_str(pred) == _norm_str(exp):
                return True
        # List comparison element-wise
        if isinstance(pred, list) and isinstance(exp, list) and len(pred) == len(exp):
            if all(_val_matches(p, [e]) for p, e in zip(pred, exp)):
                return True
        # Dict comparison
        if isinstance(pred, dict) and isinstance(exp, dict) and set(pred.keys()) == set(exp.keys()):
            if all(_val_matches(pred[k], [exp[k]]) for k in pred):
                return True
    return False


def _single_call_matches(pred_name: str, pred_args: Dict[str, Any], gt_entry: Dict[str, Dict[str, List[Any]]]) -> bool:
    if len(gt_entry) != 1:
        return False
    gt_name, gt_params = next(iter(gt_entry.items()))
    if pred_name != gt_name:
        return False
    # Check no unexpected extra keys outside gt_params
    for pk in pred_args:
        if pk not in gt_params:
            return False
    # Check every expected param
    for gk, allowed in gt_params.items():
        if gk not in pred_args:
            # Optional if "" or None is in allowed list
            if "" in allowed or None in allowed:
                continue
            return False
        if not _val_matches(pred_args[gk], allowed):
            return False
    return True


def grade_bfcl_calls(tool_calls: List[Dict[str, Any]], ground_truth: Optional[List[Dict[str, Any]]], is_irrelevance: bool) -> bool:
    if is_irrelevance:
        return len(tool_calls) == 0
    if not ground_truth or len(tool_calls) != len(ground_truth):
        return False
    parsed = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
        except Exception:
            return False
        if not isinstance(args, dict):
            return False
        parsed.append((name, args))

    # Order-independent bipartite greedy match for parallel calls
    used = [False] * len(parsed)
    for gt_entry in ground_truth:
        matched = False
        for pi, (pname, pargs) in enumerate(parsed):
            if not used[pi] and _single_call_matches(pname, pargs, gt_entry):
                used[pi] = True
                matched = True
                break
        if not matched:
            return False
    return True


def run_bfcl(
    base_url: str,
    model: str,
    max_tokens: int,
    reasoning_effort: str,
    limit_per_cat: int = 0,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    base_seed: int = 42,
) -> Dict[str, Any]:
    cats = [
        ("simple", "BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json", False),
        ("multiple", "BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json", False),
        ("parallel", "BFCL_v3_parallel.json", "possible_answer/BFCL_v3_parallel.json", False),
        ("parallel_multiple", "BFCL_v3_parallel_multiple.json", "possible_answer/BFCL_v3_parallel_multiple.json", False),
        ("irrelevance", "BFCL_v3_irrelevance.json", None, True),
    ]
    cat_results: Dict[str, Any] = {}
    grand_passed = 0
    grand_total = 0
    total_toks = 0
    total_gen_sec = 0.0
    t_start = time.perf_counter()

    for cname, qfile, afile, is_irrel in cats:
        qp = hf_hub_download("gorilla-llm/Berkeley-Function-Calling-Leaderboard", qfile, repo_type="dataset")
        qrows = [json.loads(x) for x in open(qp, encoding="utf-8") if x.strip()]
        gt_map: Dict[str, Any] = {}
        if afile:
            ap = hf_hub_download("gorilla-llm/Berkeley-Function-Calling-Leaderboard", afile, repo_type="dataset")
            for x in open(ap, encoding="utf-8"):
                if x.strip():
                    obj = json.loads(x)
                    gt_map[obj["id"]] = obj["ground_truth"]
        if limit_per_cat > 0:
            qrows = qrows[:limit_per_cat]

        passed = 0
        for idx, row in enumerate(qrows):
            msgs = row["question"][0]
            tools = bfcl_funcs_to_openai_tools(row["function"])
            res = chat_completion_stream(
                base_url,
                model,
                msgs,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                tools=tools,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=base_seed + idx,
            )
            ok = grade_bfcl_calls(res["tool_calls"], gt_map.get(row["id"]), is_irrel)
            if ok:
                passed += 1
            total_toks += res["completion_tokens"]
            total_gen_sec += res["gen_sec"]
            if (idx + 1) % 50 == 0 or idx + 1 == len(qrows):
                avg_tps = total_toks / max(1e-6, total_gen_sec)
                print(
                    f"  [BFCL:{cname}] {idx+1:3d}/{len(qrows)} | acc={passed}/{idx+1} ({100.0*passed/(idx+1):.1f}%) | avg={avg_tps:.0f} tok/s",
                    flush=True,
                )

        cat_results[cname] = {
            "passed": passed,
            "total": len(qrows),
            "accuracy_pct": round(100.0 * passed / max(1, len(qrows)), 2),
        }
        grand_passed += passed
        grand_total += len(qrows)

    wall = time.perf_counter() - t_start
    return {
        "benchmark": "BFCL-v3",
        "passed": grand_passed,
        "total": grand_total,
        "accuracy_pct": round(100.0 * grand_passed / max(1, grand_total), 2),
        "categories": cat_results,
        "avg_tps": round(total_toks / max(1e-6, total_gen_sec), 1),
        "total_completion_tokens": total_toks,
        "wall_sec": round(wall, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Run GPQA Diamond, LiveCodeBench v6, and BFCL v3 against qwen4_fast /v1 server")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="auto", help="Model ID or 'auto' to query /v1/models")
    ap.add_argument("--label", default="qwen4_fast")
    ap.add_argument("--benchmarks", default="gpqa,lcb,bfcl", help="Comma-separated subset of gpqa,lcb,bfcl")
    ap.add_argument("--reasoning-effort", default="high", choices=["xhigh", "high", "low", "off"])
    ap.add_argument("--bfcl-reasoning", default="low", choices=["xhigh", "high", "low", "off"], help="Reasoning effort for BFCL tool calls (default: low)")
    ap.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (Qwen4 official thinking: 1.0)")
    ap.add_argument("--top-p", type=float, default=0.95, help="Nucleus top_p (Qwen4 official thinking: 0.95)")
    ap.add_argument("--top-k", type=int, default=20, help="Top-k filter (Qwen4 official thinking: 20)")
    ap.add_argument("--seed", type=int, default=42, help="Base PRNG seed")
    ap.add_argument("--gpqa-samples", type=int, default=4, help="Number of samples per GPQA question for avg@k (Qwen4 official: 4)")
    ap.add_argument("--gpqa-max-tokens", type=int, default=65536)
    ap.add_argument("--lcb-max-tokens", type=int, default=65536)
    ap.add_argument("--bfcl-max-tokens", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0, help="Optional smoke-test item limit (0 = full benchmark)")
    ap.add_argument("--out", required=True, help="Output JSON path")
    args = ap.parse_args()

    if args.model == "auto":
        with urllib.request.urlopen(args.base_url.rstrip("/") + "/models", timeout=15) as r:
            mdata = json.loads(r.read().decode("utf-8"))
        args.model = (mdata.get("data") or [{}])[0].get("id") or "qwen4-35b-a3b"
        print(f"Auto-detected model ID: {args.model}", flush=True)

    selected = [b.strip().lower() for b in args.benchmarks.split(",") if b.strip()]
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "label": args.label,
        "model": args.model,
        "base_url": args.base_url,
        "protocol": {
            "reasoning_effort": args.reasoning_effort,
            "bfcl_reasoning": args.bfcl_reasoning,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "gpqa_samples": args.gpqa_samples,
            "gpqa_max_tokens": args.gpqa_max_tokens,
            "lcb_max_tokens": args.lcb_max_tokens,
            "bfcl_max_tokens": args.bfcl_max_tokens,
            "seed": args.seed,
        },
        "reasoning_effort": args.reasoning_effort,
        "bfcl_reasoning": args.bfcl_reasoning,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": {},
    }

    def _save_ckpt(key: str):
        def _fn(val: Dict[str, Any]):
            report["results"][key] = val
            out_p.write_text(json.dumps(report, indent=2) + "\n")
        return _fn

    if "gpqa" in selected:
        print(
            f"=== Running GPQA Diamond ({args.label}, reasoning={args.reasoning_effort}, "
            f"temp={args.temperature}, top_p={args.top_p}, top_k={args.top_k}, avg@{args.gpqa_samples}, max_tok={args.gpqa_max_tokens}) ===",
            flush=True,
        )
        report["results"]["gpqa_diamond"] = run_gpqa(
            args.base_url, args.model, args.gpqa_max_tokens, args.reasoning_effort,
            limit=args.limit, n_samples=args.gpqa_samples,
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, base_seed=args.seed,
            checkpoint_fn=_save_ckpt("gpqa_diamond"),
        )
        out_p.write_text(json.dumps(report, indent=2) + "\n")

    if "lcb" in selected:
        print(
            f"=== Running LiveCodeBench v6 ({args.label}, reasoning={args.reasoning_effort}, "
            f"temp={args.temperature}, top_p={args.top_p}, top_k={args.top_k}, max_tok={args.lcb_max_tokens}) ===",
            flush=True,
        )
        report["results"]["livecodebench_v6"] = run_lcb(
            args.base_url, args.model, args.lcb_max_tokens, args.reasoning_effort,
            limit=args.limit, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, base_seed=args.seed,
            checkpoint_fn=_save_ckpt("livecodebench_v6"),
        )
        out_p.write_text(json.dumps(report, indent=2) + "\n")

    if "bfcl" in selected:
        print(
            f"=== Running BFCL v3 ({args.label}, reasoning={args.bfcl_reasoning}, "
            f"temp={args.temperature}, top_p={args.top_p}, top_k={args.top_k}) ===",
            flush=True,
        )
        report["results"]["bfcl_v3"] = run_bfcl(
            args.base_url, args.model, args.bfcl_max_tokens, args.bfcl_reasoning,
            limit_per_cat=args.limit, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, base_seed=args.seed,
        )
        out_p.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n=== QUALITY SUITE COMPLETE ({args.label}) -> {out_p} ===", flush=True)
    for k, v in report["results"].items():
        metric = v.get("accuracy_pct", v.get("pass1_pct"))
        print(f"  {k:20s}: {v['passed']}/{v['total']} ({metric}%) | {v['avg_tps']} tok/s | {v['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
