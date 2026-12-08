#!/usr/bin/env python3
"""
Phase 1 RTX 5080 16GB Benchmark & Gate A (0-DIFF) Harness for qwen4_fast_iq.

Runs in a single reproducible invocation:
  1. Step latency + per-component breakdown (--profile-step --profile-breakdown)
  2. 5 canonical prompts (prose, code, math, edit, json) @ 256 tok in hybrid-both
     -> verifies 5/5 0-DIFF parity (nospec == hybrid) + records tok/s & avg_accept
  3. 4-turn multi-turn OpenCode-like session via --serve-stdin (~3.5K shared prefix + 4 turns)
     -> measures cold Turn-1 TTFT vs warm Turns 2-4 TTFT AND verifies 0-DIFF vs cold runs!
  4. Appends structured TSV row to benchmarks/phase1_rtx5080_log.tsv
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent


def load_local_config() -> Dict[str, Any]:
    cfg_path = REPO_ROOT / "local_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing {cfg_path}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def load_tokenizer(tok_dir: str):
    from tokenizers import Tokenizer
    tok_json = Path(tok_dir) / "tokenizer.json"
    if not tok_json.exists():
        raise FileNotFoundError(f"Missing {tok_json}")
    return Tokenizer.from_file(str(tok_json))


def format_qwen4_chat(messages: List[Dict[str, str]], enable_thinking: bool = False) -> str:
    parts = []
    if not any(m["role"] == "system" for m in messages):
        sys_txt = "You are a helpful coding assistant."
        if not enable_thinking:
            sys_txt += "\nReasoning effort is set to off."
        parts.append(f"<|im_start|>system\n{sys_txt}<|im_end|>\n")
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    if enable_thinking:
        parts.append("<|im_start|>assistant\n<think>\n")
    else:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


CANONICAL_PROMPTS: List[Tuple[str, str]] = [
    ("prose", "Write a clear, well-structured 400-word technical essay explaining how modern GPU memory hierarchies (HBM/GDDR, L2 cache, shared memory, and registers) impact LLM decoding latency."),
    ("code", "Implement a clean, production-quality Python LRU cache with O(1) get and put using a doubly linked list and hash map, including type hints and brief unit tests."),
    ("math", "Solve step by step: A train leaves station A at 8:00 AM traveling at 72 km/h. Another train leaves station B (540 km away) at 9:30 AM traveling toward station A at 108 km/h. At what exact time and how far from station A do they meet? Verify your answer."),
    ("edit", (
        "Refactor the following Python module by adding type annotations, replacing bare excepts with specific exceptions, "
        "and keeping every function name and behavior identical. Return the complete updated code:\n\n"
        "```python\n"
        "import json, os, time\n\n"
        "class ConfigStore:\n"
        "    def __init__(self, path):\n"
        "        self.path = path\n"
        "        self.data = {}\n"
        "        self.load()\n\n"
        "    def load(self):\n"
        "        try:\n"
        "            with open(self.path, 'r') as f:\n"
        "                self.data = json.load(f)\n"
        "        except:\n"
        "            self.data = {}\n\n"
        "    def save(self):\n"
        "        tmp = self.path + '.tmp'\n"
        "        with open(tmp, 'w') as f:\n"
        "            json.dump(self.data, f, indent=2)\n"
        "        os.replace(tmp, self.path)\n\n"
        "    def get(self, key, default=None):\n"
        "        return self.data.get(key, default)\n\n"
        "    def set(self, key, value):\n"
        "        self.data[key] = value\n"
        "        self.data['_updated_at'] = time.time()\n"
        "        self.save()\n"
        "```\n"
    )),
    ("json", "Generate a valid JSON array of 15 fictional open-source developer tools with fields: id (int), name (string), language (string), category (string), stars (int), license (string), active (bool). Output JSON only."),
]


def build_multiturn_prompts(tok) -> List[List[int]]:
    # ~3500-token realistic OpenCode-style shared system + source context + 4 incremental turns
    code_block = "\n".join(
        f"def process_record_{i:03d}(record: dict, threshold: float = {0.1 + (i % 9) * 0.1:.1f}) -> dict:\n"
        f"    \"\"\"Validate and normalize telemetry record #{i:03d} for downstream pipeline stage {i % 7}.\"\"\"\n"
        f"    score = float(record.get('score', 0.0)) * {1.0 + (i % 5) * 0.05:.2f}\n"
        f"    status = 'ok' if score >= threshold else 'drop'\n"
        f"    return {{'id': record.get('id', {i}), 'stage': {i % 7}, 'score': round(score, 4), 'status': status}}\n"
        for i in range(45)
    )
    sys_msg = (
        "You are an expert code assistant reviewing a Python data pipeline repository.\n"
        "Reasoning effort is set to off.\n\n"
        "Repository file `pipeline/stages.py`:\n```python\n" + code_block + "\n```"
    )
    turns_user = [
        "Summarize what `pipeline/stages.py` does in 2 concise sentences.",
        "Which function handles record 017 and what is its default threshold?",
        "Write a short helper `run_all(records)` that applies `process_record_000` and `process_record_001`.",
        "List the exact keys returned in the dict by each `process_record_*` function.",
    ]
    fake_asst = [
        "The module defines 45 telemetry record processors (`process_record_000` through `process_record_044`) that scale a record's score and classify it as `'ok'` or `'drop'` against a threshold. Each returns a normalized dictionary containing the id, stage, rounded score, and status.",
        "`process_record_017` handles record 017 with a default threshold of `0.9`.",
        "```python\ndef run_all(records):\n    return [process_record_001(process_record_000(r)) for r in records]\n```",
    ]
    prompts: List[List[int]] = []
    msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_msg}]
    for t_idx, u in enumerate(turns_user):
        msgs.append({"role": "user", "content": u})
        txt = format_qwen4_chat(msgs, enable_thinking=False)
        prompts.append(tok.encode(txt).ids)
        if t_idx < len(fake_asst):
            msgs.append({"role": "assistant", "content": fake_asst[t_idx]})
    return prompts


def base_engine_cmd(bin_path: Path, cfg: Dict[str, Any], preset: str, extra_args: List[str]) -> List[str]:
    p = cfg["presets"][preset]
    cmd = [
        str(bin_path),
        "--model", p["q4iq"],
        "--ple-gguf", p["ple_gguf"],
        "--dflash", cfg["dflash_q4iq"],
        "--expert-profile", str(REPO_ROOT / "profiles" / "expert_profile_q4ep.bin"),
        "--max-seq", "32768",
        "--kv", "int8",
        "--vram-reserve-mb", "512",
    ]
    cmd.extend(extra_args)
    return cmd


def run_profile(bin_path: Path, cfg: Dict[str, Any], preset: str, extra_args: List[str]) -> Tuple[Dict[str, float], str]:
    cmd = base_engine_cmd(bin_path, cfg, preset, extra_args + ["--profile-step", "--profile-breakdown", "--mode", "nospec", "--max-new", "4"])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = proc.stdout + "\n" + proc.stderr
    metrics: Dict[str, float] = {}
    patterns = {
        "t1_ms": r"\[PROFILE\]\s+T=1 dense \(graph\)\s*:\s*([0-9.]+)\s*ms",
        "t8_ms": r"\[PROFILE\]\s+T=8 verify \(graph\)\s*:\s*([0-9.]+)\s*ms",
        "t16_ms": r"\[PROFILE\]\s+T=16 verify \(graph\)\s*:\s*([0-9.]+)\s*ms",
        "df_ms": r"\[PROFILE\]\s+DFlash2 draft \(graph\)\s*:\s*([0-9.]+)\s*ms",
        "df_verify_ms": r"\[PROFILE\]\s+DF\+Verify mega \(graph\)\s*:\s*([0-9.]+)\s*ms",
        "commit5_ms": r"\[PROFILE\]\s+commit\(acc=5, graph\)\s*:\s*([0-9.]+)\s*ms",
        "mega_commit_df_v_ms": r"\[PROFILE\]\s+Commit\+DF\+V\(acc=5\)\s*:\s*([0-9.]+)\s*ms",
        "experts_vram_pct": r"Experts resident:\s*\d+/\d+\s*\(([0-9.]+)%\s*VRAM",
    }
    for k, pat in patterns.items():
        m = re.search(pat, out)
        if m:
            metrics[k] = float(m.group(1))
    # Parse LM head breakdown for B=1 and B=8
    b1_sec = re.search(r"\[BREAKDOWN B=1\](.*?)(?=\[BREAKDOWN B=8\]|\Z)", out, re.S)
    b8_sec = re.search(r"\[BREAKDOWN B=8\](.*?)(?==== PROMPT_IDX|\Z)", out, re.S)
    if b1_sec:
        for stage, key in [(r"PLE Lookup \(UVA\)", "b1_ple_ms"), (r"HC \(80x\)", "b1_hc_ms"), (r"MoE GU \(40x\)", "b1_moe_gu_ms"), (r"MoE Down \(40x\)", "b1_moe_dn_ms"), (r"LM Head \(1x\)", "b1_lm_ms")]:
            m = re.search(rf"{stage}\s*:\s*([0-9.]+)\s*ms", b1_sec.group(1))
            if m:
                metrics[key] = float(m.group(1))
    if b8_sec:
        for stage, key in [(r"PLE Lookup \(UVA\)", "b8_ple_ms"), (r"HC \(80x\)", "b8_hc_ms"), (r"MoE GU \(40x\)", "b8_moe_gu_ms"), (r"MoE Down \(40x\)", "b8_moe_dn_ms"), (r"LM Head \(1x\)", "b8_lm_ms")]:
            m = re.search(rf"{stage}\s*:\s*([0-9.]+)\s*ms", b8_sec.group(1))
            if m:
                metrics[key] = float(m.group(1))
    return metrics, out


def run_canonical_5(bin_path: Path, cfg: Dict[str, Any], preset: str, tok, max_new: int, extra_args: List[str]) -> Tuple[Dict[str, Any], str]:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        for _, prompt_text in CANONICAL_PROMPTS:
            txt = format_qwen4_chat([{"role": "user", "content": prompt_text}], enable_thinking=False)
            ids = tok.encode(txt).ids
            tf.write(",".join(str(x) for x in ids) + "\n")
        prompts_file = tf.name
    try:
        cmd = base_engine_cmd(
            bin_path, cfg, preset,
            extra_args + ["--mode", "hybrid-both", "--max-new", str(max_new), "--ids-file", prompts_file]
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        out = proc.stdout + "\n" + proc.stderr
    finally:
        try:
            os.unlink(prompts_file)
        except OSError:
            pass

    blocks = re.split(r"=== PROMPT_IDX \d+ \(\d+ tokens\) ===", out)[1:]
    per_prompt = []
    parity_pass = 0
    for idx, blk in enumerate(blocks):
        name = CANONICAL_PROMPTS[idx][0] if idx < len(CANONICAL_PROMPTS) else f"p{idx}"
        m_ns = re.search(r"\[NOSPEC\]\s+(\d+)\s+tokens\s+\|\s+([0-9.]+)\s+tok/s\s+\|\s+prefill=([0-9.]+)\s+tok/s", blk)
        m_hy = re.search(r"\[HYBRID\]\s+(\d+)\s+tokens\s+\|\s+([0-9.]+)\s+tok/s\s+\|\s+avg_accept=([0-9.]+)\s+\|\s+prefill=([0-9.]+)\s+tok/s", blk)
        m_pa = re.search(r"\[PARITY\]\s+(\d+/\d+)\s+exact match\s+\((0-DIFF PASS|DIFF)\)", blk)
        ok = bool(m_pa and m_pa.group(2) == "0-DIFF PASS")
        if ok:
            parity_pass += 1
        per_prompt.append({
            "name": name,
            "ns_tps": float(m_ns.group(2)) if m_ns else 0.0,
            "hy_tps": float(m_hy.group(2)) if m_hy else 0.0,
            "avg_acc": float(m_hy.group(3)) if m_hy else 1.0,
            "pf_tps": float(m_hy.group(4)) if m_hy else 0.0,
            "parity": m_pa.group(2) if m_pa else "MISSING",
        })
    res = {
        "per_prompt": per_prompt,
        "parity_str": f"{parity_pass}/{len(CANONICAL_PROMPTS)}",
        "parity_all_ok": parity_pass == len(CANONICAL_PROMPTS),
        "ns_mean": statistics.mean([x["ns_tps"] for x in per_prompt]) if per_prompt else 0.0,
        "hy_mean": statistics.mean([x["hy_tps"] for x in per_prompt]) if per_prompt else 0.0,
        "acc_mean": statistics.mean([x["avg_acc"] for x in per_prompt]) if per_prompt else 0.0,
    }
    return res, out


def run_multiturn_serve(bin_path: Path, cfg: Dict[str, Any], preset: str, tok, extra_args: List[str], check_cold_parity: bool = True) -> Dict[str, Any]:
    turn_prompts = build_multiturn_prompts(tok)
    cmd = base_engine_cmd(bin_path, cfg, preset, extra_args + ["--serve-stdin"])
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    assert proc.stdin is not None and proc.stdout is not None
    while True:
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"serve-stdin exited before READY:\n{err}")
        if line.strip() == "READY":
            break

    turn_results = []
    for t_idx, pids in enumerate(turn_prompts):
        ids_csv = ",".join(str(x) for x in pids)
        t_send = time.perf_counter()
        proc.stdin.write(f"GEN hybrid 64 248046,248044 {ids_csv}\n")
        proc.stdin.flush()
        first_tok_ms = None
        toks: List[int] = []
        pf_tps = 0.0
        dec_tps = 0.0
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("Engine EOF during multiturn serve")
            s = line.strip()
            if s.startswith("T "):
                if first_tok_ms is None:
                    first_tok_ms = (time.perf_counter() - t_send) * 1000.0
                toks.extend(int(x) for x in s[2:].split(",") if x)
            elif s.startswith("DONE "):
                parts = s.split()
                pf_tps = float(parts[2])
                dec_tps = float(parts[3])
                break
        turn_results.append({
            "turn": t_idx + 1,
            "prompt_len": len(pids),
            "ttft_ms": first_tok_ms or 0.0,
            "pf_tps": pf_tps,
            "dec_tps": dec_tps,
            "tokens": toks,
        })
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=10)

    # Optionally check Turn 4 token parity against cold standalone run (no prefix cache)
    mt_parity = "SKIP"
    if check_cold_parity:
        cold_args = [a for a in extra_args]
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
            tf.write(",".join(str(x) for x in turn_prompts[-1]) + "\n")
            pfile = tf.name
        try:
            cmd_cold = base_engine_cmd(
                bin_path, cfg, preset,
                cold_args + ["--mode", "nospec", "--max-new", "64", "--ids-file", pfile]
            )
            p_cold = subprocess.run(cmd_cold, capture_output=True, text=True, check=True)
            m = re.search(r"ALL_NOSPEC_IDS:([0-9,]+)", p_cold.stdout)
            cold_toks = [int(x) for x in m.group(1).split(",")] if m else []
            warm_toks = turn_results[-1]["tokens"]
            mt_parity = "0-DIFF PASS" if (cold_toks == warm_toks and len(cold_toks) > 0) else f"DIFF({len(warm_toks)} vs {len(cold_toks)})"
        finally:
            try:
                os.unlink(pfile)
            except OSError:
                pass

    return {
        "turns": turn_results,
        "t1_ttft_ms": turn_results[0]["ttft_ms"],
        "t234_ttft_ms": statistics.mean([t["ttft_ms"] for t in turn_results[1:]]),
        "mt_parity": mt_parity,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--preset", default="v2")
    ap.add_argument("--bin", default=str(REPO_ROOT / "qwen4_fast_iq.exe"))
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--extra-args", default="", help="Extra CLI flags passed to qwen4_fast_iq.exe")
    ap.add_argument("--notes", default="")
    ap.add_argument("--skip-multiturn", action="store_true")
    ap.add_argument("--log-tsv", default=str(REPO_ROOT / "benchmarks" / "phase1_rtx5080_log.tsv"))
    args = ap.parse_args()

    cfg = load_local_config()
    tok = load_tokenizer(cfg["tokenizer_dir"])
    bin_path = Path(args.bin)
    extra = args.extra_args.split() if args.extra_args.strip() else []

    print(f"\n=== Phase 1 Benchmark [{args.exp_id}] preset={args.preset} extra={extra} ===", flush=True)
    prof, prof_raw = run_profile(bin_path, cfg, args.preset, extra)
    print(f"[Profile] T1={prof.get('t1_ms', 0):.3f}ms  T8={prof.get('t8_ms', 0):.3f}ms  DF2={prof.get('df_ms', 0):.3f}ms  "
          f"DF+V={prof.get('df_verify_ms', 0):.3f}ms  Commit5={prof.get('commit5_ms', 0):.3f}ms  "
          f"ExpVRAM={prof.get('experts_vram_pct', 0):.1f}%", flush=True)
    for line in prof_raw.splitlines():
        if "[BREAKDOWN" in line or "    " in line and " ms (" in line:
            print(line, flush=True)

    c5, _ = run_canonical_5(bin_path, cfg, args.preset, tok, args.max_new, extra)
    print(f"[5-Prompt] Parity={c5['parity_str']}  NoSpec_mean={c5['ns_mean']:.1f} tok/s  "
          f"Hybrid_mean={c5['hy_mean']:.1f} tok/s  avg_acc={c5['acc_mean']:.3f}", flush=True)
    for p in c5["per_prompt"]:
        print(f"  - {p['name']:5s}: ns={p['ns_tps']:6.1f}  hyb={p['hy_tps']:6.1f} tok/s (acc={p['avg_acc']:.2f}x)  pf={p['pf_tps']:7.1f}  [{p['parity']}]", flush=True)

    mt = {"t1_ttft_ms": 0.0, "t234_ttft_ms": 0.0, "mt_parity": "SKIP"}
    if not args.skip_multiturn:
        mt = run_multiturn_serve(bin_path, cfg, args.preset, tok, extra, check_cold_parity=True)
        print(f"[MultiTurn] Turn1_TTFT={mt['t1_ttft_ms']:.1f}ms  Turns2-4_TTFT={mt['t234_ttft_ms']:.1f}ms  Parity={mt['mt_parity']}", flush=True)
        for tr in mt["turns"]:
            print(f"  - Turn {tr['turn']} ({tr['prompt_len']} tok): TTFT={tr['ttft_ms']:.1f}ms  dec={tr['dec_tps']:.1f} tok/s", flush=True)

    # Save raw profile log
    log_dir = REPO_ROOT / "benchmarks" / "phase1_rtx5080"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{args.exp_id}_profile.txt").write_text(prof_raw, encoding="utf-8")

    # Append TSV row
    tsv_path = Path(args.log_tsv)
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "exp_id\tpreset\tt1_ms\tt8_ms\tdf_ms\tdf_v_ms\tcommit5_ms\t"
        "b1_ple_ms\tb1_hc_ms\tb1_lm_ms\tb8_lm_ms\texp_vram_pct\t"
        "ns_mean_tps\thyb_mean_tps\tacc_mean\tparity_5p\t"
        "mt_t1_ms\tmt_t234_ms\tmt_parity\tnotes\n"
    )
    if not tsv_path.exists():
        tsv_path.write_text(header, encoding="utf-8")
    row = (
        f"{args.exp_id}\t{args.preset}\t"
        f"{prof.get('t1_ms', 0):.3f}\t{prof.get('t8_ms', 0):.3f}\t{prof.get('df_ms', 0):.3f}\t"
        f"{prof.get('df_verify_ms', 0):.3f}\t{prof.get('commit5_ms', 0):.3f}\t"
        f"{prof.get('b1_ple_ms', 0):.3f}\t{prof.get('b1_hc_ms', 0):.3f}\t"
        f"{prof.get('b1_lm_ms', 0):.3f}\t{prof.get('b8_lm_ms', 0):.3f}\t"
        f"{prof.get('experts_vram_pct', 0):.1f}\t"
        f"{c5['ns_mean']:.1f}\t{c5['hy_mean']:.1f}\t{c5['acc_mean']:.3f}\t{c5['parity_str']}\t"
        f"{mt['t1_ttft_ms']:.1f}\t{mt['t234_ttft_ms']:.1f}\t{mt['mt_parity']}\t{args.notes}\n"
    )
    with tsv_path.open("a", encoding="utf-8") as f:
        f.write(row)
    print(f"[Logged] {tsv_path}", flush=True)


if __name__ == "__main__":
    main()
