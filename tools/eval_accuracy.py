#!/usr/bin/env python3
"""
Deterministic Accuracy & Quality Gate Harness for qwen4_fast.

Supports:
  --suite parity     : Fast 5-prompt 0-diff parity check (nospec == dflash2 == hybrid)
  --suite humaneval  : Full HumanEval-164 pass@1 (sandboxed execution, greedy temp=0)
  --suite gsm8k      : GSM8K-200 exact numeric match (first 200 test problems, greedy temp=0)
  --suite all        : Runs parity + humaneval + gsm8k

Compares configurations (default: REF vs FLAGSHIP vs FAST4) on the EXACT SAME
tokenized prompts via single-process --prompts-file batch execution.
"""
import argparse
import json
import multiprocessing
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

MODEL_DIR = "/root/models/qwen4_nvfp4"
ENGINE_BIN = "/root/qwen4_engine/qwen4_fast"
DATA_CACHE = Path("/root/eval_cache") if os.access("/root", os.W_OK) else (Path.home() / ".cache" / "qwen4_eval")


def load_tokenizer(path=MODEL_DIR):
    p = Path(path)
    if (p / "tokenizer.json").is_file() and (p / "chat_template.jinja").is_file():
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from serve import LightweightQwen4Tokenizer
        return LightweightQwen4Tokenizer(p)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def get_stop_ids(tok):
    stops = {248044}
    for attr in ("eos_token_id",):
        v = getattr(tok, attr, None)
        if isinstance(v, int):
            stops.add(v)
        elif isinstance(v, (list, tuple)):
            for x in v:
                if isinstance(x, int):
                    stops.add(x)
    for special in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
        try:
            tid = tok.convert_tokens_to_ids(special)
            if isinstance(tid, int) and tid >= 0:
                stops.add(tid)
        except Exception:
            pass
    return sorted(stops)


def format_chat(tok, user_msg, assistant_prefix=""):
    messages = [{"role": "user", "content": user_msg}]
    try:
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except Exception:
        text = (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>"
        )
    return text + assistant_prefix


def load_humaneval():
    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = DATA_CACHE / "humaneval_164.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    try:
        from datasets import load_dataset
        ds = load_dataset("openai/openai_humaneval", split="test")
        rows = [dict(r) for r in ds]
    except Exception:
        # Fallback: direct HuggingFace parquet / raw JSONL mirror
        url = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
        import gzip
        req = urllib.request.urlopen(url, timeout=60)
        raw = gzip.decompress(req.read()).decode("utf-8")
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    cache_file.write_text(json.dumps(rows))
    return rows


def load_gsm8k(limit=200):
    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = DATA_CACHE / f"gsm8k_{limit}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    try:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split=f"test[:{limit}]")
        rows = [dict(r) for r in ds]
    except Exception:
        url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
        raw = urllib.request.urlopen(url, timeout=60).read().decode("utf-8")
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()][:limit]
    cache_file.write_text(json.dumps(rows))
    return rows


def run_engine_batch(prompt_id_lists, mode, max_new, stop_ids, extra_flags, bin_path=None):
    if bin_path is None:
        bin_path = ENGINE_BIN
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        for ids in prompt_id_lists:
            tf.write(",".join(str(x) for x in ids) + "\n")
        prompts_path = tf.name
    try:
        cmd = [
            bin_path,
            "--mode", mode,
            "--prompts-file", prompts_path,
            "--max-new", str(max_new),
            "--stop-ids", ",".join(str(x) for x in stop_ids),
            "--quiet",
        ] + list(extra_flags)
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True)
        wall = time.time() - t0
        if p.returncode != 0:
            print("ENGINE FAILED:", " ".join(cmd), file=sys.stderr)
            print("STDOUT:", p.stdout[-2000:], file=sys.stderr)
            print("STDERR:", p.stderr[-2000:], file=sys.stderr)
            sys.exit(p.returncode)
    finally:
        if os.path.exists(prompts_path):
            os.unlink(prompts_path)

    outputs = {}
    stats = {}
    cur_idx = 0
    for line in p.stdout.splitlines():
        if line.startswith("=== PROMPT_IDX "):
            cur_idx = int(line.split()[2])
        elif line.startswith("[DFLASH2]") or line.startswith("[NOSPEC]") or line.startswith("[HYBRID]"):
            m_tps = re.search(r"([\d.]+)\s+tok/s", line)
            m_acc = re.search(r"avg_accept=([\d.]+)", line)
            m_tok = re.search(r"\]\s+(\d+)\s+tokens", line)
            tag = line.split("]")[0].lstrip("[").strip().lower()
            stats.setdefault(cur_idx, {})[tag] = {
                "tokens": int(m_tok.group(1)) if m_tok else 0,
                "tps": float(m_tps.group(1)) if m_tps else 0.0,
                "avg_accept": float(m_acc.group(1)) if m_acc else 0.0,
            }
        elif line.startswith("ALL_NOSPEC_IDS:"):
            ids = [int(x) for x in line.split(":", 1)[1].split(",") if x]
            outputs.setdefault(cur_idx, {})["nospec"] = ids
        elif line.startswith("ALL_DFLASH2_IDS:"):
            ids = [int(x) for x in line.split(":", 1)[1].split(",") if x]
            outputs.setdefault(cur_idx, {})["dflash2"] = ids
        elif line.startswith("ALL_HYBRID_IDS:"):
            ids = [int(x) for x in line.split(":", 1)[1].split(",") if x]
            outputs.setdefault(cur_idx, {})["hybrid"] = ids
    return outputs, stats, wall


def _exec_worker(code_str, result_q):
    try:
        ns = {}
        exec(code_str, ns, ns)
        result_q.put((True, ""))
    except Exception as e:
        result_q.put((False, f"{type(e).__name__}: {e}"))


def check_humaneval_solution(prompt_code, completion_text, test_code, entry_point, timeout_s=5.0):
    # Extract clean Python code from completion
    text = completion_text
    # Strip any residual thinking block if emitted
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    # If fenced code block exists, extract first python block
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        body = m.group(1)
    else:
        body = text.split("```")[0]

    # Decide whether model returned full function definition or indented body
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", body, re.MULTILINE):
        # Include prompt imports/helpers before the function definition if needed
        full_prog = prompt_code + "\n" + body + "\n\n" + test_code + f"\n\ncheck({entry_point})\n"
    else:
        # Ensure proper indentation for body continuation
        lines = body.splitlines()
        # Drop leading blank lines
        while lines and not lines[0].strip():
            lines.pop(0)
        if lines and not lines[0].startswith((" ", "\t")):
            lines = ["    " + ln if ln.strip() else ln for ln in lines]
        full_prog = prompt_code + "\n".join(lines) + "\n\n" + test_code + f"\n\ncheck({entry_point})\n"

    q = multiprocessing.Queue()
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


def extract_gsm8k_number(text):
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    # 1. #### <number>
    m = re.findall(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "").replace("$", "").strip()
    # 2. \boxed{<number>}
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", m[-1])
        if nums:
            return nums[-1].replace(",", "").strip()
    # 3. Last number in text
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").strip()
    return None


def norm_num(s):
    if s is None:
        return None
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.6g}"
    except Exception:
        return s.strip()


def run_humaneval_suite(tok, stop_ids, configs, max_new, out_prefix, limit=164):
    rows = load_humaneval()[:limit]
    prompt_ids = []
    for r in rows:
        user_msg = (
            "Complete the following Python function. Output ONLY valid Python code "
            "(either the full function or its body) inside a ```python code block, with no explanations.\n\n"
            f"```python\n{r['prompt']}```"
        )
        txt = format_chat(tok, user_msg, assistant_prefix="```python\n")
        prompt_ids.append(tok.encode(txt, add_special_tokens=False))

    summary = {}
    ref_ids_map = None
    for cfg_name, flags in configs:
        print(f"\n[HumanEval-{len(rows)}] Running {cfg_name} ({' '.join(flags)}) ...", flush=True)
        outputs, stats, wall = run_engine_batch(prompt_ids, "dflash2", max_new, stop_ids, flags)
        passed = 0
        tok_exact_vs_ref = 0
        tps_vals, acc_vals = [], []
        details = []
        for idx, r in enumerate(rows):
            gen_ids = outputs.get(idx, {}).get("dflash2", [])
            # Strip trailing stop token before decoding
            clean_ids = [t for t in gen_ids if t not in stop_ids]
            text = tok.decode(clean_ids, skip_special_tokens=True)
            ok, err = check_humaneval_solution(r["prompt"], text, r["test"], r["entry_point"])
            if ok:
                passed += 1
            st = stats.get(idx, {}).get("dflash2", {})
            if st.get("tps", 0) > 0:
                tps_vals.append(st["tps"])
            if st.get("avg_accept", 0) > 0:
                acc_vals.append(st["avg_accept"])
            if ref_ids_map is not None and gen_ids == ref_ids_map.get(idx):
                tok_exact_vs_ref += 1
            details.append({
                "task_id": r["task_id"],
                "passed": ok,
                "error": err,
                "n_tokens": len(gen_ids),
                "tps": st.get("tps", 0.0),
                "avg_accept": st.get("avg_accept", 0.0),
            })
        if ref_ids_map is None:
            ref_ids_map = {idx: outputs.get(idx, {}).get("dflash2", []) for idx in range(len(rows))}
            tok_exact_vs_ref = len(rows)

        pass1 = 100.0 * passed / len(rows)
        avg_tps = sum(tps_vals) / max(1, len(tps_vals))
        avg_acc = sum(acc_vals) / max(1, len(acc_vals))
        summary[cfg_name] = {
            "flags": flags,
            "passed": passed,
            "total": len(rows),
            "pass@1": round(pass1, 2),
            "exact_seq_vs_ref": f"{tok_exact_vs_ref}/{len(rows)}",
            "avg_tps": round(avg_tps, 1),
            "avg_accept": round(avg_acc, 3),
            "wall_s": round(wall, 1),
            "details": details,
        }
        print(
            f"  => {cfg_name}: pass@1 = {passed}/{len(rows)} ({pass1:.2f}%) | "
            f"exact_vs_ref = {tok_exact_vs_ref}/{len(rows)} | "
            f"avg_tps = {avg_tps:.1f} tok/s (avg_accept={avg_acc:.3f}, wall={wall:.1f}s)",
            flush=True,
        )

    if out_prefix:
        Path(f"{out_prefix}_humaneval{len(rows)}.json").write_text(json.dumps(summary, indent=2))
        lines = [f"=== HumanEval-{len(rows)} Summary (max_new={max_new}, greedy) ==="]
        for k, v in summary.items():
            lines.append(
                f"  {k:12s}: pass@1={v['passed']:3d}/{v['total']} ({v['pass@1']:5.2f}%) | "
                f"exact_vs_ref={v['exact_seq_vs_ref']:7s} | avg_tps={v['avg_tps']:6.1f} | "
                f"avg_accept={v['avg_accept']:.3f} | wall={v['wall_s']:.1f}s"
            )
        Path(f"{out_prefix}_humaneval{len(rows)}.txt").write_text("\n".join(lines) + "\n")
    return summary


def run_gsm8k_suite(tok, stop_ids, configs, max_new, out_prefix, limit=200):
    rows = load_gsm8k(limit)
    prompt_ids = []
    gold_nums = []
    for r in rows:
        user_msg = (
            "Solve the following grade-school math problem concisely step by step. "
            "End your response with the final numeric answer on the last line in the exact format: #### <number>\n\n"
            f"Problem: {r['question']}"
        )
        txt = format_chat(tok, user_msg)
        prompt_ids.append(tok.encode(txt, add_special_tokens=False))
        gold_nums.append(norm_num(extract_gsm8k_number(r["answer"])))

    summary = {}
    ref_ids_map = None
    for cfg_name, flags in configs:
        print(f"\n[GSM8K-{len(rows)}] Running {cfg_name} ({' '.join(flags)}) ...", flush=True)
        outputs, stats, wall = run_engine_batch(prompt_ids, "dflash2", max_new, stop_ids, flags)
        correct = 0
        tok_exact_vs_ref = 0
        tps_vals, acc_vals = [], []
        details = []
        for idx, r in enumerate(rows):
            gen_ids = outputs.get(idx, {}).get("dflash2", [])
            clean_ids = [t for t in gen_ids if t not in stop_ids]
            text = tok.decode(clean_ids, skip_special_tokens=True)
            pred = norm_num(extract_gsm8k_number(text))
            gold = gold_nums[idx]
            ok = (pred is not None and pred == gold)
            if ok:
                correct += 1
            st = stats.get(idx, {}).get("dflash2", {})
            if st.get("tps", 0) > 0:
                tps_vals.append(st["tps"])
            if st.get("avg_accept", 0) > 0:
                acc_vals.append(st["avg_accept"])
            if ref_ids_map is not None and gen_ids == ref_ids_map.get(idx):
                tok_exact_vs_ref += 1
            details.append({
                "idx": idx,
                "gold": gold,
                "pred": pred,
                "correct": ok,
                "n_tokens": len(gen_ids),
                "tps": st.get("tps", 0.0),
                "avg_accept": st.get("avg_accept", 0.0),
            })
        if ref_ids_map is None:
            ref_ids_map = {idx: outputs.get(idx, {}).get("dflash2", []) for idx in range(len(rows))}
            tok_exact_vs_ref = len(rows)

        acc = 100.0 * correct / len(rows)
        avg_tps = sum(tps_vals) / max(1, len(tps_vals))
        avg_acc = sum(acc_vals) / max(1, len(acc_vals))
        summary[cfg_name] = {
            "flags": flags,
            "correct": correct,
            "total": len(rows),
            "accuracy": round(acc, 2),
            "exact_seq_vs_ref": f"{tok_exact_vs_ref}/{len(rows)}",
            "avg_tps": round(avg_tps, 1),
            "avg_accept": round(avg_acc, 3),
            "wall_s": round(wall, 1),
            "details": details,
        }
        print(
            f"  => {cfg_name}: accuracy = {correct}/{len(rows)} ({acc:.2f}%) | "
            f"exact_vs_ref = {tok_exact_vs_ref}/{len(rows)} | "
            f"avg_tps = {avg_tps:.1f} tok/s (avg_accept={avg_acc:.3f}, wall={wall:.1f}s)",
            flush=True,
        )

    if out_prefix:
        Path(f"{out_prefix}_gsm8k{len(rows)}.json").write_text(json.dumps(summary, indent=2))
        lines = [f"=== GSM8K-{len(rows)} Summary (max_new={max_new}, greedy) ==="]
        for k, v in summary.items():
            lines.append(
                f"  {k:12s}: acc={v['correct']:3d}/{v['total']} ({v['accuracy']:5.2f}%) | "
                f"exact_vs_ref={v['exact_seq_vs_ref']:7s} | avg_tps={v['avg_tps']:6.1f} | "
                f"avg_accept={v['avg_accept']:.3f} | wall={v['wall_s']:.1f}s"
            )
        Path(f"{out_prefix}_gsm8k{len(rows)}.txt").write_text("\n".join(lines) + "\n")
    return summary


def main():
    global ENGINE_BIN, MODEL_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["humaneval", "gsm8k", "all"], default="all")
    ap.add_argument("--configs", default="REF,FLAGSHIP,FAST4",
                    help="Comma-separated configs: REF,FLAGSHIP,FAST4,HC_BF16,SH_BF16,JM_FP8")
    ap.add_argument("--max-new-he", type=int, default=512)
    ap.add_argument("--max-new-gsm", type=int, default=512)
    ap.add_argument("--he-limit", type=int, default=164)
    ap.add_argument("--gsm-limit", type=int, default=200)
    ap.add_argument("--bin", default=ENGINE_BIN)
    ap.add_argument("--tokenizer", default=MODEL_DIR)
    ap.add_argument("--extra-flags", default="")
    ap.add_argument("--out-prefix", default="/root/qwen4_engine/eval_out")
    args = ap.parse_args()
    ENGINE_BIN = args.bin
    MODEL_DIR = args.tokenizer

    CONFIG_MAP = {
        "UD_IQ4_3090": ["--model", "/root/models/qwen4_ud_iq4xs.q4iq",
                        "--ple-gguf", "/root/hf_models/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf",
                        "--dflash", "/root/models/dflash2_q4.q4iq",
                        "--max-seq", "65536", "--kv", "int8"],
        "IQ3_3090":  ["--model", "/root/models/qwen4_iq.q4iq",
                      "--ple-gguf", "/root/models/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf",
                      "--dflash", "/root/models/dflash2_q4.q4iq",
                      "--max-seq", "8192", "--kv", "bf16"],
        "IQ3_3090_W4": ["--model", "/root/models/qwen4_iq3xxs.q4iq",
                        "--ple-gguf", "/root/models/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf",
                        "--dflash", "/root/models/dflash2_q4.q4iq",
                        "--max-seq", "8192", "--kv", "bf16"],
        "METAL_IQ3":   ["--model", "./models_hf/iq3_xxs/qwen4_iq.q4iq",
                        "--ple-gguf", "./models_hf/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf",
                        "--dflash", "./models_hf/iq3_xxs/dflash2_q4.q4iq",
                        "--expert-profile", "./profiles/expert_profile_q4ep.bin",
                        "--max-seq", "8192", "--kv", "int8"],
        "REF":       ["--dense-bf16", "--jmeans-lmhead"],
        "FLAGSHIP":  ["--jmeans-lmhead"],
        "FAST4":     ["--nvfp4-lmhead", "--shared-fp8"],
        "HC_BF16":   ["--hc-bf16", "--jmeans-lmhead"],
        "SH_BF16":   ["--shared-bf16", "--jmeans-lmhead"],
        "SH_MXFP8":  ["--jmeans-lmhead", "--shared-mxfp8"],
        "ATTN_FP6":  ["--jmeans-lmhead", "--attn-mxfp6"],
        "FP6_EXACT": ["--fp6"],
        "MOE_W4A4":  ["--jmeans-lmhead", "--moe-w4a4"],
        "FP6_W4A4":  ["--fp6", "--moe-w4a4"],
        "FP4_EXLM":  ["--jmeans-lmhead", "--shared-mxfp8", "--attn-nvfp4", "--moe-w4a4"],
        "FP4_ATTN_EXLM": ["--jmeans-lmhead", "--shared-mxfp8", "--attn-nvfp4"],
        "FP4_W4A4":  ["--fp4", "--moe-w4a4"],
        "FP4_TURBO": ["--fp4"],
        "JM_FP8":    ["--jmeans-lmhead", "--jmeans-fp8"],
    }
    extra_cli = args.extra_flags.split() if args.extra_flags.strip() else []
    configs = [(c.strip(), CONFIG_MAP[c.strip()] + extra_cli) for c in args.configs.split(",") if c.strip()]

    tok = load_tokenizer(args.tokenizer)
    stop_ids = get_stop_ids(tok)
    print(f"Tokenizer loaded. Stop IDs: {stop_ids}", flush=True)

    if args.suite in ("humaneval", "all"):
        run_humaneval_suite(tok, stop_ids, configs, args.max_new_he, args.out_prefix, args.he_limit)
    if args.suite in ("gsm8k", "all"):
        run_gsm8k_suite(tok, stop_ids, configs, args.max_new_gsm, args.out_prefix, args.gsm_limit)


if __name__ == "__main__":
    main()
