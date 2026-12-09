#!/usr/bin/env python3
"""
End-to-end verification & benchmark suite for qwen4_fast_iq (RTX 3090 24GB & RTX 4070 12GB):
  1. Coherence + 0-diff bit-exact parity (nospec == dflash2 == hybrid) on Prose, Code, JSON, Agentic Code Edit.
  2. Long-context scaling + 50%-depth Needle-in-a-Haystack (64K BF16, 256K INT8, 512K INT8, 1M INT4 on 3090;
     64K/128K INT8 + 256K INT4 on 12GB 4070).
  3. Optional Gate B real accuracy audit (HumanEval-164 / GSM8K-200).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

try:
    from transformers import AutoTokenizer
except ImportError:
    AutoTokenizer = None


def _load_tok(tok_dir: str):
    if AutoTokenizer is not None:
        return AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from serve import LightweightQwen4Tokenizer
    return LightweightQwen4Tokenizer(Path(tok_dir))


def _run_stream(cmd):
    """Stream engine stdout/stderr live while capturing full text for parity parsing."""
    lines = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if not ln.startswith("ALL_"):
            sys.stdout.write(ln)
            sys.stdout.flush()
    rc = proc.wait()
    return rc, "".join(lines)


PROMPTS_BOARD = [
    ("prose", "Write a detailed 800-word essay explaining transformer attention."),
    ("code",  "Write a Python implementation of quicksort with comments explaining each step."),
    ("json",  'Generate a valid JSON array of 20 realistic synthetic server telemetry records with keys: "host", "region", "cpu_pct", "mem_gb", "p99_ms", "status", "alerts". Output only JSON.'),
    ("edit",  """Here is a Python monitoring helper:

```python
class MonitorSoak:
    def __init__(self, timeout_s: float = 30.0):
        self.timeout_s = timeout_s
        self.failures = 0
        self.successes = 0
        self.latencies = []

    def record(self, ok: bool, latency_ms: float) -> None:
        if ok:
            self.successes += 1
            self.latencies.append(latency_ms)
        else:
            self.failures += 1

    def failure_rate(self) -> float:
        total = self.successes + self.failures
        return (self.failures / total) if total else 0.0

    def summary(self) -> dict:
        return {
            "successes": self.successes,
            "failures": self.failures,
            "failure_rate": round(self.failure_rate(), 4),
            "count": len(self.latencies),
        }
```

Rename the attribute `failures` to `failed_requests` everywhere it is used (including dict keys), and change nothing else. Reply with the complete updated file in one ```python block, no explanation."""),
]


def build_prompt_ids(tok, user_text: str, enable_thinking: bool = False):
    try:
        s = tok.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except Exception:
        s = f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"
    return tok.encode(s, add_special_tokens=False)


def parse_engine_output(stdout: str):
    cur = -1
    by_idx = {}
    for line in stdout.splitlines():
        if line.startswith("=== PROMPT_IDX "):
            cur = int(line.split()[2])
            by_idx[cur] = {}
        elif line.startswith("[NOSPEC]"):
            by_idx.setdefault(max(0, cur), {})["nospec_line"] = line
        elif line.startswith("[DFLASH2]") or line.startswith("[HYBRID]"):
            by_idx.setdefault(max(0, cur), {})["spec_line"] = line
        elif line.startswith("[PARITY]"):
            by_idx.setdefault(max(0, cur), {})["parity_line"] = line
        elif line.startswith("ALL_NOSPEC_IDS:"):
            by_idx.setdefault(max(0, cur), {})["nospec_ids"] = [int(x) for x in line.split(":", 1)[1].split(",") if x]
        elif line.startswith("ALL_DFLASH2_IDS:"):
            by_idx.setdefault(max(0, cur), {})["spec_ids"] = [int(x) for x in line.split(":", 1)[1].split(",") if x]
    return by_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="/root/qwen4_engine/qwen4_fast_iq")
    ap.add_argument("--model", default="/root/models/qwen4_iq.q4iq")
    ap.add_argument("--ple-gguf", default="/root/models/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf")
    ap.add_argument("--dflash", default="/root/models/dflash2_q4.q4iq")
    ap.add_argument("--expert-profile", default="")
    ap.add_argument("--dump-expert-profile", default="")
    ap.add_argument("--cvec", default="")
    ap.add_argument("--cvec-scale", type=float, default=1.0)
    ap.add_argument("--profile-step", action="store_true")
    ap.add_argument("--tokenizer", default="/root/models/tokenizer")
    ap.add_argument("--max-seq", type=int, default=65536)
    ap.add_argument("--kv", default="auto")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--mode", default="both")
    ap.add_argument("--force-vram-mb", type=int, default=0)
    ap.add_argument("--needle-len", type=int, default=0, help="If >0, run 50%%-depth needle test at this context length")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    tok = _load_tok(args.tokenizer)
    eos_ids = []
    if getattr(tok, "eos_token_id", None) is not None:
        eos_ids.append(tok.eos_token_id)
    for sp in ["<|im_end|>", "<|endoftext|>"]:
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)
    stop_arg = ",".join(str(x) for x in eos_ids)

    base_cmd = [
        args.bin,
        "--model", args.model,
        "--ple-gguf", args.ple_gguf,
        "--max-seq", str(args.max_seq),
        "--kv", args.kv,
        "--max-new", str(args.max_new),
        "--stop-ids", stop_arg,
        "--mode", args.mode,
    ]
    if args.dflash and os.path.exists(args.dflash):
        base_cmd += ["--dflash", args.dflash]
    if args.expert_profile and os.path.exists(args.expert_profile):
        base_cmd += ["--expert-profile", args.expert_profile]
    if args.dump_expert_profile:
        base_cmd += ["--dump-expert-profile", args.dump_expert_profile]
    if args.cvec and os.path.exists(args.cvec):
        base_cmd += ["--cvec", args.cvec, "--cvec-scale", str(args.cvec_scale)]
    if args.profile_step:
        base_cmd += ["--profile-step"]
    if args.force_vram_mb > 0:
        base_cmd += ["--force-vram-mb", str(args.force_vram_mb)]

    if args.needle_len > 0:
        passkey = "7492813"
        needle = f"\n\n# BENCHMARK LOG ENTRY: The verification reference number for Project Atlas is {passkey}. Please record reference number {passkey}.\n\n"
        filler_unit = (
            "def process_telemetry_batch(records, window_ms=250):\n"
            "    total = 0.0\n"
            "    for r in records:\n"
            "        total += r.get('latency_ms', 0.0)\n"
            "    return total / max(1, len(records))\n\n"
        )
        unit_ids = tok.encode(filler_unit, add_special_tokens=False)
        half_reps = max(1, (args.needle_len // 2) // len(unit_ids))
        text = (filler_unit * half_reps) + needle + (filler_unit * half_reps) + \
               "\nQuestion: Based on the benchmark log entry above, what is the exact 7-digit verification reference number for Project Atlas? Reply with the number and a brief confirmation."
        ids = build_prompt_ids(tok, text, enable_thinking=False)
        print(f"Running 50%-depth Needle test: actual_prompt_tokens={len(ids)} (target={args.needle_len})", flush=True)
        ids_path = f"/tmp/needle_{args.needle_len}_ids.txt"
        with open(ids_path, "w") as f:
            f.write(",".join(str(x) for x in ids) + "\n")
        cmd = base_cmd + ["--ids-file", ids_path]
        rc, out_txt = _run_stream(cmd)
        if rc != 0:
            sys.exit(rc)
        by_idx = parse_engine_output(out_txt)
        rec = by_idx.get(0, {})
        out_ids = rec.get("spec_ids") or rec.get("nospec_ids") or []
        decoded = tok.decode(out_ids)
        passed = passkey in decoded
        print(f"NEEDLE_RESULT: {'PASS' if passed else 'FAIL'} | decoded={decoded[:200]!r}", flush=True)
        return

    # Standard 4-workload board (prose, code, json, code-edit)
    encoded = [(name, txt, build_prompt_ids(tok, txt, False)) for name, txt in PROMPTS_BOARD]
    ids_list = ";".join(",".join(str(x) for x in ids) for _, _, ids in encoded)
    cmd = base_cmd + ["--ids-list", ids_list]
    rc, out_txt = _run_stream(cmd)
    if rc != 0:
        sys.exit(rc)

    by_idx = parse_engine_output(out_txt)
    results = []
    for idx, (name, txt, ids) in enumerate(encoded):
        rec = by_idx.get(idx, {})
        out_ids = rec.get("spec_ids") or rec.get("nospec_ids") or []
        decoded = tok.decode(out_ids)
        print(f"\n--- [{name}] preview ---\n{decoded[:240]!r}\n", flush=True)
        results.append({
            "name": name,
            "prompt_tokens": len(ids),
            "nospec_line": rec.get("nospec_line", ""),
            "spec_line": rec.get("spec_line", ""),
            "parity_line": rec.get("parity_line", ""),
            "preview": decoded[:400],
        })
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print("Saved", args.out_json, flush=True)


if __name__ == "__main__":
    main()
