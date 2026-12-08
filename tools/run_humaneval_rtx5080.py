#!/usr/bin/env python3
"""Gate B HumanEval-164 runner for local RTX 5080 v2/t16 configs."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(r"e:\research\NEXT_LLM\qwen4_fast")
sys.path.insert(0, str(REPO_ROOT / "tools"))
import eval_accuracy as ea


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--preset", default="v2")
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--out-prefix", default=str(Path(__file__).parent / "phase2_logs" / "he"))
    args = ap.parse_args()

    cfg = json.loads((REPO_ROOT / "local_config.json").read_text(encoding="utf-8"))
    p = cfg["presets"][args.preset]
    ea.ENGINE_BIN = str(REPO_ROOT / "qwen4_fast_iq.exe")
    ea.MODEL_DIR = cfg["tokenizer_dir"]

    flags = [
        "--model", p["q4iq"],
        "--ple-gguf", p["ple_gguf"],
        "--dflash", cfg["dflash_q4iq"],
        "--expert-profile", str(REPO_ROOT / "profiles" / "expert_profile_q4ep.bin"),
        "--max-seq", "32768",
        "--kv", "int8",
        "--vram-reserve-mb", "512",
    ] + (args.extra_args.split() if args.extra_args.strip() else [])

    tok = ea.load_tokenizer(cfg["tokenizer_dir"])
    stop_ids = ea.get_stop_ids(tok)
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    ea.run_humaneval_suite(tok, stop_ids, [(args.name, flags)], 512, args.out_prefix, 164)


if __name__ == "__main__":
    main()
