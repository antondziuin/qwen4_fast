#!/usr/bin/env python3
"""
Cross-platform Hugging Face auto-downloader, disk-space guard, .q4iq packer, and OpenAI server launcher
for Qwen4-35B-A3B-GDN-SAPO v1.1.1 models on qwen4_fast_iq (Windows & Linux).

Usage:
  python tools/launch_hf.py --preset v2
  python tools/launch_hf.py --preset t16 --models-dir /path/to/fast_nvme/qwen4_fast
  python tools/launch_hf.py --preset v2 --dry-run
  python tools/launch_hf.py --preset v2 --check-space-only --delete-raw-shard1

Features:
  - Mandatory pre-download and pre-pack disk space verification (per target filesystem / drive)
    with explicit safety headroom before downloading a single byte.
  - Deduplicates shared assets (11.52 GB PLE-Q4 table, DFlash2 drafter, Qwen4 tokenizer) across
    v2 and t16 presets so installing both models never downloads PLE twice.
  - Optional gitignored `local_config.json` in repo root lets local installations point directly
    to pre-existing .q4iq / PLE / tokenizer paths with zero re-download.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

MIB = 1024 ** 2
GIB = 1024 ** 3
SAFETY_HEADROOM_BYTES = 2 * GIB
PRE_PACK_HEADROOM_BYTES = 1 * GIB
DEFAULT_KV_SSD_MB = 32768

SHARED_PLE_FILENAME = "Qwen4-35B-A3B-PLE-IQ4_NL.gguf"
SHARED_PLE_BYTES = 11_520_258_240

DFLASH_REPO_ID = "RadixArk/Qwen4-35B-A3B-Dflash2"
DFLASH_FILES = [
    ("model.safetensors", 790_326_352),
    ("config.json", 2_072),
]
DFLASH_PACKED_FILENAME = "dflash2_q4.q4iq"
DFLASH_PACKED_BYTES = 421_546_496

TOKENIZER_REPO_ID = "chenwainuo/Qwen4-35B-A3B-qwen4_fast"
TOKENIZER_FILES = [
    ("tokenizer-compat/chat_template.jinja", 11_897),
    ("tokenizer-compat/merges.txt", 3_600_846),
    ("tokenizer-compat/tokenizer.json", 13_305_274),
    ("tokenizer-compat/tokenizer_config.json", 8_645),
    ("tokenizer-compat/vocab.json", 6_970_804),
]
TOKENIZER_REQUIRED = ("tokenizer.json", "chat_template.jinja")


@dataclasses.dataclass(frozen=True)
class ModelPreset:
    key: str
    model_id: str
    display_name: str
    repo_id: str
    shard1_filename: str
    ple_filename: str
    packed_filename: str
    raw_shard1_bytes: int
    packed_q4iq_bytes: int


PRESETS: Dict[str, ModelPreset] = {
    "v2": ModelPreset(
        key="v2",
        model_id="qwen4-fast-v2",
        display_name="Qwen4-35B-A3B-GDN-SAPO v1.1.1 (v2-UD-Graft 13.88 GiB)",
        repo_id="AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF",
        shard1_filename="Qwen4-35B-A3B-GDN-SAPO-v2-UD-Graft-13.88GiB-00001-of-00002.gguf",
        ple_filename="Qwen4-35B-A3B-GDN-SAPO-v2-UD-Graft-13.88GiB-00002-of-00002.gguf",
        packed_filename="qwen4_v2_ud_graft.q4iq",
        raw_shard1_bytes=14_903_993_216,
        packed_q4iq_bytes=15_326_518_592,
    ),
    "t16": ModelPreset(
        key="t16",
        model_id="qwen4-fast-t16",
        display_name="Qwen4-35B-A3B-GDN-SAPO v1.1.1 Abliterated t16 (HQ-GDN 14.12 GiB)",
        repo_id="AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF",
        shard1_filename="Qwen4-35B-A3B-GDN-SAPO-Abliterated-UD-IQ2_M-00001-of-00002.gguf",
        ple_filename="Qwen4-35B-A3B-GDN-SAPO-Abliterated-UD-IQ2_M-00002-of-00002.gguf",
        packed_filename="qwen4_t16_abliterated.q4iq",
        raw_shard1_bytes=15_163_270_144,
        packed_q4iq_bytes=15_585_795_392,
    ),
}


@dataclasses.dataclass
class ResolvedPaths:
    models_dir: Path
    cache_dir: Path
    q4iq_path: Path
    raw_shard1_path: Path
    ple_path: Path
    dflash_q4iq_path: Path
    dflash_raw_dir: Path
    tokenizer_dir: Path


@dataclasses.dataclass
class DiskItem:
    label: str
    target_path: Path
    bytes_needed: int
    already_present: bool
    temporary: bool = False


@dataclasses.dataclass
class DriveCheck:
    drive_key: str
    probe_path: Path
    needed_bytes: int
    headroom_bytes: int
    free_bytes: int
    items: List[DiskItem]

    @property
    def total_required_bytes(self) -> int:
        return self.needed_bytes + self.headroom_bytes

    @property
    def ok(self) -> bool:
        return self.free_bytes >= self.total_required_bytes

    @property
    def shortfall_bytes(self) -> int:
        return max(0, self.total_required_bytes - self.free_bytes)


def fmt_gib(nbytes: int) -> str:
    return f"{nbytes / GIB:.2f} GiB"


def existing_ancestor(path: Path) -> Path:
    p = path.resolve()
    while not p.exists():
        parent = p.parent
        if parent == p:
            break
        p = parent
    return p


def drive_key_for_path(path: Path) -> Tuple[str, Path]:
    anc = existing_ancestor(path)
    if os.name == "nt":
        drive = os.path.splitdrive(str(anc))[0].upper()
        key = drive + "\\" if drive else str(anc)
        return key, anc
    try:
        st = os.stat(anc)
        return f"dev:{st.st_dev} ({anc})", anc
    except OSError:
        return str(anc), anc


def load_local_config(repo_root: Path, explicit_path: Optional[str], disable: bool) -> Dict[str, Any]:
    if disable:
        return {}
    cfg_path = Path(explicit_path) if explicit_path else (repo_root / "local_config.json")
    if not cfg_path.is_file():
        if explicit_path:
            raise FileNotFoundError(f"Specified --local-config not found: {cfg_path}")
        return {}
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def resolve_paths(
    preset: ModelPreset,
    repo_root: Path,
    models_dir_arg: Optional[str],
    cache_dir_arg: Optional[str],
    local_cfg: Dict[str, Any],
) -> ResolvedPaths:
    preset_cfg = (local_cfg.get("presets") or {}).get(preset.key) or {}
    default_models_dir = local_cfg.get("models_dir") or str(repo_root / "models" / "qwen4_v111")
    models_dir = Path(models_dir_arg or default_models_dir).expanduser().resolve()
    raw_cache = cache_dir_arg or local_cfg.get("cache_dir")
    cache_dir = Path(raw_cache).expanduser().resolve() if raw_cache else (models_dir / "raw")

    shared_dir = models_dir / "shared"
    q4iq_path = Path(preset_cfg["q4iq"]).expanduser().resolve() if preset_cfg.get("q4iq") else (models_dir / preset.packed_filename)
    raw_shard1_path = (
        Path(preset_cfg["raw_shard1"]).expanduser().resolve()
        if preset_cfg.get("raw_shard1")
        else (cache_dir / preset.key / preset.shard1_filename)
    )
    ple_override = preset_cfg.get("ple_gguf") or local_cfg.get("ple_gguf")
    ple_path = Path(ple_override).expanduser().resolve() if ple_override else (shared_dir / SHARED_PLE_FILENAME)

    df_override = local_cfg.get("dflash_q4iq")
    dflash_q4iq_path = Path(df_override).expanduser().resolve() if df_override else (shared_dir / DFLASH_PACKED_FILENAME)
    dflash_raw_dir = cache_dir / "dflash2_raw"

    tok_override = local_cfg.get("tokenizer_dir")
    tokenizer_dir = Path(tok_override).expanduser().resolve() if tok_override else (shared_dir / "tokenizer-compat")

    return ResolvedPaths(
        models_dir=models_dir,
        cache_dir=cache_dir,
        q4iq_path=q4iq_path,
        raw_shard1_path=raw_shard1_path,
        ple_path=ple_path,
        dflash_q4iq_path=dflash_q4iq_path,
        dflash_raw_dir=dflash_raw_dir,
        tokenizer_dir=tokenizer_dir,
    )


def _file_complete(path: Path, min_bytes: int = 1) -> bool:
    try:
        return path.is_file() and path.stat().st_size >= min_bytes
    except OSError:
        return False


def query_hf_sizes(preset: ModelPreset) -> Dict[str, int]:
    """Query live Hugging Face repo metadata to verify exact remote file sizes (optional)."""
    from huggingface_hub import HfApi

    api = HfApi()
    sizes: Dict[str, int] = {}

    m_info = api.model_info(preset.repo_id, files_metadata=True)
    m_map = {s.rfilename: int(s.size or 0) for s in m_info.siblings}
    if preset.shard1_filename not in m_map:
        raise RuntimeError(f"HF repo {preset.repo_id} missing expected file: {preset.shard1_filename}")
    if preset.ple_filename not in m_map:
        raise RuntimeError(f"HF repo {preset.repo_id} missing expected file: {preset.ple_filename}")
    sizes["shard1"] = m_map[preset.shard1_filename]
    sizes["ple"] = m_map[preset.ple_filename]

    df_info = api.model_info(DFLASH_REPO_ID, files_metadata=True)
    df_map = {s.rfilename: int(s.size or 0) for s in df_info.siblings}
    for fname, _ in DFLASH_FILES:
        if fname not in df_map:
            raise RuntimeError(f"HF repo {DFLASH_REPO_ID} missing expected file: {fname}")
    sizes["dflash_raw"] = sum(df_map[fname] for fname, _ in DFLASH_FILES)

    tk_info = api.model_info(TOKENIZER_REPO_ID, files_metadata=True)
    tk_map = {s.rfilename: int(s.size or 0) for s in tk_info.siblings}
    for fname, _ in TOKENIZER_FILES:
        if fname not in tk_map:
            raise RuntimeError(f"HF repo {TOKENIZER_REPO_ID} missing expected file: {fname}")
    sizes["tokenizer"] = sum(tk_map[fname] for fname, _ in TOKENIZER_FILES)
    return sizes


def compute_disk_plan(
    preset: ModelPreset,
    paths: ResolvedPaths,
    remote_sizes: Optional[Dict[str, int]] = None,
    delete_raw_shard1: bool = False,
    dynamic_ctx: bool = False,
    kv_ssd_dir: str = "",
    kv_ssd_mb: int = 0,
) -> List[DiskItem]:
    """Compute exact remaining bytes needed on disk, skipping any artifacts already present locally."""
    rs = remote_sizes or {}
    shard1_sz = rs.get("shard1", preset.raw_shard1_bytes)
    ple_sz = rs.get("ple", SHARED_PLE_BYTES)
    dflash_raw_sz = rs.get("dflash_raw", sum(sz for _, sz in DFLASH_FILES))
    tok_sz = rs.get("tokenizer", sum(sz for _, sz in TOKENIZER_FILES))

    items: List[DiskItem] = []

    q4iq_ready = _file_complete(paths.q4iq_path, int(preset.packed_q4iq_bytes * 0.90))
    if q4iq_ready:
        items.append(DiskItem(f"Packed {preset.key} .q4iq", paths.q4iq_path, 0, already_present=True))
    else:
        raw_ready = _file_complete(paths.raw_shard1_path, int(shard1_sz * 0.98))
        items.append(
            DiskItem(
                f"Download {preset.key} Shard-1 GGUF",
                paths.raw_shard1_path,
                0 if raw_ready else shard1_sz,
                already_present=raw_ready,
                temporary=delete_raw_shard1,
            )
        )
        items.append(
            DiskItem(
                f"Pack {preset.key} .q4iq",
                paths.q4iq_path,
                preset.packed_q4iq_bytes,
                already_present=False,
            )
        )

    ple_ready = _file_complete(paths.ple_path, int(ple_sz * 0.98))
    items.append(
        DiskItem(
            "Shared PLE-Q4 Shard-2 (deduplicated)",
            paths.ple_path,
            0 if ple_ready else ple_sz,
            already_present=ple_ready,
        )
    )

    df_ready = _file_complete(paths.dflash_q4iq_path, int(DFLASH_PACKED_BYTES * 0.90))
    if df_ready:
        items.append(DiskItem("Shared DFlash2 packed .q4iq", paths.dflash_q4iq_path, 0, already_present=True))
    else:
        df_raw_ready = all(_file_complete(paths.dflash_raw_dir / fn, 16) for fn, _ in DFLASH_FILES)
        items.append(
            DiskItem(
                "Download DFlash2 raw safetensors",
                paths.dflash_raw_dir / "model.safetensors",
                0 if df_raw_ready else dflash_raw_sz,
                already_present=df_raw_ready,
                temporary=delete_raw_shard1,
            )
        )
        items.append(
            DiskItem(
                "Pack DFlash2 Q4_0 .q4iq",
                paths.dflash_q4iq_path,
                DFLASH_PACKED_BYTES,
                already_present=False,
            )
        )

    tok_ready = all(_file_complete(paths.tokenizer_dir / fn, 16) for fn in TOKENIZER_REQUIRED)
    items.append(
        DiskItem(
            "Shared Qwen4 tokenizer-compat",
            paths.tokenizer_dir / "tokenizer.json",
            0 if tok_ready else tok_sz,
            already_present=tok_ready,
        )
    )
    if dynamic_ctx and kv_ssd_dir:
        eff_ssd_mb = kv_ssd_mb if kv_ssd_mb > 0 else DEFAULT_KV_SSD_MB
        ssd_path = Path(kv_ssd_dir).expanduser().resolve()
        items.append(
            DiskItem(
                f"ElasticKV Tier 2 SSD swap ({eff_ssd_mb} MiB)",
                ssd_path,
                eff_ssd_mb * MIB,
                already_present=False,
                temporary=True,
            )
        )
    return items


def check_disk_space(
    items: List[DiskItem],
    disk_usage_fn: Optional[Callable[[Path], Any]] = None,
    headroom_bytes: int = SAFETY_HEADROOM_BYTES,
) -> List[DriveCheck]:
    """Group remaining byte requirements by target drive/filesystem and compare against free space."""
    du = disk_usage_fn or shutil.disk_usage
    grouped: Dict[str, Tuple[Path, List[DiskItem]]] = {}
    for it in items:
        dkey, anc = drive_key_for_path(it.target_path)
        if dkey not in grouped:
            grouped[dkey] = (anc, [])
        grouped[dkey][1].append(it)

    checks: List[DriveCheck] = []
    for dkey, (anc, d_items) in grouped.items():
        needed = sum(i.bytes_needed for i in d_items)
        hr = headroom_bytes if needed > 0 else 0
        usage = du(anc)
        free_b = int(usage.free)
        checks.append(
            DriveCheck(
                drive_key=dkey,
                probe_path=anc,
                needed_bytes=needed,
                headroom_bytes=hr,
                free_bytes=free_b,
                items=d_items,
            )
        )
    return checks


def print_disk_report(preset: ModelPreset, paths: ResolvedPaths, checks: List[DriveCheck], delete_raw: bool) -> None:
    print(f"\n=== Disk Space Plan: {preset.display_name} ===", flush=True)
    print(f"  Models dir : {paths.models_dir}", flush=True)
    print(f"  Raw cache  : {paths.cache_dir}", flush=True)
    if delete_raw:
        print("  Cleanup    : --delete-raw-shard1 enabled (reclaims ~14 GiB after packing)", flush=True)
    print("\n  Artifacts:", flush=True)
    for chk in checks:
        for it in chk.items:
            status = "PRESENT (0 B)" if it.already_present else f"NEED {fmt_gib(it.bytes_needed)}"
            temp_tag = " [temp]" if (it.temporary and not it.already_present) else ""
            print(f"    - {it.label:<38s} {status:<18s}{temp_tag} -> {it.target_path}", flush=True)

    print("\n  Drive Summary:", flush=True)
    print(f"    {'Drive / FS':<22s} {'Needed':>10s} {'Headroom':>10s} {'Total Req':>10s} {'Free':>10s}  Status", flush=True)
    print("    " + "-" * 74, flush=True)
    for chk in checks:
        st = "OK" if chk.ok else f"SHORT BY {fmt_gib(chk.shortfall_bytes)}"
        print(
            f"    {chk.drive_key:<22s} {fmt_gib(chk.needed_bytes):>10s} "
            f"{fmt_gib(chk.headroom_bytes):>10s} {fmt_gib(chk.total_required_bytes):>10s} "
            f"{fmt_gib(chk.free_bytes):>10s}  {st}",
            flush=True,
        )


def abort_if_insufficient(checks: List[DriveCheck], preset_key: str) -> None:
    failed = [c for c in checks if not c.ok]
    if not failed:
        return
    print("\nERROR: Insufficient free disk space — aborting before downloading/packing!", file=sys.stderr, flush=True)
    for c in failed:
        print(
            f"  Drive {c.drive_key}: need {fmt_gib(c.total_required_bytes)} "
            f"({fmt_gib(c.needed_bytes)} data + {fmt_gib(c.headroom_bytes)} safety headroom), "
            f"only {fmt_gib(c.free_bytes)} free (short by {fmt_gib(c.shortfall_bytes)}).",
            file=sys.stderr,
            flush=True,
        )
    print(
        f"\nFix: re-run pointing to a drive with more free NVMe space, e.g.:\n"
        f"  python tools/launch_hf.py --preset {preset_key} --models-dir <path_on_larger_drive> --delete-raw-shard1",
        file=sys.stderr,
        flush=True,
    )
    raise SystemExit(2)


def configure_hf_xet_env(cache_dir: Path) -> None:
    """Keep hf_xet chunk cache off the user's default home drive (~10 GiB default on C:).

    Must be called before the first `import huggingface_hub` so hf_xet reads these values.
    """
    os.environ.setdefault("HF_XET_CACHE", str(cache_dir / ".hf_xet_cache"))
    os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")


def download_file_to(repo_id: str, filename: str, dst_path: Path) -> Path:
    from huggingface_hub import hf_hub_download

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {repo_id} :: {filename} -> {dst_path}", flush=True)
    got = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(dst_path.parent),
        )
    )
    if got.resolve() != dst_path.resolve():
        os.replace(str(got), str(dst_path))
        try:
            if got.parent != dst_path.parent and got.parent.is_dir() and not any(got.parent.iterdir()):
                got.parent.rmdir()
        except OSError:
            pass
    return dst_path


def ensure_artifacts(
    preset: ModelPreset,
    paths: ResolvedPaths,
    repo_root: Path,
    delete_raw_shard1: bool,
    disk_usage_fn: Optional[Callable[[Path], Any]] = None,
) -> None:
    configure_hf_xet_env(paths.cache_dir)
    du = disk_usage_fn or shutil.disk_usage
    pack_script = repo_root / "tools" / "pack_gguf_iq.py"

    # 1. Shared Tokenizer (supports arbitrary custom tokenizer_dir names cleanly)
    if not all(_file_complete(paths.tokenizer_dir / fn, 16) for fn in TOKENIZER_REQUIRED):
        paths.tokenizer_dir.mkdir(parents=True, exist_ok=True)
        for rfn, _ in TOKENIZER_FILES:
            dst_file = paths.tokenizer_dir / Path(rfn).name
            if not _file_complete(dst_file, 16):
                download_file_to(TOKENIZER_REPO_ID, rfn, dst_file)

    # 2. Shared deduplicated PLE-Q4 Shard-2
    if not _file_complete(paths.ple_path, int(SHARED_PLE_BYTES * 0.98)):
        download_file_to(preset.repo_id, preset.ple_filename, paths.ple_path)

    # 3. Shared DFlash2 drafter -> pack dflash2_q4.q4iq
    if not _file_complete(paths.dflash_q4iq_path, int(DFLASH_PACKED_BYTES * 0.90)):
        paths.dflash_raw_dir.mkdir(parents=True, exist_ok=True)
        for fname, _ in DFLASH_FILES:
            if not _file_complete(paths.dflash_raw_dir / fname, 16):
                download_file_to(DFLASH_REPO_ID, fname, paths.dflash_raw_dir / fname)
        # Pre-pack space re-check
        _, anc = drive_key_for_path(paths.dflash_q4iq_path)
        free_b = int(du(anc).free)
        if free_b < DFLASH_PACKED_BYTES + (256 << 20):
            raise SystemExit(
                f"ERROR: Insufficient free space on {anc} before packing DFlash2 "
                f"(free={fmt_gib(free_b)}, need={fmt_gib(DFLASH_PACKED_BYTES + (256 << 20))})"
            )
        paths.dflash_q4iq_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_df = paths.dflash_q4iq_path.with_suffix(".q4iq.tmp")
        try:
            subprocess.run(
                [sys.executable, str(pack_script), "--dflash-dir", str(paths.dflash_raw_dir), "--dflash-out", str(tmp_df)],
                check=True,
            )
            os.replace(str(tmp_df), str(paths.dflash_q4iq_path))
        finally:
            if tmp_df.exists():
                tmp_df.unlink()
        if delete_raw_shard1 and paths.dflash_raw_dir.is_dir():
            shutil.rmtree(paths.dflash_raw_dir, ignore_errors=True)

    # 4. Model Shard-1 -> pack .q4iq (atomic rename + optional raw cleanup)
    if not _file_complete(paths.q4iq_path, int(preset.packed_q4iq_bytes * 0.90)):
        if not _file_complete(paths.raw_shard1_path, int(preset.raw_shard1_bytes * 0.98)):
            download_file_to(preset.repo_id, preset.shard1_filename, paths.raw_shard1_path)
        # Re-verify free space immediately before packing multi-GB .q4iq
        _, anc = drive_key_for_path(paths.q4iq_path)
        free_b = int(du(anc).free)
        min_pack = preset.packed_q4iq_bytes + PRE_PACK_HEADROOM_BYTES
        if free_b < min_pack:
            raise SystemExit(
                f"ERROR: Insufficient free space on {anc} before packing {paths.q4iq_path.name} "
                f"(free={fmt_gib(free_b)}, need={fmt_gib(min_pack)}). "
                f"Free space or pass --models-dir <larger_drive>."
            )
        paths.q4iq_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_q4 = paths.q4iq_path.with_suffix(".q4iq.tmp")
        try:
            subprocess.run(
                [sys.executable, str(pack_script), "--gguf", str(paths.raw_shard1_path), "--out", str(tmp_q4)],
                check=True,
            )
            os.replace(str(tmp_q4), str(paths.q4iq_path))
        finally:
            if tmp_q4.exists():
                tmp_q4.unlink()
        if delete_raw_shard1 and paths.raw_shard1_path.exists():
            print(f"[cleanup] Removing raw Shard-1 GGUF to reclaim {fmt_gib(paths.raw_shard1_path.stat().st_size)}: {paths.raw_shard1_path}", flush=True)
            paths.raw_shard1_path.unlink()


def resolve_engine_binary(repo_root: Path, override: Optional[str]) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    name = "qwen4_fast_iq.exe" if os.name == "nt" else "qwen4_fast_iq"
    return repo_root / name


def build_serve_invocation(
    repo_root: Path,
    engine_bin: Path,
    paths: ResolvedPaths,
    preset: ModelPreset,
    args: argparse.Namespace,
) -> List[str]:
    profile_bin = repo_root / "profiles" / "expert_profile_q4ep.bin"
    engine_parts = [
        f'"{engine_bin}"',
        "--model", f'"{paths.q4iq_path}"',
        "--ple-gguf", f'"{paths.ple_path}"',
        "--dflash", f'"{paths.dflash_q4iq_path}"',
    ]
    if profile_bin.is_file():
        engine_parts.extend(["--expert-profile", f'"{profile_bin}"'])

    dynamic_ctx = bool(getattr(args, "dynamic_ctx", False))
    kv_vram_mb = int(getattr(args, "kv_vram_mb", -1))
    kv_ram_mb = int(getattr(args, "kv_ram_mb", -1))
    kv_ssd_dir = str(getattr(args, "kv_ssd_dir", "") or "")
    kv_ssd_mb = int(getattr(args, "kv_ssd_mb", 0))
    kv_trim_idle = bool(getattr(args, "kv_trim_idle", False))
    auto_grow_output = bool(getattr(args, "auto_grow_output", False))

    if args.max_seq is not None:
        engine_parts.extend(["--max-seq", str(args.max_seq)])
    elif not dynamic_ctx:
        engine_parts.extend(["--max-seq", "32768"])

    engine_parts.extend([
        "--kv", args.kv,
        "--vram-reserve-mb", str(args.vram_reserve_mb),
    ])
    if dynamic_ctx:
        engine_parts.append("--dynamic-ctx")
        if kv_vram_mb != -1:
            engine_parts.extend(["--kv-vram-mb", str(kv_vram_mb)])
        if kv_ram_mb != -1:
            engine_parts.extend(["--kv-ram-mb", str(kv_ram_mb)])
        if kv_ssd_dir:
            ssd_path = Path(kv_ssd_dir).expanduser().resolve()
            engine_parts.extend(["--kv-ssd-dir", f'"{ssd_path}"'])
            eff_ssd_mb = kv_ssd_mb if kv_ssd_mb > 0 else DEFAULT_KV_SSD_MB
            engine_parts.extend(["--kv-ssd-mb", str(eff_ssd_mb)])
        elif kv_ssd_mb > 0:
            engine_parts.extend(["--kv-ssd-mb", str(kv_ssd_mb)])
        if kv_trim_idle:
            engine_parts.append("--kv-trim-idle")

    engine_parts.append("--serve-stdin")
    engine_cmd = " ".join(engine_parts)

    serve_cmd = [
        sys.executable, "-u", str(repo_root / "tools" / "serve.py"),
        "--host", args.host,
        "--port", str(args.port),
        "--tokenizer", str(paths.tokenizer_dir),
        "--model-id", args.model_id or preset.model_id,
        "--mode", args.mode,
        "--reasoning-effort", args.reasoning_effort,
        "--max-tokens", str(args.max_tokens),
        "--engine-cmd", engine_cmd,
    ]
    if dynamic_ctx:
        serve_cmd.append("--dynamic-ctx")
        if kv_vram_mb != -1:
            serve_cmd.extend(["--kv-vram-mb", str(kv_vram_mb)])
        if kv_ram_mb != -1:
            serve_cmd.extend(["--kv-ram-mb", str(kv_ram_mb)])
        if kv_ssd_dir:
            serve_cmd.extend(["--kv-ssd-dir", str(Path(kv_ssd_dir).expanduser().resolve())])
            eff_ssd_mb = kv_ssd_mb if kv_ssd_mb > 0 else DEFAULT_KV_SSD_MB
            serve_cmd.extend(["--kv-ssd-mb", str(eff_ssd_mb)])
        elif kv_ssd_mb > 0:
            serve_cmd.extend(["--kv-ssd-mb", str(kv_ssd_mb)])
        if kv_trim_idle:
            serve_cmd.append("--kv-trim-idle")
    if auto_grow_output:
        serve_cmd.append("--auto-grow-output")
    if args.open:
        serve_cmd.append("--open")
    return serve_cmd


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Auto-download from Hugging Face (with mandatory disk space checks), pack .q4iq, and launch qwen4_fast OpenAI server."
    )
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), required=True, help="Model preset: v2 (Improved 13.88G) or t16 (Abliterated 14.12G)")
    ap.add_argument("--models-dir", default=None, help="Directory for packed .q4iq & shared assets (default: ./models/qwen4_v111 or local_config.json)")
    ap.add_argument("--cache-dir", default=None, help="Optional separate directory for raw GGUF/DFlash2 downloads before packing")
    ap.add_argument("--local-config", default=None, help="Optional path to local_config.json (default: <repo>/local_config.json if present)")
    ap.add_argument("--no-local-config", action="store_true", help="Ignore local_config.json (use clean default/HF paths)")
    ap.add_argument("--engine-bin", default=None, help="Override path to qwen4_fast_iq(.exe)")
    ap.add_argument("--delete-raw-shard1", action="store_true", help="Delete raw Shard-1 GGUF (~14 GiB) after packing .q4iq")
    ap.add_argument("--dry-run", action="store_true", help="Resolve HF files, check disk space, print plan, and exit without downloading or launching")
    ap.add_argument("--check-space-only", action="store_true", help="Alias for --dry-run")
    ap.add_argument("--offline", action="store_true", help="Skip live HF metadata API query during --dry-run (use built-in exact byte sizes)")
    ap.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=18091, help="HTTP bind port (default: 18091)")
    ap.add_argument("--max-seq", type=int, default=None, help="Max context window (default: 32768 static, or 1M virtual ceiling with --dynamic-ctx)")
    ap.add_argument("--kv", choices=["bf16", "int8", "int4"], default="int8", help="KV cache precision (default: int8)")
    ap.add_argument("--dynamic-ctx", action="store_true", help="Enable 3-tier ElasticKV dynamic context (VRAM + Pinned RAM + NVMe SSD)")
    ap.add_argument("--kv-vram-mb", type=int, default=-1, help="Tier 0 VRAM KV budget in MiB (-1 = auto)")
    ap.add_argument("--kv-ram-mb", type=int, default=-1, help="Tier 1 Pinned UVA RAM KV budget in MiB (-1 = auto, 0 = off)")
    ap.add_argument("--kv-ssd-dir", default="", help="Tier 2 NVMe SSD KV swap directory (empty = off)")
    ap.add_argument("--kv-ssd-mb", type=int, default=0, help="Tier 2 NVMe SSD KV swap limit in MiB (default: 32768 when --kv-ssd-dir is set)")
    ap.add_argument("--kv-trim-idle", action="store_true", help="Trim idle Tier 1/2 KV slabs between requests")
    ap.add_argument("--auto-grow-output", action="store_true", help="When client omits max_tokens, grow output dynamically until EOS (max_new=0)")
    ap.add_argument("--mode", choices=["hybrid", "dflash2", "nospec"], default="hybrid", help="Decode mode (default: hybrid)")
    ap.add_argument("--reasoning-effort", choices=["xhigh", "high", "low", "off"], default="low", help="Default Qwen4 reasoning effort (default: low)")
    ap.add_argument("--vram-reserve-mb", type=int, default=512, help="VRAM headroom reserved for OS/WDDM in MiB (default: 512)")
    ap.add_argument("--max-tokens", type=int, default=16384, help="Default max_tokens when omitted by client (default: 16384)")
    ap.add_argument("--model-id", default=None, help="Override served OpenAI model ID (default: preset model_id)")
    ap.add_argument("--open", action="store_true", help="Open browser chat UI automatically")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent
    preset = PRESETS[args.preset]
    local_cfg = load_local_config(repo_root, args.local_config, args.no_local_config)
    paths = resolve_paths(preset, repo_root, args.models_dir, args.cache_dir, local_cfg)
    # Configure hf_xet env BEFORE any huggingface_hub import (query_hf_sizes or downloads)
    configure_hf_xet_env(paths.cache_dir)

    dry = args.dry_run or args.check_space_only
    remote_sizes: Optional[Dict[str, int]] = None

    # Query live HF sizes whenever anything is missing (or explicitly in online --dry-run)
    prelim_items = compute_disk_plan(preset, paths, remote_sizes=None, delete_raw_shard1=args.delete_raw_shard1)
    needs_any = any(not it.already_present for it in prelim_items)
    if (needs_any or dry) and not args.offline:
        try:
            remote_sizes = query_hf_sizes(preset)
        except Exception as exc:
            if dry and needs_any:
                print(f"[warn] Live HF metadata check skipped ({exc}); using verified built-in file sizes.", flush=True)
            elif not dry and needs_any:
                print(f"[warn] Live HF metadata check failed ({exc}); using verified built-in file sizes.", flush=True)

    items = compute_disk_plan(
        preset,
        paths,
        remote_sizes=remote_sizes,
        delete_raw_shard1=args.delete_raw_shard1,
        dynamic_ctx=args.dynamic_ctx,
        kv_ssd_dir=args.kv_ssd_dir,
        kv_ssd_mb=args.kv_ssd_mb,
    )
    checks = check_disk_space(items)
    print_disk_report(preset, paths, checks, delete_raw=args.delete_raw_shard1)
    abort_if_insufficient(checks, preset.key)

    engine_bin = resolve_engine_binary(repo_root, args.engine_bin)
    serve_cmd = build_serve_invocation(repo_root, engine_bin, paths, preset, args)

    if dry:
        print("\n=== Dry-Run / Space-Check Summary ===", flush=True)
        print(f"  Engine binary : {engine_bin} ({'FOUND' if engine_bin.is_file() else 'NOT BUILT YET'})", flush=True)
        print(f"  HF Source     : https://huggingface.co/{preset.repo_id}", flush=True)
        print(f"  Endpoint      : http://{args.host}:{args.port}/v1 (model={args.model_id or preset.model_id})", flush=True)
        if args.dynamic_ctx or args.auto_grow_output:
            vram_s = "auto" if args.kv_vram_mb == -1 else f"{args.kv_vram_mb} MiB"
            ram_s = "auto" if args.kv_ram_mb == -1 else ("off" if args.kv_ram_mb == 0 else f"{args.kv_ram_mb} MiB")
            if args.dynamic_ctx and args.kv_ssd_dir:
                eff_ssd_mb = args.kv_ssd_mb if args.kv_ssd_mb > 0 else DEFAULT_KV_SSD_MB
                ssd_s = f"{Path(args.kv_ssd_dir).expanduser().resolve()} ({eff_ssd_mb} MiB + 2.00 GiB headroom)"
            else:
                ssd_s = "off"
            print(
                f"  ElasticKV     : {'ENABLED' if args.dynamic_ctx else 'static'} "
                f"(VRAM={vram_s}, RAM={ram_s}, SSD={ssd_s}, "
                f"trim_idle={'on' if args.kv_trim_idle else 'off'}, "
                f"auto_grow_output={'on' if args.auto_grow_output else 'off'})",
                flush=True,
            )
        print("  Result        : PASS (sufficient disk space)", flush=True)
        return 0

    if not engine_bin.is_file():
        print(
            f"\nERROR: Compiled engine binary not found: {engine_bin}\n"
            f"Build it first:\n"
            f"  Windows (VS 2022 + CUDA 12.8+):\n"
            f"    nvcc -O3 -std=c++17 --use_fast_math -gencode arch=compute_120,code=sm_120 csrc\\engine_iq.cu -lcublas -o qwen4_fast_iq.exe\n"
            f"  Linux (CUDA 12.8+):\n"
            f"    nvcc -O3 -std=c++17 --use_fast_math -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 csrc/engine_iq.cu -lcublas -o qwen4_fast_iq",
            file=sys.stderr,
            flush=True,
        )
        return 1

    ensure_artifacts(preset, paths, repo_root, delete_raw_shard1=args.delete_raw_shard1)

    print(f"\n=== Launching {preset.display_name} ===", flush=True)
    print(f"  Endpoint : http://{args.host}:{args.port}/v1", flush=True)
    print(f"  OpenCode : qwen4_fast / {args.model_id or preset.model_id}", flush=True)
    return subprocess.call(serve_cmd)


if __name__ == "__main__":
    raise SystemExit(main())
