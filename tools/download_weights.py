#!/usr/bin/env python3
"""
Zero-double-download weight manager & aggregate-ETA downloader for qwen4_fast.

Features:
  - Machine-wide shared cache (~/.qwen4_fast/models) that ALSO auto-detects and reuses
    existing legacy downloads (./models, ~/qwen4_fast/models) so re-running or re-cloning
    NEVER downloads the 27-45 GB weights twice.
  - Instant (<5 ms, offline-safe) verification via <track>/.complete.json byte-size manifest.
  - Preflight checks BEFORE byte 1: free disk space (+2 GiB margin) and host/WSL2 RAM.
  - Pure-stdlib resumable HTTP download with 4-connection byte-range parallelism for large
    files (>64 MiB), atomic .part -> final rename, and a single clean aggregate progress bar
    showing total GiB / total GiB, rolling MB/s, and exact remaining ETA.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import json
import os
import platform
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_REPO = "chenwainuo/Qwen4-35B-A3B-qwen4_fast"
GIB = 1024 ** 3
MIB = 1024 ** 2


def _fmt_bytes(n: float) -> str:
    if n >= GIB:
        return f"{n / GIB:.2f} GiB"
    if n >= MIB:
        return f"{n / MIB:.1f} MiB"
    if n >= 1024:
        return f"{n / 1024:.0f} KiB"
    return f"{int(n)} B"


def _fmt_eta(sec: float) -> str:
    if sec <= 0 or sec > 3600 * 99:
        return "--:--"
    s = int(sec + 0.5)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:d}h {m:02d}m {s:02d}s"
    return f"{m:02d}m {s:02d}s"


def _default_shared_models_dir() -> Path:
    return Path.home() / ".qwen4_fast" / "models"


def _track_core_markers(track: str) -> List[str]:
    if track == "nvfp4":
        return ["nvfp4/qwen4_gpu.q4b", "nvfp4/dflash2.q4b", "tokenizer-compat/tokenizer.json"]
    if track == "ud_iq4_xs":
        return [
            "ud_iq4_xs/qwen4_ud_iq4xs.q4iq",
            "iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf",
            "iq3_xxs/dflash2_q4.q4iq",
            "tokenizer-compat/tokenizer.json",
        ]
    return [
        "iq3_xxs/qwen4_iq.q4iq",
        "iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf",
        "iq3_xxs/dflash2_q4.q4iq",
        "tokenizer-compat/tokenizer.json",
    ]


def verify_manifest(models_dir: Path, track: str) -> Tuple[bool, int]:
    """Return (is_complete, total_bytes) using <track>/.complete.json if valid."""
    manifest_p = models_dir / track / ".complete.json"
    if not manifest_p.exists():
        return False, 0
    try:
        data = json.loads(manifest_p.read_text(encoding="utf-8"))
        files = data.get("files") or {}
        if not files:
            return False, 0
        total = 0
        for rel, expected_sz in files.items():
            fp = models_dir / rel
            if not fp.exists() or fp.stat().st_size != int(expected_sz):
                return False, 0
            total += int(expected_sz)
        return True, total
    except Exception:
        return False, 0


def _has_existing_track_files(models_dir: Path, track: str) -> bool:
    if verify_manifest(models_dir, track)[0]:
        return True
    markers = _track_core_markers(track)
    return all((models_dir / m).exists() and (models_dir / m).stat().st_size > 1024 for m in markers)


def resolve_models_dir(explicit: Optional[str], track: str, repo_root: Path) -> Tuple[Path, bool]:
    """
    Pick the canonical models directory without ever causing a duplicate download:
      1. Explicit --models-dir / $QWEN4_MODELS_DIR if provided.
      2. Reuse any already-downloaded track across [repo_root/models, ~/.qwen4_fast/models, ~/qwen4_fast/models].
      3. Check for partial (.part) downloads in those candidates so Ctrl+C resume works across runs.
      4. Default to ~/.qwen4_fast/models for brand-new installs.
    Returns (models_dir, already_has_track_files).
    """
    env_dir = os.environ.get("QWEN4_MODELS_DIR", "").strip()
    if explicit:
        p = Path(os.path.expanduser(explicit)).resolve()
        return p, _has_existing_track_files(p, track)
    if env_dir:
        p = Path(os.path.expanduser(env_dir)).resolve()
        return p, _has_existing_track_files(p, track)

    candidates: List[Path] = []
    # Check saved state.json models_dir first if present
    st_file = Path.home() / ".qwen4_fast" / "state.json"
    if st_file.exists():
        try:
            saved_md = json.loads(st_file.read_text(encoding="utf-8")).get("models_dir")
            if saved_md:
                candidates.append(Path(os.path.expanduser(str(saved_md))))
        except Exception:
            pass
    candidates.extend([
        _default_shared_models_dir(),
        (repo_root / "models").resolve(),
        (Path.home() / "qwen4_fast" / "models").resolve(),
    ])
    # Also scan HF hub snapshot cache if user previously downloaded via huggingface_hub
    hf_snaps = Path.home() / ".cache" / "huggingface" / "hub" / "models--chenwainuo--Qwen4-35B-A3B-qwen4_fast" / "snapshots"
    if hf_snaps.is_dir():
        for snap in sorted(hf_snaps.iterdir(), reverse=True):
            if snap.is_dir():
                candidates.append(snap)
    # Deduplicate preserving priority order (prefer existing verified complete first!)
    seen = set()
    uniq: List[Path] = []
    for c in candidates:
        rc = c.resolve()
        if rc not in seen:
            seen.add(rc)
            uniq.append(rc)

    for c in uniq:
        if _has_existing_track_files(c, track):
            return c, True
    # Also prefer a candidate that already has partial downloads for this track
    for c in uniq:
        td = c / track
        if td.exists() and any(td.glob("*.part")):
            return c, False
    return _default_shared_models_dir().resolve(), False


def detect_host_ram_gib() -> Tuple[float, bool]:
    """Return (ram_gib, is_wsl2)."""
    is_wsl = False
    try:
        if sys.platform.startswith("linux"):
            ver = Path("/proc/version").read_text(errors="ignore").lower()
            is_wsl = ("microsoft" in ver) or ("wsl" in ver)
            for ln in Path("/proc/meminfo").read_text().splitlines():
                if ln.startswith("MemTotal:"):
                    kb = int(ln.split()[1])
                    return kb / (1024 * 1024), is_wsl
        elif sys.platform == "darwin":
            import subprocess
            b = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
            return b / GIB, False
        elif os.name == "nt":
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return st.ullTotalPhys / GIB, False
    except Exception:
        pass
    return 0.0, is_wsl


def _hf_headers() -> Dict[str, str]:
    hdrs = {"User-Agent": "qwen4_fast/0.2.0"}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        hdrs["Authorization"] = f"Bearer {tok.strip()}"
    return hdrs


def _hf_base() -> str:
    return (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")


def fetch_remote_file_list(repo_id: str, track: str) -> List[Tuple[str, int]]:
    """Query Hugging Face tree/model API for exact relative paths and byte sizes."""
    if track == "ud_iq4_xs":
        patterns = [
            "ud_iq4_xs/*",
            "iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf",
            "iq3_xxs/dflash2_q4.q4iq",
            "tokenizer-compat/*",
        ]
    else:
        patterns = [f"{track}/*", "tokenizer-compat/*"]
    hf_base = _hf_base()
    api_url = f"{hf_base}/api/models/{repo_id}?blobs=true"
    req = urllib.request.Request(api_url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=30) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    out: List[Tuple[str, int]] = []
    for sib in info.get("siblings") or []:
        rname = sib.get("rfilename") or ""
        if not any(fnmatch.fnmatch(rname, pat) for pat in patterns):
            continue
        size = sib.get("size")
        if size is None and isinstance(sib.get("lfs"), dict):
            size = sib["lfs"].get("size")
        if size is None:
            url = f"{hf_base}/{repo_id}/resolve/main/{urllib.parse.quote(rname)}"
            hreq = urllib.request.Request(url, method="HEAD", headers=_hf_headers())
            try:
                with urllib.request.urlopen(hreq, timeout=20) as hr:
                    size = int(hr.headers.get("Content-Length") or 0)
            except Exception:
                size = 0
        out.append((rname, int(size or 0)))
    # Sort smallest tokenizer/config files first, then largest weights cleanly
    out.sort(key=lambda x: (0 if x[0].startswith("tokenizer-compat/") else 1, x[1], x[0]))
    return out


class AggregateProgress:
    """Single-line aggregate byte progress bar with rolling EMA MB/s and true ETA."""

    def __init__(self, total_bytes: int, already_bytes: int, total_files: int):
        self.total_bytes = max(1, total_bytes)
        self.done_bytes = already_bytes
        self.session_bytes = 0
        self.total_files = total_files
        self.file_idx = 0
        self.cur_name = ""
        self.t_start = time.monotonic()
        self.t_last_draw = 0.0
        self.samples: List[Tuple[float, int]] = [(self.t_start, 0)]
        self.lock = threading.Lock()
        self.is_tty = sys.stdout.isatty()

    def set_file(self, idx: int, name: str) -> None:
        with self.lock:
            self.file_idx = idx
            self.cur_name = name
            self._draw_locked(force=True)

    def add(self, n: int) -> None:
        with self.lock:
            self.done_bytes += n
            self.session_bytes += n
            now = time.monotonic()
            if now - self.t_last_draw >= 0.15 or self.done_bytes >= self.total_bytes:
                self.samples.append((now, self.session_bytes))
                # Keep ~6 second rolling window for smooth speed/ETA
                cutoff = now - 6.0
                while len(self.samples) > 2 and self.samples[0][0] < cutoff:
                    self.samples.pop(0)
                self._draw_locked(force=False)

    def _speed_bps(self, now: float) -> float:
        if len(self.samples) >= 2:
            dt = now - self.samples[0][0]
            db = self.session_bytes - self.samples[0][1]
            if dt > 0.25 and db > 0:
                return db / dt
        dt_all = now - self.t_start
        return (self.session_bytes / dt_all) if dt_all > 0.1 else 0.0

    def _draw_locked(self, force: bool) -> None:
        now = time.monotonic()
        if not force and (now - self.t_last_draw) < 0.20:
            return
        self.t_last_draw = now
        pct = min(100.0, 100.0 * self.done_bytes / self.total_bytes)
        bps = self._speed_bps(now)
        rem = max(0, self.total_bytes - self.done_bytes)
        warmup_ok = (now - self.t_start) >= 2.0 and self.session_bytes >= 2 * MIB
        eta_str = _fmt_eta(rem / bps) if (warmup_ok and bps > 1024 and rem > 0) else ("00m 00s" if rem == 0 else "--:--")
        bar_w = 18
        filled = int(bar_w * pct / 100.0)
        bar = "█" * filled + "░" * (bar_w - filled)
        short_name = Path(self.cur_name).name
        if len(short_name) > 22:
            short_name = short_name[:19] + "..."
        spd = f"{bps / MIB:5.1f} MB/s" if warmup_ok else "  ... MB/s"
        line = (
            f"  [{bar}] {_fmt_bytes(self.done_bytes)}/{_fmt_bytes(self.total_bytes)} "
            f"({pct:4.1f}%) · {spd} · ETA {eta_str} · {self.file_idx}/{self.total_files} {short_name}"
        )
        if self.is_tty:
            cols = shutil.get_terminal_size((100, 24)).columns
            w = max(40, cols - 1)
            sys.stdout.write("\r" + line[:w].ljust(w))
            sys.stdout.flush()
        else:
            if force or (now - self.t_start) > 0:
                print(line, flush=True)

    def finish(self) -> None:
        with self.lock:
            self._draw_locked(force=True)
            if self.is_tty:
                sys.stdout.write("\n")
                sys.stdout.flush()


def _download_range_chunk(
    url: str,
    dest_path: Path,
    start: int,
    end: int,
    progress: AggregateProgress,
    max_retries: int = 5,
) -> None:
    """Download inclusive byte range [start, end] directly into preallocated dest_path."""
    cur = start
    for attempt in range(max_retries):
        try:
            hdrs = _hf_headers()
            hdrs["Range"] = f"bytes={cur}-{end}"
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=45) as resp:
                if resp.status not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status}")
                with open(dest_path, "r+b") as f:
                    f.seek(cur)
                    while cur <= end:
                        want = min(2 * MIB, end - cur + 1)
                        chunk = resp.read(want)
                        if not chunk:
                            break
                        f.write(chunk)
                        cur += len(chunk)
                        progress.add(len(chunk))
            if cur > end:
                return
            raise RuntimeError(f"Short read at offset {cur}/{end}")
        except Exception:
            if attempt + 1 >= max_retries:
                raise
            time.sleep(min(8.0, 1.5 * (2 ** attempt)))


def _download_single_stream(
    url: str,
    part_path: Path,
    expected_size: int,
    progress: AggregateProgress,
    max_retries: int = 5,
) -> None:
    """Resumable single-stream download into part_path."""
    for attempt in range(max_retries):
        existing = part_path.stat().st_size if part_path.exists() else 0
        if expected_size > 0 and existing == expected_size:
            return
        if expected_size > 0 and existing > expected_size:
            part_path.unlink(missing_ok=True)
            existing = 0
        try:
            hdrs = _hf_headers()
            if existing > 0:
                hdrs["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=45) as resp:
                mode = "ab" if (existing > 0 and resp.status == 206) else "wb"
                if mode == "wb" and existing > 0:
                    # Server ignored Range; restart cleanly
                    progress.add(-existing)
                    existing = 0
                with open(part_path, mode) as f:
                    while True:
                        chunk = resp.read(2 * MIB)
                        if not chunk:
                            break
                        f.write(chunk)
                        existing += len(chunk)
                        progress.add(len(chunk))
            if expected_size == 0 or existing == expected_size:
                return
            raise RuntimeError(f"Short download: {existing}/{expected_size}")
        except Exception:
            if attempt + 1 >= max_retries:
                raise
            time.sleep(min(8.0, 1.5 * (2 ** attempt)))


def _has_hf_xet() -> bool:
    """Return True when huggingface_hub + hf_xet are available for direct S3/CAS chunked transfer."""
    ep = _hf_base().lower()
    if "huggingface.co" not in ep:
        return False
    try:
        import huggingface_hub  # noqa: F401
        import hf_xet  # noqa: F401
        return True
    except Exception:
        return False


def _download_via_hf_xet(
    repo_id: str,
    rname: str,
    expected_size: int,
    models_dir: Path,
    progress: AggregateProgress,
) -> bool:
    """Download a large file via huggingface_hub + hf_xet while feeding AggregateProgress cleanly."""
    try:
        import logging as _logging
        _logging.getLogger("huggingface_hub").setLevel(_logging.ERROR)
        try:
            from huggingface_hub.utils import logging as hf_logging
            hf_logging.set_verbosity_error()
        except Exception:
            pass
        from huggingface_hub import hf_hub_download
    except Exception:
        return False

    reported = [0]
    xfer = [0]
    recon = [0]
    cap = max(1, expected_size)

    def _advance(is_transfer: bool, inc: int) -> None:
        if inc <= 0:
            return
        if is_transfer:
            xfer[0] += inc
        else:
            recon[0] += inc
        target = min(cap, max(xfer[0], recon[0]))
        delta = target - reported[0]
        if delta > 0:
            reported[0] += delta
            progress.add(delta)

    class _AggregateTqdmShim:
        """Minimal tqdm shim routing Xet transfer + reconstruction updates into AggregateProgress."""

        def __init__(self, *args, **kwargs):
            self.n = 0
            self.total = kwargs.get("total") or expected_size
            self.disable = False

        def update(self, n=1):
            try:
                inc = int(n)
            except Exception:
                inc = 0
            self.n += inc
            _advance(False, inc)

        def update_transfer(self, n=1):
            try:
                inc = int(n)
            except Exception:
                inc = 0
            _advance(True, inc)

        def set_postfix_str(self, *_a, **_kw):
            pass

        def set_transfer_postfix_str(self, *_a, **_kw):
            pass

        def set_description(self, *_a, **_kw):
            pass

        def refresh(self, *_a, **_kw):
            pass

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            self.close()
            return False

    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        hf_hub_download(
            repo_id=repo_id,
            filename=rname,
            local_dir=str(models_dir),
            token=tok.strip() if tok else False,
            tqdm_class=_AggregateTqdmShim,
        )
    except Exception:
        if reported[0] > 0:
            progress.add(-reported[0])
        raise
    if expected_size > reported[0]:
        progress.add(expected_size - reported[0])
    return True


def download_file_resumable(
    repo_id: str,
    rname: str,
    expected_size: int,
    dest_path: Path,
    progress: AggregateProgress,
    workers: int = 8,
    models_dir: Optional[Path] = None,
) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and (expected_size == 0 or dest_path.stat().st_size == expected_size):
        return

    url = f"{_hf_base()}/{repo_id}/resolve/main/{urllib.parse.quote(rname)}"
    part_path = dest_path.with_name(dest_path.name + ".part")
    state_path = dest_path.with_name(dest_path.name + ".part.json")

    # Fast path: use huggingface_hub + hf_xet direct S3/CAS chunked transfer for large files (>= 16 MiB)
    # when not resuming an existing stdlib .part file (5x-30x faster than cas-bridge HTTP Range).
    if (
        models_dir is not None
        and expected_size >= 16 * MIB
        and not part_path.exists()
        and _has_hf_xet()
    ):
        try:
            if _download_via_hf_xet(repo_id, rname, expected_size, models_dir, progress):
                if dest_path.exists() and (expected_size == 0 or dest_path.stat().st_size == expected_size):
                    return
        except KeyboardInterrupt:
            raise
        except Exception:
            # Fall through seamlessly to stdlib resumable HTTP Range downloader
            pass

    # Use parallel range streams for fresh large files (> 64 MiB) when not resuming a single-stream .part
    use_parallel = (workers > 1) and (expected_size >= 64 * MIB) and not (part_path.exists() and not state_path.exists())
    if use_parallel:
        # Check if server supports Range + preallocate / resume per-chunk state
        chunk_sz = max(32 * MIB, (expected_size + workers * 4 - 1) // (workers * 4))
        ranges: List[Tuple[int, int]] = []
        off = 0
        while off < expected_size:
            end = min(expected_size - 1, off + chunk_sz - 1)
            ranges.append((off, end))
            off = end + 1

        done_chunks = set()
        if part_path.exists() and part_path.stat().st_size == expected_size and state_path.exists():
            try:
                st = json.loads(state_path.read_text(encoding="utf-8"))
                if st.get("size") == expected_size and st.get("chunk_sz") == chunk_sz:
                    done_chunks = set(int(x) for x in st.get("done", []))
            except Exception:
                done_chunks = set()
        else:
            with open(part_path, "wb") as f:
                f.truncate(expected_size)
            state_path.write_text(
                json.dumps({"size": expected_size, "chunk_sz": chunk_sz, "done": []}),
                encoding="utf-8",
            )

        state_lock = threading.Lock()
        pending = [(idx, s, e) for idx, (s, e) in enumerate(ranges) if idx not in done_chunks]

        def _worker(item: Tuple[int, int, int]) -> None:
            idx, s, e = item
            _download_range_chunk(url, part_path, s, e, progress)
            with state_lock:
                done_chunks.add(idx)
                state_path.write_text(
                    json.dumps({"size": expected_size, "chunk_sz": chunk_sz, "done": sorted(done_chunks)}),
                    encoding="utf-8",
                )

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_worker, item) for item in pending]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
        except Exception:
            # Clean fallback to resumable single-stream if parallel fails
            state_path.unlink(missing_ok=True)
            part_path.unlink(missing_ok=True)
            _download_single_stream(url, part_path, expected_size, progress)
        state_path.unlink(missing_ok=True)
    else:
        _download_single_stream(url, part_path, expected_size, progress)

    if expected_size > 0 and part_path.stat().st_size != expected_size:
        raise RuntimeError(f"Size mismatch for {rname}: got {part_path.stat().st_size}, expected {expected_size}")
    os.replace(part_path, dest_path)


def check_preflight(models_dir: Path, track: str, remaining_bytes: int, is_apple_silicon: bool) -> None:
    """Validate free disk space and host/WSL2 RAM BEFORE downloading gigabytes."""
    models_dir.mkdir(parents=True, exist_ok=True)
    free_b = shutil.disk_usage(str(models_dir)).free
    need_b = remaining_bytes + 2 * GIB
    if remaining_bytes > 0 and free_b < need_b:
        sys.exit(
            f"\nERROR: Not enough free disk space in {models_dir}.\n"
            f"  Need : {_fmt_bytes(need_b)} ({_fmt_bytes(remaining_bytes)} weights + 2.0 GiB headroom)\n"
            f"  Free : {_fmt_bytes(free_b)}\n"
            f"  Fix  : Free disk space or pass --models-dir /path/with/space (or set QWEN4_MODELS_DIR).\n"
        )

    ram_gib, is_wsl = detect_host_ram_gib()
    if ram_gib > 0:
        min_ram = 15.0 if is_apple_silicon else (26.0 if track == "nvfp4" else 16.0)
        if ram_gib < min_ram:
            msg = (
                f"\nWARNING: Detected {ram_gib:.1f} GiB host RAM "
                f"(recommended >= {min_ram:.0f} GiB for {track} pinned UVA PLE table)."
            )
            if is_wsl:
                msg += (
                    "\n  WSL2 defaults to 50% of Windows RAM. Add to C:\\Users\\<you>\\.wslconfig:\n"
                    "    [wsl2]\n"
                    f"    memory={int(min_ram + 8)}GB\n"
                    "  then run `wsl --shutdown` in PowerShell."
                )
            print(msg, flush=True)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Shared-cache aggregate-ETA weight downloader for qwen4_fast")
    ap.add_argument("--repo", default=os.environ.get("QWEN4_HF_REPO", DEFAULT_REPO))
    ap.add_argument("--track", choices=["nvfp4", "ud_iq4_xs", "iq3_xxs"], required=True)
    ap.add_argument("--models-dir", default=None, help="Override models directory (default: auto-reuse or ~/.qwen4_fast/models)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel byte-range streams for fallback HTTP downloads (default: 8)")
    ap.add_argument("--resolve-only", action="store_true", help="Print resolved models_dir and cache status JSON, then exit")
    ap.add_argument("--apple-silicon", action="store_true", help="Running on Apple Silicon unified memory")
    args = ap.parse_args()

    models_dir, has_files = resolve_models_dir(args.models_dir, args.track, repo_root)
    manifest_ok, manifest_bytes = verify_manifest(models_dir, args.track)

    if args.resolve_only:
        print(json.dumps({
            "models_dir": str(models_dir),
            "cached": bool(manifest_ok or has_files),
            "manifest_verified": bool(manifest_ok),
            "cached_bytes": manifest_bytes,
        }))
        return

    if manifest_ok:
        print(
            f"  ✓ Cached {args.track} weights verified in {models_dir} ({_fmt_bytes(manifest_bytes)}) — skipping download.",
            flush=True,
        )
        return

    print(f"  Checking weight manifest on huggingface.co/{args.repo} ({args.track})...", flush=True)
    try:
        files = fetch_remote_file_list(args.repo, args.track)
    except Exception as e:
        if has_files:
            print(
                f"  ✓ Offline/API unavailable ({e}), but core {args.track} files exist in {models_dir} — continuing.",
                flush=True,
            )
            return
        sys.exit(f"ERROR: Could not fetch model manifest from Hugging Face ({e}). Check network / HF_TOKEN.")

    total_bytes = sum(sz for _, sz in files)
    already_bytes = 0
    to_fetch: List[Tuple[str, int]] = []
    for rname, sz in files:
        fp = models_dir / rname
        if fp.exists() and (sz == 0 or fp.stat().st_size == sz):
            already_bytes += sz
        else:
            # Count resumable partial progress too
            part_p = fp.with_name(fp.name + ".part")
            state_p = fp.with_name(fp.name + ".part.json")
            if part_p.exists():
                if state_p.exists():
                    try:
                        st = json.loads(state_p.read_text(encoding="utf-8"))
                        csz = int(st.get("chunk_sz", 0))
                        done_list = st.get("done", [])
                        if csz > 0:
                            est = min(sz, len(done_list) * csz)
                            already_bytes += est
                    except Exception:
                        pass
                else:
                    already_bytes += min(sz, part_p.stat().st_size)
            to_fetch.append((rname, sz))

    remaining_bytes = max(0, total_bytes - already_bytes)
    check_preflight(models_dir, args.track, remaining_bytes, args.apple_silicon)

    if not to_fetch:
        manifest_p = models_dir / args.track / ".complete.json"
        manifest_p.parent.mkdir(parents=True, exist_ok=True)
        manifest_p.write_text(
            json.dumps({"repo_id": args.repo, "track": args.track, "files": {r: s for r, s in files}}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"  ✓ All {len(files)} files already present in {models_dir} ({_fmt_bytes(total_bytes)}) — zero bytes downloaded!",
            flush=True,
        )
        return

    print(
        f"  Downloading Qwen4-35B-A3B ({args.track}) -> {models_dir}\n"
        f"  Remaining: {_fmt_bytes(remaining_bytes)} of {_fmt_bytes(total_bytes)} "
        f"({len(to_fetch)}/{len(files)} files · Ctrl+C safe, resumes automatically)",
        flush=True,
    )
    prog = AggregateProgress(total_bytes=total_bytes, already_bytes=already_bytes, total_files=len(files))
    completed_count = len(files) - len(to_fetch)
    try:
        for i, (rname, sz) in enumerate(to_fetch, start=completed_count + 1):
            prog.set_file(i, rname)
            download_file_resumable(
                args.repo, rname, sz, models_dir / rname, prog, workers=args.workers, models_dir=models_dir
            )
        prog.finish()
    except KeyboardInterrupt:
        print(
            f"\n  Paused! Partial download saved in {models_dir}. Re-run anytime to resume without losing progress.",
            flush=True,
        )
        sys.exit(130)

    manifest_p = models_dir / args.track / ".complete.json"
    manifest_p.parent.mkdir(parents=True, exist_ok=True)
    manifest_p.write_text(
        json.dumps({"repo_id": args.repo, "track": args.track, "files": {r: s for r, s in files}}, indent=2) + "\n",
        encoding="utf-8",
    )
    elapsed = time.monotonic() - prog.t_start
    avg_mb = (prog.session_bytes / MIB) / max(0.1, elapsed)
    print(
        f"  ✓ Weights ready in {models_dir}/{args.track} ({_fmt_bytes(total_bytes)} in {_fmt_eta(elapsed)}, avg {avg_mb:.1f} MB/s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
