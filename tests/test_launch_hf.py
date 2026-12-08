"""Unit tests for tools/launch_hf.py, tools/pack_gguf_iq.py converters, and tools/serve.py OpenCode normalization."""
from __future__ import annotations

import json
import os
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import launch_hf as lh  # noqa: E402
import pack_gguf_iq as pk  # noqa: E402
import serve as srv  # noqa: E402

DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])


def _mock_existing_files(monkeypatch, existing_sizes: dict[Path, int]) -> None:
    """Mock _file_complete without allocating multi-GB files on NTFS (where seek+write is non-sparse)."""
    resolved = {p.resolve(): sz for p, sz in existing_sizes.items()}

    def fake_complete(path: Path, min_bytes: int = 1) -> bool:
        return resolved.get(path.resolve(), 0) >= min_bytes

    monkeypatch.setattr(lh, "_file_complete", fake_complete)


# ---------------------------------------------------------------------------
# 1. Disk space guard & deduplication tests (100% offline / deterministic)
# ---------------------------------------------------------------------------

def test_insufficient_disk_space_aborts_cleanly(tmp_path: Path, capsys) -> None:
    preset = lh.PRESETS["v2"]
    paths = lh.resolve_paths(preset, REPO_ROOT, str(tmp_path / "models"), None, {})
    items = lh.compute_disk_plan(preset, paths, remote_sizes=None, delete_raw_shard1=False)
    # Simulate only 10 GiB free (fresh v2 requires ~42 GiB)
    fake_du = lambda _p: DiskUsage(total=100 * lh.GIB, used=90 * lh.GIB, free=10 * lh.GIB)
    checks = lh.check_disk_space(items, disk_usage_fn=fake_du)
    assert len(checks) == 1
    assert not checks[0].ok
    assert checks[0].shortfall_bytes > 25 * lh.GIB

    with pytest.raises(SystemExit) as exc:
        lh.abort_if_insufficient(checks, "v2")
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "Insufficient free disk space" in err
    assert "--models-dir" in err


def test_sufficient_disk_space_passes(tmp_path: Path) -> None:
    preset = lh.PRESETS["t16"]
    paths = lh.resolve_paths(preset, REPO_ROOT, str(tmp_path / "models"), None, {})
    items = lh.compute_disk_plan(preset, paths, remote_sizes=None, delete_raw_shard1=True)
    fake_du = lambda _p: DiskUsage(total=200 * lh.GIB, used=100 * lh.GIB, free=100 * lh.GIB)
    checks = lh.check_disk_space(items, disk_usage_fn=fake_du)
    assert all(c.ok for c in checks)
    lh.abort_if_insufficient(checks, "t16")


def test_deduplication_shared_ple_dflash_tokenizer(tmp_path: Path, monkeypatch) -> None:
    models_dir = tmp_path / "models"
    # Pre-populate shared PLE, packed DFlash2, and tokenizer as if v2 was already installed
    paths_v2 = lh.resolve_paths(lh.PRESETS["v2"], REPO_ROOT, str(models_dir), None, {})
    paths_t16 = lh.resolve_paths(lh.PRESETS["t16"], REPO_ROOT, str(models_dir), None, {})
    assert paths_v2.ple_path == paths_t16.ple_path
    assert paths_v2.dflash_q4iq_path == paths_t16.dflash_q4iq_path
    assert paths_v2.tokenizer_dir == paths_t16.tokenizer_dir

    existing = {
        paths_v2.ple_path: lh.SHARED_PLE_BYTES,
        paths_v2.dflash_q4iq_path: lh.DFLASH_PACKED_BYTES,
        **{paths_v2.tokenizer_dir / fn: 64 for fn in lh.TOKENIZER_REQUIRED},
    }
    _mock_existing_files(monkeypatch, existing)

    items_t16 = lh.compute_disk_plan(lh.PRESETS["t16"], paths_t16)
    by_label = {it.label: it for it in items_t16}
    assert by_label["Shared PLE-Q4 Shard-2 (deduplicated)"].already_present
    assert by_label["Shared PLE-Q4 Shard-2 (deduplicated)"].bytes_needed == 0
    assert by_label["Shared DFlash2 packed .q4iq"].already_present
    assert by_label["Shared Qwen4 tokenizer-compat"].already_present
    # Only t16 Shard-1 download + t16 .q4iq pack should remain
    total_needed = sum(it.bytes_needed for it in items_t16)
    expected = lh.PRESETS["t16"].raw_shard1_bytes + lh.PRESETS["t16"].packed_q4iq_bytes
    assert total_needed == expected


def test_all_artifacts_present_requires_zero_headroom(tmp_path: Path, monkeypatch) -> None:
    preset = lh.PRESETS["v2"]
    models_dir = tmp_path / "models"
    paths = lh.resolve_paths(preset, REPO_ROOT, str(models_dir), None, {})
    existing = {
        paths.q4iq_path: preset.packed_q4iq_bytes,
        paths.ple_path: lh.SHARED_PLE_BYTES,
        paths.dflash_q4iq_path: lh.DFLASH_PACKED_BYTES,
        **{paths.tokenizer_dir / fn: 64 for fn in lh.TOKENIZER_REQUIRED},
    }
    _mock_existing_files(monkeypatch, existing)

    items = lh.compute_disk_plan(preset, paths)
    assert all(it.already_present and it.bytes_needed == 0 for it in items)
    # Even on a nearly-full drive (100 MiB free), already-present artifacts pass cleanly
    fake_du = lambda _p: DiskUsage(total=100 * lh.GIB, used=100 * lh.GIB - 100 * 1024**2, free=100 * 1024**2)
    checks = lh.check_disk_space(items, disk_usage_fn=fake_du)
    assert all(c.ok and c.total_required_bytes == 0 for c in checks)


def test_local_config_override(tmp_path: Path) -> None:
    cfg = tmp_path / "local_config.json"
    v2_q4 = tmp_path / "custom_v2.q4iq"
    ple = tmp_path / "custom_ple.gguf"
    df = tmp_path / "custom_df.q4iq"
    tok = tmp_path / "custom_tok"
    cfg.write_text(
        json.dumps({
            "models_dir": str(tmp_path / "m"),
            "ple_gguf": str(ple),
            "dflash_q4iq": str(df),
            "tokenizer_dir": str(tok),
            "presets": {"v2": {"q4iq": str(v2_q4)}},
        }),
        encoding="utf-8",
    )
    loaded = lh.load_local_config(REPO_ROOT, str(cfg), disable=False)
    paths = lh.resolve_paths(lh.PRESETS["v2"], REPO_ROOT, None, None, loaded)
    assert paths.q4iq_path == v2_q4.resolve()
    assert paths.ple_path == ple.resolve()
    assert paths.dflash_q4iq_path == df.resolve()
    assert paths.tokenizer_dir == tok.resolve()

    disabled = lh.load_local_config(REPO_ROOT, str(cfg), disable=True)
    assert disabled == {}


def test_hf_xet_cache_env_configured_before_hf_import(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("HF_XET_CACHE", raising=False)
    monkeypatch.delenv("HF_XET_CHUNK_CACHE_SIZE_BYTES", raising=False)
    models_dir = tmp_path / "models_on_target_drive"
    captured_env: dict[str, str | None] = {}

    def fake_query(_preset):
        captured_env["HF_XET_CACHE"] = os.environ.get("HF_XET_CACHE")
        captured_env["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = os.environ.get("HF_XET_CHUNK_CACHE_SIZE_BYTES")
        return {
            "shard1": _preset.raw_shard1_bytes,
            "ple": lh.SHARED_PLE_BYTES,
            "dflash_raw": sum(sz for _, sz in lh.DFLASH_FILES),
            "tokenizer": sum(sz for _, sz in lh.TOKENIZER_FILES),
        }

    monkeypatch.setattr(lh, "query_hf_sizes", fake_query)
    monkeypatch.setattr(lh.shutil, "disk_usage", lambda _p: DiskUsage(total=500 * lh.GIB, used=100 * lh.GIB, free=400 * lh.GIB))
    rc = lh.main(["--preset", "v2", "--no-local-config", "--models-dir", str(models_dir), "--dry-run"])
    assert rc == 0
    expected_xet = str((models_dir / "raw" / ".hf_xet_cache").resolve())
    assert captured_env["HF_XET_CACHE"] == expected_xet
    assert captured_env["HF_XET_CHUNK_CACHE_SIZE_BYTES"] == "0"


# ---------------------------------------------------------------------------
# 2. Packer BF16/IQ4_NL converter & serve.py OpenCode normalization unit tests
# ---------------------------------------------------------------------------

def test_pack_f32_to_bf16_rne_edge_cases() -> None:
    arr = np.array([0.0, -0.0, 1.0, -1.5, 3.1415927, float("inf"), float("-inf"), float("nan")], dtype=np.float32)
    out_u16 = np.frombuffer(pk.f32_to_bf16_bytes(arr), dtype=np.uint16)
    assert out_u16[0] == 0x0000
    assert out_u16[1] == 0x8000
    assert out_u16[2] == 0x3F80
    assert out_u16[5] == 0x7F80
    assert out_u16[6] == 0xFF80
    assert (out_u16[7] & 0x7FFF) > 0x7F80  # valid NaN preserved


def test_serve_opencode_message_normalization() -> None:
    msgs = [
        {"role": "developer", "content": [{"type": "input_text", "text": "System prompt"}]},
        {"role": "user", "content": [{"type": "text", "text": "Hello"}, {"type": "output_text", "text": " world"}]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}}],
        },
    ]
    norm = srv.normalize_messages_for_qwen4(msgs)
    assert norm[0]["content"] == [{"type": "text", "text": "System prompt"}]
    assert norm[1]["content"] == [{"type": "text", "text": "Hello"}, {"type": "text", "text": " world"}]
    assert norm[2]["content"] == ""
    assert norm[2]["tool_calls"][0]["function"]["arguments"] == {"path": "a.py"}


# ---------------------------------------------------------------------------
# 3. Live HF metadata --dry-run tests for BOTH v2 and t16 presets
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("preset_key", ["v2", "t16"])
def test_dry_run_live_hf_metadata(preset_key: str, tmp_path: Path, monkeypatch) -> None:
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        pytest.skip("HF_HUB_OFFLINE=1")
    # Ensure sufficient simulated disk space regardless of CI runner drive size
    monkeypatch.setattr(lh.shutil, "disk_usage", lambda _p: DiskUsage(total=500 * lh.GIB, used=100 * lh.GIB, free=400 * lh.GIB))
    rc = lh.main(["--preset", preset_key, "--no-local-config", "--models-dir", str(tmp_path / "m"), "--dry-run"])
    assert rc == 0
    # Verify exact live remote sizes match our built-in preset constants
    sizes = lh.query_hf_sizes(lh.PRESETS[preset_key])
    assert sizes["shard1"] == lh.PRESETS[preset_key].raw_shard1_bytes
    assert sizes["ple"] == lh.SHARED_PLE_BYTES
    assert sizes["dflash_raw"] == sum(sz for _, sz in lh.DFLASH_FILES)
    assert sizes["tokenizer"] == sum(sz for _, sz in lh.TOKENIZER_FILES)
