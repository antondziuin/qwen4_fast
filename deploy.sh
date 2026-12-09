#!/usr/bin/env bash
# Fast, resumable one-command deploy for qwen4_fast (Linux CUDA + macOS Apple Silicon Metal).
# Flow:
#   1. Instant hardware/RAM/VRAM & shared-cache preflight (zero double-downloads across clones).
#   2. Up-front interactive choices (~8s): client/harness, project folder, CLI install, phone QR.
#   3. Isolated lightweight venv (tokenizers + jinja2 only; zero PyTorch / global pip pollution)
#      + fast SHA-256-verified prebuilt release binary with automatic tag-tracked upgrades
#      & .prev atomic swap (1-2s; --build-from-source available).
#   4. Aggregate GB / MB/s / ETA resumable weight download (~/.qwen4_fast/models shared cache).
#   5. Straight into warm server daemon + chosen coding harness (installs Day-2 `qwen4` CLI!).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

REPO_OWNER="${QWEN4_REPO_OWNER:-chenwainuo}"
REPO_NAME="${QWEN4_REPO_NAME:-qwen4_fast}"
STATE_FILE="${HOME}/.qwen4_fast/state.json"
HF_REPO="${QWEN4_HF_REPO:-chenwainuo/Qwen4-35B-A3B-qwen4_fast}"
MODELS_DIR="${QWEN4_MODELS_DIR:-}"
TRACK="auto"
SKIP_RUN=0
RUN_BENCH=0
SERVE=0
SERVE_HOST="127.0.0.1"
SERVE_PORT="8080"
PREC_FLAG="--fp6"
HARNESS="auto"
PROJECT_NAME=""
PHONE=0
BUILD_FROM_SOURCE=0
FORCE_UPGRADE=0
[[ "${QWEN4_FORCE_BINARY_UPDATE:-0}" == "1" ]] && FORCE_UPGRADE=1

UPGRADE_TMP_DIR=""
cleanup_upgrade_tmp() {
  if [[ -n "${UPGRADE_TMP_DIR:-}" && -d "${UPGRADE_TMP_DIR}" ]]; then
    rm -rf "${UPGRADE_TMP_DIR}"
  fi
}
trap cleanup_upgrade_tmp EXIT

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-dir)        MODELS_DIR="$2"; shift 2 ;;
    --repo)              HF_REPO="$2"; shift 2 ;;
    --track)             TRACK="$2"; shift 2 ;;
    --fp4)               PREC_FLAG="--fp4"; shift ;;
    --fp6)               PREC_FLAG="--fp6"; shift ;;
    --skip-run)          SKIP_RUN=1; shift ;;
    --bench)             RUN_BENCH=1; shift ;;
    --serve)             SERVE=1; shift ;;
    --harness)           HARNESS="$2"; SERVE=1; shift 2 ;;
    --project)           PROJECT_NAME="$2"; SERVE=1; shift 2 ;;
    --phone|--lan)       PHONE=1; SERVE=1; shift ;;
    --host)              SERVE_HOST="$2"; shift 2 ;;
    --port)              SERVE_PORT="$2"; shift 2 ;;
    --build-from-source) BUILD_FROM_SOURCE=1; shift ;;
    --force-upgrade)     FORCE_UPGRADE=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: bash deploy.sh [options]
  --serve                 Launch local server + interactive harness & project scaffolder (skips 3-min bench)
  --harness <name>        opencode (recommended) | browser | api
  --project <name>        Create/open project folder (sibling ../<name> or absolute path)
  --phone / --lan         Enable Tailscale/LAN phone access with Bearer token + terminal QR code
  --models-dir <dir>      Override shared weight cache (default: auto-reuse or ~/.qwen4_fast/models)
  --track <t>             auto|nvfp4|ud_iq4_xs|iq3_xxs
  --fp6 | --fp4           Blackwell precision preset (default: --fp6)
  --bench                 Run full 0-diff parity + step profile benchmark
  --skip-run              Install binary & weights only
  --force-upgrade         Force re-download & atomic upgrade of the latest prebuilt engine binary
  --build-from-source     Compile C++/CUDA/Metal locally instead of using prebuilt GitHub Release
  --host / --port         Server bind host & port (default: 127.0.0.1:8080)
EOF
      exit 0 ;;
    *) echo "Unknown arg: $1 (try --help)" >&2; exit 1 ;;
  esac
done

echo ""
echo "=== qwen4_fast Setup ==="

# ----------------------------------------------------------------------------
# Helper: Isolated lightweight Python venv (tokenizers + jinja2 ONLY; no transformers/PyTorch!)
# ----------------------------------------------------------------------------
setup_python_env() {
  local sys_py="python3"
  if ! command -v "${sys_py}" >/dev/null 2>&1; then
    echo "ERROR: python3 is required. Please install Python 3.9+ first." >&2
    exit 1
  fi
  # Reuse repo .venv if already populated, else create ~/.qwen4_fast/venv
  local venv_dir="${HOME}/.qwen4_fast/venv"
  if [[ -x "./.venv/bin/python" ]] && "./.venv/bin/python" -c "import tokenizers, jinja2, huggingface_hub, hf_xet" 2>/dev/null; then
    PY_BIN="./.venv/bin/python"
    return 0
  fi
  if [[ -x "${venv_dir}/bin/python" ]] && "${venv_dir}/bin/python" -c "import tokenizers, jinja2, huggingface_hub, hf_xet" 2>/dev/null; then
    PY_BIN="${venv_dir}/bin/python"
    return 0
  fi
  # If system python already has all packages, use it directly with zero pip wait
  if "${sys_py}" -c "import tokenizers, jinja2, huggingface_hub, hf_xet" 2>/dev/null; then
    PY_BIN="${sys_py}"
    return 0
  fi
  mkdir -p "${HOME}/.qwen4_fast"
  if "${sys_py}" -m venv "${venv_dir}" 2>/dev/null && [[ -x "${venv_dir}/bin/python" ]]; then
    PY_BIN="${venv_dir}/bin/python"
    echo "  Installing lightweight tokenizer + fast Xet download deps into ${venv_dir} (no PyTorch)..."
    "${PY_BIN}" -m pip install -q --prefer-binary tokenizers jinja2 huggingface_hub hf-xet
  else
    PY_BIN="${sys_py}"
    echo "  Installing lightweight tokenizer + fast Xet download deps (no PyTorch)..."
    "${PY_BIN}" -m pip install -q --prefer-binary --user tokenizers jinja2 huggingface_hub hf-xet 2>/dev/null || \
      "${PY_BIN}" -m pip install -q --prefer-binary --break-system-packages tokenizers jinja2 huggingface_hub hf-xet 2>/dev/null || \
      "${PY_BIN}" -m pip install -q --prefer-binary tokenizers jinja2 huggingface_hub hf-xet
  fi
}

# ----------------------------------------------------------------------------
# Helpers: Release tag state, SHA-256 verification & atomic swap (.prev backup)
# ----------------------------------------------------------------------------
read_state_binary_tag() {
  python3 - "${STATE_FILE}" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    sys.exit(0)
try:
    d = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(d, dict):
        val = d.get("binary_release_tag") or d.get("engine_version") or ""
        if isinstance(val, str):
            print(val.strip())
except Exception:
    pass
PY
}

write_state_binary_tag() {
  local tag="$1"
  python3 - "${STATE_FILE}" "${tag}" <<'PY'
import json, os, sys
from pathlib import Path
p = Path(sys.argv[1])
tag = sys.argv[2]
p.parent.mkdir(parents=True, exist_ok=True)
data = {}
if p.exists():
    try:
        loaded = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = loaded
    except Exception:
        data = {}
data["binary_release_tag"] = tag
tmp = p.with_name(p.name + ".tmp")
tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
os.replace(tmp, p)
PY
}

resolve_latest_release_tag() {
  if [[ -n "${QWEN4_RELEASE_TAG:-}" ]]; then
    echo "${QWEN4_RELEASE_TAG}"
    return 0
  fi
  local eff_url=""
  eff_url=$(curl -fsSLI -o /dev/null -w '%{url_effective}' \
    --connect-timeout 5 --max-time 10 \
    "https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/latest" 2>/dev/null || true)
  if [[ "${eff_url}" == *"/releases/tag/"* ]]; then
    local tag="${eff_url##*/releases/tag/}"
    tag="${tag%%\?*}"
    tag="${tag%%#*}"
    if [[ -n "${tag}" ]]; then
      echo "${tag}"
      return 0
    fi
  fi
  local api_json=""
  api_json=$(curl -fsSL --connect-timeout 5 --max-time 10 \
    -H "Accept: application/vnd.github+json" -H "User-Agent: qwen4_fast" \
    "https://api.github.com/repos/${REPO_OWNER}/${REPO_NAME}/releases/latest" 2>/dev/null || true)
  if [[ -n "${api_json}" ]]; then
    python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(str(d.get("tag_name","")).strip())' "${api_json}" 2>/dev/null || true
  fi
}

compute_sha256() {
  local file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${file}" | awk '{print tolower($1)}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "${file}" | awk '{print tolower($1)}'
  else
    python3 - "${file}" <<'PY'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
print(h.hexdigest().lower())
PY
  fi
}

verify_release_sha256() {
  local tag="$1"
  local asset_name="$2"
  local local_file="$3"
  local tmp_dir="$4"
  local sums_url
  if [[ -n "${tag}" ]]; then
    sums_url="https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/download/${tag}/SHA256SUMS.txt"
  else
    sums_url="https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/latest/download/SHA256SUMS.txt"
  fi
  local sums_file="${tmp_dir}/SHA256SUMS.txt"
  local http_code="000"
  http_code=$(curl -sSL --retry 2 --retry-delay 1 --connect-timeout 5 --max-time 20 \
    -o "${sums_file}" -w '%{http_code}' "${sums_url}" 2>/dev/null || echo "000")

  if [[ "${http_code}" == "404" ]]; then
    echo "  ⚠ Warning: release ${tag:-latest} lacks SHA256SUMS.txt (older release); skipping SHA-256 verification." >&2
    return 0
  fi
  if [[ "${http_code}" != "200" ]]; then
    echo "ERROR: Failed to fetch SHA256SUMS.txt from ${sums_url} (HTTP ${http_code}). Refusing unverified binary." >&2
    exit 1
  fi

  local expected=""
  expected=$(python3 - "${sums_file}" "${asset_name}" <<'PY'
import os, sys
sums_path, target = sys.argv[1], sys.argv[2]
with open(sums_path, "r", encoding="utf-8", errors="replace") as f:
    for raw in f:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest = parts[0].strip().lower()
        fname = parts[1].strip().lstrip("*").strip()
        if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
            if fname == target or os.path.basename(fname) == target:
                print(digest)
                sys.exit(0)
PY
  )
  if [[ -z "${expected}" ]]; then
    echo "ERROR: SHA256SUMS.txt on release ${tag:-latest} does not contain an entry for ${asset_name}." >&2
    exit 1
  fi

  local actual
  actual=$(compute_sha256 "${local_file}")
  if [[ "${actual}" != "${expected}" ]]; then
    echo "ERROR: SHA-256 checksum mismatch for ${asset_name}!" >&2
    echo "  Expected: ${expected}" >&2
    echo "  Actual  : ${actual}" >&2
    echo "  Refusing to install potentially corrupted or tampered binary." >&2
    exit 1
  fi
  echo "  ✓ SHA-256 verified (${actual:0:12}...)"
}

backup_existing_binary() {
  local bin="$1"
  if [[ -e "./${bin}" ]]; then
    cp -pf "./${bin}" "./${bin}.prev.tmp"
    mv -f "./${bin}.prev.tmp" "./${bin}.prev"
  fi
}

install_prebuilt_archive() {
  local tag="$1"
  local asset_name="$2"
  local target_bin="$3"
  shift 3
  local expected_bins=("$@")

  local download_url
  if [[ -n "${tag}" ]]; then
    download_url="https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/download/${tag}/${asset_name}"
  else
    download_url="https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/latest/download/${asset_name}"
  fi

  UPGRADE_TMP_DIR="$(mktemp -d "${SCRIPT_DIR}/.qwen4_upgrade.XXXXXX")"
  local archive_path="${UPGRADE_TMP_DIR}/${asset_name}"
  local extract_dir="${UPGRADE_TMP_DIR}/extract"
  mkdir -p "${extract_dir}"

  if ! curl -fsSL --retry 2 --retry-delay 1 "${download_url}" -o "${archive_path}"; then
    rm -rf "${UPGRADE_TMP_DIR}"
    UPGRADE_TMP_DIR=""
    return 1
  fi

  # Hard-fails (exit 1) on checksum mismatch; soft-warns only on HTTP 404 (older releases).
  verify_release_sha256 "${tag}" "${asset_name}" "${archive_path}" "${UPGRADE_TMP_DIR}"

  if ! tar -xzf "${archive_path}" -C "${extract_dir}" 2>/dev/null; then
    echo "ERROR: Failed to extract ${asset_name}." >&2
    rm -rf "${UPGRADE_TMP_DIR}"
    UPGRADE_TMP_DIR=""
    return 1
  fi

  if [[ ! -f "${extract_dir}/${target_bin}" ]]; then
    echo "ERROR: Expected binary ${target_bin} not found inside ${asset_name}." >&2
    rm -rf "${UPGRADE_TMP_DIR}"
    UPGRADE_TMP_DIR=""
    return 1
  fi

  local b
  for b in "${expected_bins[@]}"; do
    if [[ -f "${extract_dir}/${b}" ]]; then
      chmod +x "${extract_dir}/${b}"
      backup_existing_binary "${b}"
      mv -f "${extract_dir}/${b}" "./${b}"
    fi
  done

  rm -rf "${UPGRADE_TMP_DIR}"
  UPGRADE_TMP_DIR=""

  if [[ -n "${tag}" ]]; then
    write_state_binary_tag "${tag}"
  fi
  return 0
}

# ----------------------------------------------------------------------------
# Platform Detection (Apple Silicon Metal vs NVIDIA CUDA)
# ----------------------------------------------------------------------------
IS_MAC_ARM=0
if [[ "$(uname -s)" == "Darwin" ]] && { [[ "$(uname -m)" == "arm64" ]] || [[ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" == "1" ]]; }; then
  IS_MAC_ARM=1
  CHIP_NAME=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple Silicon")
  MEM_BYTES=$(sysctl -n hw.memsize 2>/dev/null || echo 17179869184)
  MEM_GB=$(( MEM_BYTES / 1073741824 ))
  echo "  Device : ${CHIP_NAME} (${MEM_GB} GiB Unified Memory · Metal 3.1)"
  if (( MEM_GB < 16 )); then
    echo "ERROR: Qwen4-35B-A3B requires at least 16 GiB Unified Memory (detected ${MEM_GB} GiB)." >&2
    exit 1
  fi
  TRACK="iq3_xxs"
  SERVE_TRACK="metal"
  if (( MEM_GB >= 32 )); then
    KV_MODE="bf16"; MAX_SEQ=65536
  elif (( MEM_GB >= 24 )); then
    KV_MODE="int8"; MAX_SEQ=65536
  else
    KV_MODE="int8"; MAX_SEQ=16384
  fi
else
  export PATH="/usr/local/cuda/bin:${PATH}"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found. An NVIDIA CUDA GPU (8 GB+ VRAM) or Apple Silicon Mac (16 GB+) is required." >&2
    exit 1
  fi
  # Respect CUDA_VISIBLE_DEVICES; otherwise pick the highest-VRAM NVIDIA GPU
  GPU_INFO=$(python3 - <<'PY'
import os, subprocess
lines = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
    text=True
).strip().splitlines()
gpus = []
for ln in lines:
    p = [x.strip() for x in ln.split(",")]
    if len(p) >= 4:
        gpus.append((p[0], p[1], int(float(p[2])), p[3]))
cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
pick = None
if cvd and cvd not in ("all", "-1"):
    fid = cvd.split(",")[0].strip()
    pick = next((g for g in gpus if g[0] == fid), None)
if pick is None:
    pick = max(gpus, key=lambda g: (g[2], float(g[3])))
print(f"{pick[0]}|{pick[1]}|{pick[2]}|{pick[3]}")
PY
  )
  IFS='|' read -r GPU_IDX GPU_NAME VRAM_MB CC_RAW <<< "${GPU_INFO}"
  CC_MAJOR=${CC_RAW%%.*}
  CC_MINOR=${CC_RAW#*.}
  SM_NUM="${CC_MAJOR}${CC_MINOR}"
  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" && "${GPU_IDX}" != "0" ]]; then
    export CUDA_VISIBLE_DEVICES="${GPU_IDX}"
  fi
  echo "  Device : ${GPU_NAME} (${VRAM_MB} MiB VRAM · sm_${SM_NUM})"
  if (( VRAM_MB < 7000 )); then
    echo "ERROR: Qwen4-35B-A3B requires at least 8 GB NVIDIA VRAM (detected ${VRAM_MB} MiB on ${GPU_NAME})." >&2
    exit 1
  fi
  if (( VRAM_MB < 11000 )); then
    echo "  8 GB GPU tier detected (${VRAM_MB} MiB): hot-VRAM/cold-UVA IQ3_XXS with 32K INT8 KV (32 GB+ system RAM recommended)."
  fi
  if [[ "$TRACK" == "auto" ]]; then
    if (( CC_MAJOR >= 12 && VRAM_MB >= 28000 )); then
      TRACK="nvfp4"
    elif (( VRAM_MB >= 22000 )); then
      TRACK="ud_iq4_xs"
    else
      TRACK="iq3_xxs"
    fi
  fi
  SERVE_TRACK="${TRACK}"
fi

# Resolve shared models directory immediately (auto-reuses existing ./models or ~/.qwen4_fast/models!)
RESOLVE_ARGS=(--track "${TRACK}" --resolve-only)
[[ -n "${MODELS_DIR}" ]] && RESOLVE_ARGS+=(--models-dir "${MODELS_DIR}")
RES_JSON=$(python3 tools/download_weights.py "${RESOLVE_ARGS[@]}")
MODELS_DIR=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["models_dir"])' "${RES_JSON}")
ALREADY_CACHED=$(python3 -c 'import json,sys; print("1" if json.loads(sys.argv[1])["cached"] else "0")' "${RES_JSON}")
if [[ "${ALREADY_CACHED}" == "1" ]]; then
  echo "  Track  : ${TRACK} · Cache: ${MODELS_DIR} (already downloaded ✓)"
else
  echo "  Track  : ${TRACK} · Cache: ${MODELS_DIR} (shared across all projects)"
fi

# ----------------------------------------------------------------------------
# Step 1 (Up Front ~8s!): Collect client/project/phone choices & install CLI tool FIRST!
# ----------------------------------------------------------------------------
CHOICES_FILE=""
if (( SERVE == 1 )); then
  mkdir -p "${HOME}/.qwen4_fast"
  CHOICES_FILE="${HOME}/.qwen4_fast/pending_choices.json"
  COLLECT_ARGS=(--collect-choices "${CHOICES_FILE}" --harness "${HARNESS}")
  [[ -n "${PROJECT_NAME}" ]] && COLLECT_ARGS+=(--project "${PROJECT_NAME}")
  (( PHONE == 1 )) && COLLECT_ARGS+=(--phone)
  python3 tools/scaffold.py "${COLLECT_ARGS[@]}"
fi

# ----------------------------------------------------------------------------
# Step 2: Lightweight Python deps + Verified Prebuilt Binary (with auto-upgrade & .prev swap)
# ----------------------------------------------------------------------------
echo ""
echo "[1/3] Setting up lightweight Python runtime & native engine binary..."
setup_python_env

INSTALLED_TAG="$(read_state_binary_tag)"

if (( IS_MAC_ARM == 1 )); then
  TARGET_BIN="qwen4_fast_metal"
  ASSET_NAME="qwen4_fast-macos-arm64.tar.gz"
  NEED_BIN=0
  IS_UPGRADE=0
  LATEST_TAG=""

  if (( BUILD_FROM_SOURCE == 1 )); then
    NEED_BIN=1
  elif [[ ! -x "./${TARGET_BIN}" ]]; then
    NEED_BIN=1
    LATEST_TAG="$(resolve_latest_release_tag)"
  else
    LATEST_TAG="$(resolve_latest_release_tag)"
    if (( FORCE_UPGRADE == 1 )); then
      NEED_BIN=1
      IS_UPGRADE=1
      echo "  Forcing binary upgrade for ./${TARGET_BIN} (${INSTALLED_TAG:-untracked} -> ${LATEST_TAG:-latest})..."
    elif [[ -z "${LATEST_TAG}" ]]; then
      echo "  ✓ Reusing existing ./${TARGET_BIN}${INSTALLED_TAG:+ (${INSTALLED_TAG})} (offline / release check skipped)"
    elif [[ "${INSTALLED_TAG}" == "${LATEST_TAG}" ]]; then
      echo "  ✓ Up to date: ./${TARGET_BIN} (${INSTALLED_TAG})"
    else
      NEED_BIN=1
      IS_UPGRADE=1
      echo "  New release available for ./${TARGET_BIN}: ${INSTALLED_TAG:-untracked} -> ${LATEST_TAG}"
    fi
  fi

  if (( NEED_BIN == 1 )); then
    GOT_BIN=0
    if (( BUILD_FROM_SOURCE == 0 )); then
      echo "  Fetching prebuilt macOS arm64 Metal 3.1 binary (${LATEST_TAG:-latest})..."
      if install_prebuilt_archive "${LATEST_TAG}" "${ASSET_NAME}" "${TARGET_BIN}" "qwen4_fast_metal"; then
        GOT_BIN=1
        if (( IS_UPGRADE == 1 )); then
          echo "  ✓ Upgraded ./${TARGET_BIN} -> ${LATEST_TAG:-latest} (previous binary backed up as ./${TARGET_BIN}.prev)"
        else
          echo "  ✓ Ready: ./${TARGET_BIN} (${LATEST_TAG:-latest}, prebuilt)"
        fi
      elif (( IS_UPGRADE == 1 && FORCE_UPGRADE == 0 )); then
        echo "  ⚠ Could not download ${LATEST_TAG:-latest}; keeping existing ./${TARGET_BIN}." >&2
        GOT_BIN=1
      elif (( IS_UPGRADE == 1 && FORCE_UPGRADE == 1 )); then
        echo "ERROR: --force-upgrade requested, but failed to download ${ASSET_NAME}." >&2
        exit 1
      fi
    fi
    if (( GOT_BIN == 0 )); then
      if xcode-select -p >/dev/null 2>&1; then
        echo "  Compiling native arm64 Metal 3.1 engine (qwen4_fast_metal)..."
        backup_existing_binary "qwen4_fast_metal"
        make -f Makefile.metal
        write_state_binary_tag "local-source"
      else
        echo "ERROR: Prebuilt binary unavailable and Xcode Command Line Tools not installed." >&2
        echo "  Run: xcode-select --install" >&2
        exit 1
      fi
    fi
  fi
else
  TARGET_BIN="qwen4_fast_iq"
  [[ "${TRACK}" == "nvfp4" ]] && TARGET_BIN="qwen4_fast"
  ASSET_NAME="qwen4_fast-linux-x86_64.tar.gz"
  HAS_PREBUILT_ARCH=0
  [[ "$(uname -m)" == "x86_64" ]] && HAS_PREBUILT_ARCH=1

  NEED_BIN=0
  IS_UPGRADE=0
  LATEST_TAG=""

  if (( BUILD_FROM_SOURCE == 1 )); then
    NEED_BIN=1
  elif [[ ! -x "./${TARGET_BIN}" ]]; then
    NEED_BIN=1
    if (( HAS_PREBUILT_ARCH == 1 )); then
      LATEST_TAG="$(resolve_latest_release_tag)"
    fi
  elif (( HAS_PREBUILT_ARCH == 1 )); then
    LATEST_TAG="$(resolve_latest_release_tag)"
    if (( FORCE_UPGRADE == 1 )); then
      NEED_BIN=1
      IS_UPGRADE=1
      echo "  Forcing binary upgrade for ./${TARGET_BIN} (${INSTALLED_TAG:-untracked} -> ${LATEST_TAG:-latest})..."
    elif [[ -z "${LATEST_TAG}" ]]; then
      echo "  ✓ Reusing existing ./${TARGET_BIN}${INSTALLED_TAG:+ (${INSTALLED_TAG})} (offline / release check skipped)"
    elif [[ "${INSTALLED_TAG}" == "${LATEST_TAG}" ]]; then
      echo "  ✓ Up to date: ./${TARGET_BIN} (${INSTALLED_TAG})"
    else
      NEED_BIN=1
      IS_UPGRADE=1
      echo "  New release available for ./${TARGET_BIN}: ${INSTALLED_TAG:-untracked} -> ${LATEST_TAG}"
    fi
  else
    echo "  ✓ Reusing existing ./${TARGET_BIN}${INSTALLED_TAG:+ (${INSTALLED_TAG})}"
  fi

  if (( NEED_BIN == 1 )); then
    GOT_BIN=0
    if (( BUILD_FROM_SOURCE == 0 && HAS_PREBUILT_ARCH == 1 )); then
      echo "  Fetching prebuilt Linux CUDA fatbin (${TARGET_BIN}, ${LATEST_TAG:-latest})..."
      if install_prebuilt_archive "${LATEST_TAG}" "${ASSET_NAME}" "${TARGET_BIN}" "qwen4_fast_iq" "qwen4_fast"; then
        GOT_BIN=1
        if (( IS_UPGRADE == 1 )); then
          echo "  ✓ Upgraded ./${TARGET_BIN} -> ${LATEST_TAG:-latest} (previous binary backed up as ./${TARGET_BIN}.prev)"
        else
          echo "  ✓ Ready: ./${TARGET_BIN} (${LATEST_TAG:-latest}, prebuilt multi-arch CUDA)"
        fi
      elif (( IS_UPGRADE == 1 && FORCE_UPGRADE == 0 )); then
        echo "  ⚠ Could not download ${LATEST_TAG:-latest}; keeping existing ./${TARGET_BIN}." >&2
        GOT_BIN=1
      elif (( IS_UPGRADE == 1 && FORCE_UPGRADE == 1 )); then
        echo "ERROR: --force-upgrade requested, but failed to download ${ASSET_NAME}." >&2
        exit 1
      fi
    fi
    if (( GOT_BIN == 0 )); then
      if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: Prebuilt binary unavailable for $(uname -m) and nvcc not found. Install CUDA Toolkit 12.8+." >&2
        exit 1
      fi
      if [[ "${TRACK}" == "nvfp4" ]]; then
        echo "  Compiling qwen4_fast for Blackwell sm_120a..."
        backup_existing_binary "qwen4_fast"
        nvcc -O3 -std=c++17 -Icsrc -gencode=arch=compute_120a,code=sm_120a --use_fast_math \
          -Xcompiler -fopenmp -lineinfo csrc/engine.cu -o qwen4_fast.new -lcudart
        mv -f qwen4_fast.new qwen4_fast
      else
        echo "  Compiling qwen4_fast_iq for sm_${SM_NUM}..."
        backup_existing_binary "qwen4_fast_iq"
        nvcc -O3 -std=c++17 -Icsrc --use_fast_math \
          -gencode "arch=compute_${SM_NUM},code=sm_${SM_NUM}" \
          csrc/engine_iq.cu -lcublas -o qwen4_fast_iq.new
        mv -f qwen4_fast_iq.new qwen4_fast_iq
      fi
      write_state_binary_tag "local-source"
    fi
  fi

  # Ensure libcublas.so.12 / libcudart.so.12 are resolvable even without system CUDA Toolkit
  if [[ -x "./${TARGET_BIN}" ]] && command -v ldd >/dev/null 2>&1 && ldd "./${TARGET_BIN}" 2>/dev/null | grep -q "libcublas.*not found"; then
    echo "  Installing lightweight CUDA runtime wheels (nvidia-cublas-cu12) into Python runtime..."
    "${PY_BIN}" -m pip install -q --prefer-binary nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 2>/dev/null || true
  fi
fi

# ----------------------------------------------------------------------------
# Step 3: Zero-double-download resumable weights with aggregate GiB / MB/s / ETA!
# ----------------------------------------------------------------------------
echo ""
echo "[2/3] Checking & downloading pre-packed ${TRACK} weights..."
DL_ARGS=(--repo "${HF_REPO}" --track "${TRACK}" --models-dir "${MODELS_DIR}")
(( IS_MAC_ARM == 1 )) && DL_ARGS+=(--apple-silicon)
"${PY_BIN}" tools/download_weights.py "${DL_ARGS[@]}"
if (( IS_MAC_ARM == 1 )) && command -v tmutil >/dev/null 2>&1; then
  tmutil addexclusion "${MODELS_DIR}" 2>/dev/null || true
fi

# Install convenient Day-2 `qwen4` CLI command
"${PY_BIN}" tools/scaffold.py --install-shim >/dev/null 2>&1 || true

# ----------------------------------------------------------------------------
# Step 4: Launch chosen harness (when --serve) OR run live-streaming parity bench!
# ----------------------------------------------------------------------------
if (( SERVE == 1 )); then
  echo ""
  echo "[3/3] Booting local server & launching your selected client..."
  APPLY_ARGS=(
    --models-dir "${MODELS_DIR}"
    --track "${SERVE_TRACK}"
    "${PREC_FLAG}"
    --host "${SERVE_HOST}"
    --port "${SERVE_PORT}"
  )
  [[ -n "${CHOICES_FILE}" && -f "${CHOICES_FILE}" ]] && APPLY_ARGS+=(--apply-choices "${CHOICES_FILE}")
  exec "${PY_BIN}" tools/scaffold.py "${APPLY_ARGS[@]}"
fi

if (( SKIP_RUN == 0 || RUN_BENCH == 1 )); then
  echo ""
  echo "[3/3] Running verification benchmark (streaming live output)..."
  if (( IS_MAC_ARM == 1 )); then
    "${PY_BIN}" tools/bench_iq_3090_4070.py \
      --bin ./qwen4_fast_metal \
      --model "${MODELS_DIR}/iq3_xxs/qwen4_iq.q4iq" \
      --ple-gguf "${MODELS_DIR}/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
      --dflash "${MODELS_DIR}/iq3_xxs/dflash2_q4.q4iq" \
      --expert-profile profiles/expert_profile_q4ep.bin \
      --tokenizer "${MODELS_DIR}/tokenizer-compat" \
      --mode both --max-seq "${MAX_SEQ}" --kv "${KV_MODE}" --profile-step
  elif [[ "${TRACK}" == "nvfp4" ]]; then
    ./qwen4_fast \
      --model "${MODELS_DIR}/nvfp4/qwen4_gpu.q4b" \
      --dflash "${MODELS_DIR}/nvfp4/dflash2.q4b" \
      --ple-dir "${MODELS_DIR}/nvfp4/ple_fp8" \
      "${PREC_FLAG}" --profile
    "${PY_BIN}" tools/eval_engine.py 256 --quick "${PREC_FLAG}" \
      --bin ./qwen4_fast \
      --tokenizer "${MODELS_DIR}/tokenizer-compat" \
      --model "${MODELS_DIR}/nvfp4/qwen4_gpu.q4b" \
      --dflash "${MODELS_DIR}/nvfp4/dflash2.q4b" \
      --ple-dir "${MODELS_DIR}/nvfp4/ple_fp8"
  else
    EXTRA_ARGS=()
    if [[ "${TRACK}" == "ud_iq4_xs" ]]; then
      MODEL_FILE="${MODELS_DIR}/ud_iq4_xs/qwen4_ud_iq4xs.q4iq"
      if (( VRAM_MB >= 32000 )); then
        KV_MODE="bf16"
      else
        KV_MODE="int8"
      fi
    else
      MODEL_FILE="${MODELS_DIR}/iq3_xxs/qwen4_iq.q4iq"
      if (( VRAM_MB >= 22000 )); then
        KV_MODE="bf16"
        BENCH_SEQ=65536
      elif (( VRAM_MB >= 15000 )); then
        KV_MODE="int8"
        BENCH_SEQ=65536
      elif (( VRAM_MB >= 11000 )); then
        KV_MODE="int8"
        BENCH_SEQ=65536
        EXTRA_ARGS=(--expert-profile profiles/expert_profile_q4ep.bin)
        echo "  12 GB tier detected: enabling hot-VRAM expert profile (11.63 GiB VRAM)."
      else
        KV_MODE="int8"
        BENCH_SEQ=32768
        EXTRA_ARGS=(--expert-profile profiles/expert_profile_q4ep.bin)
        echo "  8 GB tier detected: enabling hot-VRAM/cold-UVA expert profile + 32K INT8 KV."
      fi
    fi
    "${PY_BIN}" tools/bench_iq_3090_4070.py \
      --bin ./qwen4_fast_iq \
      --model "${MODEL_FILE}" \
      --ple-gguf "${MODELS_DIR}/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
      --dflash "${MODELS_DIR}/iq3_xxs/dflash2_q4.q4iq" \
      --tokenizer "${MODELS_DIR}/tokenizer-compat" \
      --mode both --max-seq "${BENCH_SEQ:-65536}" --kv "${KV_MODE}" --profile-step \
      "${EXTRA_ARGS[@]}"
  fi
fi

echo ""
echo "=== Deploy complete! ==="
echo "Start coding (OpenCode / Browser Chat UI / Phone QR) anytime with:"
echo "  qwen4   (or: ${PY_BIN} tools/scaffold.py --models-dir \"${MODELS_DIR}\" --track \"${SERVE_TRACK}\" ${PREC_FLAG} --port ${SERVE_PORT})"
