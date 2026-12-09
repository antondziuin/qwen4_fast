#!/usr/bin/env bash
# True 1-line installer for qwen4_fast + OpenCode (Linux CUDA + macOS Apple Silicon Metal):
#   curl -fsSL https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/install.sh | bash
# Wrapped in main() so piped `curl | bash` is truncation-safe.

main() {
  set -euo pipefail

  local repo_url="${QWEN4_REPO_URL:-https://github.com/chenwainuo/qwen4_fast.git}"
  local install_dir="${QWEN4_DIR:-${HOME}/qwen4_fast}"

  echo ""
  echo "=== qwen4_fast 1-Line Installer ==="

  if ! command -v git >/dev/null 2>&1; then
    echo "ERROR: git is required. Install git and re-run." >&2
    exit 1
  fi

  if [[ -d "${install_dir}/.git" ]]; then
    echo "  Updating existing install in ${install_dir}..."
    git -C "${install_dir}" pull --ff-only -q 2>/dev/null || true
  else
    echo "  Cloning qwen4_fast into ${install_dir}..."
    git clone --depth 1 -q "${repo_url}" "${install_dir}"
  fi

  cd "${install_dir}"

  # Reattach controlling terminal when invoked via `curl ... | bash` so interactive setup & OpenCode TUI work cleanly!
  if [[ ! -t 0 ]] && [[ -r /dev/tty ]]; then
    exec bash deploy.sh --serve "$@" </dev/tty
  else
    exec bash deploy.sh --serve "$@"
  fi
}

main "$@"
