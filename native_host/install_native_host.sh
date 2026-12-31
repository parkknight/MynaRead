#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
chmod +x "$SCRIPT_DIR/mynaread_launcher.sh" "$SCRIPT_DIR/install_native_host.sh"

PYTHON_EXE=""
if [ -n "${MYNAREAD_PYTHON:-}" ] && [ -x "${MYNAREAD_PYTHON}" ]; then
  PYTHON_EXE="${MYNAREAD_PYTHON}"
fi

if [ -z "$PYTHON_EXE" ]; then
  for cand in \
    "$REPO_ROOT/.venv/bin/python" \
    "$HOME/miniconda3/envs/mynaread/bin/python" \
    "$HOME/anaconda3/envs/mynaread/bin/python" \
    "$HOME/miniforge3/envs/mynaread/bin/python" \
    "$HOME/mambaforge/envs/mynaread/bin/python" \
    "$HOME/.conda/envs/mynaread/bin/python" \
    "/opt/homebrew/Caskroom/miniconda/base/envs/mynaread/bin/python" \
    "/opt/homebrew/Caskroom/miniforge/base/envs/mynaread/bin/python"
  do
    if [ -x "$cand" ]; then
      PYTHON_EXE="$cand"
      break
    fi
  done
fi

if [ -z "$PYTHON_EXE" ]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_EXE="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_EXE="$(command -v python)"
  else
    echo "[ERROR] Python executable not found."
    echo "Run ./setup.sh first, or set MYNAREAD_PYTHON."
    exit 1
  fi
fi

"$PYTHON_EXE" "$SCRIPT_DIR/mynaread_launcher.py" --install "$@"
