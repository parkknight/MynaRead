#!/usr/bin/env bash
set -euo pipefail

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

if [ "$(uname -s)" = "Darwin" ]; then
  for d in /opt/homebrew/bin /usr/local/bin; do
    if [ -d "$d" ] && [[ ":$PATH:" != *":$d:"* ]]; then
      export PATH="$d:$PATH"
    fi
  done
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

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
    echo "[ERROR] Python executable not found." >&2
    exit 1
  fi
fi

# On Linux, expose pip-installed NVIDIA CUDA shared libs if present inside the env
if [ "$(uname -s)" = "Linux" ]; then
  ENV_PREFIX="$(cd "$(dirname "$PYTHON_EXE")/.." && pwd)"
  for nv_lib in "$ENV_PREFIX"/lib/python*/site-packages/nvidia/*/lib; do
    if [ -d "$nv_lib" ] && [[ ":${LD_LIBRARY_PATH:-}:" != *":$nv_lib:"* ]]; then
      export LD_LIBRARY_PATH="$nv_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
  done
fi

exec "$PYTHON_EXE" -u "$SCRIPT_DIR/mynaread_launcher.py"
