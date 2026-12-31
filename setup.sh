#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$REPO_ROOT/.venv"
VENV_PY="$VENV_DIR/bin/python"

# Ensure common user/Homebrew binary paths are on PATH (especially on macOS)
for d in "$HOME/.local/bin" "$HOME/.cargo/bin" /opt/homebrew/bin /usr/local/bin; do
  if [ -d "$d" ] && [[ ":$PATH:" != *":$d:"* ]]; then
    export PATH="$d:$PATH"
  fi
done

chmod +x "$REPO_ROOT/setup.sh" "$REPO_ROOT/native_host/mynaread_launcher.sh" "$REPO_ROOT/native_host/install_native_host.sh" 2>/dev/null || true

# Handle --uninstall cleanly outside .venv
for arg in "$@"; do
  if [ "$arg" = "--uninstall" ]; then
    echo "[MynaRead] Uninstalling MynaRead..."
    if [ -x "$VENV_PY" ]; then
      "$VENV_PY" "$REPO_ROOT/native_host/mynaread_launcher.py" --uninstall || true
    elif command -v python3 >/dev/null 2>&1; then
      python3 "$REPO_ROOT/native_host/mynaread_launcher.py" --uninstall || true
    fi
    if [ -d "$VENV_DIR" ]; then
      echo "[MynaRead] Removing .venv ..."
      rm -rf "$VENV_DIR"
    fi
    echo "[OK] Uninstalled. Saved transcripts, dictionaries, settings.json, and models were preserved."
    exit 0
  fi
done

# 1. Locate uv (install automatically if missing and curl is available)
UV_EXE=""
if command -v uv >/dev/null 2>&1; then
  UV_EXE="$(command -v uv)"
fi

if [ -z "$UV_EXE" ] && command -v curl >/dev/null 2>&1; then
  echo "[MynaRead] Installing uv (fast standalone Python manager)..."
  if curl -LsSf https://astral.sh/uv/install.sh | sh; then
    for d in "$HOME/.local/bin" "$HOME/.cargo/bin"; do
      if [ -x "$d/uv" ]; then
        UV_EXE="$d/uv"
        export PATH="$d:$PATH"
        break
      fi
    done
  fi
fi

# 2. Create project-local .venv (Python 3.11) if not already present
if [ ! -x "$VENV_PY" ] && [ -n "$UV_EXE" ]; then
  echo "[MynaRead] Creating isolated Python 3.11 environment in .venv ..."
  "$UV_EXE" venv "$VENV_DIR" --python 3.11 || true
fi

if [ ! -x "$VENV_PY" ]; then
  echo "[MynaRead] Falling back to system python3 to create .venv ..."
  if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] Neither uv nor python3 was found."
    echo "Install Python 3.11+ (e.g. 'brew install python@3.11' or 'sudo apt install python3 python3-venv') and re-run ./setup.sh."
    exit 1
  fi
  python3 -m venv "$VENV_DIR"
fi

if [ ! -x "$VENV_PY" ]; then
  echo "[ERROR] Failed to create virtual environment at $VENV_DIR"
  exit 1
fi

# 3. Run cross-platform setup inside .venv
if [ -n "$UV_EXE" ]; then
  export MYNAREAD_UV="$UV_EXE"
fi
exec "$VENV_PY" "$REPO_ROOT/setup_mynaread.py" "$@"
