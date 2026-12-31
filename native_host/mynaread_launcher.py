"""
MynaRead — Chrome Native Messaging Launcher

Allows the MynaRead Bridge Chrome extension to silently start mynaread.py
on Windows, macOS, and Linux with a single click when the local server is
not already running.

==============================================================================
EXTENSION ID and CHROME WEB STORE (CWS) SETUP
==============================================================================
Chrome requires an exact 32-letter extension ID (characters a–p) inside the
Native Messaging host manifest's `allowed_origins` list (wildcards are NOT
allowed).

1. Unpacked development (no Web Store yet):
   - Open chrome://extensions (Developer mode ON) and copy the ID shown on the
     MynaRead Bridge card.
   - Pass it when running install_native_host.bat (Windows) or
     install_native_host.sh (macOS/Linux), or put it in
     DEFAULT_ALLOWED_EXTENSION_IDS below.
   - Tip: Unpacked IDs change if you move the folder or install on another PC.
     For GitHub-only distribution, you can pin a fixed ID by adding a public
     "key" field to mynaread-extension/manifest.json.

2. Chrome Web Store (CWS) publishing:
   - Upload your first ZIP to the Chrome Web Store Developer Dashboard (Draft
     or Unlisted is fine). Google assigns a permanent 32-letter CWS ID and
     public key (Package -> View public key).
   - Put that permanent CWS ID into DEFAULT_ALLOWED_EXTENSION_IDS below (and
     into ALLOWED_EXTENSION_IDS in mynaread.py).
   - For local unpacked testing with the same ID, temporarily add the matching
     "key" field to your local manifest.json. Remember to REMOVE "key" before
     uploading a new ZIP to CWS (Google rejects packages containing "key").

Usage:
  (called by Chrome)  mynaread_launcher.bat (Win) / mynaread_launcher.sh (macOS/Linux)
  (one-time setup)    python mynaread_launcher.py --install
  (remove setup)      python mynaread_launcher.py --uninstall
==============================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

HOST_NAME = "com.mynaread.launcher"
DEFAULT_PORT = 8765

# Permanent Chrome Web Store ID for MynaRead Bridge.
DEFAULT_ALLOWED_EXTENSION_IDS: list[str] = [
    "bpokcgkfgidpcabgifnlhkcjimeimloj",
]

HOST_DIR = Path(__file__).resolve().parent
REPO_ROOT = HOST_DIR.parent
SCRIPT_PATH = REPO_ROOT / "mynaread.py"
SETTINGS_FILE = REPO_ROOT / "settings.json"
WRAPPER_BAT = HOST_DIR / "mynaread_launcher.bat"
WRAPPER_SH = HOST_DIR / "mynaread_launcher.sh"
MANIFEST_PATH = HOST_DIR / f"{HOST_NAME}.json"
LOGS_DIR = REPO_ROOT / "logs"

_EXT_ID_RE = re.compile(r"^[a-p]{32}$")
_MAX_MSG_BYTES = 1024 * 1024

_REG_PATHS = (
    rf"Software\Google\Chrome\NativeMessagingHosts\{HOST_NAME}",
    rf"Software\Microsoft\Edge\NativeMessagingHosts\{HOST_NAME}",
)


def _posix_manifest_targets() -> list[Path]:
    """Return user-level NativeMessagingHosts manifest paths for macOS or Linux."""
    home = Path.home()
    if sys.platform == "darwin":
        base = home / "Library" / "Application Support"
        browser_dirs = [
            (base / "Google" / "Chrome", True),
            (base / "Chromium", False),
            (base / "Microsoft Edge", False),
            (base / "BraveSoftware" / "Brave-Browser", False),
        ]
    else:
        cfg = Path(os.environ.get("XDG_CONFIG_HOME") or (home / ".config"))
        browser_dirs = [
            (cfg / "google-chrome", True),
            (cfg / "chromium", False),
            (cfg / "microsoft-edge", False),
            (cfg / "BraveSoftware" / "Brave-Browser", False),
        ]

    targets: list[Path] = []
    for browser_dir, always_include in browser_dirs:
        if always_include or browser_dir.exists():
            targets.append(browser_dir / "NativeMessagingHosts" / f"{HOST_NAME}.json")
    return targets


def _all_posix_manifest_targets() -> list[Path]:
    """Return all known POSIX manifest locations (used by --uninstall)."""
    home = Path.home()
    if sys.platform == "darwin":
        base = home / "Library" / "Application Support"
        dirs = [
            base / "Google" / "Chrome",
            base / "Chromium",
            base / "Microsoft Edge",
            base / "BraveSoftware" / "Brave-Browser",
        ]
    else:
        cfg = Path(os.environ.get("XDG_CONFIG_HOME") or (home / ".config"))
        dirs = [
            cfg / "google-chrome",
            cfg / "chromium",
            cfg / "microsoft-edge",
            cfg / "BraveSoftware" / "Brave-Browser",
        ]
    return [d / "NativeMessagingHosts" / f"{HOST_NAME}.json" for d in dirs]


def is_valid_ext_id(raw: str) -> bool:
    return bool(_EXT_ID_RE.fullmatch(raw.strip().lower()))


def read_configured_port() -> int:
    if SETTINGS_FILE.is_file():
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            p = int(data.get("port", DEFAULT_PORT))
            if 1024 <= p <= 65535:
                return p
        except Exception:
            pass
    return DEFAULT_PORT


def is_server_running(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.6) as resp:
            return resp.status == 200
    except Exception:
        return False


def _read_exact(stream: Any, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        data = stream.read(remaining)
        if not data:
            return b""
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)


def read_native_message() -> dict[str, Any] | None:
    raw_len = _read_exact(sys.stdin.buffer, 4)
    if len(raw_len) < 4:
        return None
    msg_len = struct.unpack("<I", raw_len)[0]
    if msg_len == 0 or msg_len > _MAX_MSG_BYTES:
        return None
    raw_body = _read_exact(sys.stdin.buffer, msg_len)
    if len(raw_body) < msg_len:
        return None
    parsed = json.loads(raw_body.decode("utf-8"))
    return parsed if isinstance(parsed, dict) else None


def send_native_message(payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<I", len(encoded)))
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()


def spawn_server() -> dict[str, Any]:
    if not SCRIPT_PATH.is_file():
        return {"ok": False, "error": f"Could not find {SCRIPT_PATH.name}"}

    port = read_configured_port()
    if is_server_running(port):
        return {"ok": True, "already_running": True, "port": port}

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["MYNAREAD_LOG_DIR"] = str(LOGS_DIR)
    if sys.platform == "darwin":
        extra_bins = ["/opt/homebrew/bin", "/usr/local/bin", "/Applications/Tailscale.app/Contents/MacOS"]
        cur_path = env.get("PATH", "")
        parts = cur_path.split(os.pathsep) if cur_path else []
        for b in reversed(extra_bins):
            if b not in parts and os.path.isdir(b):
                parts.insert(0, b)
        env["PATH"] = os.pathsep.join(parts)
    elif sys.platform.startswith("linux"):
        nvidia_root = Path(sys.prefix) / "lib"
        nvidia_libs = [str(p) for p in nvidia_root.glob("python*/site-packages/nvidia/*/lib") if p.is_dir()]
        if nvidia_libs:
            cur_ld = env.get("LD_LIBRARY_PATH", "")
            ld_parts = [p for p in cur_ld.split(os.pathsep) if p]
            for d in reversed(nvidia_libs):
                if d not in ld_parts:
                    ld_parts.insert(0, d)
            env["LD_LIBRARY_PATH"] = os.pathsep.join(ld_parts)

    popen_kwargs: dict[str, Any] = {
        "cwd": str(REPO_ROOT),
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        # Hide console window and detach process group so Chrome's Native Messaging pipes never block/hang
        popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    try:
        subprocess.Popen(
            [sys.executable, str(SCRIPT_PATH), "--backend", "extension", "--log-dir", str(LOGS_DIR)],
            **popen_kwargs,
        )
    except Exception as exc:
        try:
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            from core.rotating_log import RotatingLogStream

            stream = RotatingLogStream(LOGS_DIR)
            try:
                stream.write(f"[launcher] Failed to start server: {exc}\n")
            finally:
                stream.close()
        except Exception:
            pass
        return {"ok": False, "error": str(exc)}

    return {"ok": True, "started": True, "port": port}


def run_native_host() -> int:
    try:
        msg = read_native_message()
        if not msg:
            return 0
        action = str(msg.get("action") or "").strip().lower()
        if action == "start":
            send_native_message(spawn_server())
        elif action == "status":
            port = read_configured_port()
            send_native_message({"ok": True, "running": is_server_running(port), "port": port})
        else:
            send_native_message({"ok": False, "error": f"Unknown action: {action}"})
    except Exception as exc:
        try:
            send_native_message({"ok": False, "error": str(exc)})
        except Exception:
            pass
    return 0


def install_host(cli_ext_ids: list[str], non_interactive: bool = False) -> int:
    cli_ids = [s.strip().lower() for s in cli_ext_ids if s.strip()]
    default_ids = [s.strip().lower() for s in DEFAULT_ALLOWED_EXTENSION_IDS if s.strip()]

    if cli_ids:
        ext_ids = cli_ids
    elif default_ids:
        if non_interactive or not sys.stdin.isatty():
            ext_ids = default_ids
        else:
            print("Chrome extension ID for MynaRead Bridge:")
            print(f"  Default (Chrome Web Store): {', '.join(default_ids)}")
            print("  - If you installed from the Chrome Web Store, just press Enter.")
            print("  - If you loaded an unpacked/dev build, paste its 32-letter ID")
            print("    from chrome://extensions (Developer mode ON).")
            entered = input(f"> [{', '.join(default_ids)}] ").strip().lower()
            if entered:
                ext_ids = [part.strip() for part in entered.split(",") if part.strip()]
            else:
                ext_ids = default_ids
    else:
        if non_interactive or not sys.stdin.isatty():
            print("[ERROR] No default Chrome extension ID configured and running non-interactively.")
            return 1
        print("Enter your 32-letter MynaRead Bridge extension ID")
        print("(find it at chrome://extensions with Developer mode ON):")
        entered = input("> ").strip().lower()
        ext_ids = [part.strip() for part in entered.split(",") if part.strip()] if entered else []

    valid_ids = [eid for eid in ext_ids if is_valid_ext_id(eid)]
    if not valid_ids:
        print("[ERROR] No valid 32-letter extension ID provided (characters a-p only).")
        return 1

    if os.name == "nt":
        if not WRAPPER_BAT.is_file():
            print(f"[ERROR] Missing wrapper script: {WRAPPER_BAT}")
            return 1
        wrapper_path = WRAPPER_BAT
    else:
        if not WRAPPER_SH.is_file():
            print(f"[ERROR] Missing wrapper script: {WRAPPER_SH}")
            return 1
        try:
            WRAPPER_SH.chmod(WRAPPER_SH.stat().st_mode | 0o111)
        except OSError:
            pass
        wrapper_path = WRAPPER_SH

    manifest = {
        "name": HOST_NAME,
        "description": "Starts the local MynaRead caption server from the MynaRead Bridge extension.",
        "path": str(wrapper_path),
        "type": "stdio",
        "allowed_origins": [f"chrome-extension://{eid}/" for eid in valid_ids],
    }
    manifest_text = json.dumps(manifest, indent=2) + "\n"

    if os.name == "nt":
        MANIFEST_PATH.write_text(manifest_text, encoding="utf-8")

        import winreg

        for reg_path in _REG_PATHS:
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, reg_path) as key:
                winreg.SetValueEx(key, "", 0, winreg.REG_SZ, str(MANIFEST_PATH))

        print(f"\n[OK] Registered Native Messaging host: {HOST_NAME}")
        print(f"     Manifest : {MANIFEST_PATH}")
    else:
        targets = _posix_manifest_targets()
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(manifest_text, encoding="utf-8")
        print(f"\n[OK] Registered Native Messaging host: {HOST_NAME}")
        for target in targets:
            print(f"     Manifest : {target}")

    print(f"     Origins  : {', '.join(manifest['allowed_origins'])}")
    print("\nNote: Make sure 'nativeMessaging' is enabled in your extension (reload it if needed).")
    return 0


def uninstall_host() -> int:
    if os.name == "nt":
        import winreg

        for reg_path in _REG_PATHS:
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, reg_path)
                print(f"[OK] Removed HKCU\\{reg_path}")
            except FileNotFoundError:
                pass

        if MANIFEST_PATH.is_file():
            MANIFEST_PATH.unlink()
            print(f"[OK] Deleted {MANIFEST_PATH}")
    else:
        for target in _all_posix_manifest_targets():
            if target.is_file():
                target.unlink()
                print(f"[OK] Deleted {target}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MynaRead Chrome Native Messaging launcher")
    parser.add_argument("--install", action="store_true", help="Register native host for Chrome/Edge")
    parser.add_argument("--uninstall", action="store_true", help="Remove native host registration")
    parser.add_argument(
        "--ext-id",
        action="append",
        default=[],
        help="32-letter Chrome extension ID to allow (repeatable)",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Non-interactive mode (accept default Chrome Web Store extension ID)",
    )
    args = parser.parse_args()

    if args.install:
        return install_host(args.ext_id, non_interactive=args.yes)
    if args.uninstall:
        return uninstall_host()
    return run_native_host()


if __name__ == "__main__":
    raise SystemExit(main())