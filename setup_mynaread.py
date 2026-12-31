"""
MynaRead — Cross-Platform Tier 1 Setup Script (Windows, macOS, Linux)

Normally invoked via:
  Windows     : setup.bat
  macOS/Linux : ./setup.sh

Can also be run directly inside an existing Python environment:
  python setup_mynaread.py [--cuda | --cpu] [--skip-models] [--ext-id <id>] [--yes]
"""

from __future__ import annotations

import argparse
import ctypes.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
REQUIREMENTS_CORE = REPO_ROOT / "requirements.txt"
REQUIREMENTS_CUDA = REPO_ROOT / "requirements-cuda.txt"
NATIVE_LAUNCHER = REPO_ROOT / "native_host" / "mynaread_launcher.py"

SHERPA_CUDA_SPEC = "sherpa-onnx==2.0.4+cuda12.cudnn9"
SHERPA_CUDA_FIND_LINKS = "https://k2-fsa.github.io/sherpa/onnx/cuda.html"
# onnxruntime-gpu >= 1.27 switched default PyPI wheels to CUDA 13; pin <1.27 for CUDA 12 + cuDNN 9
ORT_CUDA12_SPEC = "onnxruntime-gpu>=1.19,<1.27"


def _ensure_macos_paths() -> None:
    if sys.platform != "darwin":
        return
    extra = ["/opt/homebrew/bin", "/usr/local/bin", "/Applications/Tailscale.app/Contents/MacOS"]
    cur = os.environ.get("PATH", "")
    parts = [p for p in cur.split(os.pathsep) if p]
    for d in reversed(extra):
        if d not in parts and os.path.isdir(d):
            parts.insert(0, d)
    os.environ["PATH"] = os.pathsep.join(parts)


def find_uv() -> str | None:
    env_uv = os.environ.get("MYNAREAD_UV", "").strip()
    if env_uv and os.path.isfile(env_uv):
        return env_uv
    found = shutil.which("uv")
    if found:
        return found
    home = Path.home()
    candidates = [
        home / ".local" / "bin" / ("uv.exe" if os.name == "nt" else "uv"),
        home / ".cargo" / "bin" / ("uv.exe" if os.name == "nt" else "uv"),
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def detect_nvidia_gpu() -> bool:
    if sys.platform == "darwin":
        return False
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            out = subprocess.check_output(
                [nvidia_smi, "-L"],
                timeout=3,
                stderr=subprocess.DEVNULL,
                text=True,
                creationflags=creationflags,
            )
            if "GPU " in out:
                return True
        except Exception:
            pass
    if sys.platform.startswith("linux") and os.path.exists("/dev/nvidia0"):
        return True
    return False


def _run_install(args: list[str], uv_bin: str | None) -> int:
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--python", sys.executable, *args]
    else:
        if subprocess.call([sys.executable, "-m", "pip", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0:
            subprocess.call([sys.executable, "-m", "ensurepip", "--upgrade"])
        cmd = [sys.executable, "-m", "pip", "install", *args]
    print(f"  > {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(REPO_ROOT))


def _run_uninstall(packages: list[str], uv_bin: str | None) -> int:
    if uv_bin:
        cmd = [uv_bin, "pip", "uninstall", "--python", sys.executable, *packages]
    else:
        cmd = [sys.executable, "-m", "pip", "uninstall", "-y", *packages]
    print(f"  > {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(REPO_ROOT))


def check_os_dependencies() -> None:
    print("\n[1/5] Checking OS dependencies...")
    if sys.platform.startswith("linux"):
        missing_required: list[str] = []
        missing_optional: list[str] = []
        if not ctypes.util.find_library("portaudio"):
            missing_required.append("portaudio (libportaudio2)")
        if not ctypes.util.find_library("sndfile"):
            missing_required.append("libsndfile (libsndfile1)")
        if not shutil.which("ffmpeg"):
            missing_optional.append("ffmpeg (only needed for Music Mode on local audio files)")

        has_picker = bool(shutil.which("zenity") or shutil.which("kdialog"))
        if not has_picker:
            try:
                import tkinter  # noqa: F401
                has_picker = True
            except Exception:
                has_picker = False
        if not has_picker:
            missing_optional.append("python3-tk or zenity (for local file Browse dialog)")

        if missing_required:
            print("  [WARN] Missing recommended Linux audio libraries:")
            for item in missing_required:
                print(f"         - {item}")
        if missing_optional:
            print("  [INFO] Optional Linux tools not found:")
            for item in missing_optional:
                print(f"         - {item}")
        if missing_required or missing_optional:
            if shutil.which("apt-get"):
                print("         Debian/Ubuntu: sudo apt install libportaudio2 libsndfile1 ffmpeg zenity")
            elif shutil.which("dnf"):
                print("         Fedora:        sudo dnf install portaudio libsndfile ffmpeg zenity")
            elif shutil.which("pacman"):
                print("         Arch:          sudo pacman -S portaudio libsndfile ffmpeg zenity")
            elif shutil.which("zypper"):
                print("         openSUSE:      sudo zypper install libportaudio2 libsndfile1 ffmpeg zenity")
        else:
            print("  [OK] Linux system libraries and ffmpeg detected.")

    elif sys.platform == "darwin":
        if shutil.which("ffmpeg"):
            print("  [OK] ffmpeg detected.")
        else:
            print("  [INFO] ffmpeg not found (optional — only needed for Music Mode on local audio files).")
            print("         Install later with: brew install ffmpeg")

    else:
        if shutil.which("ffmpeg"):
            print("  [OK] ffmpeg detected.")
        else:
            print("  [INFO] ffmpeg not found (optional — only needed for Music Mode on local audio files).")
            print("         Install later with: winget install Gyan.FFmpeg")


def _read_requirements_excluding(path: Path, excluded_names: set[str]) -> list[str]:
    specs: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        pkg_name = line.split(";", 1)[0]
        for sep in ("==", ">=", "<=", "~=", "!=", ">", "<", "["):
            pkg_name = pkg_name.split(sep, 1)[0]
        if pkg_name.strip().lower().replace("_", "-") in excluded_names:
            continue
        specs.append(line)
    return specs


def _is_package_installed(dist_name: str) -> bool:
    code = (
        "import importlib.metadata as m, sys; "
        f"m.distribution({dist_name!r}); sys.exit(0)"
    )
    return (
        subprocess.call(
            [sys.executable, "-c", code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        == 0
    )


def install_python_packages(
    want_cuda: bool,
    uv_bin: str | None,
    *,
    has_nvidia_gpu: bool = False,
) -> bool:
    print("\n[2/5] Installing core Python dependencies...")
    if not REQUIREMENTS_CORE.is_file():
        print(f"  [ERROR] Missing {REQUIREMENTS_CORE}")
        return False

    if want_cuda:
        core_specs = _read_requirements_excluding(REQUIREMENTS_CORE, {"onnxruntime"})
        rc = _run_install(core_specs, uv_bin) if core_specs else 0
    else:
        rc = _run_install(["-r", str(REQUIREMENTS_CORE)], uv_bin)
    if rc != 0:
        print("  [ERROR] Failed to install core Python packages.")
        if os.name == "nt":
            print("          If MynaRead is currently running, close it first and re-run setup.bat.")
        return False
    print("  [OK] Core Python dependencies installed.")

    if want_cuda:
        print("\n[3/5] Installing optional NVIDIA CUDA GPU add-on...")
        if REQUIREMENTS_CUDA.is_file():
            rc_cuda = _run_install(["-r", str(REQUIREMENTS_CUDA)], uv_bin)
            if rc_cuda != 0:
                print("  [WARN] Optional CUDA packages failed to install; continuing with CPU mode.")
                return True
        rc_sherpa = _run_install(
            ["--find-links", SHERPA_CUDA_FIND_LINKS, "--upgrade", SHERPA_CUDA_SPEC],
            uv_bin,
        )
        if rc_sherpa != 0:
            print("  [WARN] Could not install CUDA sherpa-onnx wheel for this platform/Python.")
            print("         Keeping CPU sherpa-onnx (Music Mode & Nemotron 3.5 will run on CPU).")

        # Replace CPU onnxruntime (pulled in by faster-whisper or earlier CPU setup) with CUDA 12 onnxruntime-gpu.
        # Force-reinstall onnxruntime-gpu when uninstalling `onnxruntime` so shared files are never stripped.
        had_cpu_ort = _is_package_installed("onnxruntime")
        if had_cpu_ort:
            _run_uninstall(["onnxruntime"], uv_bin)
            ort_args = (
                ["--reinstall-package", "onnxruntime-gpu", ORT_CUDA12_SPEC]
                if uv_bin
                else ["--force-reinstall", ORT_CUDA12_SPEC]
            )
        else:
            ort_args = [ORT_CUDA12_SPEC]
        rc_ort = _run_install(ort_args, uv_bin)
        if rc_ort != 0:
            print("  [WARN] Could not install CUDA 12 onnxruntime-gpu; restoring CPU onnxruntime.")
            _run_install(["onnxruntime>=1.19"], uv_bin)
        elif rc_sherpa == 0:
            print("  [OK] NVIDIA CUDA GPU support installed.")
    else:
        if sys.platform == "darwin":
            print("\n[3/5] Skipping NVIDIA CUDA add-on (macOS uses CPU mode).")
            print("  [INFO] CPU models and Music Mode (vocal separation on CPU) are ready out of the box.")
            print("         Models labeled CUDA are currently NVIDIA-only (Apple Silicon CoreML/Metal GPU acceleration is not enabled yet).")
        elif not has_nvidia_gpu:
            print("\n[3/5] Skipping NVIDIA CUDA add-on (no NVIDIA GPU detected — CPU mode).")
            print("  [INFO] AMD/Intel GPUs cannot run NVIDIA CUDA. CPU models and Music Mode (on CPU) work out of the box.")
            print("         Models labeled CUDA require an NVIDIA GPU on Windows or Linux.")
        else:
            print("\n[3/5] Skipping optional NVIDIA CUDA add-on (CPU mode).")
            print("  [INFO] CPU models and Music Mode (on CPU) are ready. Re-run setup with --cuda anytime for GPU models and faster Music Mode.")

    return True


def predownload_starter_models() -> None:
    print("\n[4/5] Checking starter models (Silero VAD + default CPU model)...")
    script = (
        "from core.model_manifest import ("
        "DEFAULT_MODEL, SILERO_VAD_PATH, SILERO_VAD_URL, USER_MODELS, "
        "ensure_model_files, ensure_silero_vad_onnx"
        "); "
        "print('  Starter model:', USER_MODELS[DEFAULT_MODEL]['label']); "
        "ensure_silero_vad_onnx(SILERO_VAD_PATH, SILERO_VAD_URL); "
        "ensure_model_files(USER_MODELS[DEFAULT_MODEL])"
    )
    rc = subprocess.call([sys.executable, "-c", script], cwd=str(REPO_ROOT))
    if rc == 0:
        print("  [OK] Starter models ready.")
    else:
        print("  [WARN] Could not pre-download starter models now (they will download automatically on first launch).")


def verify_imports() -> bool:
    check = (
        "import aiohttp, huggingface_hub, numpy, onnxruntime, PIL, psutil, qrcode, sherpa_onnx, sounddevice, soundfile; "
        "assert hasattr(onnxruntime, 'SessionOptions') and hasattr(onnxruntime, 'InferenceSession'), "
        "'onnxruntime installation is corrupted/empty (missing SessionOptions)'; "
        "import core.model_manifest, core.audio_pipeline, core.nemotron_onnx_backend, core.rnnt_beam_search, "
        "core.whisper_common, core.whisper_onnx_backend, "
        "core.settings_store, core.transcript_store, core.file_player, core.vocal_separator, "
        "core.dictionary_manager, core.dict_hub; "
        "print('  [OK] Verified Python imports (sherpa-onnx ' + getattr(sherpa_onnx, '__version__', 'unknown') "
        "+ ', onnxruntime ' + getattr(onnxruntime, '__version__', 'unknown') + ')')"
    )
    rc = subprocess.call([sys.executable, "-c", check], cwd=str(REPO_ROOT))
    return rc == 0


def register_native_host(ext_ids: list[str], non_interactive: bool) -> bool:
    print("\n[5/5] Registering Chrome Native Messaging host...")
    if not NATIVE_LAUNCHER.is_file():
        print(f"  [ERROR] Missing {NATIVE_LAUNCHER}")
        return False

    # Check whether a Chrome Web Store ID is already configured in mynaread_launcher.py
    sys.path.insert(0, str(NATIVE_LAUNCHER.parent))
    try:
        import mynaread_launcher  # type: ignore[import-not-found]
        has_default_ids = any(
            mynaread_launcher.is_valid_ext_id(eid)
            for eid in getattr(mynaread_launcher, "DEFAULT_ALLOWED_EXTENSION_IDS", [])
        )
    except Exception:
        has_default_ids = False

    if not ext_ids and not has_default_ids and non_interactive:
        print("  [WARN] No Chrome Web Store extension ID is configured in native_host/mynaread_launcher.py yet.")
        print("         Re-run with --ext-id <32-letter-id> or add your CWS ID to DEFAULT_ALLOWED_EXTENSION_IDS.")
        return True

    cmd = [sys.executable, str(NATIVE_LAUNCHER), "--install"]
    if non_interactive:
        cmd.append("--yes")
    for eid in ext_ids:
        cmd.extend(["--ext-id", eid])
    rc = subprocess.call(cmd, cwd=str(REPO_ROOT))
    return rc == 0


def main() -> int:
    _ensure_macos_paths()

    parser = argparse.ArgumentParser(description="MynaRead cross-platform setup")
    gpu_group = parser.add_mutually_exclusive_group()
    gpu_group.add_argument("--cuda", action="store_true", help="Install optional NVIDIA CUDA GPU add-on")
    gpu_group.add_argument("--cpu", action="store_true", help="CPU-only install (skip GPU prompt)")
    parser.add_argument("--skip-models", action="store_true", help="Do not pre-download starter ASR/VAD models")
    parser.add_argument("--skip-native-host", action="store_true", help="Do not register Chrome Native Messaging host")
    parser.add_argument("--ext-id", action="append", default=[], help="Optional 32-letter extension ID override")
    parser.add_argument("-y", "--yes", action="store_true", help="Non-interactive mode (use defaults)")
    parser.add_argument("--uninstall", action="store_true", help="Unregister Chrome Native Messaging host")
    args = parser.parse_args()

    if args.uninstall:
        if NATIVE_LAUNCHER.is_file():
            return subprocess.call([sys.executable, str(NATIVE_LAUNCHER), "--uninstall"], cwd=str(REPO_ROOT))
        return 0

    print("=" * 60)
    print("  MynaRead — Setup")
    print("=" * 60)
    print(f"  Python : {sys.executable} ({sys.version.split()[0]})")
    uv_bin = find_uv()
    print(f"  Tool   : {'uv (' + uv_bin + ')' if uv_bin else 'pip'}")

    check_os_dependencies()

    has_nvidia_gpu = detect_nvidia_gpu()
    want_cuda = False
    if args.cuda:
        if sys.platform == "darwin":
            print("\n  [INFO] --cuda ignored on macOS: NVIDIA CUDA is not supported on Apple hardware.")
            print("         Installing in CPU mode (CPU models and Music Mode on CPU work out of the box;")
            print("         Apple Silicon CoreML/Metal GPU acceleration is not enabled yet).")
        else:
            if not has_nvidia_gpu:
                print("\n  [WARN] No NVIDIA GPU detected (AMD/Intel GPUs cannot run NVIDIA CUDA).")
                print("         Installing CUDA packages as requested via --cuda, but CUDA models require an NVIDIA GPU.")
                print("         CPU models and Music Mode (CPU fallback) will still work without CUDA.")
            want_cuda = True
    elif not args.cpu and sys.platform != "darwin" and has_nvidia_gpu:
        if args.yes or not sys.stdin.isatty():
            want_cuda = False
        else:
            print("\nNVIDIA GPU detected.")
            print("  Note: Music Mode works on CPU too, but CUDA accelerates it and unlocks GPU models")
            print("        (Whisper Large v3 Turbo, Kotoba Whisper translation, and CUDA Nemotron).")
            ans = input("Install optional NVIDIA CUDA GPU add-on (+~2.5 GB)? [y/N]: ").strip().lower()
            want_cuda = ans in ("y", "yes")

    if not install_python_packages(want_cuda=want_cuda, uv_bin=uv_bin, has_nvidia_gpu=has_nvidia_gpu):
        return 1

    if not verify_imports():
        print("  [ERROR] One or more required Python packages failed to import.")
        return 1

    if args.skip_models:
        print("\n[4/5] Skipping starter model download (--skip-models).")
    else:
        predownload_starter_models()

    if args.skip_native_host:
        print("\n[5/5] Skipping Chrome Native Messaging registration (--skip-native-host).")
    else:
        if not register_native_host(args.ext_id, non_interactive=args.yes):
            print("  [WARN] Native host registration did not complete. You can re-run setup later.")

    print("\n" + "=" * 60)
    print("  MynaRead setup complete!")
    print("  Next steps:")
    print("    1. Install 'MynaRead Bridge' from the Chrome Web Store (if not already installed).")
    print("    2. Open any tab with audio and click 'Capture This Tab'.")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
