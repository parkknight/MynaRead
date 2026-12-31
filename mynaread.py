"""
MynaRead — Zero-Lag Caption Streamer
Captures dedicated player audio (Chrome extension, VB-Cable, WASAPI loopback, or local file),
streams delayed audio + synced captions to desktop/phone over private Wi-Fi,
and supports Follow-Along navigation, Re-transcribe, and locked Transcript Save/Load/Autosave.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
from datetime import datetime
import gc
import hashlib
import hmac
import html
import inspect
import io
import json
import os
import queue
import re
import secrets
import socket
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Optional
import ipaddress
import shutil
import subprocess


def _extract_cli_log_dir(argv: list[str]) -> str:
    for i, arg in enumerate(argv):
        if arg == "--log-dir" and i + 1 < len(argv):
            return argv[i + 1].strip()
        if arg.startswith("--log-dir="):
            return arg.split("=", 1)[1].strip()
    return ""


def _bootstrap_rotating_logging() -> None:
    log_dir = _extract_cli_log_dir(sys.argv[1:]) if __name__ == "__main__" else ""
    if not log_dir:
        log_dir = os.environ.get("MYNAREAD_LOG_DIR", "").strip()
    if not log_dir:
        return
    from core.rotating_log import install_rotating_stdio

    install_rotating_stdio(log_dir)


_bootstrap_rotating_logging()

import aiohttp
from aiohttp import web
import numpy as np
import psutil


def _register_nvidia_dlls() -> None:
    if os.name != "nt":
        return
    nvidia_dir = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not nvidia_dir.exists():
        return
    bins = [str(p) for p in nvidia_dir.glob("*/bin") if p.is_dir()]
    if not bins:
        return
    os.environ["PATH"] = os.pathsep.join(bins) + os.pathsep + os.environ.get("PATH", "")
    for b in bins:
        try:
            os.add_dll_directory(b)
        except OSError:
            pass


def _ensure_posix_paths() -> None:
    if sys.platform != "darwin":
        return
    extra = ["/opt/homebrew/bin", "/usr/local/bin", "/Applications/Tailscale.app/Contents/MacOS"]
    cur = os.environ.get("PATH", "")
    parts = cur.split(os.pathsep) if cur else []
    changed = False
    for d in reversed(extra):
        if d not in parts and os.path.isdir(d):
            parts.insert(0, d)
            changed = True
    if changed:
        os.environ["PATH"] = os.pathsep.join(parts)


_register_nvidia_dlls()
_ensure_posix_paths()
import sherpa_onnx

from core.audio_pipeline import (
    ASR_NUM_THREADS,
    ASR_SAMPLE_RATE,
    CHUNK_PRE_ROLL_MS,
    ChunkGate,
    StreamingResampler,
    StreamingVADGate,
    build_backend,
    make_infinite_wav_header,
)
from core.model_manifest import (
    DEFAULT_MAX_VRAM_GB,
    DEFAULT_MODEL,
    MODELS_DIR,
    SILERO_VAD_PATH,
    SILERO_VAD_URL,
    USER_MODELS,
    build_model_list_payload,
    delete_model_files,
    ensure_silero_vad_onnx,
    fallback_model_key,
    hardware_visible_model_keys,
    is_model_visible,
    model_disk_usage,
    model_translation_info,
    visible_model_keys,
)
from core.dict_hub import DictHub, DictHubError, sanitize_folder_path
from core.dictionary_manager import DictionaryManager
from core.file_player import LocalFilePlayer, browse_local_audio_file
from core.model_languages import (
    canonical_language_base,
    check_dictionary_language_compatibility,
    get_model_languages,
    language_display_label,
    language_name_map,
)
from core.settings_store import (
    DEFAULT_CAPTION_LEAD,
    MAX_CAPTION_LEAD,
    MAX_DELAY_SECONDS,
    MIN_CAPTION_LEAD,
    MIN_DELAY_SECONDS,
    SERVER_PORT,
    VOCAL_RMS_GATE,
    clamp_vad_params,
    default_vad_params,
    load_settings_file,
    parse_caption_lead,
    parse_chunk_max_sec_by_model,
    parse_delays_by_model,
    parse_hidden_models,
    parse_hub_folder,
    parse_languages_by_model,
    parse_max_vram_gb,
    parse_music_mode,
    parse_translation_targets_by_model,
    parse_vad_params,
    parse_vocal_rms_gate,
    resolve_chunk_max_sec_for_model,
    resolve_delay_for_model,
    resolve_language_for_model,
    resolve_translation_target_for_model,
    save_settings_file,
    validate_port,
)
from core.speaker_output import LocalSpeakerOutput
from core.transcript_store import (
    AUTOSAVE_INTERVAL_SEC,
    default_transcript_filename,
    export_transcript_dict,
    list_transcripts as list_transcript_files,
    parse_loaded_transcript,
    ranges_overlap,
    read_transcript_file,
    safe_transcript_path,
    write_transcript_file,
)
from core.vocal_separator import (
    BoundedVocalLookahead,
    LiveVocalMonitor,
    VocalSeparator,
    upsample_mono_16k_to_stereo_48k_pcm16,
)

STATIC_DIR = Path(__file__).parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"
LANDING_HTML_PATH = STATIC_DIR / "landing.html"
HUB_HTML_PATH = STATIC_DIR / "hub.html"
HUB_CSS_PATH = STATIC_DIR / "hub.css"
HUB_JS_PATH = STATIC_DIR / "hub.js"
LANG_WHEEL_CSS_PATH = STATIC_DIR / "lang_wheel.css"
LANG_WHEEL_JS_PATH = STATIC_DIR / "lang_wheel.js"
ADVANCED_PANEL_JS_PATH = STATIC_DIR / "advanced_panel.js"
MODELS_PANEL_JS_PATH = STATIC_DIR / "models_panel.js"
I18N_JS_PATH = STATIC_DIR / "i18n.js"
LOCALES_DIR = STATIC_DIR / "locales"
_LOCALE_CODE_RE = re.compile(r"^[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{2,8})*$")
_LOCALE_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")


def _flatten_locale_strings(obj: Any, prefix: str = "") -> Optional[dict[str, str]]:
    """Flatten nested locale strings; return None if any entry has an invalid type or empty value."""
    if not isinstance(obj, dict):
        return None
    out: dict[str, str] = {}
    for key, val in obj.items():
        if not isinstance(key, str) or not key:
            return None
        if not prefix and key == "_meta":
            continue
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(val, dict):
            if not val:
                return None
            nested = _flatten_locale_strings(val, full_key)
            if nested is None:
                return None
            out.update(nested)
        elif isinstance(val, str):
            if not val:
                return None
            out[full_key] = val
        else:
            return None
    if not prefix and not out:
        return None
    return out


def _validate_locale_payload(
    data: Any,
    expected_code: str,
    reference_schema: Optional[dict[str, set[str]]] = None,
) -> Optional[tuple[dict[str, str], dict[str, str]]]:
    """Validate locale JSON structure, metadata, and optional key/placeholder parity."""
    if not isinstance(data, dict):
        return None
    meta = data.get("_meta")
    if not isinstance(meta, dict):
        return None
    raw_code = meta.get("code")
    raw_name = meta.get("name")
    raw_dir = meta.get("dir")
    if not isinstance(raw_code, str) or not isinstance(raw_name, str):
        return None
    code = raw_code.strip()
    name = raw_name.strip()
    if not code or not name or not _LOCALE_CODE_RE.fullmatch(code):
        return None
    if code.lower() != expected_code.lower():
        return None
    if raw_dir not in ("ltr", "rtl"):
        return None

    flat = _flatten_locale_strings(data)
    if flat is None:
        return None

    if reference_schema is not None:
        if set(flat.keys()) != set(reference_schema.keys()):
            return None
        for key, text in flat.items():
            if set(_LOCALE_PLACEHOLDER_RE.findall(text)) != reference_schema[key]:
                return None

    return {"code": code, "name": name, "dir": raw_dir}, flat


def _load_reference_locale_schema(locales_dir: Path) -> Optional[dict[str, set[str]]]:
    en_path = locales_dir / "en.json"
    if not en_path.is_file():
        return None
    try:
        data = json.loads(en_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    validated = _validate_locale_payload(data, "en", reference_schema=None)
    if validated is None:
        return None
    _, flat = validated
    return {key: set(_LOCALE_PLACEHOLDER_RE.findall(val)) for key, val in flat.items()}
APP_ICON_PATH = Path(__file__).parent / "static" / "icon.ico"
LANDING_ICON_PATH = STATIC_DIR / "iconfull.png"

# ==============================================================================
#  USER CONFIGURATION
#  (Model definitions live in core/model_manifest.py;
#   audio/VAD/chunk defaults live in core/audio_pipeline.py;
#   settings/timing defaults live in core/settings_store.py;
#   transcript quotas live in core/transcript_store.py)
# ==============================================================================

# Custom replacement dictionaries (stored as *.json inside dictionaries/)
DICTIONARIES_DIR = Path(__file__).parent / "dictionaries"
DEFAULT_DICT = "example"                           # "" for None (Off), or stem like "shogun"
DICT_HUB_REPO = "mynaspace/mynaread-dict"
DICT_HUB_BRANCH = "main"

# Saved transcripts directory (locked *.json storage shared across devices)
TRANSCRIPTS_DIR = Path(__file__).parent / "transcripts"
LOGS_DIR = Path(__file__).parent / "logs"

# Server and network settings
BIND_LAN = False                 # Default local-only (127.0.0.1). Enable Phone Access from Options, or pass --lan / --tailscale
TAILSCALE_DOWNLOAD_URL = "https://tailscale.com/download"
CHROME_PROFILE_DIR = str((Path(__file__).parent / "chrome_profile").resolve())

# Timing and persistence paths
SETTINGS_FILE = Path(__file__).parent / "settings.json"
CAPTION_HISTORY_LIMIT = 2000     # Keeps full chapters clickable and saveable

# Whisper rolling initial_prompt (speech mode only, cleared after silence >= threshold)
WHISPER_PROMPT_SILENCE_GAP_SEC = 1.0

# Live partial streaming inside the large #current box
STREAM_PARTIALS = True

# Capture defaults
CAPTURE_FALLBACK_RATE = 48000
CAPTURE_FALLBACK_CHANNELS = 2
STREAM_SAMPLE_RATE = 48000       # HQ Stereo: 48 kHz stereo int16 PCM (192 KB/s)
STREAM_CHANNELS = 2
VOICE_SAMPLE_RATE = 24000        # Voice Mono: 24 kHz mono int16 PCM (48 KB/s)
VOICE_CHANNELS = 1

CAPTURE_BACKEND = "extension"     # "extension" | "vb_cable" | "proctap" | "file"
CAPTURE_DEVICE_MATCH = "CABLE Output"  # Substring match for the virtual recording device
AUDIO_FILE_PATH = ""                   # Used when CAPTURE_BACKEND = "file" (or pass --file on CLI)
LOOP_AUDIO_FILE = False                # Restart file automatically when it reaches the end

# Security: leave ACCESS_TOKEN = "" to auto-generate a fresh 6-digit PIN on startup when BIND_LAN=True.
# To set your own password, you have two options:
#   1. Set the MYNAREAD_PIN environment variable, or
#   2. Change ACCESS_TOKEN directly e.g. ACCESS_TOKEN = os.environ.get("MYNAREAD_PIN", "123456").strip()
ACCESS_TOKEN = os.environ.get("MYNAREAD_PIN", "").strip()  
REQUIRE_PIN_ON_LOCALHOST = False
LOGIN_MAX_FAILURES = 5
LOGIN_WINDOW_SEC = 60.0

# Allowed 32-letter Chrome extension IDs (a-p) for /ws/bridge and /ws/tab_audio.
# Matches DEFAULT_ALLOWED_EXTENSION_IDS in native_host/mynaread_launcher.py.
# Any valid IDs registered locally in com.mynaread.launcher.json (e.g. via
# setup --ext-id <dev-id>) are also allowed on direct localhost requests.
ALLOWED_EXTENSION_IDS: tuple[str, ...] = (
    "bpokcgkfgidpcabgifnlhkcjimeimloj",
)


def _load_native_host_extension_ids() -> set[str]:
    """Read valid extension IDs registered in local com.mynaread.launcher.json manifests."""
    host_name = "com.mynaread.launcher"
    candidates: list[Path] = [Path(__file__).parent / "native_host" / f"{host_name}.json"]
    if os.name != "nt":
        home = Path.home()
        if sys.platform == "darwin":
            base = home / "Library" / "Application Support"
            dirs = (
                base / "Google" / "Chrome",
                base / "Chromium",
                base / "Microsoft Edge",
                base / "BraveSoftware" / "Brave-Browser",
            )
        else:
            cfg = Path(os.environ.get("XDG_CONFIG_HOME") or (home / ".config"))
            dirs = (
                cfg / "google-chrome",
                cfg / "chromium",
                cfg / "microsoft-edge",
                cfg / "BraveSoftware" / "Brave-Browser",
            )
        candidates.extend(d / "NativeMessagingHosts" / f"{host_name}.json" for d in dirs)

    found: set[str] = set()
    for manifest_path in candidates:
        if not manifest_path.is_file():
            continue
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        for raw_origin in data.get("allowed_origins") or ():
            if not isinstance(raw_origin, str):
                continue
            m = re.fullmatch(r"chrome-extension://([a-p]{32})/?", raw_origin.strip().lower())
            if m:
                found.add(m.group(1))
    return found


# ------------------------------------------------------------------------------
# Network Helpers
# ------------------------------------------------------------------------------


def resolve_access_token(configured: str, bind_lan: bool) -> tuple[str, bool]:
    """Return (token, was_auto_generated)."""
    tok = str(configured or "").strip()
    if tok:
        return tok, False
    if bind_lan:
        return f"{secrets.randbelow(1_000_000):06d}", True
    return "", False


def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"

_TAILSCALE_NET = ipaddress.IPv4Network("100.64.0.0/10")


def detect_tailscale_ip() -> str:
    """
    Return the local Tailscale IPv4 address (100.64.0.0/10) if Tailscale is active,
    otherwise return "". Avoids false positives on ISP CGNAT by matching interface
    name or querying the Tailscale CLI directly.
    """
    try:
        for if_name, addrs in psutil.net_if_addrs().items():
            if "tailscale" not in if_name.lower():
                continue
            for addr in addrs:
                if addr.family == socket.AF_INET and addr.address:
                    try:
                        ip_obj = ipaddress.IPv4Address(addr.address)
                        if ip_obj in _TAILSCALE_NET:
                            return addr.address
                    except ipaddress.AddressValueError:
                        continue
    except Exception:
        pass

    ts_bin = shutil.which("tailscale")
    if not ts_bin and sys.platform == "darwin":
        for cand in (
            "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
            "/opt/homebrew/bin/tailscale",
            "/usr/local/bin/tailscale",
        ):
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                ts_bin = cand
                break
    if ts_bin:
        try:
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            out = subprocess.check_output(
                [ts_bin, "ip", "-4"],
                timeout=2,
                stderr=subprocess.DEVNULL,
                text=True,
                creationflags=creationflags,
            )
            for line in out.splitlines():
                cand = line.strip()
                if not cand:
                    continue
                try:
                    ip_obj = ipaddress.IPv4Address(cand)
                    if ip_obj in _TAILSCALE_NET:
                        return cand
                except ipaddress.AddressValueError:
                    continue
        except Exception:
            pass

    return ""


def find_dedicated_chrome_pid(profile_dir: str, timeout: float = 15.0) -> Optional[int]:
    """Find the root browser process PID belonging to our isolated --user-data-dir."""
    norm_profile = os.path.normcase(os.path.normpath(profile_dir))
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        candidates: list[psutil.Process] = []
        for proc in psutil.process_iter(["pid", "name", "cmdline", "ppid"]):
            try:
                name = (proc.info["name"] or "").lower()
                if "chrome" not in name and "msedge" not in name:
                    continue
                cmdline = " ".join(proc.info["cmdline"] or [])
                if "--type=" in cmdline:
                    continue
                if norm_profile in os.path.normcase(cmdline):
                    candidates.append(proc)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        if candidates:
            candidates.sort(key=lambda p: p.info["pid"])
            return candidates[0].info["pid"]
        time.sleep(0.3)

    return None


def print_ascii_qr(url: str) -> None:
    try:
        import qrcode

        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.make(fit=True)
        qr.print_ascii(invert=True)
    except Exception:
        pass


# ------------------------------------------------------------------------------
# Main Application Core
# ------------------------------------------------------------------------------
class MynaRead:
    def __init__(
        self,
        audio_file: Optional[str] = None,
        backend: Optional[str] = None,
        local_only: bool = False,
        port: Optional[int] = None,
        startup_phone_mode: str = "",
    ) -> None:
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        if local_only:
            self._startup_phone_mode = ""
        elif startup_phone_mode in ("tailscale", "lan"):
            self._startup_phone_mode = startup_phone_mode
        elif BIND_LAN:
            self._startup_phone_mode = "lan"
        else:
            self._startup_phone_mode = ""

        # Always keep primary listener on loopback; phone access adds a targeted site dynamically.
        self.server_host = "127.0.0.1"
        self._runner: Optional[web.AppRunner] = None
        self._phone_site: Optional[web.TCPSite] = None
        self._phone_lock = asyncio.Lock()
        self._ws_remote: dict[web.WebSocketResponse, str] = {}

        self.phone_access_active: bool = False
        self.phone_access_mode: str = ""  # "" | "tailscale" | "lan"
        self.phone_access_ip: str = ""
        self._phone_access_rev: int = 0
        self.tailscale_ip: str = detect_tailscale_ip()
        self.lan_ip: str = get_lan_ip()

        self.access_token: str = str(ACCESS_TOKEN or "").strip()
        self.pin_generated: bool = False
        self._login_failures: dict[str, collections.deque[float]] = {}

        # Load settings before resolving port
        self._settings = self._load_settings()
        self.saved_port = self._load_saved_port()
        self.server_port = self._validate_port(port) if port is not None else self.saved_port
        self.phone_url: str = ""

        self.show_cuda_models: bool = self._load_saved_show_cuda_models()
        self.max_vram_gb: float = self._load_saved_max_vram_gb()
        self.hidden_models: set[str] = self._load_saved_hidden_models()
        self.keep_server_running: bool = self._load_saved_keep_server_running()
        self.save_all_tracks: bool = self._load_saved_save_all_tracks()
        self.current_model_key = self._load_saved_model()
        self._model_disk_cache: dict[str, tuple[bool, int]] = {}
        self._model_disk_cache_ready: bool = False
        self._model_state_cond = threading.Condition()
        self._loaded_model_key: Optional[str] = None
        self._loading_model_key: Optional[str] = None
        self._asr_worker_running: bool = False
        self.delay_by_model: dict[str, float] = self._load_saved_delays_by_model()
        self.delay_seconds = self._get_delay_for_model(self.current_model_key)
        self.languages_by_model: dict[str, str] = self._load_saved_languages_by_model()
        self.current_language = self._get_language_for_model(self.current_model_key)
        self.translation_targets_by_model: dict[str, str] = self._load_saved_translation_targets_by_model()
        self.translation_target: str = self._get_translation_target_for_model(self.current_model_key)
        self.translation_enabled: bool = self._load_saved_translation_enabled()
        self.chunk_max_sec_by_model: dict[str, float] = self._load_saved_chunk_max_sec_by_model()
        self.chunk_max_sec = self._get_chunk_max_sec_for_model(self.current_model_key)
        self.whisper_rolling_prompt = self._load_saved_whisper_rolling_prompt()

        self.caption_lead = self._load_saved_caption_lead()
        self.ws_lead_overrides: dict[web.WebSocketResponse, float] = {}
        self.status = "Initializing..."
        self.status_kind = "loading"  # "loading" | "ok" | "err"
        self.model_version = 0
        self.buffer_epoch = 0

        # Clients
        self.ws_clients: set[web.WebSocketResponse] = set()
        self.ws_no_audio: set[web.WebSocketResponse] = set()
        self.ws_quality: dict[web.WebSocketResponse, str] = {}
        self.speaker = LocalSpeakerOutput(STREAM_SAMPLE_RATE, STREAM_CHANNELS)
        self.wav_queues: dict[asyncio.Queue[Optional[bytes]], str] = {}
        self._voice_odd_sample: Optional[int] = None
        self.caption_history: collections.deque[dict[str, Any]] = collections.deque(maxlen=CAPTION_HISTORY_LIMIT)

        # Follow-Along media clock, chapter tracking, and transcript persistence
        self.track_epoch = 1
        self.chapter_titles: dict[int, str] = {}
        self._last_chapter_sig: Optional[str] = None
        self._next_caption_id = 0
        self._active_caption_id: Optional[int] = None
        self._awaiting_jump_audio = False
        self.retranscribe_mode = False
        self._asr_skipped = False
        self._retranscribed_ids: set[int] = set()
        self._covered_end_by_epoch: dict[int, float] = {}
        self._ignore_external_seek_until = 0.0
        self._clock_lock = threading.Lock()
        self._clock_samples: collections.deque[tuple[float, int, float, float]] = collections.deque(maxlen=300)
        self._epoch_marks: collections.deque[tuple[float, int]] = collections.deque(
            [(0.0, self.track_epoch)], maxlen=64
        )
        self._last_played_epoch: int = self.track_epoch
        self._media_ref: Optional[tuple[float, int, float, float, bool]] = None
        self._file_rate = 1.0

        TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
        self._last_transcript_name: str = ""
        self.autosave_enabled: bool = False
        self.autosave_filename: str = ""
        self._autosave_dirty: bool = False
        self._autosave_last_ts: float = 0.0
        self._autosave_last_saved_at: str = ""

        # Queues (thread-safe handoffs)
        self.raw_audio_q: collections.deque[tuple[float, bytes, int, int]] = collections.deque(maxlen=400)
        self.delay_ring: collections.deque[tuple[float, bytes, int, Optional[float]]] = collections.deque()
        self.asr_cmd_q: queue.Queue[tuple[str, int, int, float, Optional[Any], float]] = queue.Queue()
        self.model_cmd_q: queue.Queue[tuple[str, int]] = queue.Queue()
        self._pending_partial_task: Optional[tuple[int, asyncio.Task[Any]]] = None
        self._pending_caption_tasks: set[asyncio.Task[Any]] = set()
        self._max_final_utt_id = 0

        # Resamplers and VAD
        self.resampler_stream_l = StreamingResampler(STREAM_SAMPLE_RATE)
        self.resampler_stream_r = StreamingResampler(STREAM_SAMPLE_RATE)
        self.resampler_asr = StreamingResampler(ASR_SAMPLE_RATE)
        self._vad_model_path: Optional[Path] = None
        self.vad_params: dict[str, Any] = self._load_saved_vad_params()
        self.vad: Optional[StreamingVADGate] = None
        self._live_vocal_vad: Optional[StreamingVADGate] = None
        self.chunk_gate = ChunkGate(max_sec=self.chunk_max_sec)

        # Capture state
        self.audio_file = audio_file or AUDIO_FILE_PATH
        self.capture_backend = (backend or ("file" if audio_file else CAPTURE_BACKEND)).lower()
        self.capture = None
        self.file_player: Optional[LocalFilePlayer] = None
        self.capture_rate = CAPTURE_FALLBACK_RATE
        self.capture_channels = CAPTURE_FALLBACK_CHANNELS
        self._stop_event = threading.Event()
        self._last_browse_dir: Optional[Path] = (
            Path(self.audio_file).expanduser().resolve().parent
            if self.audio_file
            else Path(__file__).parent
        )
        self._audio_stream_active = False

        # Dictionaries and GitHub Dictionary Hub
        self.dicts = DictionaryManager(
            dictionaries_dir=DICTIONARIES_DIR,
            default_dict=DEFAULT_DICT,
        )
        startup_dict_warn = self.dictionary_language_warning()
        if startup_dict_warn:
            print(f"[MynaRead] Warning: {startup_dict_warn}")
        self.hub = DictHub(
            hub_repo=DICT_HUB_REPO,
            hub_branch=DICT_HUB_BRANCH,
        )
        self.hub_last_folder: str = self._load_saved_hub_folder()
        self.browsing_mode: bool = self._load_saved_browsing_mode()
        self.music_mode: bool = self._load_saved_music_mode()
        self.vad_enabled: bool = self._load_saved_vad_enabled()

        # Advanced Mode runtime-only vocal playback toggles
        self.adv_vocal_playback: bool = False
        self.adv_live_vocal_playback: bool = False

        # Desktop / Chrome extension control bridge
        self.bridge_ws: set[web.WebSocketResponse] = set()

        self.vocal_rms_gate = self._load_saved_vocal_rms_gate()
        self.vocal_sep = VocalSeparator(
            models_dir=MODELS_DIR,
            provider="auto",
            cpu_threads=ASR_NUM_THREADS,
            status_cb=self.set_status,
        )
        self.vocal_lookahead = BoundedVocalLookahead(
            separator=self.vocal_sep,
            get_state=self._vocal_lookahead_state,
            on_error=lambda msg: self.set_status(msg, "err"),
        )
        self.live_vocal_monitor = LiveVocalMonitor(
            separator=self.vocal_sep,
            rms_gate=self.vocal_rms_gate,
            on_error=lambda msg: self.set_status(msg, "err"),
        )
        self._live_stereo_buf: list[np.ndarray] = []
        self._live_stereo_preroll: collections.deque[np.ndarray] = collections.deque()
        self._live_stereo_preroll_len = 0
        self._live_stereo_sr = 0
        self._live_utt_media_start: Optional[float] = None

    # -- State helpers --

    def _hardware_visible_model_keys(self) -> list[str]:
        return hardware_visible_model_keys(
            show_cuda_models=self.show_cuda_models,
            max_vram_gb=self.max_vram_gb,
            models=USER_MODELS,
            platform=sys.platform,
        )

    def _is_model_visible(self, model_key: str) -> bool:
        return is_model_visible(
            model_key,
            show_cuda_models=self.show_cuda_models,
            max_vram_gb=self.max_vram_gb,
            hidden_models=self.hidden_models,
            models=USER_MODELS,
            platform=sys.platform,
        )

    def _visible_model_keys(self) -> list[str]:
        return visible_model_keys(
            show_cuda_models=self.show_cuda_models,
            max_vram_gb=self.max_vram_gb,
            hidden_models=self.hidden_models,
            models=USER_MODELS,
            platform=sys.platform,
        )

    def _fallback_model_key(self) -> str:
        return fallback_model_key(
            show_cuda_models=self.show_cuda_models,
            max_vram_gb=self.max_vram_gb,
            hidden_models=self.hidden_models,
            default_model=DEFAULT_MODEL,
            models=USER_MODELS,
            platform=sys.platform,
        )

    def model_list_payload(self) -> list[dict[str, str]]:
        return build_model_list_payload(
            show_cuda_models=self.show_cuda_models,
            max_vram_gb=self.max_vram_gb,
            hidden_models=self.hidden_models,
            models=USER_MODELS,
            platform=sys.platform,
        )

    def _refresh_model_disk_cache(self) -> dict[str, tuple[bool, int]]:
        fresh = {k: model_disk_usage(k, models=USER_MODELS) for k in USER_MODELS}
        self._model_disk_cache = fresh
        self._model_disk_cache_ready = True
        return fresh

    def manage_models_payload(self) -> list[dict[str, Any]]:
        if not self._model_disk_cache_ready or set(self._model_disk_cache) != set(USER_MODELS):
            self._refresh_model_disk_cache()
        out: list[dict[str, Any]] = []
        for k in self._hardware_visible_model_keys():
            downloaded, disk_bytes = self._model_disk_cache.get(k, (False, 0))
            out.append({
                "key": k,
                "label": USER_MODELS[k].get("label", k),
                "hidden": k in self.hidden_models,
                "active": k == self.current_model_key,
                "downloaded": downloaded,
                "disk_bytes": disk_bytes,
                "translation": model_translation_info(k, models=USER_MODELS),
            })
        return out

    @staticmethod
    def _format_bytes(num_bytes: int) -> str:
        val = float(max(0, int(num_bytes)))
        for unit in ("B", "KB", "MB", "GB"):
            if val < 1024.0 or unit == "GB":
                if unit == "B":
                    return f"{int(val)} B"
                if unit == "GB":
                    return f"{val:.2f} GB"
                return f"{val:.1f} {unit}" if val < 10.0 else f"{int(round(val))} {unit}"
            val /= 1024.0
        return f"{val:.2f} GB"

    def _ensure_active_model_visible(self) -> bool:
        """
        Ensure at least one hardware-compatible model remains visible and that
        `self.current_model_key` is visible. Returns True if the active model changed.
        """
        visible = self._visible_model_keys()
        if not visible:
            fallback = self._fallback_model_key()
            if fallback in self.hidden_models:
                self.hidden_models.discard(fallback)
                self._settings["hidden_models"] = sorted(self.hidden_models)
            visible = self._visible_model_keys()

        if self.current_model_key in visible:
            return False

        fallback = self._fallback_model_key()
        if fallback == self.current_model_key:
            return False

        self.current_model_key = fallback
        self.delay_seconds = self._get_delay_for_model(fallback)
        self.chunk_max_sec = self._get_chunk_max_sec_for_model(fallback)
        self.chunk_gate.set_max_sec(self.chunk_max_sec)
        self.current_language = self._get_language_for_model(fallback)
        self._sync_translation_for_current_model()
        self._settings["model"] = fallback
        self.model_version += 1
        self.model_cmd_q.put((fallback, self.model_version))
        return True

    def _wait_for_model_unloaded(self, model_key: str, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + max(0.1, float(timeout))
        with self._model_state_cond:
            while self._asr_worker_running and (
                self._loaded_model_key == model_key or self._loading_model_key == model_key
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._model_state_cond.wait(timeout=remaining)
            return True

    def dictionary_language_warning(self) -> str:
        if not self.dicts.active_name:
            return ""
        dict_lang = self.dicts.active_meta.get("language", "")
        if not dict_lang:
            return ""
        model_cfg = USER_MODELS.get(self.current_model_key)
        if not model_cfg:
            return ""
        return (
            check_dictionary_language_compatibility(
                dict_lang,
                model_cfg,
                selected_language=self.current_language,
            )
            or ""
        )

    def translation_state(self) -> dict[str, Any]:
        info = model_translation_info(self.current_model_key, models=USER_MODELS)
        capable = bool(info["capable"])
        target = self._get_translation_target_for_model(self.current_model_key) if capable else ""
        enabled = bool(capable and self.translation_enabled)
        same_language = False
        warning = ""
        if enabled and target and self.current_language:
            src_base = canonical_language_base(self.current_language)
            tgt_base = canonical_language_base(target)
            if src_base and tgt_base and src_base == tgt_base:
                same_language = True
                lang_disp = language_display_label(target)
                warning = (
                    f"Input and output languages are both {lang_disp} — "
                    "not translating, transcribing normally."
                )
        active = bool(enabled and target and not same_language)
        return {
            "info": info,
            "capable": capable,
            "enabled": enabled,
            "active": active,
            "target": target,
            "same_language": same_language,
            "warning": warning,
        }

    def _sync_translation_for_current_model(self) -> None:
        info = model_translation_info(self.current_model_key, models=USER_MODELS)
        if not info["capable"]:
            self.translation_enabled = False
            self.translation_target = ""
            self._settings["translation_enabled"] = False
        else:
            self.translation_target = self._get_translation_target_for_model(self.current_model_key)

    def state_payload(self) -> dict[str, Any]:
        supported_langs = get_model_languages(USER_MODELS[self.current_model_key])
        tx = self.translation_state()
        tx_targets = tx["info"]["target_languages"]
        return {
            "type": "state",
            "model": self.current_model_key,
            "models": self.model_list_payload(),
            "model_translation": tx["info"],
            "translation_enabled": tx["enabled"],
            "translation_active": tx["active"],
            "translation_target": tx["target"],
            "translation_same_language": tx["same_language"],
            "translation_warning": tx["warning"],
            "translation_target_names": language_name_map(tx_targets),
            "language": self.current_language,
            "supported_languages": supported_langs,
            "language_names": language_name_map(supported_langs),
            **self.dicts.state_fields(),
            "dict_warning": self.dictionary_language_warning(),
            "delay": self.delay_seconds,
            "lead": self.caption_lead,
            "status": self.status,
            "status_kind": self.status_kind,
            "sample_rate": STREAM_SAMPLE_RATE,
            "stream_channels": STREAM_CHANNELS,
            "voice_sample_rate": VOICE_SAMPLE_RATE,
            "voice_channels": VOICE_CHANNELS,
            "capture_backend": self.capture_backend,
            "file_name": self.file_player.path.name if self.file_player is not None else "",
            "file_playing": self.file_player.is_playing if self.file_player is not None else None,
            "local_audio": self.speaker.enabled,
            "track_epoch": self.track_epoch,
            "transcript_count": len(self.caption_history),
            "transcript_name": self._last_transcript_name,
            "autosave": self.autosave_enabled,
            "autosave_file": self.autosave_filename,
            "autosave_last": self._autosave_last_saved_at,
            "retranscribe": self.retranscribe_mode,
            "asr_skipped": self._asr_skipped,
            "browsing_mode": self.browsing_mode,
            "music_mode": self.music_mode,
            "vad_enabled": self.vad_enabled,
            "vad_params": dict(self.vad_params),
            "chunk_max_sec": self.chunk_max_sec,
            "vocal_rms_gate": self.vocal_rms_gate,
            "whisper_rolling_prompt": self.whisper_rolling_prompt,
            "adv_vocal_playback": self.adv_vocal_playback,
            "adv_live_vocal_playback": self.adv_live_vocal_playback,
            "server_port": self.server_port,
            "saved_port": self.saved_port,
            "show_cuda_models": self.show_cuda_models,
            "max_vram_gb": self.max_vram_gb,
            "hidden_models": sorted(self.hidden_models),
            "manage_models": self.manage_models_payload(),
            "keep_server_running": self.keep_server_running,
            "save_all_tracks": self.save_all_tracks,
            "hub_last_folder": self.hub_last_folder,
            "hub_repo": self.hub.hub_repo,
            "hub_repo_url": self.hub.repo_url,
            "lan_enabled": self.phone_access_active,
            "phone_access_active": self.phone_access_active,
            "phone_access_mode": self.phone_access_mode,
            "phone_access_rev": self._phone_access_rev,
            "tailscale_available": bool(self.tailscale_ip),
        }

    def transcript_replace_payload(self) -> dict[str, Any]:
        return {
            "type": "transcript_replace",
            "track_epoch": self.track_epoch,
            "active_id": self._active_caption_id,
            "chapters": {str(k): v for k, v in self.chapter_titles.items()},
            "captions": list(self.caption_history),
        }

    def export_transcript_dict(self) -> dict[str, Any]:
        return export_transcript_dict(
            captions=self.caption_history,
            chapter_titles=self.chapter_titles,
            track_epoch=self.track_epoch,
            default_model=self.current_model_key,
            source=self.capture_backend,
            fallback_title=self.file_player.path.name if self.file_player is not None else "",
            current_track_only=not self.save_all_tracks,
        )

    def default_transcript_filename(self) -> str:
        return default_transcript_filename(
            chapter_titles=self.chapter_titles,
            track_epoch=self.track_epoch,
            fallback_stem=self.file_player.path.stem if self.file_player is not None else "",
        )

    @staticmethod
    def _load_settings() -> dict[str, Any]:
        return load_settings_file(SETTINGS_FILE)

    @staticmethod
    def _validate_port(raw: Any, fallback: int = SERVER_PORT) -> int:
        return validate_port(raw, fallback)

    def _load_saved_port(self) -> int:
        return self._validate_port(self._settings.get("port"), SERVER_PORT)

    def _load_saved_show_cuda_models(self) -> bool:
        return bool(self._settings.get("show_cuda_models", False))

    def _load_saved_max_vram_gb(self) -> float:
        return parse_max_vram_gb(self._settings.get("max_vram_gb"), DEFAULT_MAX_VRAM_GB)

    def _load_saved_hidden_models(self) -> set[str]:
        return parse_hidden_models(self._settings.get("hidden_models"), models=USER_MODELS)

    def _load_saved_keep_server_running(self) -> bool:
        return bool(self._settings.get("keep_server_running", False))

    def _load_saved_save_all_tracks(self) -> bool:
        return bool(self._settings.get("save_all_tracks", False))

    def _load_saved_model(self) -> str:
        raw = self._settings.get("model")
        visible = self._visible_model_keys()
        if not visible:
            fallback = self._fallback_model_key()
            self.hidden_models.discard(fallback)
            return fallback
        if isinstance(raw, str) and raw in visible:
            return raw
        return self._fallback_model_key()

    def _load_saved_delays_by_model(self) -> dict[str, float]:
        return parse_delays_by_model(self._settings.get("delay_by_model"))

    def _get_delay_for_model(self, model_key: str) -> float:
        return resolve_delay_for_model(
            model_key,
            delay_by_model=self.delay_by_model,
            settings=self._settings,
            models=USER_MODELS,
        )

    def _load_saved_caption_lead(self) -> float:
        return parse_caption_lead(self._settings.get("caption_lead"))

    def _effective_max_lead(self) -> float:
        """
        Return the earliest caption lead currently requested by either the
        server-global setting or any connected device's per-device override.
        Clients with a later lead delay locally using `sent_lead`.
        """
        vals = [self.caption_lead, *self.ws_lead_overrides.values()]
        return max(MIN_CAPTION_LEAD, min(MAX_CAPTION_LEAD, max(vals)))

    def _load_saved_languages_by_model(self) -> dict[str, str]:
        return parse_languages_by_model(
            self._settings.get("languages_by_model"),
            models=USER_MODELS,
        )

    def _get_language_for_model(self, model_key: str) -> str:
        return resolve_language_for_model(
            model_key,
            languages_by_model=self.languages_by_model,
            models=USER_MODELS,
        )

    def _load_saved_translation_targets_by_model(self) -> dict[str, str]:
        return parse_translation_targets_by_model(
            self._settings.get("translation_targets_by_model"),
            models=USER_MODELS,
        )

    def _get_translation_target_for_model(self, model_key: str) -> str:
        return resolve_translation_target_for_model(
            model_key,
            translation_targets_by_model=self.translation_targets_by_model,
            models=USER_MODELS,
        )

    def _load_saved_translation_enabled(self) -> bool:
        if not bool(self._settings.get("translation_enabled", False)):
            return False
        info = model_translation_info(self.current_model_key, models=USER_MODELS)
        return bool(info["capable"])

    def _load_saved_chunk_max_sec_by_model(self) -> dict[str, float]:
        return parse_chunk_max_sec_by_model(self._settings.get("chunk_max_sec_by_model"))

    def _get_chunk_max_sec_for_model(self, model_key: str) -> float:
        return resolve_chunk_max_sec_for_model(
            model_key,
            chunk_max_sec_by_model=self.chunk_max_sec_by_model,
            settings=self._settings,
            models=USER_MODELS,
        )

    def _load_saved_vocal_rms_gate(self) -> float:
        return parse_vocal_rms_gate(self._settings.get("vocal_rms_gate"))

    def _load_saved_whisper_rolling_prompt(self) -> bool:
        return bool(self._settings.get("whisper_rolling_prompt", True))

    def _load_saved_hub_folder(self) -> str:
        return parse_hub_folder(self._settings)

    def _load_saved_browsing_mode(self) -> bool:
        return bool(self._settings.get("browsing_mode", False))

    def _load_saved_music_mode(self) -> bool:
        return parse_music_mode(self._settings)

    def _load_saved_vad_enabled(self) -> bool:
        return bool(self._settings.get("vad_enabled", True))

    @staticmethod
    def _default_vad_params() -> dict[str, Any]:
        return default_vad_params()

    @classmethod
    def _clamp_vad_params(cls, raw: dict[str, Any], base: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        return clamp_vad_params(raw, base=base)

    def _load_saved_vad_params(self) -> dict[str, Any]:
        return parse_vad_params(self._settings.get("vad_params"))

    def _build_vad_gates(self) -> None:
        if self._vad_model_path is None:
            return
        p = self.vad_params
        new_vad = StreamingVADGate(self._vad_model_path, **p)
        new_live_vad = StreamingVADGate(self._vad_model_path, **p)
        # Atomic swap so asr_worker_thread never touches a half-built instance
        self.vad = new_vad
        self._live_vocal_vad = new_live_vad

    def set_hub_last_folder(self, folder: Any) -> str:
        clean = sanitize_folder_path(folder)
        if clean != self.hub_last_folder:
            self.hub_last_folder = clean
            self._settings["hub_last_folder"] = clean
            self._save_settings()
        return clean

    def _save_settings(self) -> None:
        save_settings_file(SETTINGS_FILE, self._settings)

    def _vocal_lookahead_state(self) -> tuple[bool, Optional[Path], float, float, bool]:
        fp = self.file_player
        if fp is None:
            return (self.music_mode, None, 0.0, 0.0, False)
        return (self.music_mode, fp.path, fp.position_sec, fp.duration_sec, fp.is_playing)

    def _reset_asr_pipeline(self) -> None:
        self.buffer_epoch += 1
        self._max_final_utt_id = 0
        self.resampler_asr.reset()
        if self.vad:
            self.vad.reset()
        self.chunk_gate.reset()
        self._clear_live_stereo()
        while True:
            try:
                self.asr_cmd_q.get_nowait()
            except queue.Empty:
                break
        self.asr_cmd_q.put(("reset", self.buffer_epoch, 0, 0.0, None, 0.0))
        if self._pending_partial_task is not None:
            self._pending_partial_task[1].cancel()
            self._pending_partial_task = None
        for task in list(self._pending_caption_tasks):
            task.cancel()
        self._pending_caption_tasks.clear()

    def _clear_live_stereo(self) -> None:
        self._live_stereo_buf.clear()
        self._live_stereo_preroll.clear()
        self._live_stereo_preroll_len = 0
        self._live_stereo_sr = 0
        self._live_utt_media_start = None

    # -- Locked TRANSCRIPTS_DIR storage + quotas + autosave --

    def _safe_transcript_path(self, raw_name: str, allow_existing: bool = True) -> Path:
        return safe_transcript_path(TRANSCRIPTS_DIR, raw_name, allow_existing=allow_existing)

    def list_transcripts(self) -> dict[str, Any]:
        return list_transcript_files(TRANSCRIPTS_DIR)

    def _save_transcript_file(self, dest: str | Path, *, append: bool = False) -> tuple[Path, int]:
        incoming = self.export_transcript_dict()
        path, count = write_transcript_file(TRANSCRIPTS_DIR, dest, incoming, append=append)
        self._last_transcript_name = path.name
        self._autosave_dirty = False
        self._autosave_last_ts = time.monotonic()
        self._autosave_last_saved_at = datetime.now().strftime("%H:%M:%S")
        return path, count

    def save_transcript_to_path(self, dest: str | Path) -> Path:
        path, _ = self._save_transcript_file(dest, append=False)
        return path

    def autosave_transcript_to_path(self, dest: str | Path) -> Path:
        """Append/merge current session into dest (replacing only overlapping timestamps)."""
        path, _ = self._save_transcript_file(dest, append=True)
        return path
        
    def _has_saveable_captions(self) -> bool:
        if not self.caption_history:
            return False
        if self.save_all_tracks:
            return True
        return any(c.get("epoch", 1) == self.track_epoch for c in self.caption_history)

    def _perform_autosave(self) -> Optional[Path]:
        if not self._has_saveable_captions():
            return None
        if not self.autosave_filename:
            return None
        path = self._safe_transcript_path(self.autosave_filename, allow_existing=True)
        saved = self.autosave_transcript_to_path(path)
        self.autosave_filename = saved.name
        return saved

    async def _flush_autosave_if_dirty(self) -> None:
        if not (self.autosave_enabled and self._autosave_dirty and self.caption_history):
            return
        try:
            saved = self._perform_autosave()
            if saved is not None:
                await self.broadcast_state()
        except Exception as exc:
            self.set_status(f"Autosave error: {exc}", "err")

    def _stop_autosave_sync(self, reason: str = "manual") -> bool:
        if not self.autosave_enabled:
            return False
        saved_name = ""
        save_err = ""
        if self._autosave_dirty and self.caption_history:
            try:
                saved = self._perform_autosave()
                if saved is not None:
                    saved_name = saved.name
            except Exception as exc:
                save_err = str(exc)
        self.autosave_enabled = False
        if save_err:
            self.set_status(f"Autosave off ({reason}) · save error: {save_err}", "err")
        elif saved_name:
            prefix = "Autosave off" if reason == "manual" else f"Autosave off ({reason})"
            self.set_status(f"{prefix} · saved {saved_name}", "ok")
        else:
            self.set_status(f"Autosave off ({reason})", "ok")
        return True

    async def _stop_autosave(self, reason: str = "manual") -> None:
        if self._stop_autosave_sync(reason=reason):
            if not (self.loop and self.loop.is_running()):
                await self.broadcast_state()

    async def autosave_loop(self) -> None:
        while not self._stop_event.is_set():
            await asyncio.sleep(1.0)
            if not self.autosave_enabled:
                continue
            if (
                self._autosave_dirty
                and self.caption_history
                and (time.monotonic() - self._autosave_last_ts) >= AUTOSAVE_INTERVAL_SEC
            ):
                await self._flush_autosave_if_dirty()

    def load_transcript_data(self, raw: Any, source_name: str = "") -> int:
        parsed_items, raw_chapters = parse_loaded_transcript(
            raw, default_model=self.current_model_key
        )
        raw_epochs = [item["raw_epoch"] for item in parsed_items]

        max_loaded_ep = max(raw_epochs)
        if max_loaded_ep > self.track_epoch:
            self.track_epoch = max_loaded_ep
            with self._clock_lock:
                self._epoch_marks.append((time.monotonic(), self.track_epoch))
            self._last_played_epoch = self.track_epoch
            ep_offset = 0
        else:
            ep_offset = self.track_epoch - max_loaded_ep

        new_chapters: dict[int, str] = {}
        for k, v in raw_chapters.items():
            try:
                ek = int(k) + ep_offset
            except (TypeError, ValueError):
                continue
            title = str(v or "").strip()
            if ek >= 1 and title:
                new_chapters[ek] = title

        if self.track_epoch in self.chapter_titles and self.track_epoch not in new_chapters:
            new_chapters[self.track_epoch] = self.chapter_titles[self.track_epoch]

        self.caption_history.clear()
        self._next_caption_id = 0
        for item in parsed_items:
            self._next_caption_id += 1
            entry: dict[str, Any] = {
                "type": "caption",
                "id": self._next_caption_id,
                "epoch": item["raw_epoch"] + ep_offset,
                "start_time": item["start_time"],
                "end_time": item["end_time"],
                "text": item["text"],
                "model": item["model"],
            }
            if item.get("original_text"):
                entry["original_text"] = item["original_text"]
            self.caption_history.append(entry)

        self.chapter_titles = new_chapters
        self._active_caption_id = self.caption_history[-1]["id"] if self.caption_history else None
        self._awaiting_jump_audio = False
        self._last_transcript_name = source_name
        self._retranscribed_ids.clear()
        self._rebuild_covered_end_cache()
        self._autosave_dirty = False
        return len(self.caption_history)

    def clear_transcript(self) -> None:
        self.caption_history.clear()
        self.chapter_titles = {}
        self._active_caption_id = None
        self._awaiting_jump_audio = False
        self._last_transcript_name = ""
        self._retranscribed_ids.clear()
        self._covered_end_by_epoch.clear()
        self._asr_skipped = False
        self.autosave_enabled = False
        self._autosave_dirty = False

    def delete_caption(self, cap_id: int) -> bool:
        items = list(self.caption_history)
        new_items = [c for c in items if c.get("id") != cap_id]
        if len(new_items) == len(items):
            return False
        self.caption_history.clear()
        self.caption_history.extend(new_items)
        self._retranscribed_ids.discard(cap_id)
        self._rebuild_covered_end_cache()
        if self._active_caption_id == cap_id:
            self._active_caption_id = new_items[-1]["id"] if new_items else None
        self._autosave_dirty = True
        return True

    def set_status(self, text: str, kind: str = "loading") -> None:
        self.status = text
        self.status_kind = kind
        print(f"[MynaRead] {text}")
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast_state(), self.loop)

    async def broadcast_state(self) -> None:
        payload = self.state_payload()
        await self.broadcast_json(payload)

    async def broadcast_json(self, obj: dict[str, Any]) -> None:
        dead: list[web.WebSocketResponse] = []
        raw = json.dumps(obj)
        for ws in list(self.ws_clients):
            try:
                await ws.send_str(raw)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)
            self.ws_no_audio.discard(ws)
            self.ws_quality.pop(ws, None)
            self.ws_lead_overrides.pop(ws, None)
            self._ws_remote.pop(ws, None)

    async def send_bridge_cmd(self, obj: dict[str, Any]) -> None:
        dead: list[web.WebSocketResponse] = []
        raw = json.dumps(obj)
        for ws in list(self.bridge_ws):
            try:
                await ws.send_str(raw)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.bridge_ws.discard(ws)

    async def http_bridge_ws(self, request: web.Request) -> web.WebSocketResponse:
        if not self._is_direct_localhost(request):
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        self.bridge_ws.add(ws)
        print("[MynaRead] Extension control bridge connected")
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                        dtype = data.get("type")
                        if dtype == "player_telemetry":
                            await self._handle_player_telemetry(data)
                        elif dtype == "player_event" and data.get("flush"):
                            if (
                                not self.browsing_mode
                                and time.monotonic() >= self._ignore_external_seek_until
                            ):
                                self.flush_buffers()
                    except Exception:
                        pass
        finally:
            self.bridge_ws.discard(ws)
            print("[MynaRead] Extension control bridge disconnected")
        return ws

    async def http_tab_audio_ws(self, request: web.Request) -> web.WebSocketResponse:
        if not self._is_direct_localhost(request):
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=4 * 1024 * 1024)
        await ws.prepare(request)
        sr = STREAM_SAMPLE_RATE
        ch = STREAM_CHANNELS
        print("[MynaRead] Extension audio stream connected")
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                        if data.get("type") == "config":
                            req_sr = int(data.get("sample_rate") or STREAM_SAMPLE_RATE)
                            req_ch = int(data.get("channels") or STREAM_CHANNELS)
                            if 8000 <= req_sr <= 192000:
                                sr = req_sr
                            if req_ch in (1, 2):
                                ch = req_ch
                            self.capture_rate = sr
                            self.capture_channels = ch
                    except Exception:
                        pass
                elif msg.type == aiohttp.WSMsgType.BINARY and msg.data:
                    if self.capture_backend == "extension":
                        self.raw_audio_q.append((time.monotonic(), msg.data, sr, ch))
        finally:
            print("[MynaRead] Extension audio stream disconnected")
            if self.capture_backend == "extension":
                self.flush_buffers()
        return ws

    def _downmix_hq_to_voice(self, pcm16_hq: bytes) -> bytes:
        """Convert 48 kHz stereo int16 PCM to 24 kHz mono int16 PCM on demand."""
        if not pcm16_hq:
            return b""
        usable = len(pcm16_hq) - (len(pcm16_hq) % 4)
        if usable <= 0:
            return b""
        stereo = np.frombuffer(pcm16_hq[:usable], dtype=np.int16).reshape(-1, 2).astype(np.int32)
        mono = ((stereo[:, 0] + stereo[:, 1]) // 2).astype(np.int16)
        if self._voice_odd_sample is not None:
            mono = np.concatenate([np.array([self._voice_odd_sample], dtype=np.int16), mono])
            self._voice_odd_sample = None
        if mono.size % 2 == 1:
            self._voice_odd_sample = int(mono[-1])
            mono = mono[:-1]
        if mono.size == 0:
            return b""
        out = (mono.reshape(-1, 2).astype(np.int32).sum(axis=1) // 2).astype(np.int16)
        return out.tobytes()

    async def broadcast_audio(self, pcm16_hq: bytes) -> None:
        self.speaker.write(pcm16_hq)

        need_voice = any(
            (ws not in self.ws_no_audio and self.ws_quality.get(ws, "hq") == "voice")
            for ws in self.ws_clients
        ) or any(q_qual == "voice" for q_qual in self.wav_queues.values())
        pcm16_voice = self._downmix_hq_to_voice(pcm16_hq) if need_voice else b""

        dead: list[web.WebSocketResponse] = []
        for ws in list(self.ws_clients):
            if ws in self.ws_no_audio:
                continue
            payload = pcm16_voice if self.ws_quality.get(ws, "hq") == "voice" else pcm16_hq
            if not payload:
                continue
            try:
                await ws.send_bytes(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)
            self.ws_no_audio.discard(ws)
            self.ws_quality.pop(ws, None)
            self.ws_lead_overrides.pop(ws, None)
            self._ws_remote.pop(ws, None)


        for q, q_qual in list(self.wav_queues.items()):
            payload = pcm16_voice if q_qual == "voice" else pcm16_hq
            if not payload:
                continue
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def flush_buffers(self) -> None:
        self._audio_stream_active = False
        self.raw_audio_q.clear()
        self.delay_ring.clear()
        self.live_vocal_monitor.clear()
        self.speaker.flush()
        with self._clock_lock:
            self._clock_samples.clear()
        self.resampler_stream_l.reset()
        self.resampler_stream_r.reset()
        self._voice_odd_sample = None
        self._reset_asr_pipeline()
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast_json({"type": "flush"}), self.loop)

    # -- Follow-Along clock and chapter tracking helpers --

    def _record_clock(self, ts: float, media_time: float, rate: float = 1.0) -> None:
        with self._clock_lock:
            self._clock_samples.append((ts, self.track_epoch, float(media_time), float(rate)))

    def _epoch_at(self, ts: float) -> int:
        with self._clock_lock:
            chosen = self.track_epoch
            for m_ts, m_epoch in reversed(self._epoch_marks):
                if m_ts <= ts:
                    chosen = m_epoch
                    break
            return chosen

    def _estimate_media_time(
        self, ts: float, expected_epoch: Optional[int] = None
    ) -> Optional[float]:
        target_epoch = self.track_epoch if expected_epoch is None else expected_epoch
        with self._clock_lock:
            if self._clock_samples:
                chosen = None
                first_for_epoch = None
                for s in self._clock_samples:
                    if s[1] != target_epoch:
                        continue
                    if first_for_epoch is None:
                        first_for_epoch = s
                    if s[0] <= ts:
                        chosen = s
                    else:
                        break
                if chosen is None:
                    chosen = first_for_epoch
                if chosen is None:
                    return None
                s_ts, _s_epoch, s_pos, s_rate = chosen
                dt = max(0.0, ts - s_ts)
                return max(0.0, s_pos + dt * s_rate)
            ref = self._media_ref
        if ref is None:
            return None
        r_ts, r_epoch, r_pos, r_rate, r_paused = ref
        if r_epoch != target_epoch:
            return None
        if r_paused:
            return max(0.0, r_pos)
        return max(0.0, r_pos + max(0.0, ts - r_ts) * r_rate)

    def _rebuild_covered_end_cache(self) -> None:
        cache: dict[int, float] = {}
        for c in self.caption_history:
            ep = c.get("epoch")
            et = c.get("end_time")
            if isinstance(ep, int) and isinstance(et, (int, float)):
                prev = cache.get(ep)
                if prev is None or float(et) > prev:
                    cache[ep] = float(et)
        self._covered_end_by_epoch = cache

    def _covered_end_for_epoch(self, epoch: int) -> Optional[float]:
        return self._covered_end_by_epoch.get(epoch)

    def _replace_overlapping_captions(
        self, t_epoch: int, c_start: float, c_end: float, new_payload: dict[str, Any]
    ) -> tuple[list[int], Optional[int]]:
        """Replace pre-existing captions in t_epoch overlapping [c_start, c_end]."""
        items = list(self.caption_history)
        removed_ids: list[int] = []
        insert_idx: Optional[int] = None
        new_items: list[dict[str, Any]] = []

        for c in items:
            cid = c.get("id")
            if (
                c.get("epoch") == t_epoch
                and cid not in self._retranscribed_ids
                and isinstance(c.get("start_time"), (int, float))
            ):
                st = float(c["start_time"])
                et = float(c["end_time"]) if isinstance(c.get("end_time"), (int, float)) else st
                if ranges_overlap(st, et, c_start, c_end):
                    if insert_idx is None:
                        insert_idx = len(new_items)
                    if cid is not None:
                        removed_ids.append(int(cid))
                    continue
            new_items.append(c)

        if insert_idx is None:
            for idx, c in enumerate(new_items):
                ep = int(c.get("epoch") or 1)
                st = c.get("start_time")
                if ep > t_epoch or (ep == t_epoch and isinstance(st, (int, float)) and st > c_start):
                    insert_idx = idx
                    break
            if insert_idx is None:
                insert_idx = len(new_items)

        insert_before_id: Optional[int] = (
            int(new_items[insert_idx]["id"])
            if insert_idx < len(new_items) and new_items[insert_idx].get("id") is not None
            else None
        )
        new_items.insert(insert_idx, new_payload)

        self.caption_history.clear()
        self.caption_history.extend(new_items)
        self._rebuild_covered_end_cache()
        return removed_ids, insert_before_id

    def _find_caption_by_id(self, cap_id: int) -> Optional[dict[str, Any]]:
        for c in reversed(self.caption_history):
            if c.get("id") == cap_id:
                return c
        return None

    async def _handle_player_telemetry(self, data: dict[str, Any]) -> None:
        event = str(data.get("event") or "tick")
        pos = max(0.0, float(data.get("time") or 0.0))
        duration = max(0.0, float(data.get("duration") or 0.0))
        rate = max(0.5, min(3.0, float(data.get("rate") or 1.0)))
        paused = bool(data.get("paused", False))
        src = str(data.get("src") or "")
        page = str(data.get("page") or "")
        title = str(data.get("title") or "").strip()
        now = time.monotonic()

        # When Browsing Mode is ON, ignore page/track changes and player
        # navigation flushes so ongoing audio playback is never cut off.
        if self.browsing_mode:
            return

        # Detect track / chapter change
        has_media_id = bool(src or duration > 5.0)
        if has_media_id:
            dur_bucket = int(round(duration)) if duration > 5.0 else 0
            sig = f"{page}|{src}|{dur_bucket}"
            if self._last_chapter_sig is None:
                self._last_chapter_sig = sig
                if title and self.track_epoch not in self.chapter_titles:
                    self.chapter_titles[self.track_epoch] = title
            elif sig != self._last_chapter_sig:
                stopped_autosave = False
                if self.autosave_enabled and not self.save_all_tracks:
                    stopped_autosave = self._stop_autosave_sync("track change")
                self._last_chapter_sig = sig
                self.track_epoch += 1
                with self._clock_lock:
                    self._epoch_marks.append((now, self.track_epoch))
                if title:
                    self.chapter_titles[self.track_epoch] = title
                self._active_caption_id = None
                self._awaiting_jump_audio = False
                self._ignore_external_seek_until = now + 1.5
                print(f"[MynaRead] Track/chapter changed -> #{self.track_epoch} ({title or page})")
                if stopped_autosave and not (self.loop and self.loop.is_running()):
                    await self.broadcast_state()
            elif title and self.track_epoch not in self.chapter_titles:
                self.chapter_titles[self.track_epoch] = title

        prev_est = self._estimate_media_time(now)
        with self._clock_lock:
            self._media_ref = (now, self.track_epoch, pos, rate, paused)
        if not paused:
            self._record_clock(now, pos, rate)

        # Two-way sync: flush if user manually seeks/pauses/changes speed inside Player pane
        if now >= self._ignore_external_seek_until:
            at_track_end = duration > 0.0 and pos >= (duration - 0.5)
            if event == "seeked" and (prev_est is None or abs(pos - prev_est) > 0.8):
                self._awaiting_jump_audio = False
                self.flush_buffers()
            elif event == "pause" and not at_track_end:
                self.flush_buffers()
            elif event == "ratechange":
                self.flush_buffers()

        if self.autosave_enabled and event in ("pause", "ended"):
            await self._flush_autosave_if_dirty()

    # -- Command handling  --

    async def handle_command(
        self, msg: dict[str, Any], ws: Optional[web.WebSocketResponse] = None
    ) -> None:
        t = msg.get("type")
        if t == "set_model":
            key = msg.get("model")
            if key in USER_MODELS and key in self._visible_model_keys() and key != self.current_model_key:
                self.current_model_key = key
                self.delay_seconds = self._get_delay_for_model(key)
                self.chunk_max_sec = self._get_chunk_max_sec_for_model(key)
                self.chunk_gate.set_max_sec(self.chunk_max_sec)
                self.current_language = self._get_language_for_model(key)
                self._sync_translation_for_current_model()
                self._settings["model"] = key
                self._save_settings()
                self.model_version += 1
                self.model_cmd_q.put((key, self.model_version))
                self.set_status(f"Loading {USER_MODELS[key]['label']}...", "loading")
        elif t == "set_language":
            supported = get_model_languages(USER_MODELS[self.current_model_key])
            if not supported:
                return
            req_lang = str(msg.get("language") or "").strip().lower()
            allowed = {s.lower(): s for s in supported}
            if req_lang not in allowed:
                return
            chosen = allowed[req_lang]
            self.current_language = chosen
            self.languages_by_model[self.current_model_key] = chosen
            self._settings["languages_by_model"] = dict(self.languages_by_model)
            self._save_settings()
            self._reset_asr_pipeline()
            self.asr_cmd_q.put(("set_language", self.buffer_epoch, 0, 0.0, chosen, 0.0))
            tx = self.translation_state()
            self.asr_cmd_q.put(
                ("set_translation", self.buffer_epoch, 0, 0.0, (tx["active"], tx["target"]), 0.0)
            )
            self.set_status(f"Language: {chosen}", "ok")
        elif t == "set_translation_enabled":
            info = model_translation_info(self.current_model_key, models=USER_MODELS)
            req_enabled = bool(msg.get("enabled", False))
            if not info["capable"]:
                self.translation_enabled = False
                self._settings["translation_enabled"] = False
                self._save_settings()
                return
            self.translation_enabled = req_enabled
            self.translation_target = self._get_translation_target_for_model(self.current_model_key)
            self._settings["translation_enabled"] = req_enabled
            self._save_settings()
            self._reset_asr_pipeline()
            tx = self.translation_state()
            self.asr_cmd_q.put(
                ("set_translation", self.buffer_epoch, 0, 0.0, (tx["active"], tx["target"]), 0.0)
            )
            if tx["active"]:
                self.set_status(f"Translation: ON → {tx['target'].upper()}", "ok")
            elif tx["enabled"] and tx["same_language"]:
                self.set_status("Translation: same input/output language (transcribing)", "ok")
            else:
                self.set_status("Translation: OFF", "ok")
        elif t == "set_translation_target":
            info = model_translation_info(self.current_model_key, models=USER_MODELS)
            targets = info.get("target_languages") or []
            if not info["capable"] or not targets:
                return
            if info["one_way"]:
                chosen_tgt = targets[0]
            else:
                req_tgt = str(msg.get("language") or "").strip().lower()
                if req_tgt not in targets:
                    return
                chosen_tgt = req_tgt
            self.translation_target = chosen_tgt
            self.translation_targets_by_model[self.current_model_key] = chosen_tgt
            self._settings["translation_targets_by_model"] = dict(self.translation_targets_by_model)
            self._save_settings()
            self._reset_asr_pipeline()
            tx = self.translation_state()
            self.asr_cmd_q.put(
                ("set_translation", self.buffer_epoch, 0, 0.0, (tx["active"], tx["target"]), 0.0)
            )
            if tx["active"]:
                self.set_status(f"Translation output: {chosen_tgt.upper()}", "ok")
            elif tx["enabled"] and tx["same_language"]:
                self.set_status("Translation: same input/output language (transcribing)", "ok")
            else:
                self.set_status(f"Translation target: {chosen_tgt.upper()}", "ok")
        elif t == "set_dict":
            name = str(msg.get("name", "")).strip()
            try:
                active = self.dicts.select(name)
                warn = self.dictionary_language_warning()
                if warn:
                    print(f"[MynaRead] Warning: {warn}")
                self.set_status(f"Dict: {active}" if active else "Dict: Off", "ok")
            except Exception as exc:
                self.set_status(f"Dict error: {exc}", "err")
        elif t == "refresh_dicts":
            try:
                active, dicts = self.dicts.refresh()
                warn = self.dictionary_language_warning()
                if warn:
                    print(f"[MynaRead] Warning: {warn}")
                count = len(dicts)
                noun = "dict" if count == 1 else "dicts"
                detail = f" · {active}" if active else ""
                self.set_status(f"Refreshed {count} {noun}{detail}", "ok")
            except Exception as exc:
                self.set_status(f"Dict refresh error: {exc}", "err")
        elif t == "set_dict_meta":
            raw_meta = msg.get("meta")
            if not isinstance(raw_meta, dict):
                raw_meta = {
                    k: msg[k]
                    for k in ("title", "author", "publication_year", "language")
                    if k in msg
                }
            if not self.dicts.active_name:
                return
            try:
                self.dicts.update_meta(raw_meta)
                warn = self.dictionary_language_warning()
                if warn:
                    print(f"[MynaRead] Warning: {warn}")
                self.set_status(f"Updated metadata: {self.dicts.active_name}", "ok")
            except Exception as exc:
                self.set_status(f"Metadata error: {exc}", "err")
        elif t == "create_dict":
            try:
                safe = self.dicts.create(str(msg.get("name", "")))
                self.set_status(f"Created dict: {safe}", "ok")
            except Exception as exc:
                self.set_status(f"Dict error: {exc}", "err")
        elif t == "delete_dict":
            try:
                safe = self.dicts.delete(str(msg.get("name", "")))
                if safe:
                    self.set_status(f"Deleted dict: {safe}", "ok")
            except Exception as exc:
                self.set_status(f"Delete error: {exc}", "err")
        elif t == "add_rule":
            res = self.dicts.add_rule(msg.get("wrong", ""), str(msg.get("right", "")))
            if res is not None:
                variants, canon_right = res
                self.set_status(f"Fixed: {canon_right} ← {', '.join(variants)}", "ok")
        elif t == "add_hotword":
            res = self.dicts.add_hotword(msg.get("word", ""), msg.get("weight", 2.0))
            if res is not None:
                word, weight = res
                self.set_status(f"Boosted: {word} (:{weight:g})", "ok")
        elif t == "remove_hotword":
            word = str(msg.get("word", "")).strip()
            if self.dicts.remove_hotword(word):
                self.set_status(f"Removed hotword: {word}", "ok")
        elif t == "remove_rule":
            wrong = str(msg.get("wrong", "")).strip()
            if self.dicts.remove_rule(str(msg.get("right", "")), wrong):
                self.set_status(f"Removed: {wrong}", "ok")
        elif t == "remove_group":
            right = str(msg.get("right", "")).strip()
            if self.dicts.remove_group(right):
                self.set_status(f"Deleted entry: {right}", "ok")
        elif t == "hub_search":
            try:
                folder_arg = msg.get("folder")
                folder_val = str(folder_arg) if folder_arg is not None else self.hub_last_folder
                data = await self.hub.search(
                    str(msg.get("q", "")),
                    folder=folder_val,
                    force=bool(msg.get("refresh", False)),
                )
                payload = {
                    "type": "hub_results",
                    "ok": True,
                    "last_folder": self.hub_last_folder,
                    "local_dicts": self.dicts.list_dictionaries(),
                    "active_dict": self.dicts.active_name,
                    **data,
                }
                await self.broadcast_json(payload)
            except Exception as exc:
                payload = {"type": "hub_results", "ok": False, "error": str(exc)}
                await self.broadcast_json(payload)
        elif t == "hub_set_folder":
            folder = self.set_hub_last_folder(msg.get("folder", ""))
            await self.broadcast_state()
            await self.broadcast_json({"type": "hub_folder", "folder": folder})
        elif t == "hub_download":
            try:
                res = await self.hub.download_entry(
                    self.dicts,
                    entry_id=str(msg.get("id", "")),
                    file_path=str(msg.get("file", "")),
                    merge=True,
                )
                action = "Merged" if res["merged"] else "Downloaded"
                warn = self.dictionary_language_warning()
                if warn:
                    print(f"[MynaRead] Warning: {warn}")
                self.set_status(f"{action} dict: {res['title']} ({res['entries']} entries)", "ok")
            except Exception as exc:
                self.set_status(f"Hub error: {exc}", "err")
        elif t == "set_browsing_mode":
            enabled = bool(msg.get("enabled", False))
            if enabled != self.browsing_mode:
                self.browsing_mode = enabled
                self._settings["browsing_mode"] = enabled
                self._save_settings()
            label = "Browsing mode: ON (audio won't reset)" if enabled else "Browsing mode: OFF"
            self.set_status(label, "ok")
        elif t == "set_music_mode":
            enabled = bool(msg.get("enabled", False))
            if enabled != self.music_mode:
                self.music_mode = enabled
                self._settings["music_mode"] = enabled
                self._save_settings()
            self._reset_asr_pipeline()
            if enabled:
                self.vocal_lookahead.start()
                if self.adv_live_vocal_playback:
                    self.live_vocal_monitor.start()
            else:
                self.vocal_lookahead.stop()
                self.live_vocal_monitor.stop()
                await asyncio.to_thread(self.vocal_sep.unload)
            label = "Music mode: ON (vocal isolation)" if enabled else "Music mode: OFF"
            self.set_status(label, "ok")
        elif t == "set_vad_enabled":
            enabled = bool(msg.get("enabled", True))
            if enabled != self.vad_enabled:
                self.vad_enabled = enabled
                self._settings["vad_enabled"] = enabled
                self._save_settings()
            self._reset_asr_pipeline()
            label = "VAD: ON" if enabled else "VAD: OFF (fixed chunks)"
            self.set_status(label, "ok")
        elif t == "set_vad_params":
            raw_params = msg.get("params")
            if not isinstance(raw_params, dict):
                return
            updated = self._clamp_vad_params(raw_params, base=self.vad_params)
            if updated != self.vad_params:
                self.vad_params = updated
                self._settings["vad_params"] = dict(self.vad_params)
                self._save_settings()
                self._build_vad_gates()
                self._reset_asr_pipeline()
            await self.broadcast_state()
            self.set_status("VAD settings updated", "ok")
        elif t == "reset_vad_params":
            defaults = self._default_vad_params()
            if defaults != self.vad_params:
                self.vad_params = defaults
                self._settings.pop("vad_params", None)
                self._save_settings()
                self._build_vad_gates()
                self._reset_asr_pipeline()
            await self.broadcast_state()
            self.set_status("VAD settings reset to defaults", "ok")
        elif t == "set_chunk_max_sec":
            try:
                raw_sec = float(msg["value"])
                if raw_sec != raw_sec or raw_sec in (float("inf"), float("-inf")):
                    return
                new_sec = round(max(2.0, min(10.0, raw_sec)) * 2.0) / 2.0
                changed = (
                    new_sec != self.chunk_max_sec
                    or self.chunk_max_sec_by_model.get(self.current_model_key) != new_sec
                )
                self.chunk_max_sec = new_sec
                self.chunk_max_sec_by_model[self.current_model_key] = new_sec
                self.chunk_gate.set_max_sec(new_sec)
                if changed:
                    self._settings["chunk_max_sec_by_model"] = dict(self.chunk_max_sec_by_model)
                    self._save_settings()
                await self.broadcast_state()
            except Exception:
                pass
        elif t == "set_whisper_rolling_prompt":
            enabled = bool(msg.get("enabled", True))
            if enabled != self.whisper_rolling_prompt:
                self.whisper_rolling_prompt = enabled
                self._settings["whisper_rolling_prompt"] = enabled
                self._save_settings()
            self.asr_cmd_q.put(("set_rolling_prompt", self.buffer_epoch, 0, 0.0, enabled, 0.0))
            await self.broadcast_state()
            self.set_status(
                "Whisper rolling prompt: ON" if enabled else "Whisper rolling prompt: OFF",
                "ok",
            )
        elif t == "set_show_cuda_models":
            enabled = bool(msg.get("enabled", False))
            switched_fallback = False
            if enabled != self.show_cuda_models:
                self.show_cuda_models = enabled
                self._settings["show_cuda_models"] = enabled
                switched_fallback = self._ensure_active_model_visible()
                self._save_settings()
            await self.broadcast_state()
            if switched_fallback:
                self.set_status(f"Loading {USER_MODELS[self.current_model_key]['label']}...", "loading")
            else:
                self.set_status("CUDA models: Shown" if enabled else "CUDA models: Hidden", "ok")
        elif t == "set_max_vram_gb":
            try:
                raw_vram = float(msg["value"])
            except (KeyError, TypeError, ValueError):
                return
            if not np.isfinite(raw_vram):
                return
            new_vram = round(max(0.0, min(256.0, raw_vram)), 2)
            switched_fallback = False
            if new_vram != self.max_vram_gb:
                self.max_vram_gb = new_vram
                self._settings["max_vram_gb"] = new_vram
                switched_fallback = self._ensure_active_model_visible()
                self._save_settings()
            await self.broadcast_state()
            if switched_fallback:
                self.set_status(f"Loading {USER_MODELS[self.current_model_key]['label']}...", "loading")
            else:
                self.set_status(f"Max GPU VRAM: {new_vram:g} GB", "ok")
        elif t == "set_model_hidden":
            key = msg.get("model")
            if not isinstance(key, str) or key not in USER_MODELS:
                return
            want_hidden = bool(msg.get("hidden", False))
            label = USER_MODELS[key].get("label", key)
            if want_hidden:
                visible = self._visible_model_keys()
                if visible == [key]:
                    await self.broadcast_state()
                    self.set_status("At least one model must remain visible", "err")
                    return
                changed = key not in self.hidden_models
                self.hidden_models.add(key)
                self._settings["hidden_models"] = sorted(self.hidden_models)
                switched_fallback = self._ensure_active_model_visible()
                if changed or switched_fallback:
                    self._save_settings()
                await self.broadcast_state()
                if switched_fallback:
                    self.set_status(f"Loading {USER_MODELS[self.current_model_key]['label']}...", "loading")
                else:
                    self.set_status(f"Hidden: {label}", "ok")
            else:
                changed = key in self.hidden_models
                self.hidden_models.discard(key)
                self._settings["hidden_models"] = sorted(self.hidden_models)
                if changed:
                    self._save_settings()
                await self.broadcast_state()
                self.set_status(f"Shown: {label}", "ok")
        elif t == "delete_model":
            key = msg.get("model")
            if not isinstance(key, str) or key not in USER_MODELS:
                return
            label = USER_MODELS[key].get("label", key)
            visible = self._visible_model_keys()
            if visible == [key]:
                await self.broadcast_state()
                self.set_status("At least one model must remain visible", "err")
                return

            was_hidden = key in self.hidden_models
            self.hidden_models.add(key)
            self._settings["hidden_models"] = sorted(self.hidden_models)
            switched_fallback = self._ensure_active_model_visible()
            if not was_hidden or switched_fallback:
                self._save_settings()
                await self.broadcast_state()

            await asyncio.to_thread(self._wait_for_model_unloaded, key, 10.0)

            protected_keys = set(self._visible_model_keys())
            protected_keys.add(self.current_model_key)
            with self._model_state_cond:
                if self._loaded_model_key and self._loaded_model_key != key:
                    protected_keys.add(self._loaded_model_key)

            result = await asyncio.to_thread(
                delete_model_files,
                key,
                models=USER_MODELS,
                protected_model_keys=protected_keys,
            )
            await asyncio.to_thread(self._refresh_model_disk_cache)
            await self.broadcast_state()

            if result["errors"]:
                self.set_status(f"Could not delete {label}: {result['errors'][0]}", "err")
            elif result["deleted_bytes"] > 0 or result["deleted_files"] > 0:
                freed = self._format_bytes(result["deleted_bytes"])
                self.set_status(f"Deleted {freed} · {label}", "ok")
            elif result["kept_shared_by"]:
                sib_labels = ", ".join(
                    USER_MODELS[s].get("label", s) for s in result["kept_shared_by"] if s in USER_MODELS
                )
                self.set_status(f"Hidden · shared files kept for {sib_labels}", "ok")
            else:
                self.set_status(f"Hidden · no local files on disk ({label})", "ok")
        elif t == "refresh_model_storage":
            await asyncio.to_thread(self._refresh_model_disk_cache)
            await self.broadcast_state()
        elif t == "set_keep_server_running":
            enabled = bool(msg.get("enabled", False))
            if enabled != self.keep_server_running:
                self.keep_server_running = enabled
                self._settings["keep_server_running"] = enabled
                self._save_settings()
            await self.broadcast_state()
            self.set_status(
                "Server stays running when popup closes"
                if enabled
                else "Server stops automatically when popup closes",
                "ok",
            )
        elif t == "set_save_all_tracks":
            enabled = bool(msg.get("enabled", False))
            if enabled != self.save_all_tracks:
                self.save_all_tracks = enabled
                self._settings["save_all_tracks"] = enabled
                self._save_settings()
            await self.broadcast_state()
            self.set_status(
                "Transcript save: All tracks in session"
                if enabled
                else "Transcript save: Current track only",
                "ok",
            )
        elif t == "set_adv_vocal_playback":
            enabled = bool(msg.get("enabled", False))
            self.adv_vocal_playback = enabled
            await self.broadcast_state()
            self.set_status(
                "Adv: File vocal playback ON" if enabled else "Adv: File vocal playback OFF",
                "ok",
            )
        elif t == "set_adv_live_vocal_playback":
            enabled = bool(msg.get("enabled", False))
            self.adv_live_vocal_playback = enabled
            if enabled and self.music_mode:
                self.live_vocal_monitor.start()
            else:
                self.live_vocal_monitor.stop()
            await self.broadcast_state()
            self.set_status(
                "Adv: Live vocal monitor ON" if enabled else "Adv: Live vocal monitor OFF",
                "ok",
            )
        elif t == "set_vocal_rms_gate":
            try:
                raw_gate = float(msg["value"])
                if raw_gate != raw_gate or raw_gate in (float("inf"), float("-inf")):
                    return
                new_gate = round(max(0.0, min(0.2, raw_gate)), 4)
                if new_gate != self.vocal_rms_gate:
                    self.vocal_rms_gate = new_gate
                    self.live_vocal_monitor.set_rms_gate(new_gate)
                    self._settings["vocal_rms_gate"] = new_gate
                    self._save_settings()
                await self.broadcast_state()
                self.set_status(f"Vocal gate: {new_gate:.3f}", "ok")
            except Exception:
                pass
        elif t == "set_server_port":
            try:
                raw_port = int(msg.get("port"))
            except (TypeError, ValueError):
                self.set_status("Invalid port number", "err")
                return
            if not (1024 <= raw_port <= 65535):
                self.set_status("Port must be 1024–65535", "err")
                return
            self.saved_port = raw_port
            self._settings["port"] = raw_port
            self._save_settings()
            await self.broadcast_state()
            if raw_port == self.server_port:
                self.set_status(f"Port {raw_port} saved", "ok")
            else:
                self.set_status(f"Port {raw_port} saved (restart required)", "ok")
        elif t == "set_delay":
            try:
                raw_delay = float(msg["value"])
                if raw_delay != raw_delay or raw_delay in (float("inf"), float("-inf")):
                    return
                new_delay = round(max(MIN_DELAY_SECONDS, min(MAX_DELAY_SECONDS, raw_delay)), 1)
                changed = (
                    new_delay != self.delay_seconds
                    or self.delay_by_model.get(self.current_model_key) != new_delay
                )
                self.delay_seconds = new_delay
                self.delay_by_model[self.current_model_key] = new_delay
                if changed:
                    self._settings["delay_by_model"] = dict(self.delay_by_model)
                    self._settings["delay_seconds"] = new_delay
                    self._save_settings()
                await self.broadcast_state()
            except Exception:
                pass
        elif t == "set_lead":
            try:
                raw_lead = float(msg["value"])
                if raw_lead != raw_lead or raw_lead in (float("inf"), float("-inf")):
                    return
                new_lead = round(max(MIN_CAPTION_LEAD, min(MAX_CAPTION_LEAD, raw_lead)), 2)
                if new_lead != self.caption_lead:
                    self.caption_lead = new_lead
                    self._settings["caption_lead"] = new_lead
                    self._save_settings()
                await self.broadcast_state()
            except Exception:
                pass
        elif t == "register_lead":
            if ws is None:
                return
            if not bool(msg.get("enabled", False)):
                self.ws_lead_overrides.pop(ws, None)
                return
            try:
                raw_lead = float(msg["value"])
                if raw_lead != raw_lead or raw_lead in (float("inf"), float("-inf")):
                    return
                self.ws_lead_overrides[ws] = round(
                    max(MIN_CAPTION_LEAD, min(MAX_CAPTION_LEAD, raw_lead)), 2
                )
            except Exception:
                pass
        elif t == "reset_settings":
            await self.reset_all_settings()
        elif t == "seek_to":
            self._retranscribed_ids.clear()
            cap_id = msg.get("id")
            cap = self._find_caption_by_id(int(cap_id)) if cap_id is not None else None
            raw_time = (
                float(cap["start_time"])
                if (cap and isinstance(cap.get("start_time"), (int, float)))
                else float(msg.get("time", 0.0))
            )
            cap_epoch = int(cap["epoch"]) if cap else int(msg.get("epoch", self.track_epoch))

            clamped = cap_epoch < self.track_epoch
            target_time = 0.0 if clamped else max(0.0, raw_time - 0.3)

            self._ignore_external_seek_until = time.monotonic() + 1.2
            self._awaiting_jump_audio = True
            if cap is not None:
                self._active_caption_id = cap["id"]
                jump_msg: dict[str, Any] = {
                    "type": "jump_highlight",
                    "id": cap["id"],
                    "text": cap["text"],
                    "epoch": cap_epoch,
                    "time": round(target_time, 2),
                    "clamped": clamped,
                }
                if cap.get("original_text"):
                    jump_msg["original_text"] = cap["original_text"]
                await self.broadcast_json(jump_msg)

            if self.file_player is not None:
                pos = self.file_player.seek_to(target_time)
                with self._clock_lock:
                    self._media_ref = (
                        time.monotonic(),
                        self.track_epoch,
                        pos,
                        self._file_rate,
                        not self.file_player.is_playing,
                    )
                self.flush_buffers()
                note = "Previous chapter — jumped to start" if clamped else f"Jumped to {pos:.1f}s"
                self.set_status(note, "ok")
            elif self.bridge_ws:
                with self._clock_lock:
                    prev_rate = self._media_ref[3] if self._media_ref else 1.0
                    prev_paused = self._media_ref[4] if self._media_ref else False
                    self._media_ref = (
                        time.monotonic(),
                        self.track_epoch,
                        target_time,
                        prev_rate,
                        prev_paused,
                    )
                await self.send_bridge_cmd({"type": "seek_to", "time": target_time})
                self.flush_buffers()
                if clamped:
                    self.set_status("Previous chapter — jumped to start", "ok")
        elif t == "seek":
            self._retranscribed_ids.clear()
            delta = float(msg.get("delta", 0.0))
            self._awaiting_jump_audio = False
            if self.file_player is not None:
                pos = self.file_player.seek(delta)
                with self._clock_lock:
                    self._media_ref = (
                        time.monotonic(),
                        self.track_epoch,
                        pos,
                        self._file_rate,
                        not self.file_player.is_playing,
                    )
                self.flush_buffers()
                self.set_status(f"Seek: {pos:.1f}s", "ok")
            elif self.bridge_ws:
                now = time.monotonic()
                prev_est = self._estimate_media_time(now)
                if prev_est is not None:
                    with self._clock_lock:
                        prev_rate = self._media_ref[3] if self._media_ref else 1.0
                        prev_paused = self._media_ref[4] if self._media_ref else False
                        self._media_ref = (
                            now,
                            self.track_epoch,
                            max(0.0, prev_est + delta),
                            prev_rate,
                            prev_paused,
                        )
                self._ignore_external_seek_until = now + 1.0
                await self.send_bridge_cmd({"type": "seek", "delta": delta})
                self.flush_buffers()
        elif t == "toggle":
            if self.file_player is not None:
                playing = self.file_player.toggle()
                with self._clock_lock:
                    self._media_ref = (
                        time.monotonic(),
                        self.track_epoch,
                        self.file_player.position_sec,
                        self._file_rate,
                        not playing,
                    )
                self.flush_buffers()
                self.set_status("Playing" if playing else "Paused", "ok")
                if not playing and self.autosave_enabled:
                    await self._flush_autosave_if_dirty()
            elif self.bridge_ws:
                self._ignore_external_seek_until = time.monotonic() + 1.0
                await self.send_bridge_cmd({"type": "toggle"})
                self.flush_buffers()
        elif t == "set_rate":
            rate = max(0.5, min(3.0, float(msg.get("rate", 1.0))))
            if self.file_player is not None:
                self._file_rate = rate
                self.file_player.set_rate(rate)
                self.flush_buffers()
            elif self.bridge_ws:
                self._ignore_external_seek_until = time.monotonic() + 1.0
                await self.send_bridge_cmd({"type": "set_rate", "rate": rate})
                self.flush_buffers()
        elif t == "set_local_audio":
            enabled = bool(msg.get("enabled", False))
            try:
                self.speaker.set_enabled(enabled)
                await self.broadcast_state()
                if enabled and self._audio_stream_active:
                    await self.broadcast_json({"type": "stream_status", "active": True})
            except Exception as exc:
                self.set_status(f"Speaker error: {exc}", "err")
        elif t == "set_ws_audio":
            if ws is not None:
                if bool(msg.get("enabled", False)):
                    self.ws_no_audio.discard(ws)
                else:
                    self.ws_no_audio.add(ws)
        elif t == "set_audio_quality":
            if ws is not None:
                raw_q = str(msg.get("quality") or "hq").strip().lower()
                qual = "voice" if raw_q == "voice" else "hq"
                self.ws_quality[ws] = qual
                await ws.send_str(json.dumps({
                    "type": "audio_quality_ack",
                    "quality": qual,
                }))
        elif t == "clear_transcript":
            self.clear_transcript()
            await self.broadcast_json(self.transcript_replace_payload())
            self.set_status("Transcript cleared", "ok")
        elif t == "delete_caption":
            try:
                cap_id = int(msg.get("id"))
            except (TypeError, ValueError):
                return
            if self.delete_caption(cap_id):
                await self.broadcast_json({
                    "type": "caption_delete",
                    "id": cap_id,
                    "active_id": self._active_caption_id,
                })
                self.set_status("Deleted line", "ok")
        elif t == "set_retranscribe":
            enabled = bool(msg.get("enabled", False))
            self.retranscribe_mode = enabled
            self._retranscribed_ids.clear()
            self._asr_skipped = False
            self._reset_asr_pipeline()
            await self.broadcast_json({
                "type": "asr_status",
                "skipped": False,
                "retranscribe": self.retranscribe_mode,
            })
            await self.broadcast_state()
            self.set_status("Re-transcribe: ON" if enabled else "Follow-Along: ON", "ok")
        elif t == "set_autosave":
            enabled = bool(msg.get("enabled", False))
            if enabled:
                req_name = str(msg.get("file_name") or "").strip()
                if not req_name:
                    self.set_status("Select a file in transcripts/ for autosave", "err")
                    await self.broadcast_state()
                    return
                try:
                    target_path = self._safe_transcript_path(req_name, allow_existing=True)
                    existed = target_path.is_file()
                    self.autosave_filename = target_path.name
                except Exception as exc:
                    self.set_status(f"Autosave error: {exc}", "err")
                    await self.broadcast_state()
                    return
                self.autosave_enabled = True
                self._autosave_last_ts = 0.0
                if self.caption_history:
                    try:
                        self._perform_autosave()
                    except Exception as exc:
                        self.autosave_enabled = False
                        self.set_status(f"Autosave error: {exc}", "err")
                        await self.broadcast_state()
                        return
                action = "appending to" if existed else "saving to"
                self.set_status(f"Autosave ON ({action} {self.autosave_filename})", "ok")
            else:
                await self._stop_autosave("manual")

    async def reset_all_settings(self) -> None:
        """Revert all server & runtime settings to defaults (keeps transcripts and dictionaries)."""
        self._settings = {}
        self._save_settings()

        self.show_cuda_models = False
        self.max_vram_gb = float(DEFAULT_MAX_VRAM_GB)
        self.hidden_models = set()
        self.keep_server_running = False
        self.save_all_tracks = False
        default_model = self._fallback_model_key()
        model_changed = default_model != self.current_model_key
        self.current_model_key = default_model

        self.delay_by_model = {}
        self.delay_seconds = self._get_delay_for_model(default_model)
        self.languages_by_model = {}
        self.current_language = self._get_language_for_model(default_model)
        self.translation_enabled = False
        self.translation_targets_by_model = {}
        self.translation_target = self._get_translation_target_for_model(default_model)
        self.caption_lead = float(DEFAULT_CAPTION_LEAD)
        self.ws_lead_overrides.clear()

        self.browsing_mode = False
        self.music_mode = False
        self.vad_enabled = True
        self.vad_params = self._default_vad_params()
        self._build_vad_gates()
        self.chunk_max_sec_by_model = {}
        self.chunk_max_sec = self._get_chunk_max_sec_for_model(default_model)
        self.chunk_gate.set_max_sec(self.chunk_max_sec)
        self.vocal_rms_gate = float(VOCAL_RMS_GATE)
        self.live_vocal_monitor.set_rms_gate(self.vocal_rms_gate)
        self.whisper_rolling_prompt = True
        self.hub_last_folder = ""

        self.adv_vocal_playback = False
        self.adv_live_vocal_playback = False
        self.saved_port = SERVER_PORT

        self.vocal_lookahead.stop()
        self.live_vocal_monitor.stop()
        await asyncio.to_thread(self.vocal_sep.unload)
        self._reset_asr_pipeline()
        self.asr_cmd_q.put(("set_rolling_prompt", self.buffer_epoch, 0, 0.0, True, 0.0))
        self.asr_cmd_q.put(("set_translation", self.buffer_epoch, 0, 0.0, (False, ""), 0.0))

        if model_changed:
            self.model_version += 1
            self.model_cmd_q.put((default_model, self.model_version))
        else:
            self.asr_cmd_q.put(("set_language", self.buffer_epoch, 0, 0.0, self.current_language, 0.0))

        await self.broadcast_json({"type": "settings_reset"})
        await self.broadcast_state()
        port_note = f" (restart to restore port {SERVER_PORT})" if self.server_port != SERVER_PORT else ""
        self.set_status(f"Settings reset to defaults{port_note}", "ok")

    def _build_phone_url(self, ip: str) -> str:
        token_q = f"?token={urllib.parse.quote(self.access_token)}" if self.access_token else ""
        return f"http://{ip}:{self.server_port}/welcome{token_q}"

    def _refresh_network_ips(self) -> tuple[str, str]:
        self.tailscale_ip = detect_tailscale_ip()
        self.lan_ip = get_lan_ip()
        return self.tailscale_ip, self.lan_ip

    async def enable_phone_access(self, mode: str = "auto") -> dict[str, Any]:
        """Start listening on Tailscale IP (preferred) or LAN IP without restarting."""
        if self._runner is None:
            raise RuntimeError("Server is not ready yet")

        async with self._phone_lock:
            ts_ip, lan_ip = self._refresh_network_ips()
            req = str(mode or "auto").strip().lower()

            if req == "tailscale":
                if not ts_ip:
                    raise ValueError(
                        "Tailscale is not detected. Make sure Tailscale is installed and connected."
                    )
                chosen_mode = "tailscale"
                bind_ip = ts_ip
            elif req == "lan":
                if not lan_ip or lan_ip == "127.0.0.1":
                    raise ValueError("No Wi-Fi or LAN network interface detected.")
                chosen_mode = "lan"
                bind_ip = lan_ip
            else:
                if ts_ip:
                    chosen_mode = "tailscale"
                    bind_ip = ts_ip
                elif lan_ip and lan_ip != "127.0.0.1":
                    chosen_mode = "lan"
                    bind_ip = lan_ip
                else:
                    raise ValueError(
                        "No Tailscale or Wi-Fi/LAN network detected. Connect to a network first."
                    )

            # Already active on the exact same mode and IP
            if (
                self._phone_site is not None
                and self.phone_access_active
                and self.phone_access_mode == chosen_mode
                and self.phone_access_ip == bind_ip
            ):
                return {
                    "active": True,
                    "mode": chosen_mode,
                    "ip": bind_ip,
                    "tailscale_available": bool(ts_ip),
                    "tailscale_ip": ts_ip,
                }

            # Close previous remote listener before switching mode/IP
            if self._phone_site is not None:
                try:
                    await self._phone_site.stop()
                except Exception:
                    pass
                self._phone_site = None

            if not self.access_token:
                self.access_token, self.pin_generated = resolve_access_token(ACCESS_TOKEN, True)

            new_site = web.TCPSite(self._runner, bind_ip, self.server_port)
            try:
                await new_site.start()
            except Exception as exc:
                if self.pin_generated:
                    self.access_token = ""
                    self.pin_generated = False
                self.phone_access_active = False
                self.phone_access_mode = ""
                self.phone_access_ip = ""
                self.phone_url = ""
                self._phone_access_rev += 1
                await self.broadcast_state()
                raise RuntimeError(f"Could not bind {bind_ip}:{self.server_port}: {exc}") from exc

            self._phone_site = new_site
            self.phone_access_active = True
            self.phone_access_mode = chosen_mode
            self.phone_access_ip = bind_ip
            self.phone_url = self._build_phone_url(bind_ip)
            self._phone_access_rev += 1

        label = "Tailscale" if chosen_mode == "tailscale" else "Home Wi-Fi / LAN"
        print(f"[MynaRead] Phone access ON ({label}): {self.phone_url}")
        if self.pin_generated:
            print(f"[MynaRead] Session PIN     : {self.access_token}  (auto-generated)")
        await self.broadcast_state()
        self.set_status(f"Phone access ON ({label})", "ok")
        return {
            "active": True,
            "mode": chosen_mode,
            "ip": bind_ip,
            "tailscale_available": bool(ts_ip),
            "tailscale_ip": ts_ip,
        }

    async def disable_phone_access(self) -> dict[str, Any]:
        """Stop the external listener and disconnect any remote WebSocket clients."""
        async with self._phone_lock:
            ts_ip, _ = self._refresh_network_ips()
            if self._phone_site is not None:
                try:
                    await self._phone_site.stop()
                except Exception:
                    pass
                self._phone_site = None

            self.phone_access_active = False
            self.phone_access_mode = ""
            self.phone_access_ip = ""
            self.phone_url = ""
            if self.pin_generated:
                self.access_token = ""
                self.pin_generated = False
            self._phone_access_rev += 1

            # Disconnect non-localhost WebSocket clients
            remote_ws = [
                ws for ws, addr in list(self._ws_remote.items())
                if addr not in ("127.0.0.1", "::1")
            ]
            for ws in remote_ws:
                try:
                    await ws.close(code=1000, message=b"Phone access disabled")
                except Exception:
                    pass
                self.ws_clients.discard(ws)
                self.ws_no_audio.discard(ws)
                self.ws_quality.pop(ws, None)
                self.ws_lead_overrides.pop(ws, None)
                self._ws_remote.pop(ws, None)

        print("[MynaRead] Phone access OFF (local-only)")
        await self.broadcast_state()
        self.set_status("Phone access OFF (local-only)", "ok")
        return {
            "active": False,
            "mode": "",
            "ip": "",
            "tailscale_available": bool(ts_ip),
            "tailscale_ip": ts_ip,
        }
    
    def load_audio_file(self, file_path: str) -> LocalFilePlayer:
        """Stop any existing capture/file player and immediately start streaming a local file."""
        new_player_holder: list[LocalFilePlayer] = []

        def on_file_data(data: bytes) -> None:
            now = time.monotonic()
            if new_player_holder:
                self._record_clock(now, new_player_holder[0].last_chunk_start_sec, self._file_rate)
            self.raw_audio_q.append((now, data, self.capture_rate, self.capture_channels))

        new_player = LocalFilePlayer(
            file_path,
            on_data=on_file_data,
            loop=LOOP_AUDIO_FILE,
            status_cb=self.set_status,
        )
        new_player_holder.append(new_player)

        if self._last_chapter_sig is not None and self.autosave_enabled and not self.save_all_tracks:
            self._stop_autosave_sync("track change")

        old_capture = self.capture
        self.file_player = None
        self.capture = None
        if old_capture is not None:
            try:
                old_capture.stop()
                if hasattr(old_capture, "close"):
                    old_capture.close()
            except Exception:
                pass

        self.audio_file = str(new_player.path)
        self._last_browse_dir = new_player.path.parent
        self.capture_backend = "file"
        self.file_player = new_player
        self.capture = new_player
        self.capture_rate = new_player.sample_rate
        self.capture_channels = new_player.channels

        if self._last_chapter_sig is not None:
            self.track_epoch += 1
        self._last_chapter_sig = f"file:{new_player.path}"
        self.chapter_titles[self.track_epoch] = new_player.path.name
        self._file_rate = 1.0
        self._active_caption_id = None
        self._awaiting_jump_audio = False
        now_load = time.monotonic()
        with self._clock_lock:
            self._epoch_marks.append((now_load, self.track_epoch))
            self._media_ref = (now_load, self.track_epoch, 0.0, 1.0, False)
        self._last_played_epoch = self.track_epoch

        self.flush_buffers()
        new_player.start()
        print(
            f"[MynaRead] File playback active: '{new_player.path.name}' "
            f"({new_player.duration_sec:.1f}s, {new_player.sample_rate} Hz, {new_player.channels} ch)"
        )
        return new_player

    def start_audio_capture(self) -> None:
        if self.capture_backend == "file":
            if not self.audio_file:
                self.set_status("No audio file set (click Browse... or pass --file)", "err")
                return
            try:
                self.load_audio_file(self.audio_file)
            except Exception as exc:
                self.set_status(f"File error: {exc}", "err")
            return

        if self.capture_backend == "extension":
            self.capture = None
            self.capture_rate = STREAM_SAMPLE_RATE
            self.capture_channels = STREAM_CHANNELS
            print("[MynaRead] Waiting for Chrome extension audio (/ws/tab_audio)...")
            return

        if self.capture_backend == "vb_cable":
            import sounddevice as sd

            match_candidates = [CAPTURE_DEVICE_MATCH.lower()]
            if os.name != "nt" and CAPTURE_DEVICE_MATCH == "CABLE Output":
                if sys.platform == "darwin":
                    match_candidates.extend(["blackhole", "soundflower", "loopback"])
                else:
                    match_candidates.extend(["monitor of"])

            dev_idx = None
            devices = sd.query_devices()
            for cand in match_candidates:
                for i, d in enumerate(devices):
                    if cand in d["name"].lower() and d["max_input_channels"] > 0:
                        dev_idx = i
                        break
                if dev_idx is not None:
                    break

            if dev_idx is None:
                avail = [d["name"] for d in devices if d["max_input_channels"] > 0]
                hint = (
                    " (install BlackHole or set CAPTURE_DEVICE_MATCH)"
                    if sys.platform == "darwin"
                    else (" (use a PulseAudio/PipeWire Monitor or set CAPTURE_DEVICE_MATCH)" if os.name != "nt" else "")
                )
                self.set_status(f"Could not find input matching '{CAPTURE_DEVICE_MATCH}'{hint}", "err")
                print(f"[MynaRead] Available input devices: {avail}")
                return

            info = devices[dev_idx]
            self.capture_rate = int(info["default_samplerate"] or CAPTURE_FALLBACK_RATE)
            self.capture_channels = min(2, int(info["max_input_channels"]))

            def on_sd_data(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
                self.raw_audio_q.append((time.monotonic(), indata.tobytes(), self.capture_rate, self.capture_channels))

            self.capture = sd.InputStream(
                device=dev_idx,
                samplerate=self.capture_rate,
                channels=self.capture_channels,
                dtype="float32",
                callback=on_sd_data,
            )
            self.capture.start()
            print(f"[MynaRead] Virtual audio capture active: '{info['name']}' ({self.capture_rate} Hz, {self.capture_channels} ch)")
            return

        # Fallback: Windows WASAPI process loopback
        if os.name != "nt":
            self.set_status("WASAPI loopback (proctap) is Windows-only; use extension, vb_cable, or file", "err")
            return

        from proctap import ProcessAudioCapture
        import proctap

        pid = find_dedicated_chrome_pid(CHROME_PROFILE_DIR, timeout=15.0)
        if not pid:
            self.set_status("Could not find dedicated browser PID", "err")
            return
        print(f"[MynaRead] Attaching WASAPI loopback to browser PID {pid}...")

        def on_audio_data(data: bytes, *args: Any) -> None:
            if not data:
                return
            self.raw_audio_q.append((time.monotonic(), data, self.capture_rate, self.capture_channels))

        kwargs: dict[str, Any] = {"pid": pid, "on_data": on_audio_data}
        sig = inspect.signature(ProcessAudioCapture.__init__)
        if "sample_format" in sig.parameters and hasattr(proctap, "SampleFormat"):
            kwargs["sample_format"] = proctap.SampleFormat.FLOAT32

        self.capture = ProcessAudioCapture(**kwargs)
        self.capture_rate = int(getattr(self.capture, "sample_rate", CAPTURE_FALLBACK_RATE) or CAPTURE_FALLBACK_RATE)
        self.capture_channels = int(getattr(self.capture, "channels", CAPTURE_FALLBACK_CHANNELS) or CAPTURE_FALLBACK_CHANNELS)
        self.capture.start()
        print(f"[MynaRead] Audio capture active ({self.capture_rate} Hz, {self.capture_channels} ch)")

    # -- Audio Pump and Delay Ring Task --

    async def audio_pump_loop(self) -> None:
        while not self._stop_event.is_set():
            processed_any = False
            while self.raw_audio_q:
                processed_any = True
                ts, raw_bytes, sr, ch = self.raw_audio_q.popleft()
                if len(raw_bytes) % 4 == 0:
                    pcm = np.frombuffer(raw_bytes, dtype=np.float32)
                elif len(raw_bytes) % 2 == 0:
                    pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                else:
                    continue

                if ch > 1:
                    usable = (pcm.size // ch) * ch
                    if usable == 0:
                        continue
                    frames = pcm[:usable].reshape(-1, ch)
                    mono = frames.mean(axis=1)
                else:
                    frames = pcm.reshape(-1, 1)
                    mono = pcm

                stereo_pkt: Optional[np.ndarray] = None
                if self.music_mode and self.file_player is None:
                    stereo_pkt = frames[:, :2] if ch >= 2 else np.repeat(frames[:, :1], 2, axis=1)
                    stereo_pkt = np.ascontiguousarray(stereo_pkt, dtype=np.float32)
                    if self.adv_live_vocal_playback:
                        self.live_vocal_monitor.push(ts, stereo_pkt, sr)

                pkt_epoch = self._epoch_at(ts)
                pkt_media_time = self._estimate_media_time(ts, expected_epoch=pkt_epoch)

                # Path 1: HQ Stereo passthrough (48 kHz stereo int16) for speakers and HQ clients
                if ch == STREAM_CHANNELS and sr == STREAM_SAMPLE_RATE:
                    hq_f32 = frames.reshape(-1)
                    if hq_f32.size:
                        pcm16 = np.clip(hq_f32 * 32767.0, -32768, 32767).astype(np.int16).tobytes()
                        self.delay_ring.append((ts, pcm16, pkt_epoch, pkt_media_time))
                else:
                    left_out = self.resampler_stream_l.push(frames[:, 0], sr)
                    right_src = frames[:, 1] if ch >= 2 else frames[:, 0]
                    right_out = self.resampler_stream_r.push(right_src, sr)
                    n_frames = min(left_out.size, right_out.size)
                    if n_frames > 0:
                        interleaved = np.empty(n_frames * 2, dtype=np.float32)
                        interleaved[0::2] = left_out[:n_frames]
                        interleaved[1::2] = right_out[:n_frames]
                        pcm16 = np.clip(interleaved * 32767.0, -32768, 32767).astype(np.int16).tobytes()
                        self.delay_ring.append((ts, pcm16, pkt_epoch, pkt_media_time))

                # Path 2: VAD / ChunkGate -> ASR queue (all 4 music_mode x vad_enabled combos)
                if self.vad is not None:
                    est_time = pkt_media_time
                    covered_end = self._covered_end_for_epoch(pkt_epoch)
                    skip_asr = (
                        not self.retranscribe_mode
                        and est_time is not None
                        and covered_end is not None
                        and est_time < (covered_end - 0.6)
                    )
                    if skip_asr:
                        if not self._asr_skipped:
                            self._asr_skipped = True
                            self.resampler_asr.reset()
                            self.vad.reset()
                            self.chunk_gate.reset()
                            self._clear_live_stereo()
                            while True:
                                try:
                                    self.asr_cmd_q.get_nowait()
                                except queue.Empty:
                                    break
                            self.asr_cmd_q.put(("reset", self.buffer_epoch, 0, 0.0, None, 0.0))
                            if self._pending_partial_task is not None:
                                self._pending_partial_task[1].cancel()
                                self._pending_partial_task = None
                            await self.broadcast_json({
                                "type": "asr_status",
                                "skipped": True,
                                "retranscribe": False,
                            })
                    else:
                        if self._asr_skipped:
                            self._asr_skipped = False
                            await self.broadcast_json({
                                "type": "asr_status",
                                "skipped": False,
                                "retranscribe": self.retranscribe_mode,
                            })
                        asr_f32 = self.resampler_asr.push(mono, sr)
                        if asr_f32.size:
                            fp = self.file_player
                            if self.music_mode and (fp is None or not self.vad_enabled):
                                if stereo_pkt is None:
                                    stereo_pkt = frames[:, :2] if ch >= 2 else np.repeat(frames[:, :1], 2, axis=1)
                                    stereo_pkt = np.ascontiguousarray(stereo_pkt, dtype=np.float32)

                                if self._live_stereo_sr and self._live_stereo_sr != sr:
                                    self._clear_live_stereo()
                                self._live_stereo_sr = sr
                                max_pre_samples = int((float(CHUNK_PRE_ROLL_MS) / 1000.0) * sr)

                                events = self.chunk_gate.push(asr_f32, ts)
                                for kind, utt_id, start_ts, _chunk in events:
                                    if kind == "start":
                                        pre = (
                                            np.concatenate(list(self._live_stereo_preroll), axis=0)
                                            if self._live_stereo_preroll
                                            else np.empty((0, 2), dtype=np.float32)
                                        )
                                        self._live_stereo_preroll.clear()
                                        self._live_stereo_preroll_len = 0
                                        self._live_stereo_buf = [pre, stereo_pkt.copy()] if pre.shape[0] else [stereo_pkt.copy()]
                                        self._live_utt_media_start = self._estimate_media_time(start_ts)
                                    elif kind == "chunk":
                                        self._live_stereo_buf.append(stereo_pkt.copy())
                                    elif kind == "end":
                                        if self._live_stereo_buf:
                                            stereo_chunk = np.concatenate(self._live_stereo_buf, axis=0)
                                            self._live_stereo_buf.clear()
                                        else:
                                            stereo_chunk = np.empty((0, 2), dtype=np.float32)
                                        payload = (
                                            stereo_chunk,
                                            sr,
                                            fp.path if fp is not None else None,
                                            self._live_utt_media_start,
                                            self._estimate_media_time(ts),
                                        )
                                        self._live_utt_media_start = None
                                        self.asr_cmd_q.put(("vocal_end", self.buffer_epoch, utt_id, start_ts, payload, ts))

                                if not events:
                                    if self._live_stereo_buf:
                                        self._live_stereo_buf.append(stereo_pkt.copy())
                                    else:
                                        self._live_stereo_preroll.append(stereo_pkt.copy())
                                        self._live_stereo_preroll_len += stereo_pkt.shape[0]
                                        while self._live_stereo_preroll_len > max_pre_samples and self._live_stereo_preroll:
                                            oldest = self._live_stereo_preroll.popleft()
                                            self._live_stereo_preroll_len -= oldest.shape[0]
                            elif self.music_mode and fp is not None and self.vad_enabled:
                                vad_input = asr_f32
                                if est_time is not None:
                                    pkt_dur = asr_f32.size / float(ASR_SAMPLE_RATE)
                                    v_res = self.vocal_lookahead.get_vocal_slice(
                                        fp.path, est_time, est_time + pkt_dur
                                    )
                                    if v_res is not None and v_res[0].size > 0:
                                        vad_input = v_res[0]
                                for kind, utt_id, start_ts, chunk in self.vad.push(vad_input, ts):
                                    self.asr_cmd_q.put((kind, self.buffer_epoch, utt_id, start_ts, chunk, ts))
                            elif self.vad_enabled:
                                for kind, utt_id, start_ts, chunk in self.vad.push(asr_f32, ts):
                                    self.asr_cmd_q.put((kind, self.buffer_epoch, utt_id, start_ts, chunk, ts))
                            else:
                                for kind, utt_id, start_ts, chunk in self.chunk_gate.push(asr_f32, ts):
                                    self.asr_cmd_q.put((kind, self.buffer_epoch, utt_id, start_ts, chunk, ts))

            # Release delayed audio chunks once delay_seconds has elapsed
            now = time.monotonic()
            playhead_sample: Optional[tuple[int, float]] = None
            while self.delay_ring and (now - self.delay_ring[0][0]) >= self.delay_seconds:
                p_ts, pcm16, p_epoch, p_time = self.delay_ring.popleft()
                if p_epoch != self._last_played_epoch:
                    self._last_played_epoch = p_epoch
                    if p_epoch > 1:
                        await self.broadcast_json({
                            "type": "chapter",
                            "epoch": p_epoch,
                            "title": self.chapter_titles.get(p_epoch, ""),
                        })
                if not self._audio_stream_active:
                    self._audio_stream_active = True
                    self._awaiting_jump_audio = False
                    await self.broadcast_json({"type": "stream_status", "active": True})
                if p_time is not None:
                    playhead_sample = (p_epoch, p_time)

                # Advanced Menu isolated vocal playback substitution (not persisted)
                if self.music_mode and pcm16:
                    n_frames = len(pcm16) // (STREAM_CHANNELS * 2)
                    if self.adv_vocal_playback and self.file_player is not None and p_time is not None:
                        pkt_dur = n_frames / float(STREAM_SAMPLE_RATE)
                        v_res = self.vocal_lookahead.get_vocal_slice(
                            self.file_player.path, p_time, p_time + pkt_dur
                        )
                        if v_res is not None:
                            pcm16 = upsample_mono_16k_to_stereo_48k_pcm16(v_res[0], n_frames)
                        else:
                            pcm16 = bytes(n_frames * STREAM_CHANNELS * 2)
                    elif self.adv_live_vocal_playback and self.file_player is None:
                        live_pcm = self.live_vocal_monitor.get_slice(p_ts, n_frames)
                        pcm16 = live_pcm if live_pcm is not None else bytes(n_frames * STREAM_CHANNELS * 2)

                await self.broadcast_audio(pcm16)

            if playhead_sample is not None and not self._awaiting_jump_audio and not self.retranscribe_mode:
                ph_epoch, ph_time = playhead_sample
                best: Optional[dict[str, Any]] = None
                effective_lead = self._effective_max_lead()
                for c in self.caption_history:
                    if c.get("epoch") != ph_epoch:
                        continue
                    st = c.get("start_time")
                    if isinstance(st, (int, float)) and st <= ph_time + effective_lead:
                        best = c
                if best is not None and best["id"] != self._active_caption_id:
                    self._active_caption_id = best["id"]
                    ph_msg: dict[str, Any] = {
                        "type": "playhead",
                        "id": best["id"],
                        "text": best["text"],
                        "epoch": ph_epoch,
                        "time": round(ph_time, 2),
                        "sent_lead": round(effective_lead, 3),
                    }
                    if best.get("original_text"):
                        ph_msg["original_text"] = best["original_text"]
                    await self.broadcast_json(ph_msg)

            await asyncio.sleep(0.008 if processed_any else 0.015)

    # -- Streaming ASR Worker Thread --

    def asr_worker_thread(self) -> None:
        backend: Optional[Any] = None
        active_key: Optional[str] = None
        active_utt_id = 0
        last_partial_text = ""
        last_chunk_ts = 0.0
        last_utt_end_ts = 0.0
        cached_hw_ver = -1
        cached_hw_payload = ""

        def clear_backend_prompt() -> None:
            if backend is not None and hasattr(backend, "clear_prompt"):
                backend.clear_prompt()

        def current_hotwords() -> str:
            nonlocal cached_hw_ver, cached_hw_payload
            if (
                backend is None
                or not getattr(backend, "supports_hotwords", True)
            ):
                return ""
            ver = self.dicts.hotwords_version
            if ver != cached_hw_ver:
                cached_hw_ver = ver
                if getattr(backend, "hotwords_format", "sherpa") == "plain":
                    hw_map = self.dicts.state_fields().get("dict_hotwords") or {}
                    items: list[tuple[str, float]] = []
                    for word, weight in hw_map.items():
                        clean_word = str(word or "").strip()
                        if not clean_word:
                            continue
                        try:
                            wt = float(weight)
                        except (TypeError, ValueError):
                            wt = 1.0
                        items.append((clean_word, wt))
                    items.sort(key=lambda pair: pair[1], reverse=True)
                    cached_hw_payload = ", ".join(w for w, _ in items)
                    if cached_hw_payload:
                        print(f"[MynaRead] Whisper hotwords updated ({len(items)} terms)")
                else:
                    cached_hw_payload = self.dicts.format_sherpa_hotwords(backend.vocab)
                    if cached_hw_payload:
                        n_hw = cached_hw_payload.count("\n") + 1
                        print(f"[MynaRead] Hotwords updated ({n_hw} encoded)")
            return cached_hw_payload

        self.model_cmd_q.put((self.current_model_key, self.model_version))
        with self._model_state_cond:
            self._asr_worker_running = True

        while not self._stop_event.is_set():
            try:
                req_key, _ = self.model_cmd_q.get_nowait()
                while True:
                    try:
                        req_key, _ = self.model_cmd_q.get_nowait()
                    except queue.Empty:
                        break
                if req_key != active_key:
                    if backend is not None:
                        backend.unload()
                        backend = None
                        gc.collect()
                    with self._model_state_cond:
                        self._loaded_model_key = None
                        self._loading_model_key = req_key
                        self._model_state_cond.notify_all()
                    try:
                        cfg = dict(USER_MODELS[req_key])
                        lang_for_model = self._get_language_for_model(req_key)
                        if lang_for_model:
                            cfg["language"] = lang_for_model
                        tx_state = self.translation_state()
                        if req_key == self.current_model_key:
                            cfg["translation_enabled"] = tx_state["active"]
                            if tx_state["target"]:
                                cfg["translation_target"] = tx_state["target"]
                        cfg["rolling_prompt_enabled"] = self.whisper_rolling_prompt
                        self.set_status(f"Loading {cfg['label']}...", "loading")
                        new_backend = build_backend(cfg, status_cb=self.set_status)
                        new_backend.load()
                        backend = new_backend
                        cached_hw_ver = -1
                        backend.reset_stream(hotwords=current_hotwords())
                        active_key = req_key
                        active_utt_id = 0
                        last_partial_text = ""
                        last_chunk_ts = 0.0
                        last_utt_end_ts = 0.0
                        with self._model_state_cond:
                            self._loaded_model_key = req_key
                            self._loading_model_key = None
                            self._model_state_cond.notify_all()
                        self._refresh_model_disk_cache()
                        self.set_status(f"Ready: {cfg['label']}", "ok")
                    except Exception as exc:
                        backend = None
                        active_key = None
                        with self._model_state_cond:
                            self._loaded_model_key = None
                            self._loading_model_key = None
                            self._model_state_cond.notify_all()
                        self.set_status(f"Model error: {exc}", "err")
            except queue.Empty:
                pass

            try:
                kind, epoch, utt_id, start_ts, audio, chunk_ts = self.asr_cmd_q.get(timeout=0.03)
            except queue.Empty:
                continue

            if backend is None:
                continue

            if kind == "reset":
                clear_backend_prompt()
                backend.reset_stream(hotwords=current_hotwords())
                active_utt_id = 0
                last_partial_text = ""
                last_chunk_ts = 0.0
                last_utt_end_ts = 0.0
                continue

            if kind == "set_language":
                clear_backend_prompt()
                if hasattr(backend, "set_language"):
                    backend.set_language(audio)
                active_utt_id = 0
                last_partial_text = ""
                last_chunk_ts = 0.0
                last_utt_end_ts = 0.0
                continue

            if kind == "set_rolling_prompt":
                if hasattr(backend, "set_rolling_prompt_enabled"):
                    backend.set_rolling_prompt_enabled(bool(audio))
                if not audio:
                    clear_backend_prompt()
                continue

            if kind == "set_translation":
                clear_backend_prompt()
                tx_on, tx_tgt = audio if isinstance(audio, tuple) else (False, "")
                if hasattr(backend, "set_translation"):
                    backend.set_translation(bool(tx_on), tx_tgt or None)
                active_utt_id = 0
                last_partial_text = ""
                last_chunk_ts = 0.0
                last_utt_end_ts = 0.0
                continue

            if epoch != self.buffer_epoch:
                continue

            emit_partials = (
                STREAM_PARTIALS
                and bool(getattr(backend, "emit_partials", True))
            )
            apply_dict = True

            try:
                if kind == "start":
                    if self.music_mode or not self.whisper_rolling_prompt:
                        clear_backend_prompt()
                    elif (
                        last_utt_end_ts > 0.0
                        and (start_ts - last_utt_end_ts) >= WHISPER_PROMPT_SILENCE_GAP_SEC
                    ):
                        clear_backend_prompt()

                    backend.reset_stream(hotwords=current_hotwords())
                    active_utt_id = utt_id
                    last_partial_text = ""
                    last_chunk_ts = chunk_ts or start_ts
                    if audio is not None and audio.size > 0:
                        t0 = time.monotonic()
                        raw_text = backend.accept_audio(audio)
                        raw_orig = str(getattr(backend, "last_original_text", "") or "")
                        elapsed_ms = (time.monotonic() - t0) * 1000.0
                        if emit_partials and raw_text and epoch == self.buffer_epoch:
                            clean = self.dicts.apply(raw_text) if apply_dict else raw_text
                            clean_orig = (self.dicts.apply(raw_orig) if (apply_dict and raw_orig) else raw_orig)
                            partial_sig = f"{clean}\x00{clean_orig}"
                            if clean and partial_sig != last_partial_text:
                                last_partial_text = partial_sig
                                self._emit_from_worker(
                                    clean, start_ts, elapsed_ms, epoch, utt_id, False, last_chunk_ts,
                                    original_text=clean_orig,
                                )

                elif kind == "chunk":
                    if utt_id != active_utt_id or audio is None or audio.size == 0:
                        continue
                    last_chunk_ts = chunk_ts or last_chunk_ts
                    t0 = time.monotonic()
                    raw_text = backend.accept_audio(audio)
                    raw_orig = str(getattr(backend, "last_original_text", "") or "")
                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                    if emit_partials and raw_text and epoch == self.buffer_epoch:
                        clean = self.dicts.apply(raw_text) if apply_dict else raw_text
                        clean_orig = (self.dicts.apply(raw_orig) if (apply_dict and raw_orig) else raw_orig)
                        partial_sig = f"{clean}\x00{clean_orig}"
                        if clean and partial_sig != last_partial_text:
                            last_partial_text = partial_sig
                            self._emit_from_worker(
                                clean, start_ts, elapsed_ms, epoch, utt_id, False, last_chunk_ts,
                                original_text=clean_orig,
                            )

                elif kind == "end":
                    if utt_id != active_utt_id:
                        continue
                    end_ts = last_chunk_ts or start_ts
                    t0 = time.monotonic()
                    raw_text = backend.finish_utterance(next_hotwords=current_hotwords())
                    raw_orig = str(getattr(backend, "last_original_text", "") or "")
                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                    active_utt_id = 0
                    last_partial_text = ""
                    last_chunk_ts = 0.0
                    last_utt_end_ts = end_ts
                    if raw_text and epoch == self.buffer_epoch:
                        clean = self.dicts.apply(raw_text) if apply_dict else raw_text
                        clean_orig = (self.dicts.apply(raw_orig) if (apply_dict and raw_orig) else raw_orig)
                        if clean:
                            if (
                                not self.music_mode
                                and not clean_orig
                                and self.whisper_rolling_prompt
                                and hasattr(backend, "update_prompt")
                            ):
                                backend.update_prompt(clean)
                            else:
                                clear_backend_prompt()
                            self._emit_from_worker(
                                clean, start_ts, elapsed_ms, epoch, utt_id, True, end_ts,
                                original_text=clean_orig,
                            )
                        else:
                            clear_backend_prompt()
                    else:
                        clear_backend_prompt()

                elif kind == "vocal_end":
                    clear_backend_prompt()
                    if not self.music_mode or audio is None:
                        continue
                    stereo_chunk, chunk_sr, fpath, media_start, media_end = audio
                    vocal_res: Optional[tuple[np.ndarray, float]] = None

                    if fpath is not None and media_start is not None and media_end is not None and media_end > media_start:
                        vocal_res = self.vocal_lookahead.get_vocal_slice(fpath, media_start, media_end)

                    if vocal_res is None and fpath is None and self.adv_live_vocal_playback:
                        vocal_res = self.live_vocal_monitor.get_vocal_slice_16k(
                            start_ts, chunk_ts or start_ts
                        )
                    if vocal_res is None:
                        if stereo_chunk.shape[0] < int(0.5 * chunk_sr):
                            continue
                        if not self.vocal_sep.is_loaded:
                            self.vocal_sep.load()
                        if not self.music_mode or epoch != self.buffer_epoch or not self.vocal_sep.is_loaded:
                            continue
                        try:
                            vocal_res = self.vocal_sep.extract_vocals_16k(stereo_chunk, chunk_sr)
                        except RuntimeError:
                            if not self.music_mode or not self.vocal_sep.is_loaded:
                                continue
                            raise

                    vocal_16k, vocal_rms = vocal_res
                    if vocal_16k.size == 0 or vocal_rms < self.vocal_rms_gate:
                        active_utt_id = 0
                        last_partial_text = ""
                        last_chunk_ts = 0.0
                        continue

                    # Live Music Mode + VAD ON: filter separated vocals through worker Silero VAD
                    live_vad = self._live_vocal_vad
                    if fpath is None and self.vad_enabled and live_vad is not None:
                        vocal_16k = live_vad.extract_speech(vocal_16k)
                        if vocal_16k.size == 0:
                            active_utt_id = 0
                            last_partial_text = ""
                            last_chunk_ts = 0.0
                            continue

                    if not self.music_mode or epoch != self.buffer_epoch:
                        continue

                    t0 = time.monotonic()
                    backend.reset_stream(hotwords=current_hotwords())
                    backend.accept_audio(vocal_16k)
                    raw_text = backend.finish_utterance(next_hotwords=current_hotwords())
                    raw_orig = str(getattr(backend, "last_original_text", "") or "")
                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                    active_utt_id = 0
                    last_partial_text = ""
                    last_chunk_ts = 0.0
                    last_utt_end_ts = chunk_ts or start_ts
                    if raw_text and epoch == self.buffer_epoch:
                        clean = self.dicts.apply(raw_text) if apply_dict else raw_text
                        clean_orig = (self.dicts.apply(raw_orig) if (apply_dict and raw_orig) else raw_orig)
                        if clean:
                            self._emit_from_worker(
                                clean, start_ts, elapsed_ms, epoch, utt_id, True, chunk_ts or start_ts,
                                original_text=clean_orig,
                            )
            except Exception as exc:
                self.set_status(f"ASR error: {exc}", "err")

        if backend is not None:
            backend.unload()
        with self._model_state_cond:
            self._loaded_model_key = None
            self._loading_model_key = None
            self._asr_worker_running = False
            self._model_state_cond.notify_all()

    def _emit_from_worker(
        self,
        text: str,
        seg_start_ts: float,
        elapsed_ms: float,
        epoch: int,
        utt_id: int,
        is_final: bool,
        end_ts: float = 0.0,
        original_text: str = "",
    ) -> None:
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(
                self.schedule_caption(
                    text,
                    seg_start_ts,
                    elapsed_ms,
                    epoch,
                    utt_id,
                    is_final,
                    end_ts,
                    original_text=original_text,
                ),
                self.loop,
            )

    async def schedule_caption(
        self,
        text: str,
        seg_start_ts: float,
        elapsed_ms: float,
        epoch: int,
        utt_id: int,
        is_final: bool,
        end_ts: float = 0.0,
        original_text: str = "",
    ) -> None:
        """Align partial/final reveal with delayed audio minus caption_lead."""
        t_epoch = self._epoch_at(seg_start_ts)
        c_start = self._estimate_media_time(seg_start_ts, expected_epoch=t_epoch)
        c_end = (
            self._estimate_media_time(end_ts, expected_epoch=t_epoch)
            if end_ts > 0
            else c_start
        )
        if c_start is not None and c_end is not None and c_end < c_start:
            c_end = c_start

        sent_lead = self._effective_max_lead()
        display_at = seg_start_ts + self.delay_seconds - sent_lead
        wait_s = display_at - time.monotonic()

        if self._pending_partial_task is not None:
            pend_utt, pend_task = self._pending_partial_task
            if pend_utt <= utt_id:
                pend_task.cancel()
                self._pending_partial_task = None

        async def _emit() -> None:
            try:
                if wait_s > 0.02:
                    await asyncio.sleep(wait_s)
                if epoch != self.buffer_epoch:
                    return
                if not is_final and utt_id <= self._max_final_utt_id:
                    return

                covered_end = self._covered_end_for_epoch(t_epoch)
                if not self.retranscribe_mode and covered_end is not None and c_start is not None:
                    if not is_final and c_start < (covered_end - 0.5):
                        return
                    if is_final and (c_end if c_end is not None else c_start) <= (covered_end + 0.35):
                        return

                payload: dict[str, Any] = {
                    "type": "caption" if is_final else "caption_partial",
                    "text": text,
                    "elapsed_ms": round(elapsed_ms, 1),
                    "model": self.current_model_key,
                    "epoch": t_epoch,
                    "chapter_title": self.chapter_titles.get(t_epoch, ""),
                    "start_time": round(c_start, 2) if c_start is not None else None,
                    "end_time": round(c_end, 2) if c_end is not None else None,
                    "sent_lead": round(sent_lead, 3),
                }
                if original_text:
                    payload["original_text"] = original_text
                if is_final:
                    if utt_id > self._max_final_utt_id:
                        self._max_final_utt_id = utt_id
                    self._next_caption_id += 1
                    payload["id"] = self._next_caption_id
                    self._active_caption_id = payload["id"]

                    if self.retranscribe_mode and c_start is not None:
                        c_end_val = c_end if c_end is not None else c_start
                        removed_ids, insert_before_id = self._replace_overlapping_captions(
                            t_epoch, c_start, c_end_val, payload
                        )
                        self._retranscribed_ids.add(payload["id"])
                        self._autosave_dirty = True
                        replace_msg = {
                            "type": "caption_replace",
                            "remove_ids": removed_ids,
                            "insert_before_id": insert_before_id,
                            "caption": payload,
                        }
                        await self.broadcast_json(replace_msg)
                        return

                    self.caption_history.append(payload)
                    self._autosave_dirty = True
                    end_val = c_end if c_end is not None else c_start
                    if end_val is not None:
                        prev_end = self._covered_end_by_epoch.get(t_epoch)
                        if prev_end is None or end_val > prev_end:
                            self._covered_end_by_epoch[t_epoch] = end_val

                await self.broadcast_json(payload)
            except asyncio.CancelledError:
                pass

        task = asyncio.create_task(_emit())
        self._pending_caption_tasks.add(task)
        if not is_final:
            self._pending_partial_task = (utt_id, task)

        def _cleanup(t: asyncio.Task[Any]) -> None:
            self._pending_caption_tasks.discard(t)
            if self._pending_partial_task is not None and self._pending_partial_task[1] is t:
                self._pending_partial_task = None

        task.add_done_callback(_cleanup)

    # -- Security, CSRF, Rate-Limiting, and Web Server (aiohttp) --

    _PROXY_HEADERS = ("X-Forwarded-For", "Forwarded", "X-Real-IP", "CF-Connecting-IP")

    def _is_direct_localhost(self, request: web.Request) -> bool:
        """True only for direct loopback connections with no reverse-proxy forwarding headers."""
        if request.remote not in ("127.0.0.1", "::1"):
            return False
        headers = getattr(request, "headers", None)
        if headers:
            for hdr in self._PROXY_HEADERS:
                if headers.get(hdr):
                    return False
        return True

    def _allowed_hosts(self) -> set[str]:
        """Exact hostnames/IPs accepted in the HTTP Host header (blocks DNS rebinding)."""
        hosts = {"127.0.0.1", "localhost", "::1"}
        for ip in (self.phone_access_ip, self.lan_ip, self.tailscale_ip):
            clean = str(ip or "").strip().lower()
            if clean:
                hosts.add(clean)
        return hosts

    def _host_allowed(self, request: web.Request) -> bool:
        raw_host = str(getattr(request, "host", "") or "").strip().lower()
        if not raw_host:
            return False
        parsed = urllib.parse.urlparse(f"http://{raw_host}")
        hostname = (parsed.hostname or "").lower()
        return bool(hostname) and hostname in self._allowed_hosts()

    def _origin_allowed(self, request: web.Request) -> bool:
        """Verify same-origin on browser requests (allows localhost extension on bridge endpoints)."""
        if not self._host_allowed(request):
            return False
        origin = request.headers.get("Origin", "").strip()
        is_bridge_endpoint = (
            request.path in ("/ws/bridge", "/ws/tab_audio", "/api/shutdown")
            and self._is_direct_localhost(request)
        )
        if is_bridge_endpoint and origin.lower().startswith("chrome-extension://"):
            parsed = urllib.parse.urlparse(origin)
            ext_id = parsed.netloc.lower()
            allowed_ids = {eid.strip().lower() for eid in ALLOWED_EXTENSION_IDS if eid.strip()}
            allowed_ids.update(_load_native_host_extension_ids())
            if allowed_ids:
                return ext_id in allowed_ids
            return bool(re.fullmatch(r"[a-p]{32}", ext_id))

        sec_fetch = request.headers.get("Sec-Fetch-Site", "").lower()
        if sec_fetch == "cross-site":
            return False
        if not origin:
            return True
        if origin.lower() == "null":
            return False
        parsed = urllib.parse.urlparse(origin)
        return parsed.scheme in ("http", "https") and parsed.netloc.lower() == request.host.lower()

    @web.middleware
    async def security_middleware(self, request: web.Request, handler: Any) -> web.StreamResponse:
        if not self._host_allowed(request):
            return web.json_response({"ok": False, "error": "Host header not allowed"}, status=403)
        path = request.path
        is_protected_target = (
            path.startswith("/api/")
            or path in ("/ws", "/ws/bridge", "/ws/tab_audio")
            or (path == "/login" and request.method == "POST")
        )
        if is_protected_target and (request.method != "GET" or path.startswith("/ws")):
            if not self._origin_allowed(request):
                return web.json_response({"ok": False, "error": "Cross-origin request blocked"}, status=403)
            if path in ("/api/transcript/save", "/api/transcript/load", "/api/hub/download", "/api/hub/folder", "/api/phone_access"):
                if request.content_length and request.content_length > 0:
                    if request.content_type != "application/json":
                        return web.json_response(
                            {"ok": False, "error": "Expected Content-Type: application/json"},
                            status=415,
                        )

        resp = await handler(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        return resp

    def _login_locked_out(self, remote_ip: str) -> int:
        now = time.monotonic()
        q = self._login_failures.get(remote_ip)
        if not q:
            return 0
        while q and (now - q[0]) >= LOGIN_WINDOW_SEC:
            q.popleft()
        if len(q) >= LOGIN_MAX_FAILURES:
            return max(1, int(LOGIN_WINDOW_SEC - (now - q[0])))
        return 0

    def _record_login_failure(self, remote_ip: str) -> None:
        now = time.monotonic()
        q = self._login_failures.setdefault(remote_ip, collections.deque())
        while q and (now - q[0]) >= LOGIN_WINDOW_SEC:
            q.popleft()
        q.append(now)

    def _auth_cookie_value(self) -> str:
        return hashlib.sha256(f"mynaread:{self.access_token}".encode("utf-8")).hexdigest()

    def _authorized(self, request: web.Request) -> bool:
        if not self.access_token:
            return True
        if not REQUIRE_PIN_ON_LOCALHOST and self._is_direct_localhost(request):
            return True
        qtok = request.query.get("token", "")
        if qtok and hmac.compare_digest(qtok, self.access_token):
            return True
        cookie = request.cookies.get("mynaread_auth", "")
        expected = self._auth_cookie_value()
        return bool(cookie) and hmac.compare_digest(cookie, expected)

    def _pin_page(self, error: str = "", status: int = 200) -> web.Response:
        err_html = (
            f'<p style="color:#f87171;font-size:13px;margin:0;">{html.escape(error)}</p>'
            if error
            else ""
        )
        page = f"""<!doctype html><html><head>
        <meta name="viewport" content="width=device-width,initial-scale=1" />
        <link rel="icon" href="/favicon.ico" type="image/x-icon" />
        <title>MynaRead Login</title></head>
        <body style="margin:0;height:100dvh;display:flex;align-items:center;justify-content:center;
        background:#0e1015;color:#f3f4f6;font-family:system-ui,-apple-system,sans-serif;">
        <form method="POST" action="/login" style="background:#151821;border:1px solid #252a38;
        padding:24px;border-radius:14px;width:min(320px,90vw);display:flex;flex-direction:column;gap:12px;">
          <h2 style="margin:0;font-size:18px;">MynaRead</h2>
          <p style="margin:0;color:#9ca3af;font-size:13px;">Enter PIN to listen</p>
          {err_html}
          <input name="pin" type="password" inputmode="numeric" autofocus autocomplete="off"
            placeholder="PIN" style="padding:11px 12px;border-radius:9px;border:1px solid #31384a;
            background:#0e1015;color:#fff;font-size:18px;letter-spacing:3px;text-align:center;" />
          <button type="submit" style="padding:11px;border:none;border-radius:9px;
            background:#2563eb;color:#fff;font-size:15px;font-weight:600;cursor:pointer;">Unlock</button>
        </form></body></html>"""
        return web.Response(text=page, content_type="text/html", status=status)

    async def http_favicon(self, request: web.Request) -> web.Response:
        if not APP_ICON_PATH.is_file():
            raise web.HTTPNotFound()
        return web.Response(
            body=APP_ICON_PATH.read_bytes(),
            content_type="image/x-icon",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    async def http_landing_icon(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        if not LANDING_ICON_PATH.is_file():
            raise web.HTTPNotFound()
        return web.Response(
            body=LANDING_ICON_PATH.read_bytes(),
            content_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    async def http_welcome(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._pin_page()
        if not LANDING_HTML_PATH.exists():
            return await self.http_index(request)
        resp = web.Response(
            text=LANDING_HTML_PATH.read_text(encoding="utf-8"),
            content_type="text/html",
        )
        qtok = request.query.get("token", "")
        if self.access_token and qtok and hmac.compare_digest(qtok, self.access_token):
            redirect = web.HTTPFound(request.path)
            redirect.set_cookie(
                "mynaread_auth",
                self._auth_cookie_value(),
                path="/",
                httponly=True,
                samesite="Lax",
                max_age=86400 * 30,
            )
            raise redirect
        return resp

    async def http_index(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._pin_page()
        if not INDEX_HTML_PATH.exists():
            return web.Response(status=500, text=f"Missing UI file: {INDEX_HTML_PATH}")
        resp = web.Response(
            text=INDEX_HTML_PATH.read_text(encoding="utf-8"),
            content_type="text/html",
        )
        qtok = request.query.get("token", "")
        if self.access_token and qtok and hmac.compare_digest(qtok, self.access_token):
            redirect = web.HTTPFound(request.path)
            redirect.set_cookie(
                "mynaread_auth",
                self._auth_cookie_value(),
                path="/",
                httponly=True,
                samesite="Lax",
                max_age=86400 * 30,
            )
            raise redirect
        return resp

    async def http_login(self, request: web.Request) -> web.Response:
        ip = request.remote or "unknown"
        wait_s = self._login_locked_out(ip)
        if wait_s > 0:
            return self._pin_page(f"Too many attempts. Try again in {wait_s}s.", status=429)

        data = await request.post()
        pin = str(data.get("pin", "")).strip()
        if self.access_token and hmac.compare_digest(pin, self.access_token):
            self._login_failures.pop(ip, None)
            resp = web.HTTPFound("/")
            resp.set_cookie(
                "mynaread_auth",
                self._auth_cookie_value(),
                httponly=True,
                samesite="Lax",
                max_age=86400 * 30,
            )
            raise resp

        self._record_login_failure(ip)
        return self._pin_page("Incorrect PIN", status=401)

    async def http_health(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        return web.json_response({
            "ok": True,
            "model": self.current_model_key,
            "status": self.status,
            "status_kind": self.status_kind,
            "keep_server_running": self.keep_server_running,
        })

    async def http_shutdown(self, request: web.Request) -> web.Response:
        """Cleanly stop the server (localhost and authorized remote clients)."""
        if not self._authorized(request):
            raise web.HTTPForbidden()
        print("[MynaRead] Shutdown requested via API")
        await self.broadcast_json({"type": "server_stopping"})
        self._stop_event.set()
        return web.json_response({"ok": True})
    
    async def http_phone_access(self, request: web.Request) -> web.Response:
        """Enable, switch (Tailscale/LAN), or disable phone access (localhost-only)."""
        if not self._is_direct_localhost(request) or not self._authorized(request):
            return web.json_response(
                {"ok": False, "error": "Phone access controls are localhost-only"},
                status=403,
            )
        try:
            body = await request.json() if (request.content_length and request.content_length > 0) else {}
        except Exception as exc:
            return web.json_response({"ok": False, "error": f"Invalid request: {exc}"}, status=400)

        action = str(body.get("action") or "").strip().lower()
        mode = str(body.get("mode") or "auto").strip().lower()
        try:
            if action == "enable":
                res = await self.enable_phone_access(mode)
            elif action == "disable":
                res = await self.disable_phone_access()
            else:
                ts_ip, _ = self._refresh_network_ips()
                res = {
                    "active": self.phone_access_active,
                    "mode": self.phone_access_mode,
                    "ip": self.phone_access_ip,
                    "tailscale_available": bool(ts_ip),
                    "tailscale_ip": ts_ip,
                }
            return web.json_response({"ok": True, **res})
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def http_qr(self, request: web.Request) -> web.Response:
        if not self._is_direct_localhost(request) or not self._authorized(request):
            return web.Response(status=403, text="QR page is localhost-only")
        if not self.phone_access_active or not self.phone_url:
            return web.Response(status=404, text="Phone access is currently off. Enable it from Options.")
        try:
            import base64
            import qrcode

            img = qrcode.make(self.phone_url)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            body = f'<img src="data:image/png;base64,{b64}" style="width:260px;height:260px;border-radius:12px;" />'
        except Exception:
            body = "<p>Install <code>qrcode</code> + <code>pillow</code> for QR image.</p>"

        mode_label = "Tailscale (private encrypted)" if self.phone_access_mode == "tailscale" else "Home Wi-Fi / LAN"
        safe_url = html.escape(self.phone_url)
        page = f"""<!doctype html><html><body style="background:#0e1015;color:#fff;font-family:system-ui;
        display:flex;flex-direction:column;align-items:center;justify-content:center;height:100vh;margin:0;gap:14px;">
        <h3 style="margin:0;">Scan on your phone ({mode_label})</h3>{body}
        <code style="color:#93c5fd;font-size:13px;">{safe_url}</code></body></html>"""
        return web.Response(text=page, content_type="text/html")

    async def http_qr_png(self, request: web.Request) -> web.Response:
        if not self._is_direct_localhost(request) or not self._authorized(request):
            raise web.HTTPForbidden()
        if not self.phone_access_active or not self.phone_url:
            raise web.HTTPNotFound()
        try:
            import qrcode

            qr = qrcode.QRCode(border=1, box_size=5)
            qr.add_data(self.phone_url)
            qr.make(fit=True)
            img = qr.make_image(fill_color="black", back_color="white")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return web.Response(
                body=buf.getvalue(),
                content_type="image/png",
                headers={"Cache-Control": "no-store"},
            )
        except Exception:
            raise web.HTTPNotFound()
        
    async def http_ws(self, request: web.Request) -> web.WebSocketResponse:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        self.ws_clients.add(ws)
        self._ws_remote[ws] = request.remote or ""
        raw_q = request.query.get("quality", "hq").strip().lower()
        self.ws_quality[ws] = "voice" if raw_q == "voice" else "hq"
        if request.query.get("no_audio") == "1":
            self.ws_no_audio.add(ws)
        try:
            await ws.send_str(json.dumps(self.state_payload()))
            if self.caption_history:
                await ws.send_str(json.dumps(self.transcript_replace_payload()))
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        await self.handle_command(json.loads(msg.data), ws=ws)
                    except Exception:
                        pass
        finally:
            self.ws_clients.discard(ws)
            self.ws_no_audio.discard(ws)
            self.ws_quality.pop(ws, None)
            self.ws_lead_overrides.pop(ws, None)
            self._ws_remote.pop(ws, None)
        return ws

    async def http_audio_wav(self, request: web.Request) -> web.StreamResponse:
        """Infinite live PCM WAV stream for background/screen-off <audio> playback."""
        if not self._authorized(request):
            raise web.HTTPForbidden()
        raw_q = request.query.get("quality", "hq").strip().lower()
        quality = "voice" if raw_q == "voice" else "hq"
        sr = VOICE_SAMPLE_RATE if quality == "voice" else STREAM_SAMPLE_RATE
        ch = VOICE_CHANNELS if quality == "voice" else STREAM_CHANNELS
        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "audio/wav",
                "Cache-Control": "no-store, no-cache",
                "Connection": "keep-alive",
            },
        )
        await resp.prepare(request)
        q: asyncio.Queue[Optional[bytes]] = asyncio.Queue(maxsize=120)
        self.wav_queues[q] = quality
        try:
            await resp.write(make_infinite_wav_header(sr, channels=ch, bits_per_sample=16))
            while not self._stop_event.is_set():
                chunk = await q.get()
                if chunk is None:
                    break
                await resp.write(chunk)
        except (ConnectionResetError, asyncio.CancelledError, ClientDisconnectException):
            pass
        finally:
            self.wav_queues.pop(q, None)
        return resp

    # -- Locked Transcript Save / Load / List / Clear endpoints --

    async def http_transcript_list(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        listing = await asyncio.to_thread(self.list_transcripts)
        return web.json_response({
            "ok": True,
            "folder": "transcripts",
            "default_name": self._last_transcript_name or self.autosave_filename or self.default_transcript_filename(),
            **listing,
        })

    async def http_transcript_save(self, request: web.Request) -> web.Response:
        """Save current transcript strictly inside TRANSCRIPTS_DIR (works from PC & phone)."""
        if not self._authorized(request):
            raise web.HTTPForbidden()
        if not self._has_saveable_captions():
            err_msg = (
                "No transcript lines to save yet"
                if (self.save_all_tracks or not self.caption_history)
                else "No transcript lines for the current track to save yet"
            )
            return web.json_response(
                {"ok": False, "error": err_msg},
                status=400,
            )
        raw_name = ""
        mode = "overwrite"
        if request.content_length and request.content_length > 0:
            try:
                body = await request.json()
                if not isinstance(body, dict):
                    return web.json_response({"ok": False, "error": "Invalid request body"}, status=400)
                raw_name = body.get("file_name") if isinstance(body.get("file_name"), str) else ""
                raw_name = raw_name.strip()
                raw_mode_val = body.get("mode") if isinstance(body.get("mode"), str) else "overwrite"
                raw_mode = raw_mode_val.strip().lower() or "overwrite"
                if raw_mode not in ("overwrite", "append"):
                    return web.json_response(
                        {"ok": False, "error": "Invalid save mode (expected 'overwrite' or 'append')"},
                        status=400,
                    )
                mode = raw_mode
            except Exception:
                return web.json_response({"ok": False, "error": "Invalid JSON request"}, status=400)
        if not raw_name:
            raw_name = self._last_transcript_name or self.default_transcript_filename()

        try:
            target = self._safe_transcript_path(raw_name, allow_existing=True)
            is_append = mode == "append"
            saved_path, saved_count = self._save_transcript_file(target, append=is_append)
            if self.autosave_enabled:
                self.autosave_filename = saved_path.name
            verb = "Appended" if is_append else "Saved"
            self.set_status(f"{verb}: {saved_path.name} ({saved_count} lines)", "ok")
            return web.json_response({
                "ok": True,
                "file_name": saved_path.name,
                "count": saved_count,
                "mode": mode,
            })
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:
            self.set_status(f"Transcript save error: {exc}", "err")
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def http_transcript_load(self, request: web.Request) -> web.Response:
        """Load a transcript strictly from TRANSCRIPTS_DIR (works from PC & phone)."""
        if not self._authorized(request):
            raise web.HTTPForbidden()
        try:
            body = await request.json()
            if not isinstance(body, dict) or not isinstance(body.get("file_name"), str):
                raise ValueError("No filename specified")
            raw_name = body["file_name"].strip()
            if not raw_name:
                raise ValueError("No filename specified")
            path, raw_data = await asyncio.to_thread(read_transcript_file, TRANSCRIPTS_DIR, raw_name)
            count = self.load_transcript_data(raw_data, source_name=path.name)
            if self.autosave_enabled:
                self.autosave_filename = path.name
        except FileNotFoundError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=404)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception:
            self.set_status("Transcript load error", "err")
            return web.json_response({"ok": False, "error": "Failed to load transcript."}, status=400)

        await self.broadcast_json(self.transcript_replace_payload())
        self.set_status(f"Loaded: {path.name} ({count} lines)", "ok")
        return web.json_response({
            "ok": True,
            "file_name": path.name,
            "count": count,
        })

    async def http_transcript_clear(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        self.clear_transcript()
        await self.broadcast_json(self.transcript_replace_payload())
        self.set_status("Transcript cleared", "ok")
        return web.json_response({"ok": True})

    # -- Hub and Local File endpoints --

    async def http_hub_page(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._pin_page()
        if not HUB_HTML_PATH.exists():
            return web.Response(status=500, text=f"Missing UI file: {HUB_HTML_PATH}")
        resp = web.Response(
            text=HUB_HTML_PATH.read_text(encoding="utf-8"),
            content_type="text/html",
        )
        qtok = request.query.get("token", "")
        if self.access_token and qtok and hmac.compare_digest(qtok, self.access_token):
            resp.set_cookie(
                "mynaread_auth",
                self._auth_cookie_value(),
                httponly=True,
                samesite="Lax",
                max_age=86400 * 30,
            )
        return resp

    async def http_hub_css(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        if not HUB_CSS_PATH.exists():
            raise web.HTTPNotFound()
        return web.Response(text=HUB_CSS_PATH.read_text(encoding="utf-8"), content_type="text/css")

    async def http_hub_js(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        if not HUB_JS_PATH.exists():
            raise web.HTTPNotFound()
        return web.Response(
            text=HUB_JS_PATH.read_text(encoding="utf-8"),
            content_type="application/javascript",
        )

    async def http_lang_wheel_css(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        if not LANG_WHEEL_CSS_PATH.exists():
            raise web.HTTPNotFound()
        return web.Response(
            text=LANG_WHEEL_CSS_PATH.read_text(encoding="utf-8"),
            content_type="text/css",
        )

    async def http_lang_wheel_js(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        if not LANG_WHEEL_JS_PATH.exists():
            raise web.HTTPNotFound()
        return web.Response(
            text=LANG_WHEEL_JS_PATH.read_text(encoding="utf-8"),
            content_type="application/javascript",
        )

    async def http_advanced_panel_js(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        if not ADVANCED_PANEL_JS_PATH.exists():
            raise web.HTTPNotFound()
        return web.Response(
            text=ADVANCED_PANEL_JS_PATH.read_text(encoding="utf-8"),
            content_type="application/javascript",
        )

    async def http_models_panel_js(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        if not MODELS_PANEL_JS_PATH.exists():
            raise web.HTTPNotFound()
        return web.Response(
            text=MODELS_PANEL_JS_PATH.read_text(encoding="utf-8"),
            content_type="application/javascript",
        )

    async def http_i18n_js(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        if not I18N_JS_PATH.exists():
            raise web.HTTPNotFound()
        return web.Response(
            text=I18N_JS_PATH.read_text(encoding="utf-8"),
            content_type="application/javascript",
        )

    async def http_locale_json(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        raw_lang = str(request.match_info.get("lang", "") or "").strip()
        if not raw_lang or not _LOCALE_CODE_RE.fullmatch(raw_lang):
            raise web.HTTPNotFound()
        locales_root = LOCALES_DIR.resolve()
        candidate = (locales_root / f"{raw_lang}.json").resolve()
        if candidate.parent != locales_root or not candidate.is_file():
            raise web.HTTPNotFound()
        try:
            raw_text = candidate.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except Exception:
            raise web.HTTPNotFound()
        ref_schema = (
            None
            if candidate.stem.lower() == "en"
            else _load_reference_locale_schema(locales_root)
        )
        if _validate_locale_payload(parsed, candidate.stem, reference_schema=ref_schema) is None:
            raise web.HTTPNotFound()
        return web.Response(
            text=raw_text,
            content_type="application/json",
            headers={"Cache-Control": "no-cache"},
        )

    @staticmethod
    def list_available_locales() -> list[dict[str, str]]:
        locales: list[dict[str, str]] = []
        if not LOCALES_DIR.is_dir():
            return locales
        ref_schema = _load_reference_locale_schema(LOCALES_DIR)
        for path in sorted(LOCALES_DIR.glob("*.json")):
            stem = path.stem
            if not _LOCALE_CODE_RE.fullmatch(stem):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            schema = None if stem.lower() == "en" else ref_schema
            validated = _validate_locale_payload(data, stem, reference_schema=schema)
            if validated is None:
                continue
            meta, _ = validated
            locales.append(meta)
        locales.sort(key=lambda item: (0 if item["code"].lower() == "en" else 1, item["code"].lower()))
        return locales

    async def http_locales_list(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        locales = self.list_available_locales()
        default_code = locales[0]["code"] if locales else ""
        return web.json_response({
            "ok": True,
            "default": default_code,
            "locales": locales,
        })

    async def http_hub_search(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        q = request.query.get("q", "")
        folder_param = request.query.get("folder")
        folder_val = self.hub_last_folder if folder_param is None else folder_param
        force = request.query.get("refresh") == "1"
        try:
            data = await self.hub.search(q, folder=folder_val, force=force)
            return web.json_response({
                "ok": True,
                "last_folder": self.hub_last_folder,
                "local_dicts": self.dicts.list_dictionaries(),
                "active_dict": self.dicts.active_name,
                **data,
            })
        except DictHubError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"ok": False, "error": f"Network error: {exc}"}, status=502)

    async def http_hub_folder(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        try:
            body = await request.json()
        except Exception:
            body = {}
        folder = self.set_hub_last_folder(body.get("folder", ""))
        await self.broadcast_state()
        return web.json_response({"ok": True, "folder": folder})

    async def http_hub_download(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        try:
            body = await request.json()
            if not isinstance(body, dict):
                return web.json_response({"ok": False, "error": "Invalid request body"}, status=400)
            entry_id = body.get("id", "") if isinstance(body.get("id"), str) else ""
            file_path = body.get("file", "") if isinstance(body.get("file"), str) else ""
            entry_id = entry_id.strip()
            file_path = file_path.strip()
            merge = bool(body.get("merge", True))
            res = await self.hub.download_entry(
                self.dicts,
                entry_id=entry_id,
                file_path=file_path,
                merge=merge,
            )
            action = "Merged" if res["merged"] else "Downloaded"
            warn = self.dictionary_language_warning()
            if warn:
                print(f"[MynaRead] Warning: {warn}")
            self.set_status(f"{action} dict: {res['title']} ({res['entries']} entries)", "ok")
            return web.json_response({
                "ok": True,
                "local_dicts": self.dicts.list_dictionaries(),
                "active_dict": self.dicts.active_name,
                "dict_warning": warn,
                **res,
            })
        except DictHubError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception:
            return web.json_response({"ok": False, "error": "Dictionary download failed."}, status=502)

    async def http_hub_submit_info(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            raise web.HTTPForbidden()
        name = request.query.get("name", "") or None
        try:
            info = self.hub.submit_info(self.dicts, name)
            return web.json_response({"ok": True, **info})
        except DictHubError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def http_file_browse(self, request: web.Request) -> web.Response:
        """Open a native OS file picker on the host PC (localhost-only)."""
        if not self._is_direct_localhost(request) or not self._authorized(request):
            return web.json_response(
                {"ok": False, "error": "File browser is localhost-only"},
                status=403,
            )
        try:
            chosen = await asyncio.to_thread(browse_local_audio_file, self._last_browse_dir)
        except ImportError as exc:
            return web.json_response(
                {"ok": False, "error": str(exc) or "tkinter is not available; use --file instead"},
                status=500,
            )
        except Exception as exc:
            return web.json_response(
                {"ok": False, "error": f"Browse dialog error: {exc}"},
                status=500,
            )

        if not chosen:
            return web.json_response({"ok": True, "cancelled": True})

        try:
            was_autosave = self.autosave_enabled
            player = self.load_audio_file(chosen)
            if was_autosave and not self.autosave_enabled:
                self.set_status(f"Loaded: {player.path.name} · Autosave off (track change)", "ok")
            else:
                self.set_status(f"Loaded: {player.path.name}", "ok")
            return web.json_response({
                "ok": True,
                "cancelled": False,
                "file_name": player.path.name,
                "duration_sec": round(player.duration_sec, 1),
            })
        except Exception as exc:
            self.set_status(f"File error: {exc}", "err")
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def run(self) -> None:
        self.loop = asyncio.get_running_loop()

        print("=" * 60)
        print("  MynaRead — Zero-Lag Caption Streamer")
        print("=" * 60)
        if self._startup_phone_mode == "tailscale":
            print("  Mode            : Local + Tailscale (phone access on startup)")
        elif self._startup_phone_mode == "lan":
            print("  Mode            : Local + Home Wi-Fi / LAN (phone access on startup)")
        else:
            print("  Mode            : Local-only (127.0.0.1; enable Phone Access in Options)")
        if self.tailscale_ip:
            print(f"  Tailscale ready : {self.tailscale_ip}")
        print(f"  Health endpoint : http://127.0.0.1:{self.server_port}/health")
        print(f"  Default model   : {USER_MODELS[self.current_model_key]['label']}")
        print(f"  sherpa-onnx     : {getattr(sherpa_onnx, '__version__', 'unknown')}")
        print("=" * 60)

        vad_path = ensure_silero_vad_onnx(SILERO_VAD_PATH, SILERO_VAD_URL)
        print(f"[MynaRead] Loading Silero VAD ({vad_path})...")
        self._vad_model_path = vad_path
        self._build_vad_gates()

        # Start audio capture
        self.start_audio_capture()

        if self.music_mode:
            self.vocal_lookahead.start()

        # Start ASR streaming worker thread
        asr_thread = threading.Thread(target=self.asr_worker_thread, daemon=True)
        asr_thread.start()

        # Start aiohttp server
        app = web.Application(
            middlewares=[self.security_middleware],
            client_max_size=16 * 1024 * 1024,
        )
        app.router.add_get("/", self.http_index)
        app.router.add_get("/welcome", self.http_welcome)
        app.router.add_get("/favicon.ico", self.http_favicon)
        app.router.add_get("/iconfull.png", self.http_landing_icon)
        app.router.add_get("/hub", self.http_hub_page)
        app.router.add_get("/static/hub.css", self.http_hub_css)
        app.router.add_get("/static/hub.js", self.http_hub_js)
        app.router.add_get("/static/lang_wheel.css", self.http_lang_wheel_css)
        app.router.add_get("/static/lang_wheel.js", self.http_lang_wheel_js)
        app.router.add_get("/static/advanced_panel.js", self.http_advanced_panel_js)
        app.router.add_get("/static/models_panel.js", self.http_models_panel_js)
        app.router.add_get("/static/i18n.js", self.http_i18n_js)
        app.router.add_get("/static/locales/{lang}.json", self.http_locale_json)
        app.router.add_get("/api/locales", self.http_locales_list)
        app.router.add_get("/health", self.http_health)
        app.router.add_post("/api/shutdown", self.http_shutdown)
        app.router.add_get("/qr", self.http_qr)
        app.router.add_get("/qr.png", self.http_qr_png)
        app.router.add_get("/ws", self.http_ws)
        app.router.add_get("/ws/bridge", self.http_bridge_ws)
        app.router.add_get("/ws/tab_audio", self.http_tab_audio_ws)
        app.router.add_get("/audio.wav", self.http_audio_wav)
        app.router.add_post("/login", self.http_login)
        app.router.add_get("/api/hub/search", self.http_hub_search)
        app.router.add_post("/api/hub/folder", self.http_hub_folder)
        app.router.add_post("/api/hub/download", self.http_hub_download)
        app.router.add_get("/api/hub/submit_info", self.http_hub_submit_info)
        app.router.add_post("/api/file/browse", self.http_file_browse)
        app.router.add_post("/api/phone_access", self.http_phone_access)
        app.router.add_get("/api/transcript/list", self.http_transcript_list)
        app.router.add_post("/api/transcript/save", self.http_transcript_save)
        app.router.add_post("/api/transcript/load", self.http_transcript_load)
        app.router.add_post("/api/transcript/clear", self.http_transcript_clear)

        runner = web.AppRunner(app)
        await runner.setup()
        self._runner = runner
        site = web.TCPSite(runner, self.server_host, self.server_port)
        await site.start()
        print(f"[MynaRead] Server listening on http://{self.server_host}:{self.server_port}")

        if self._startup_phone_mode:
            try:
                await self.enable_phone_access(self._startup_phone_mode)
                print_ascii_qr(self.phone_url)
            except Exception as exc:
                print(f"[MynaRead] Phone access not started: {exc}")

        pump_task = asyncio.create_task(self.audio_pump_loop())
        autosave_task = asyncio.create_task(self.autosave_loop())

        try:
            while not self._stop_event.is_set():
                await asyncio.sleep(0.5)
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        finally:
            print("\n[MynaRead] Shutting down...")
            if self.autosave_enabled and self._autosave_dirty and self.caption_history:
                try:
                    self._perform_autosave()
                except Exception:
                    pass
            self._stop_event.set()
            pump_task.cancel()
            autosave_task.cancel()
            for q in list(self.wav_queues):
                try:
                    q.put_nowait(None)
                except asyncio.QueueFull:
                    pass
            if self.capture is not None:
                try:
                    self.capture.stop()
                    if hasattr(self.capture, "close"):
                        self.capture.close()
                except Exception:
                    pass
            self.vocal_lookahead.stop()
            self.live_vocal_monitor.stop()
            self.vocal_sep.unload()
            self.speaker.close()
            if self._phone_site is not None:
                try:
                    await self._phone_site.stop()
                except Exception:
                    pass
                self._phone_site = None
            self._runner = None
            await runner.cleanup()


ClientDisconnectException = aiohttp.ClientConnectionResetError


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MynaRead streaming caption & audio server")
    parser.add_argument("--file", default=None, help="Play a local audio file (.wav/.mp3/.flac/.ogg)")
    parser.add_argument(
        "--backend",
        choices=["extension", "vb_cable", "proctap", "file"],
        default=None,
    )
    parser.add_argument("--port", type=int, default=None, help="Override server port")
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Write stdout/stderr to size-rotating log files in this directory",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--local-only", action="store_true", help="Bind strictly to 127.0.0.1 (default)")
    mode_group.add_argument("--tailscale", action="store_true", help="Enable phone access on Tailscale IP at startup")
    mode_group.add_argument("--lan", action="store_true", help="Enable phone access on LAN/Wi-Fi IP at startup")
    args = parser.parse_args()

    startup_phone_mode = "tailscale" if args.tailscale else ("lan" if args.lan else "")

    try:
        asyncio.run(
            MynaRead(
                audio_file=args.file,
                backend=args.backend,
                local_only=args.local_only,
                port=args.port,
                startup_phone_mode=startup_phone_mode,
            ).run()
        )
    except KeyboardInterrupt:
        pass