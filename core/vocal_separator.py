"""
Optional UVR MDX-Net vocal separator for MynaRead Lyrics Mode (via sherpa-onnx).
Lazy-loaded only when lyrics_mode=True, and uses a bounded sliding-window lookahead
for local files so long audio files are never pre-processed end-to-end.
"""

from __future__ import annotations

import collections
import gc
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import numpy as np
import sherpa_onnx

ASR_SAMPLE_RATE = 16000
UVR_SAMPLE_RATE = 44100

DEFAULT_UVR_MODEL_NAME = "UVR-MDX-NET-Voc_FT.onnx"
DEFAULT_UVR_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    f"source-separation-models/{DEFAULT_UVR_MODEL_NAME}"
)

# Sliding-window lookahead limits for local files
LOOKAHEAD_SEC = 20.0       # Never process more than 20s ahead of playhead
BEHIND_KEEP_SEC = 6.0      # Evict separated chunks older than this behind playhead
WINDOW_CHUNK_SEC = 6.0     # Separation chunk size (good quality/latency balance)
WINDOW_OVERLAP_SEC = 0.5   # Context padding to prevent clipped words at boundaries


def ensure_uvr_model(
    models_dir: Path,
    filename: str = DEFAULT_UVR_MODEL_NAME,
    url: str = DEFAULT_UVR_MODEL_URL,
    status_cb: Optional[Callable[[str, str], None]] = None,
) -> Path:
    """Atomically download a sherpa-onnx-compatible UVR MDX-Net ONNX model."""
    dest = Path(models_dir) / filename
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".onnx.tmp")
    if status_cb:
        status_cb(f"Downloading {filename}...", "loading")
    print(f"[MynaRead] Downloading {filename} from {url} ...")

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "MynaRead/2.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            while True:
                chunk = resp.read(128 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = (downloaded / total) * 100.0
                    print(
                        f"\r[MynaRead] {filename}: {pct:5.1f}% "
                        f"({downloaded // (1024 * 1024)} / {total // (1024 * 1024)} MB)",
                        end="",
                        flush=True,
                    )
        print()
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise

    print(f"[MynaRead] Saved {dest}")
    return dest


def _resample_mono(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if samples.size == 0 or src_rate == dst_rate:
        return samples.astype(np.float32, copy=False)
    ratio = src_rate / float(dst_rate)
    n_out = int((samples.size - 1) / ratio)
    if n_out <= 0:
        return np.empty(0, dtype=np.float32)
    pos = np.arange(n_out, dtype=np.float64) * ratio
    idx = np.floor(pos).astype(np.int64)
    frac = (pos - idx).astype(np.float32)
    return (samples[idx] * (1.0 - frac) + samples[idx + 1] * frac).astype(np.float32, copy=False)


def _sherpa_has_cuda_support() -> bool:
    """Return True if the installed sherpa_onnx package appears built with CUDA support."""
    ver = str(getattr(sherpa_onnx, "__version__", "") or "").lower()
    if "+cuda" in ver:
        return True
    mod_file = getattr(sherpa_onnx, "__file__", None)
    if not mod_file:
        return True
    try:
        pkg_dir = Path(mod_file).resolve().parent
        for p in pkg_dir.rglob("*"):
            if p.is_file() and "cuda" in p.name.lower():
                return True
    except OSError:
        return True
    return False


def detect_cuda_available() -> bool:
    """
    Return True if an NVIDIA CUDA GPU and CUDA-enabled sherpa_onnx runtime
    appear available on this host. Always returns False on macOS.
    """
    if sys.platform == "darwin":
        return False
    if not _sherpa_has_cuda_support():
        return False

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            out = subprocess.check_output(
                [nvidia_smi, "-L"],
                timeout=2,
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

    try:
        import ctranslate2  # type: ignore[import-not-found]

        if ctranslate2.get_cuda_device_count() > 0:
            return True
    except Exception:
        pass

    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        if "CUDAExecutionProvider" in ort.get_available_providers():
            return True
    except Exception:
        pass

    return False


def _read_exact(stream: Any, n: int) -> bytes:
    """Read exactly `n` bytes from a binary stream, or return b'' on premature EOF."""
    if n <= 0:
        return b""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return b""
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks) if len(chunks) > 1 else chunks[0]


def _build_inprocess_uvr_separator(
    model_path: Path, provider: str, num_threads: int
) -> sherpa_onnx.OfflineSourceSeparation:
    cfg = sherpa_onnx.OfflineSourceSeparationConfig(
        model=sherpa_onnx.OfflineSourceSeparationModelConfig(
            uvr=sherpa_onnx.OfflineSourceSeparationUvrModelConfig(
                model=str(model_path),
            ),
            num_threads=int(num_threads),
            debug=False,
            provider=str(provider),
        )
    )
    if not cfg.validate():
        raise ValueError(f"Invalid UVR config for {model_path}")
    return sherpa_onnx.OfflineSourceSeparation(cfg)


class _SubprocessSeparator:
    """
    Runs sherpa_onnx.OfflineSourceSeparation inside an isolated child process.

    Prevents native Windows/Linux DLL ABI collisions when the main process also
    loads a different version of onnxruntime-gpu CUDA (e.g. Kotoba Whisper or
    Nemotron ONNX on CUDA alongside sherpa-onnx's bundled ORT CUDA runtime),
    and guarantees CUDA VRAM is fully returned to the OS on unload().
    """

    def __init__(self, model_path: Path, provider: str, num_threads: int) -> None:
        self._proc: Optional[subprocess.Popen[bytes]] = None
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            str(model_path),
            str(provider),
            str(int(num_threads)),
        ]
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "bufsize": 0,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        proc = subprocess.Popen(cmd, **popen_kwargs)
        self._proc = proc
        try:
            assert proc.stdout is not None
            hdr = _read_exact(proc.stdout, 5)
            if len(hdr) != 5:
                rc = proc.poll()
                raise RuntimeError(
                    f"Vocal separator worker exited during startup (code={rc})"
                )
            status, msg_len = struct.unpack("<BI", hdr)
            if status != 0:
                err_bytes = _read_exact(proc.stdout, msg_len) if msg_len else b""
                err_msg = err_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(err_msg or "Vocal separator worker init failed")
        except Exception:
            self.close()
            raise

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def process(self, *, sample_rate: int, samples: np.ndarray) -> Any:
        proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None or proc.stdout is None:
            self.close()
            raise RuntimeError("Vocal separator worker process is not running")

        arr = np.ascontiguousarray(samples, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        ch, n = int(arr.shape[0]), int(arr.shape[1])

        try:
            proc.stdin.write(struct.pack("<BIII", 1, int(sample_rate), ch, n))
            if arr.size > 0:
                proc.stdin.write(arr.tobytes())
            proc.stdin.flush()

            status_b = _read_exact(proc.stdout, 1)
            if len(status_b) != 1:
                raise RuntimeError("Vocal separator worker exited unexpectedly")
            status = status_b[0]
            if status != 0:
                len_b = _read_exact(proc.stdout, 4)
                msg_len = struct.unpack("<I", len_b)[0] if len(len_b) == 4 else 0
                err_bytes = _read_exact(proc.stdout, msg_len) if msg_len else b""
                err_msg = err_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(err_msg or "Vocal separator worker inference error")

            meta = _read_exact(proc.stdout, 12)
            if len(meta) != 12:
                raise RuntimeError("Vocal separator worker truncated response header")
            out_sr, out_ch, out_n = struct.unpack("<III", meta)
            n_bytes = out_ch * out_n * 4
            raw = _read_exact(proc.stdout, n_bytes)
            if len(raw) != n_bytes:
                raise RuntimeError("Vocal separator worker truncated audio payload")
            vocals = (
                np.frombuffer(raw, dtype=np.float32).reshape(out_ch, out_n).copy()
                if n_bytes > 0
                else np.empty((out_ch, 0), dtype=np.float32)
            )
            return SimpleNamespace(
                stems=[SimpleNamespace(data=vocals)],
                sample_rate=int(out_sr),
            )
        except OSError as exc:
            self.close()
            raise RuntimeError(f"Vocal separator worker IPC failed: {exc}") from exc

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                try:
                    if proc.poll() is None:
                        proc.stdin.write(struct.pack("<BIII", 0, 0, 0, 0))
                        proc.stdin.flush()
                except OSError:
                    pass
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _run_worker_main(argv: list[str]) -> int:
    """Isolated worker process entry point for sherpa-onnx UVR vocal separation."""
    if len(argv) < 3:
        return 2
    model_path = Path(argv[0])
    provider = argv[1]
    num_threads = int(argv[2])

    # Reserve fd 1 exclusively for binary IPC; redirect stray stdout to stderr
    ipc_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    if os.name == "nt":
        import msvcrt

        msvcrt.setmode(0, os.O_BINARY)
        msvcrt.setmode(ipc_fd, os.O_BINARY)

    ipc_in = os.fdopen(0, "rb", buffering=0)
    ipc_out = os.fdopen(ipc_fd, "wb", buffering=0)

    def _send_error(msg: str) -> None:
        data = msg.encode("utf-8", errors="replace")
        ipc_out.write(struct.pack("<BI", 1, len(data)))
        if data:
            ipc_out.write(data)
        ipc_out.flush()

    try:
        sep = _build_inprocess_uvr_separator(model_path, provider, num_threads)
    except Exception as exc:
        try:
            _send_error(str(exc))
        except OSError:
            pass
        return 1

    try:
        ipc_out.write(struct.pack("<BI", 0, 0))
        ipc_out.flush()
    except OSError:
        return 0

    try:
        while True:
            hdr = _read_exact(ipc_in, 13)
            if len(hdr) != 13:
                break
            cmd, sample_rate, ch, n = struct.unpack("<BIII", hdr)
            if cmd == 0:
                break
            if cmd != 1:
                _send_error(f"Unknown worker command: {cmd}")
                continue
            n_bytes = ch * n * 4
            raw = _read_exact(ipc_in, n_bytes)
            if len(raw) != n_bytes:
                break
            try:
                arr = (
                    np.frombuffer(raw, dtype=np.float32).reshape(ch, n).copy()
                    if n_bytes > 0
                    else np.empty((ch, 0), dtype=np.float32)
                )
                out = sep.process(sample_rate=int(sample_rate), samples=arr)
                vocals = np.ascontiguousarray(out.stems[0].data, dtype=np.float32)
                if vocals.ndim == 1:
                    vocals = vocals[None, :]
                out_sr = int(out.sample_rate)
                out_ch, out_n = int(vocals.shape[0]), int(vocals.shape[1])
                ipc_out.write(struct.pack("<BIII", 0, out_sr, out_ch, out_n))
                if vocals.size > 0:
                    ipc_out.write(vocals.tobytes())
                ipc_out.flush()
            except Exception as exc:
                _send_error(str(exc))
    except OSError:
        pass
    finally:
        sep = None
        gc.collect()
    return 0


class VocalSeparator:
    """Lazy wrapper around sherpa_onnx.OfflineSourceSeparation (UVR MDX-Net)."""

    def __init__(
        self,
        models_dir: Path,
        filename: str = DEFAULT_UVR_MODEL_NAME,
        url: str = DEFAULT_UVR_MODEL_URL,
        provider: str = "auto",
        num_threads: Optional[int] = None,
        cpu_threads: int = 4,
        status_cb: Optional[Callable[[str, str], None]] = None,
        isolate_cuda_subprocess: bool = True,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.filename = filename
        self.url = url
        self.requested_provider = str(provider or "auto").strip().lower()
        self.cpu_threads = max(1, int(cpu_threads))
        if self.requested_provider == "auto":
            self.provider = "cuda" if detect_cuda_available() else "cpu"
        else:
            self.provider = self.requested_provider
        if num_threads is not None:
            self.num_threads = max(1, int(num_threads))
        else:
            self.num_threads = 1 if self.provider == "cuda" else self.cpu_threads
        self.status_cb = status_cb
        self.isolate_cuda_subprocess = bool(isolate_cuda_subprocess)
        self._sep: Optional[Any] = None
        self._lock = threading.Lock()
        self._dl_lock = threading.Lock()
        self._load_gen = 0

    @property
    def is_loaded(self) -> bool:
        sep = self._sep
        if sep is None:
            return False
        alive = getattr(sep, "is_alive", None)
        if alive is not None and not alive:
            return False
        return True

    def _build_separator(self, model_path: Path, provider: str, num_threads: int) -> Any:
        if provider == "cuda" and self.isolate_cuda_subprocess:
            return _SubprocessSeparator(model_path, provider, num_threads)
        return _build_inprocess_uvr_separator(model_path, provider, num_threads)

    def load(self) -> None:
        with self._lock:
            if self._sep is not None:
                return
            my_gen = self._load_gen

        with self._dl_lock:
            with self._lock:
                if self._sep is not None or self._load_gen != my_gen:
                    return
            model_path = ensure_uvr_model(
                self.models_dir, self.filename, self.url, status_cb=self.status_cb
            )

        with self._lock:
            if self._sep is not None or self._load_gen != my_gen:
                return
            if self.status_cb:
                self.status_cb(
                    f"Loading vocal separator ({self.filename}, {self.provider.upper()})...",
                    "loading",
                )
            try:
                self._sep = self._build_separator(model_path, self.provider, self.num_threads)
            except Exception as exc:
                if self.provider != "cuda":
                    raise
                print(f"[MynaRead] Vocal separator CUDA init failed ({exc}); falling back to CPU")
                self.provider = "cpu"
                self.num_threads = max(self.num_threads, self.cpu_threads)
                if self.status_cb:
                    self.status_cb(
                        f"Loading vocal separator ({self.filename}, CPU fallback)...",
                        "loading",
                    )
                self._sep = self._build_separator(model_path, self.provider, self.num_threads)
            if self.status_cb:
                self.status_cb(f"Vocal separator ready ({self.provider.upper()})", "ok")

    def unload(self) -> None:
        with self._lock:
            self._load_gen += 1
            if self._sep is not None:
                close_fn = getattr(self._sep, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                self._sep = None
                gc.collect()

    def extract_vocals_raw(
        self, stereo_frames: np.ndarray, sample_rate: int
    ) -> tuple[np.ndarray, int]:
        """
        Separate vocals and return (vocals_stereo_float32, out_sample_rate).
        Output shape is (num_samples, 2).
        """
        with self._lock:
            if self._sep is None:
                raise RuntimeError("VocalSeparator is not loaded")

            if stereo_frames.ndim == 1:
                ch_first = np.stack([stereo_frames, stereo_frames], axis=0)
            elif stereo_frames.shape[1] == 1:
                mono = stereo_frames[:, 0]
                ch_first = np.stack([mono, mono], axis=0)
            else:
                ch_first = np.transpose(stereo_frames[:, :2])

            ch_first = np.ascontiguousarray(ch_first, dtype=np.float32)
            try:
                out = self._sep.process(sample_rate=int(sample_rate), samples=ch_first)
            except Exception:
                alive = getattr(self._sep, "is_alive", None)
                if alive is not None and not alive:
                    close_fn = getattr(self._sep, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass
                    self._sep = None
                raise
            vocals = out.stems[0].data  # shape: (channels, num_samples) or (num_samples,)
            out_sr = int(out.sample_rate)

        if vocals.ndim == 1:
            v_stereo = np.stack([vocals, vocals], axis=1).astype(np.float32, copy=False)
        elif vocals.shape[0] == 1:
            m = vocals[0]
            v_stereo = np.stack([m, m], axis=1).astype(np.float32, copy=False)
        else:
            v_stereo = np.transpose(vocals[:2]).astype(np.float32, copy=False)
        return np.ascontiguousarray(v_stereo, dtype=np.float32), out_sr

    def extract_vocals_16k(
        self, stereo_frames: np.ndarray, sample_rate: int
    ) -> tuple[np.ndarray, float]:
        """
        Separate vocals and return (mono_16k_float32, vocal_rms).
        Accepts stereo_frames of shape (num_samples, num_channels) or (num_samples,).
        """
        v_stereo, out_sr = self.extract_vocals_raw(stereo_frames, sample_rate)
        mono_vocal = v_stereo.mean(axis=1).astype(np.float32, copy=False)
        vocal_rms = float(np.sqrt(np.mean(np.square(mono_vocal)))) if mono_vocal.size else 0.0
        mono_16k = _resample_mono(mono_vocal, out_sr, ASR_SAMPLE_RATE)
        return mono_16k, vocal_rms


def _read_audio_window_ffmpeg(path: Path, start_sec: float, dur_sec: float) -> np.ndarray:
    """Decode only [start_sec, start_sec + dur_sec] as 44.1 kHz stereo float32 via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{max(0.0, start_sec):.3f}",
        "-t", f"{max(0.1, dur_sec):.3f}",
        "-i", str(path),
        "-vn",
        "-ac", "2",
        "-ar", str(UVR_SAMPLE_RATE),
        "-f", "f32le",
        "-",
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    raw = subprocess.check_output(cmd, timeout=30, creationflags=creationflags)
    if not raw:
        return np.empty((0, 2), dtype=np.float32)
    usable = len(raw) - (len(raw) % 8)  # 2 ch * 4 bytes/float32
    return np.frombuffer(raw[:usable], dtype=np.float32).reshape(-1, 2).copy()


class BoundedVocalLookahead:
    """
    Background worker that separates vocals for a local file strictly within
    [playhead, playhead + LOOKAHEAD_SEC]. Immediately pauses when lyrics_mode
    is off or playhead stops advancing, and evicts old chunks.
    """

    def __init__(
        self,
        separator: VocalSeparator,
        get_state: Callable[[], tuple[bool, Optional[Path], float, float, bool]],
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        """
        get_state() -> (lyrics_mode, file_path, position_sec, duration_sec, is_playing)
        """
        self.separator = separator
        self.get_state = get_state
        self.on_error = on_error

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cached_path: Optional[Path] = None
        # Maps chunk_idx -> (chunk_start_sec, chunk_end_sec, vocal_16k, vocal_rms)
        self._cache: collections.OrderedDict[int, tuple[float, float, np.ndarray, float]] = (
            collections.OrderedDict()
        )

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive() and not self._stop.is_set():
                return
            stop_ev = threading.Event()
            self._stop = stop_ev
            self._thread = threading.Thread(target=self._loop, args=(stop_ev,), daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            self._cache.clear()
            self._cached_path = None

    def get_vocal_slice(
        self, file_path: Path, start_sec: float, end_sec: float
    ) -> Optional[tuple[np.ndarray, float]]:
        """Assemble pre-separated 16 kHz vocal audio for [start_sec, end_sec] if cached."""
        first_idx = int(max(0.0, start_sec) // WINDOW_CHUNK_SEC)
        last_idx = int(max(0.0, end_sec - 0.001) // WINDOW_CHUNK_SEC)

        parts: list[np.ndarray] = []
        with self._lock:
            if self._cached_path != file_path:
                return None
            for idx in range(first_idx, last_idx + 1):
                entry = self._cache.get(idx)
                if entry is None:
                    return None
                c_start, _c_end, vocal_16k, _rms = entry
                s_off = max(0, int((start_sec - c_start) * ASR_SAMPLE_RATE))
                e_off = min(vocal_16k.size, int((end_sec - c_start) * ASR_SAMPLE_RATE))
                if e_off > s_off:
                    parts.append(vocal_16k[s_off:e_off])

        if not parts:
            return None
        audio = np.concatenate(parts).astype(np.float32, copy=False)
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        return audio, rms

    def _loop(self, stop_ev: threading.Event) -> None:
        while not stop_ev.is_set():
            lyrics_on, fpath, pos_sec, dur_sec, is_playing = self.get_state()

            if not lyrics_on or fpath is None:
                with self._lock:
                    if self._cache:
                        self._cache.clear()
                        self._cached_path = None
                stop_ev.wait(0.25)
                continue

            if not self.separator.is_loaded:
                try:
                    self.separator.load()
                except Exception as exc:
                    if not stop_ev.is_set() and self.on_error:
                        self.on_error(f"Vocal separator error: {exc}")
                    stop_ev.wait(2.0)
                    continue
                if stop_ev.is_set():
                    break

            with self._lock:
                if stop_ev.is_set():
                    break
                if self._cached_path != fpath:
                    self._cache.clear()
                    self._cached_path = fpath

                # Evict chunks far behind playhead (or far ahead after a backward seek)
                min_keep = max(0, int((pos_sec - BEHIND_KEEP_SEC) // WINDOW_CHUNK_SEC))
                max_keep = int((pos_sec + LOOKAHEAD_SEC + WINDOW_CHUNK_SEC) // WINDOW_CHUNK_SEC)
                for k in list(self._cache.keys()):
                    if k < min_keep or k > max_keep:
                        del self._cache[k]

                # Pick the earliest missing chunk inside [playhead, playhead + LOOKAHEAD_SEC]
                start_idx = max(0, int(pos_sec // WINDOW_CHUNK_SEC))
                end_pos = min(dur_sec, pos_sec + LOOKAHEAD_SEC) if dur_sec > 0 else pos_sec + LOOKAHEAD_SEC
                end_idx = int(max(0.0, end_pos) // WINDOW_CHUNK_SEC)

                next_idx: Optional[int] = None
                for idx in range(start_idx, end_idx + 1):
                    if idx not in self._cache:
                        next_idx = idx
                        break

            # Nothing left in the lookahead window (or paused once window is warm)
            if next_idx is None:
                stop_ev.wait(0.25 if is_playing else 0.5)
                continue

            c_start = next_idx * WINDOW_CHUNK_SEC
            c_end = min(dur_sec, c_start + WINDOW_CHUNK_SEC) if dur_sec > 0 else c_start + WINDOW_CHUNK_SEC
            if c_end <= c_start:
                stop_ev.wait(0.25)
                continue

            pad_before = min(c_start, WINDOW_OVERLAP_SEC)
            read_start = c_start - pad_before
            read_dur = (c_end - read_start) + WINDOW_OVERLAP_SEC

            try:
                stereo = _read_audio_window_ffmpeg(fpath, read_start, read_dur)
                if stereo.shape[0] == 0:
                    stop_ev.wait(0.2)
                    continue
                if stop_ev.is_set() or not self.separator.is_loaded:
                    continue
                vocal_16k, _ = self.separator.extract_vocals_16k(stereo, UVR_SAMPLE_RATE)

                # Trim overlap padding so chunk boundaries align cleanly to [c_start, c_end]
                trim_l = int(pad_before * ASR_SAMPLE_RATE)
                trim_r = trim_l + int((c_end - c_start) * ASR_SAMPLE_RATE)
                trimmed = vocal_16k[trim_l:trim_r]
                rms = float(np.sqrt(np.mean(np.square(trimmed)))) if trimmed.size else 0.0

                with self._lock:
                    if not stop_ev.is_set() and self._cached_path == fpath:
                        self._cache[next_idx] = (c_start, c_end, trimmed, rms)
            except Exception as exc:
                if not stop_ev.is_set() and self.on_error:
                    self.on_error(f"Vocal lookahead error: {exc}")
                stop_ev.wait(1.0)

def _resample_stereo_exact(stereo: np.ndarray, target_frames: int) -> np.ndarray:
    """Resample (num_samples, 2) float32 to an exact frame count using Catmull-Rom cubic."""
    n_in = stereo.shape[0]
    if target_frames <= 0 or n_in == 0:
        return np.empty((0, 2), dtype=np.float32)
    if n_in == target_frames:
        return np.ascontiguousarray(stereo, dtype=np.float32)

    pos = np.linspace(0.0, n_in - 1, target_frames, dtype=np.float64)
    idx = np.floor(pos).astype(np.int64)
    frac = (pos - idx).astype(np.float32)

    if n_in < 4:
        idx_next = np.minimum(idx + 1, n_in - 1)
        f = frac[:, None]
        out = stereo[idx] * (1.0 - f) + stereo[idx_next] * f
        return np.ascontiguousarray(out, dtype=np.float32)

    p0 = stereo[np.clip(idx - 1, 0, n_in - 1)]
    p1 = stereo[np.clip(idx, 0, n_in - 1)]
    p2 = stereo[np.clip(idx + 1, 0, n_in - 1)]
    p3 = stereo[np.clip(idx + 2, 0, n_in - 1)]
    t = frac[:, None]
    t2 = t * t
    t3 = t2 * t
    out = 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )
    return np.ascontiguousarray(np.clip(out, -1.0, 1.0), dtype=np.float32)


def upsample_mono_16k_to_stereo_48k_pcm16(
    mono_16k: np.ndarray, target_frames: int
) -> bytes:
    """Fast 16 kHz mono float32 -> 48 kHz stereo int16 PCM matching target_frames."""
    if target_frames <= 0:
        return b""
    if mono_16k.size < 2:
        return bytes(target_frames * 4)
    pos = np.linspace(0.0, mono_16k.size - 1, target_frames, dtype=np.float64)
    idx = np.floor(pos).astype(np.int64)
    idx_next = np.minimum(idx + 1, mono_16k.size - 1)
    frac = (pos - idx).astype(np.float32)
    mono_up = mono_16k[idx] * (1.0 - frac) + mono_16k[idx_next] * frac
    pcm_mono = np.clip(mono_up * 32767.0, -32768, 32767).astype(np.int16)
    interleaved = np.empty(target_frames * 2, dtype=np.int16)
    interleaved[0::2] = pcm_mono
    interleaved[1::2] = pcm_mono
    return interleaved.tobytes()


class LiveVocalMonitor:
    """
    Rolling background vocal separator for Advanced Mode real-time vocal playback.
    Uses both left and right overlap context, crossfaded chunk joins, cubic resampling,
    and a continuous playback cursor to eliminate boundary static and jitter clicks.
    """

    CHUNK_SEC = 1.0
    LEFT_PAD_SEC = 0.5
    RIGHT_PAD_SEC = 0.25
    CROSSFADE_SEC = 0.015
    KEEP_SEC = 18.0
    TARGET_RATE = 48000

    def __init__(
        self,
        separator: VocalSeparator,
        rms_gate: float = 0.012,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.separator = separator
        self.on_error = on_error

        self._lock = threading.Lock()
        self._rms_gate = max(0.0, float(rms_gate))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._pending: collections.deque[tuple[float, np.ndarray, int]] = collections.deque()
        self._pending_samples = 0
        self._pending_sr = 0
        self._tail_ctx = np.empty((0, 2), dtype=np.float32)
        self._prev_post_tail = np.empty((0, 2), dtype=np.float32)
        self._next_seg_ts: Optional[float] = None
        self._read_ts: Optional[float] = None
        self._gate_gain = 1.0
        # Entries: (t_start, t_end, stereo_48k_int16, mono_16k_float32)
        self._segments: collections.deque[tuple[float, float, np.ndarray, np.ndarray]] = collections.deque()
        self._last_miss_log = 0.0
        self._last_slow_log = 0.0

    def set_rms_gate(self, value: float) -> None:
        with self._lock:
            self._rms_gate = max(0.0, min(0.2, float(value)))

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive() and not self._stop.is_set():
                return
            stop_ev = threading.Event()
            self._stop = stop_ev
            self._thread = threading.Thread(target=self._loop, args=(stop_ev,), daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            self._pending.clear()
            self._pending_samples = 0
            self._tail_ctx = np.empty((0, 2), dtype=np.float32)
            self._prev_post_tail = np.empty((0, 2), dtype=np.float32)
            self._next_seg_ts = None
            self._read_ts = None
            self._gate_gain = 1.0
            self._segments.clear()

    def clear(self) -> None:
        with self._lock:
            self._pending.clear()
            self._pending_samples = 0
            self._tail_ctx = np.empty((0, 2), dtype=np.float32)
            self._prev_post_tail = np.empty((0, 2), dtype=np.float32)
            self._next_seg_ts = None
            self._read_ts = None
            self._gate_gain = 1.0
            self._segments.clear()

    def push(self, ts: float, stereo_f32: np.ndarray, sample_rate: int) -> None:
        if stereo_f32.shape[0] == 0:
            return
        with self._lock:
            if self._stop.is_set():
                return
            if self._pending_sr and self._pending_sr != sample_rate:
                self._pending.clear()
                self._pending_samples = 0
                self._tail_ctx = np.empty((0, 2), dtype=np.float32)
                self._prev_post_tail = np.empty((0, 2), dtype=np.float32)
                self._next_seg_ts = None
                self._read_ts = None
            self._pending_sr = sample_rate
            pkt = np.ascontiguousarray(stereo_f32[:, :2], dtype=np.float32)
            self._pending.append((ts, pkt, sample_rate))
            self._pending_samples += pkt.shape[0]
            max_samples = int(8.0 * sample_rate)
            while self._pending_samples > max_samples and self._pending:
                _, old, _ = self._pending.popleft()
                self._pending_samples -= old.shape[0]

    def get_slice(self, start_ts: float, n_frames: int) -> Optional[bytes]:
        """Return isolated 48 kHz stereo int16 PCM using a jitter-free continuous cursor."""
        if n_frames <= 0:
            return None
        dur = n_frames / float(self.TARGET_RATE)
        out = np.zeros((n_frames, 2), dtype=np.int16)
        filled = 0

        with self._lock:
            if self._read_ts is None or abs(start_ts - self._read_ts) > 0.25:
                read_start = start_ts
            else:
                read_start = self._read_ts
            read_end = read_start + dur

            for seg_start, seg_end, seg_pcm, _seg_16k in self._segments:
                if seg_end <= read_start or seg_start >= read_end:
                    continue
                ov_s = max(read_start, seg_start)
                ov_e = min(read_end, seg_end)
                src_s = max(0, int(round((ov_s - seg_start) * self.TARGET_RATE)))
                src_e = min(seg_pcm.shape[0], int(round((ov_e - seg_start) * self.TARGET_RATE)))
                dst_s = max(0, int(round((ov_s - read_start) * self.TARGET_RATE)))
                count = min(src_e - src_s, n_frames - dst_s)
                if count > 0:
                    out[dst_s:dst_s + count] = seg_pcm[src_s:src_s + count]
                    filled += count

            if filled > 0:
                self._read_ts = read_end

        if filled == 0:
            now = time.monotonic()
            if (now - self._last_miss_log) >= 2.0:
                self._last_miss_log = now
                print("[MynaRead] Live vocal monitor miss (try increasing Audio Delay)")
            return None
        return out.tobytes()

    def get_vocal_slice_16k(
        self, start_ts: float, end_ts: float
    ) -> Optional[tuple[np.ndarray, float]]:
        """Assemble cached 16 kHz mono vocals for ASR reuse if mostly covered."""
        req_dur = end_ts - start_ts
        if req_dur <= 0.1:
            return None
        req_samples = int(round(req_dur * ASR_SAMPLE_RATE))
        out = np.zeros(req_samples, dtype=np.float32)
        filled = 0

        with self._lock:
            for seg_start, seg_end, _seg_pcm, seg_16k in self._segments:
                if seg_end <= start_ts or seg_start >= end_ts:
                    continue
                ov_s = max(start_ts, seg_start)
                ov_e = min(end_ts, seg_end)
                src_s = max(0, int(round((ov_s - seg_start) * ASR_SAMPLE_RATE)))
                src_e = min(seg_16k.size, int(round((ov_e - seg_start) * ASR_SAMPLE_RATE)))
                dst_s = max(0, int(round((ov_s - start_ts) * ASR_SAMPLE_RATE)))
                count = min(src_e - src_s, req_samples - dst_s)
                if count > 0:
                    out[dst_s:dst_s + count] = seg_16k[src_s:src_s + count]
                    filled += count

        if filled < int(req_samples * 0.75):
            return None
        rms = float(np.sqrt(np.mean(np.square(out)))) if out.size else 0.0
        return out, rms

    def _loop(self, stop_ev: threading.Event) -> None:
        fade_48k = max(1, int(round(self.CROSSFADE_SEC * self.TARGET_RATE)))

        while not stop_ev.is_set():
            if not self.separator.is_loaded:
                try:
                    self.separator.load()
                except Exception as exc:
                    if not stop_ev.is_set() and self.on_error:
                        self.on_error(f"Live vocal monitor error: {exc}")
                    stop_ev.wait(1.5)
                    continue
                if stop_ev.is_set():
                    break

            batch_pkts: list[np.ndarray] = []
            right_ctx = np.empty((0, 2), dtype=np.float32)
            tail_ctx = np.empty((0, 2), dtype=np.float32)
            prev_post_tail = np.empty((0, 2), dtype=np.float32)
            chunk_ts = 0.0
            sr = 0

            with self._lock:
                if self._pending_sr > 0:
                    target_n = int(self.CHUNK_SEC * self._pending_sr)
                    right_n = int(self.RIGHT_PAD_SEC * self._pending_sr)
                    if self._pending_samples >= (target_n + right_n):
                        sr = self._pending_sr
                        chunk_ts = self._pending[0][0]
                        got = 0
                        while self._pending and got < target_n:
                            p_ts, pkt, p_sr = self._pending.popleft()
                            self._pending_samples -= pkt.shape[0]
                            remain = target_n - got
                            if pkt.shape[0] > remain:
                                batch_pkts.append(pkt[:remain])
                                tail_ts = p_ts + (remain / float(sr))
                                self._pending.appendleft((tail_ts, pkt[remain:], p_sr))
                                self._pending_samples += pkt.shape[0] - remain
                                got += remain
                            else:
                                batch_pkts.append(pkt)
                                got += pkt.shape[0]

                        # Peek right context without consuming it
                        right_parts: list[np.ndarray] = []
                        r_got = 0
                        for _p_ts, pkt, _p_sr in self._pending:
                            if r_got >= right_n:
                                break
                            take = min(pkt.shape[0], right_n - r_got)
                            right_parts.append(pkt[:take])
                            r_got += take
                        if right_parts:
                            right_ctx = np.concatenate(right_parts, axis=0)
                        tail_ctx = self._tail_ctx
                        prev_post_tail = self._prev_post_tail

            if not batch_pkts:
                stop_ev.wait(0.02)
                continue

            body = np.concatenate(batch_pkts, axis=0)
            pad_l = tail_ctx.shape[0]
            pieces = [p for p in (tail_ctx, body, right_ctx) if p.shape[0] > 0]
            combined = np.concatenate(pieces, axis=0)

            keep_tail = int(self.LEFT_PAD_SEC * sr)
            left_plus_body = np.concatenate([tail_ctx, body], axis=0) if pad_l else body
            new_tail = (
                left_plus_body[-keep_tail:].copy()
                if left_plus_body.shape[0] > keep_tail
                else left_plus_body.copy()
            )

            try:
                t0 = time.monotonic()
                v_stereo, out_sr = self.separator.extract_vocals_raw(combined, sr)
                sep_ms = (time.monotonic() - t0) * 1000.0
                if sep_ms > (self.CHUNK_SEC * 1000.0) and (time.monotonic() - self._last_slow_log) >= 5.0:
                    self._last_slow_log = time.monotonic()
                    print(f"[MynaRead] Live vocal sep slow: {sep_ms:.0f} ms for {self.CHUNK_SEC:.1f}s chunk")

                ratio_out = out_sr / float(sr)
                trim_l = int(round(pad_l * ratio_out))
                trim_len = int(round(body.shape[0] * ratio_out))
                body_end = min(v_stereo.shape[0], trim_l + trim_len)
                trimmed = v_stereo[trim_l:body_end]

                target_frames = max(1, int(round(body.shape[0] * (self.TARGET_RATE / float(sr)))))
                resampled = _resample_stereo_exact(trimmed, target_frames)

                # Save a short post-tail (already separated with context) for crossfading into next chunk
                post_src_n = int(round(self.CROSSFADE_SEC * out_sr))
                raw_post = v_stereo[body_end:body_end + post_src_n]
                next_post_tail = (
                    _resample_stereo_exact(raw_post, fade_48k)
                    if raw_post.shape[0] >= 4
                    else np.empty((0, 2), dtype=np.float32)
                )

                # Crossfade start of this chunk against the previous chunk's post-tail
                if prev_post_tail.shape[0] == fade_48k and resampled.shape[0] >= fade_48k:
                    ramp = np.linspace(0.0, 1.0, fade_48k, dtype=np.float32)[:, None]
                    resampled[:fade_48k] = (prev_post_tail * (1.0 - ramp)) + (resampled[:fade_48k] * ramp)

                # Smoothed stereo RMS gate (no hard click on open/close)
                stereo_rms = float(np.sqrt(np.mean(np.square(resampled)))) if resampled.size else 0.0
                with self._lock:
                    gate = self._rms_gate
                    prev_gain = self._gate_gain
                target_gain = 0.0 if (gate > 0.0 and stereo_rms < gate) else 1.0
                if target_gain != prev_gain:
                    r_len = min(fade_48k, resampled.shape[0])
                    g_ramp = np.linspace(prev_gain, target_gain, r_len, dtype=np.float32)[:, None]
                    resampled[:r_len] *= g_ramp
                    if r_len < resampled.shape[0]:
                        resampled[r_len:] *= target_gain
                elif target_gain == 0.0:
                    resampled.fill(0.0)

                pcm = np.clip(resampled * 32767.0, -32768, 32767).astype(np.int16)
                mono_16k = _resample_mono(trimmed.mean(axis=1), out_sr, ASR_SAMPLE_RATE)

                with self._lock:
                    if not stop_ev.is_set():
                        # Snap consecutive chunk timestamps to eliminate micro-gaps / overlaps
                        if self._next_seg_ts is None or abs(chunk_ts - self._next_seg_ts) > 0.15:
                            seg_start = chunk_ts
                        else:
                            seg_start = self._next_seg_ts
                        seg_end = seg_start + (pcm.shape[0] / float(self.TARGET_RATE))
                        self._next_seg_ts = seg_end
                        self._tail_ctx = new_tail
                        self._prev_post_tail = next_post_tail
                        self._gate_gain = target_gain
                        self._segments.append((seg_start, seg_end, pcm, mono_16k))
                        cutoff = time.monotonic() - self.KEEP_SEC
                        while self._segments and self._segments[0][1] < cutoff:
                            self._segments.popleft()
            except Exception as exc:
                if not stop_ev.is_set() and self.on_error:
                    self.on_error(f"Live vocal monitor error: {exc}")
                stop_ev.wait(0.5)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        sys.exit(_run_worker_main(sys.argv[2:]))
