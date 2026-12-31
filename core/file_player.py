"""
file_player.py — Local audio file streaming & OS browse dialog helper for MynaRead.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

AUDIO_FILE_TYPES = [
    ("Audio files", "*.wav *.mp3 *.flac *.ogg *.opus"),
    ("WAV files", "*.wav"),
    ("MP3 files", "*.mp3"),
    ("FLAC files", "*.flac"),
    ("OGG/Opus files", "*.ogg *.opus"),
    ("All files", "*.*"),
]


def _browse_with_tkinter(start_dir: str) -> Optional[str]:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        chosen = filedialog.askopenfilename(
            parent=root,
            title="Select an audio file for MynaRead",
            initialdir=start_dir,
            filetypes=AUDIO_FILE_TYPES,
        )
        return chosen or None
    finally:
        root.destroy()


def _browse_tkinter_subprocess(start_dir: str) -> tuple[bool, Optional[str]]:
    """
    Run Tkinter in a short-lived child process so tk.Tk() owns the main thread
    (required by macOS Cocoa/AppKit and safer under Linux X11/Wayland).
    Returns (ran_ok, chosen_path_or_none).
    """
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--browse", start_dir],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        chosen = proc.stdout.strip()
        return True, (chosen or None)
    return False, None


def _browse_macos_osascript(start_dir: str) -> Optional[str]:
    osa = shutil.which("osascript")
    if not osa:
        raise ImportError("osascript not available")
    escaped = start_dir.replace("\\", "\\\\").replace('"', '\\"')
    script = (
        'set defaultLoc to POSIX file "' + escaped + '"\n'
        'set chosenFile to choose file with prompt "Select an audio file for MynaRead" '
        'default location defaultLoc\n'
        'return POSIX path of chosenFile'
    )
    proc = subprocess.run([osa, "-e", script], capture_output=True, text=True)
    if proc.returncode == 0:
        return proc.stdout.strip() or None
    stderr = (proc.stderr or "").lower()
    if "-128" in stderr or "cancel" in stderr:
        return None
    raise RuntimeError(proc.stderr.strip() or "osascript file dialog failed")


def _browse_linux_native(start_dir: str) -> Optional[str]:
    zenity = shutil.which("zenity")
    if zenity:
        proc = subprocess.run(
            [
                zenity,
                "--file-selection",
                "--title=Select an audio file for MynaRead",
                f"--filename={start_dir.rstrip('/')}/",
                "--file-filter=Audio files | *.wav *.mp3 *.flac *.ogg *.opus",
                "--file-filter=All files | *",
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            return proc.stdout.strip() or None
        if proc.returncode == 1:
            return None

    kdialog = shutil.which("kdialog")
    if kdialog:
        proc = subprocess.run(
            [
                kdialog,
                "--getopenfilename",
                start_dir,
                "Audio files (*.wav *.mp3 *.flac *.ogg *.opus);;All files (*)",
                "--title",
                "Select an audio file for MynaRead",
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            return proc.stdout.strip() or None
        if proc.returncode == 1:
            return None

    raise ImportError("No GUI file picker available (install python3-tk or zenity, or use --file)")


def browse_local_audio_file(initial_dir: Optional[str | Path] = None) -> Optional[str]:
    """Open a native OS file picker dialog and return the chosen path (or None if cancelled)."""
    start_dir = str(Path(initial_dir).expanduser().resolve()) if initial_dir else str(Path.home())
    if not Path(start_dir).exists():
        start_dir = str(Path.home())

    if os.name == "nt":
        return _browse_with_tkinter(start_dir)

    ok, chosen = _browse_tkinter_subprocess(start_dir)
    if ok:
        return chosen

    if sys.platform == "darwin":
        return _browse_macos_osascript(start_dir)
    return _browse_linux_native(start_dir)


class LocalFilePlayer:
    """Streams a local audio file (.wav, .mp3, .flac, .ogg, .opus) into raw_audio_q in real time."""

    def __init__(
        self,
        file_path: str | Path,
        on_data: Any,
        loop: bool = False,
        chunk_ms: int = 40,
        status_cb: Optional[Any] = None,
    ) -> None:
        import soundfile as sf

        self.path = Path(file_path).expanduser().resolve()
        if not self.path.exists():
            raise FileNotFoundError(f"Audio file not found: {self.path}")

        self._sf = sf.SoundFile(str(self.path), mode="r")
        self.sample_rate = int(self._sf.samplerate)
        self.channels = int(self._sf.channels)
        self.total_frames = int(len(self._sf))
        self.chunk_frames = max(256, int(self.sample_rate * chunk_ms / 1000.0))
        self.on_data = on_data
        self.loop = loop
        self.status_cb = status_cb

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._paused = False
        self._rate = 1.0
        self._eof_announced = False
        self._thread: Optional[threading.Thread] = None
        self.last_chunk_start_sec = 0.0

    @property
    def duration_sec(self) -> float:
        return self.total_frames / float(max(1, self.sample_rate))

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return not self._paused

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def close(self) -> None:
        with self._lock:
            try:
                self._sf.close()
            except Exception:
                pass

    def toggle(self) -> bool:
        with self._lock:
            if self._paused and self._sf.tell() >= self.total_frames:
                self._sf.seek(0)
                self._eof_announced = False
            self._paused = not self._paused
            return not self._paused  # True if now playing

    def seek(self, delta_sec: float) -> float:
        with self._lock:
            cur = self._sf.tell()
            target = int(round(cur + delta_sec * self.sample_rate))
            target = max(0, min(self.total_frames, target))
            self._sf.seek(target)
            self._eof_announced = False
            return target / float(max(1, self.sample_rate))

    @property
    def position_sec(self) -> float:
        with self._lock:
            return self._sf.tell() / float(max(1, self.sample_rate))

    @property
    def rate(self) -> float:
        with self._lock:
            return self._rate

    def seek_to(self, target_sec: float) -> float:
        with self._lock:
            target = int(round(max(0.0, float(target_sec)) * self.sample_rate))
            target = max(0, min(self.total_frames, target))
            self._sf.seek(target)
            self._eof_announced = False
            pos = target / float(max(1, self.sample_rate))
            self.last_chunk_start_sec = pos
            return pos

    def set_rate(self, rate: float) -> None:
        with self._lock:
            self._rate = max(0.5, min(3.0, float(rate)))

    def _run(self) -> None:
        chunk_dur = self.chunk_frames / float(self.sample_rate)
        next_tick = time.monotonic()

        while not self._stop.is_set():
            with self._lock:
                paused = self._paused
                rate = self._rate
                if paused:
                    raw = None
                else:
                    src_frames = max(1, int(round(self.chunk_frames * rate)))
                    start_pos = self._sf.tell() / float(max(1, self.sample_rate))
                    data = self._sf.read(src_frames, dtype="float32", always_2d=True)
                    if data.shape[0] == 0:
                        if self.loop:
                            self._sf.seek(0)
                            data = self._sf.read(src_frames, dtype="float32", always_2d=True)
                        else:
                            self._paused = True
                            if self.status_cb and not self._eof_announced:
                                self._eof_announced = True
                                self.status_cb(f"Finished: {self.path.name}", "ok")
                            raw = None
                            paused = True
                    if not paused and data.shape[0] > 0:
                        if abs(rate - 1.0) > 1e-3 and data.shape[0] > 1:
                            # Keep output sample rate constant while changing playback speed
                            n_out = max(1, int(round(data.shape[0] / rate)))
                            pos = np.linspace(0, data.shape[0] - 1, n_out, dtype=np.float64)
                            idx = np.floor(pos).astype(np.int64)
                            nxt = np.minimum(idx + 1, data.shape[0] - 1)
                            frac = (pos - idx).astype(np.float32)[:, None]
                            data = data[idx] * (1.0 - frac) + data[nxt] * frac
                        raw = np.ascontiguousarray(data, dtype=np.float32).tobytes()
                    else:
                        raw = None

            if raw is not None:
                self.last_chunk_start_sec = start_pos
                self.on_data(raw)

            next_tick += chunk_dur
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
            elif sleep_s < -0.25:
                next_tick = time.monotonic()


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--browse":
        _dir = sys.argv[2] if len(sys.argv) >= 3 else str(Path.home())
        try:
            _picked = _browse_with_tkinter(_dir)
        except ImportError:
            raise SystemExit(2)
        if _picked:
            print(_picked)
        raise SystemExit(0)