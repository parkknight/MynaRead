"""
speaker_output.py — Delayed PCM16 playback straight to host PC speakers for MynaRead.

Keeps Electron's Pane 2 (Listener) completely silent at the OS level so that
Phase 5's native audio tap on Electron's Audio Service only ever sees Pane 1.
"""

from __future__ import annotations

import threading
from typing import Any


class LocalSpeakerOutput:
    """Thread-safe int16 output stream targeting the default OS audio device."""

    def __init__(
        self,
        sample_rate: int = 48000,
        channels: int = 2,
        max_buffer_sec: float = 1.5,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.channels = max(1, int(channels))
        self.frame_bytes = self.channels * 2  # int16
        self.max_bytes = int(self.sample_rate * self.frame_bytes * max_buffer_sec)
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._ctrl_lock = threading.Lock()
        self._stream: Any = None
        self._enabled = False

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def _callback(self, outdata: Any, frames: int, time_info: Any, status: Any) -> None:
        needed = frames * self.frame_bytes
        with self._lock:
            avail = len(self._buf)
            take = min(avail, needed)
            take -= take % self.frame_bytes
            if take > 0:
                chunk = bytes(self._buf[:take])
                del self._buf[:take]
            else:
                chunk = b""

        mv = memoryview(outdata).cast("B")
        if chunk:
            mv[:len(chunk)] = chunk
        if len(chunk) < needed:
            mv[len(chunk):needed] = b"\x00" * (needed - len(chunk))

    def set_enabled(self, enabled: bool) -> bool:
        want = bool(enabled)
        with self._ctrl_lock:
            if want == self.enabled:
                return want

            if want:
                import sounddevice as sd

                with self._lock:
                    self._buf.clear()

                stream = sd.RawOutputStream(
                    samplerate=self.sample_rate,
                    channels=self.channels,
                    dtype="int16",
                    callback=self._callback,
                )
                stream.start()
                with self._lock:
                    self._stream = stream
                    self._enabled = True
                ch_label = "stereo" if self.channels == 2 else "mono"
                print(
                    f"[MynaRead] Local speaker output enabled "
                    f"({self.sample_rate} Hz {ch_label})"
                )
            else:
                self._close_unlocked()
                print("[MynaRead] Local speaker output muted")

            return want

    def write(self, pcm16_bytes: bytes) -> None:
        if not pcm16_bytes:
            return
        n = len(pcm16_bytes) - (len(pcm16_bytes) % self.frame_bytes)
        if n <= 0:
            return
        with self._lock:
            if not self._enabled:
                return
            self._buf.extend(pcm16_bytes[:n])
            if len(self._buf) > self.max_bytes:
                overflow = len(self._buf) - self.max_bytes
                overflow += (-overflow) % self.frame_bytes
                del self._buf[:overflow]

    def flush(self) -> None:
        with self._lock:
            self._buf.clear()

    def _close_unlocked(self) -> None:
        with self._lock:
            stream = self._stream
            self._stream = None
            self._enabled = False
            self._buf.clear()
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._ctrl_lock:
            self._close_unlocked()