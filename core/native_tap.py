"""
native_tap.py — Windows named-pipe PCM receiver for MynaRead's native WASAPI tap DLL.

Reads framed interleaved float32 PCM from \\\\.\\pipe\\mynaread_pcm:
  [4B magic="MYNA"][uint32 sample_rate][uint32 channels][uint32 payload_bytes][float32...]
and pushes packets straight into MynaRead's raw_audio_q callback.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import struct
import threading
import time
from typing import Callable, Optional

PIPE_NAME = r"\\.\pipe\mynaread_pcm"
HEADER_STRUCT = struct.Struct("<4sIII")
HEADER_MAGIC = b"MYNA"
MAX_PAYLOAD_BYTES = 1024 * 1024  # 1 MB safety guard per frame packet

# Win32 named-pipe constants
_PIPE_ACCESS_INBOUND = 0x00000001
_PIPE_TYPE_BYTE = 0x00000000
_PIPE_READMODE_BYTE = 0x00000000
_PIPE_WAIT = 0x00000000
_INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value
_ERROR_PIPE_CONNECTED = 535

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)

_k32.CreateNamedPipeW.argtypes = [
    wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
    wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
]
_k32.CreateNamedPipeW.restype = wintypes.HANDLE
_k32.ConnectNamedPipe.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
_k32.ConnectNamedPipe.restype = wintypes.BOOL
_k32.DisconnectNamedPipe.argtypes = [wintypes.HANDLE]
_k32.DisconnectNamedPipe.restype = wintypes.BOOL
_k32.ReadFile.argtypes = [
    wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
]
_k32.ReadFile.restype = wintypes.BOOL
_k32.CloseHandle.argtypes = [wintypes.HANDLE]
_k32.CloseHandle.restype = wintypes.BOOL
_k32.CreateFileW.argtypes = [
    wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
]
_k32.CreateFileW.restype = wintypes.HANDLE


def _read_exact(handle: int, n: int) -> Optional[bytes]:
    buf = bytearray()
    tmp = ctypes.create_string_buffer(min(65536, n))
    read_n = wintypes.DWORD(0)
    while len(buf) < n:
        want = min(len(tmp), n - len(buf))
        ok = _k32.ReadFile(handle, tmp, want, ctypes.byref(read_n), None)
        if not ok or read_n.value == 0:
            return None
        buf.extend(tmp.raw[: read_n.value])
    return bytes(buf)


class NativeTapServer:
    """Hosts \\\\.\\pipe\\mynaread_pcm and forwards tapped float32 PCM frames to on_data."""

    def __init__(
        self,
        on_data: Callable[[bytes, int, int], None],
        pipe_name: str = PIPE_NAME,
        status_cb: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.pipe_name = pipe_name
        self.on_data = on_data
        self.status_cb = status_cb
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cur_handle: Optional[int] = None
        self._lock = threading.Lock()
        self.sample_rate = 48000
        self.channels = 2

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        # Wake a blocking ConnectNamedPipe with a dummy write-handle open
        try:
            dummy = _k32.CreateFileW(self.pipe_name, 0x40000000, 0, None, 3, 0, None)
            if dummy != _INVALID_HANDLE_VALUE:
                _k32.CloseHandle(dummy)
        except Exception:
            pass
        with self._lock:
            h = self._cur_handle
            self._cur_handle = None
        if h is not None and h != _INVALID_HANDLE_VALUE:
            try:
                _k32.DisconnectNamedPipe(h)
                _k32.CloseHandle(h)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def close(self) -> None:
        self.stop()

    def _run(self) -> None:
        print(f"[MynaRead] Native tap pipe listening on {self.pipe_name}")
        while not self._stop.is_set():
            h = _k32.CreateNamedPipeW(
                self.pipe_name,
                _PIPE_ACCESS_INBOUND,
                _PIPE_TYPE_BYTE | _PIPE_READMODE_BYTE | _PIPE_WAIT,
                1,
                0,
                256 * 1024,
                0,
                None,
            )
            if h == _INVALID_HANDLE_VALUE:
                err = ctypes.get_last_error()
                print(f"[MynaRead] CreateNamedPipeW failed ({err})")
                time.sleep(0.5)
                continue

            with self._lock:
                self._cur_handle = h

            connected = _k32.ConnectNamedPipe(h, None)
            if not connected and ctypes.get_last_error() != _ERROR_PIPE_CONNECTED:
                with self._lock:
                    if self._cur_handle == h:
                        self._cur_handle = None
                _k32.CloseHandle(h)
                continue

            if self._stop.is_set():
                with self._lock:
                    if self._cur_handle == h:
                        self._cur_handle = None
                _k32.DisconnectNamedPipe(h)
                _k32.CloseHandle(h)
                break

            print("[MynaRead] Native audio tap connected")
            while not self._stop.is_set():
                hdr = _read_exact(h, HEADER_STRUCT.size)
                if not hdr:
                    break
                magic, sr, ch, payload_bytes = HEADER_STRUCT.unpack(hdr)
                if magic != HEADER_MAGIC or sr == 0 or ch == 0 or payload_bytes > MAX_PAYLOAD_BYTES:
                    print("[MynaRead] Native tap framing error; resetting pipe")
                    break
                if payload_bytes == 0:
                    continue
                payload = _read_exact(h, payload_bytes)
                if not payload:
                    break
                self.sample_rate = int(sr)
                self.channels = int(ch)
                self.on_data(payload, self.sample_rate, self.channels)

            with self._lock:
                if self._cur_handle == h:
                    self._cur_handle = None
            try:
                _k32.DisconnectNamedPipe(h)
                _k32.CloseHandle(h)
            except Exception:
                pass
            if not self._stop.is_set():
                print("[MynaRead] Native audio tap disconnected; waiting for reconnect...")