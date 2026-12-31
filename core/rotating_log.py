"""
Thread-safe size-rotating stdout/stderr logger for MynaRead server.

Writes logs into timestamped files inside `log_dir` (e.g.
``logs/mynaread_server_20261228_010530.log``). When the active file reaches
``max_bytes`` (default 100 KB), a new timestamped file is opened and older
files beyond ``max_files`` (default 2) are deleted.
"""

from __future__ import annotations

import atexit
from datetime import datetime
import io
from pathlib import Path
import re
import sys
import threading
from typing import Callable, Optional, TextIO

DEFAULT_LOG_MAX_BYTES = 500 * 1024
DEFAULT_LOG_MAX_FILES = 2
DEFAULT_LOG_PREFIX = "mynaread_server"


class RotatingLogStream(io.TextIOBase):
    """Thread-safe text stream that rotates across timestamped files by byte size."""

    def __init__(
        self,
        log_dir: str | Path,
        *,
        prefix: str = DEFAULT_LOG_PREFIX,
        max_bytes: int = DEFAULT_LOG_MAX_BYTES,
        max_files: int = DEFAULT_LOG_MAX_FILES,
        now_fn: Optional[Callable[[], datetime]] = None,
    ) -> None:
        super().__init__()
        self.log_dir = Path(log_dir)
        self.prefix = prefix
        self.max_bytes = max(1, int(max_bytes))
        self.max_files = max(1, int(max_files))
        self._now_fn = now_fn or datetime.now
        self._lock = threading.Lock()
        self._pattern = re.compile(
            rf"^{re.escape(self.prefix)}_(\d{{8}}_\d{{6}})(?:_(\d+))?\.log$"
        )
        self._fp: Optional[TextIO] = None
        self._current_path: Optional[Path] = None
        self._last_stamp: str = ""
        self._last_seq: int = -1
        self._bytes_written = 0
        self._at_line_start = True
        self._closed = False

        self.log_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._open_initial_locked()

    @property
    def encoding(self) -> str:
        return "utf-8"

    @property
    def errors(self) -> str:
        return "replace"

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def current_path(self) -> Optional[Path]:
        with self._lock:
            return self._current_path

    def writable(self) -> bool:
        return not self._closed

    def isatty(self) -> bool:
        return False

    def _sort_key(self, path: Path) -> tuple[str, int, str]:
        m = self._pattern.fullmatch(path.name)
        if not m:
            return ("", 0, path.name)
        stamp = m.group(1)
        seq = int(m.group(2)) if m.group(2) is not None else 0
        return (stamp, seq, path.name)

    def _list_logs_locked(self) -> list[Path]:
        if not self.log_dir.exists():
            return []
        files = [
            p
            for p in self.log_dir.iterdir()
            if p.is_file() and self._pattern.fullmatch(p.name)
        ]
        files.sort(key=self._sort_key)
        return files

    def _prune_locked(self) -> None:
        files = self._list_logs_locked()
        while len(files) > self.max_files:
            oldest = files.pop(0)
            if self._current_path is not None and oldest == self._current_path:
                break
            try:
                oldest.unlink(missing_ok=True)
            except OSError:
                pass

    def _next_log_path_locked(self) -> Path:
        stamp = self._now_fn().strftime("%Y%m%d_%H%M%S")
        max_disk_seq = -1
        for p in self._list_logs_locked():
            m = self._pattern.fullmatch(p.name)
            if m and m.group(1) == stamp:
                seq = int(m.group(2)) if m.group(2) is not None else 0
                if seq > max_disk_seq:
                    max_disk_seq = seq

        prev_seq = self._last_seq if stamp == self._last_stamp else -1
        next_seq = max(max_disk_seq, prev_seq) + 1
        while True:
            suffix = "" if next_seq == 0 else f"_{next_seq:02d}"
            candidate = self.log_dir / f"{self.prefix}_{stamp}{suffix}.log"
            if not candidate.exists() and candidate != self._current_path:
                self._last_stamp = stamp
                self._last_seq = next_seq
                return candidate
            next_seq += 1

    def _open_new_locked(self) -> None:
        if self._fp is not None:
            try:
                self._fp.flush()
            except OSError:
                pass
            try:
                self._fp.close()
            except OSError:
                pass
            self._fp = None

        new_path = self._next_log_path_locked()
        self._fp = new_path.open("a", encoding="utf-8", errors="replace", newline="\n")
        self._current_path = new_path
        self._bytes_written = 0
        self._at_line_start = True
        self._prune_locked()

    def _open_initial_locked(self) -> None:
        self._prune_locked()
        files = self._list_logs_locked()
        if files:
            latest = files[-1]
            try:
                size = latest.stat().st_size
            except OSError:
                size = self.max_bytes
            if size < self.max_bytes:
                self._fp = latest.open("a", encoding="utf-8", errors="replace", newline="\n")
                self._current_path = latest
                self._bytes_written = size
                self._at_line_start = size == 0
                return
        self._open_new_locked()

    def write(self, s: str) -> int:
        if not isinstance(s, str):
            s = str(s)
        if not s:
            return 0
        encoded_len = len(s.encode("utf-8", errors="replace"))

        with self._lock:
            if self._closed or self._fp is None:
                raise ValueError("I/O operation on closed file.")

            should_rotate = self._bytes_written > 0 and (
                self._bytes_written >= self.max_bytes
                or self._bytes_written + encoded_len > self.max_bytes
            )
            if (
                should_rotate
                and s == "\n"
                and not self._at_line_start
                and self._bytes_written < self.max_bytes + 256
            ):
                should_rotate = False

            if should_rotate:
                self._open_new_locked()

            assert self._fp is not None
            self._fp.write(s)
            self._fp.flush()
            self._bytes_written += encoded_len
            self._at_line_start = s.endswith("\n")

        return len(s)

    def writelines(self, lines) -> None:  # type: ignore[override]
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        with self._lock:
            if self._fp is not None and not self._closed:
                self._fp.flush()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._fp is not None:
                try:
                    self._fp.flush()
                except OSError:
                    pass
                try:
                    self._fp.close()
                except OSError:
                    pass
                self._fp = None


def install_rotating_stdio(
    log_dir: str | Path,
    *,
    prefix: str = DEFAULT_LOG_PREFIX,
    max_bytes: int = DEFAULT_LOG_MAX_BYTES,
    max_files: int = DEFAULT_LOG_MAX_FILES,
) -> RotatingLogStream:
    """Redirect ``sys.stdout`` and ``sys.stderr`` to a rotating log stream."""
    stream = RotatingLogStream(
        log_dir,
        prefix=prefix,
        max_bytes=max_bytes,
        max_files=max_files,
    )
    sys.stdout = stream
    sys.stderr = stream
    atexit.register(stream.close)
    return stream
