from datetime import datetime, timedelta
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from core.rotating_log import (
    DEFAULT_LOG_MAX_BYTES,
    DEFAULT_LOG_MAX_FILES,
    RotatingLogStream,
    install_rotating_stdio,
)
from native_host import mynaread_launcher


def test_defaults_match_100kb_and_two_files():
    assert DEFAULT_LOG_MAX_BYTES == 100 * 1024
    assert DEFAULT_LOG_MAX_FILES == 2


def test_rotation_creates_timestamped_files_and_deletes_oldest(tmp_path: Path):
    base = datetime(2026, 12, 28, 1, 10, 0)
    tick = [0]

    def fake_now() -> datetime:
        dt = base + timedelta(seconds=tick[0])
        tick[0] += 1
        return dt

    log_dir = tmp_path / "logs"
    stream = RotatingLogStream(log_dir, max_bytes=100, max_files=2, now_fn=fake_now)
    try:
        # First file (< 100 bytes)
        stream.write("a" * 60 + "\n")
        files = sorted(p.name for p in log_dir.iterdir())
        assert files == ["mynaread_server_20261228_011000.log"]

        # Exceeds 100 bytes -> creates second file, keeps both
        stream.write("b" * 60 + "\n")
        files = sorted(p.name for p in log_dir.iterdir())
        assert files == [
            "mynaread_server_20261228_011000.log",
            "mynaread_server_20261228_011001.log",
        ]

        # Exceeds 100 bytes again -> creates third file and deletes the first
        stream.write("c" * 60 + "\n")
        files = sorted(p.name for p in log_dir.iterdir())
        assert files == [
            "mynaread_server_20261228_011001.log",
            "mynaread_server_20261228_011002.log",
        ]

        assert (log_dir / "mynaread_server_20261228_011001.log").read_text(encoding="utf-8") == "b" * 60 + "\n"
        assert (log_dir / "mynaread_server_20261228_011002.log").read_text(encoding="utf-8") == "c" * 60 + "\n"
    finally:
        stream.close()


def test_same_second_collision_and_pruning_order(tmp_path: Path):
    fixed_now = datetime(2026, 12, 28, 1, 15, 30)
    log_dir = tmp_path / "logs"
    stream = RotatingLogStream(log_dir, max_bytes=20, max_files=2, now_fn=lambda: fixed_now)
    try:
        for i in range(12):
            stream.write(f"line-{i:02d}-padding-12345\n")

        files = sorted(p.name for p in log_dir.iterdir())
        assert files == [
            "mynaread_server_20261228_011530_10.log",
            "mynaread_server_20261228_011530_11.log",
        ]
    finally:
        stream.close()


def test_reopen_appends_under_limit_and_rotates_over_limit(tmp_path: Path):
    base = datetime(2026, 12, 28, 1, 20, 0)
    log_dir = tmp_path / "logs"

    s1 = RotatingLogStream(log_dir, max_bytes=100, max_files=2, now_fn=lambda: base)
    s1.write("first\n")
    first_path = s1.current_path
    s1.close()

    # Reopen while under limit -> appends to the same file
    s2 = RotatingLogStream(
        log_dir,
        max_bytes=100,
        max_files=2,
        now_fn=lambda: base + timedelta(seconds=5),
    )
    assert s2.current_path == first_path
    s2.write("x" * 94)
    s2.write("\n")  # trailing newline completes the line on the same file
    assert s2.current_path == first_path
    s2.close()

    # Reopen when existing file is >= max_bytes -> starts a new file
    s3 = RotatingLogStream(
        log_dir,
        max_bytes=100,
        max_files=2,
        now_fn=lambda: base + timedelta(seconds=10),
    )
    assert s3.current_path != first_path
    s3.write("second\n")
    s3.close()

    files = sorted(p.name for p in log_dir.iterdir())
    assert files == [
        "mynaread_server_20261228_012000.log",
        "mynaread_server_20261228_012010.log",
    ]


def test_single_oversized_write_and_multithreaded_writes(tmp_path: Path):
    log_dir = tmp_path / "logs"
    stream = RotatingLogStream(log_dir, max_bytes=1024, max_files=2)
    try:
        # Single write bigger than max_bytes succeeds without infinite rotation
        stream.write("Z" * 1500 + "\n")
        assert len(list(log_dir.iterdir())) == 1

        def worker(tid: int) -> None:
            for j in range(40):
                stream.write(f"thread-{tid}-msg-{j}-" + ("x" * 40) + "\n")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        files = list(log_dir.iterdir())
        assert len(files) == 2
        for f in files:
            assert f.stat().st_size <= 2048
    finally:
        stream.close()


def test_install_rotating_stdio_and_launcher_spawn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    orig_out, orig_err = sys.stdout, sys.stderr
    log_dir = tmp_path / "logs"
    stream = install_rotating_stdio(log_dir, max_bytes=100 * 1024, max_files=2)
    try:
        print("hello stdout")
        print("hello stderr", file=sys.stderr)
        assert sys.stdout is stream
        assert sys.stderr is stream
        assert stream.current_path is not None
        content = stream.current_path.read_text(encoding="utf-8")
        assert "hello stdout\n" in content
        assert "hello stderr\n" in content
    finally:
        sys.stdout = orig_out
        sys.stderr = orig_err
        stream.close()

    # Verify launcher configures MYNAREAD_LOG_DIR and --log-dir without locking stdout/stderr
    recorded: dict = {}

    def fake_popen(cmd, **kwargs):
        recorded["cmd"] = cmd
        recorded["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(mynaread_launcher, "LOGS_DIR", log_dir)
    monkeypatch.setattr(mynaread_launcher, "is_server_running", lambda _port: False)
    monkeypatch.setattr(mynaread_launcher.subprocess, "Popen", fake_popen)

    res = mynaread_launcher.spawn_server()
    assert res["ok"] is True
    assert res["started"] is True
    assert "--log-dir" in recorded["cmd"]
    assert str(log_dir) in recorded["cmd"]
    assert recorded["kwargs"]["env"]["MYNAREAD_LOG_DIR"] == str(log_dir)
    assert recorded["kwargs"]["stdout"] == subprocess.DEVNULL
    assert recorded["kwargs"]["stderr"] == subprocess.DEVNULL
