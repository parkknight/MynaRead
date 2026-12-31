import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web

import mynaread


@pytest.fixture
def isolated_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> mynaread.MynaRead:
    settings_path = tmp_path / "settings.json"
    dicts_dir = tmp_path / "dictionaries"
    tx_dir = tmp_path / "transcripts"
    monkeypatch.setattr(mynaread, "SETTINGS_FILE", settings_path)
    monkeypatch.setattr(mynaread, "DICTIONARIES_DIR", dicts_dir)
    monkeypatch.setattr(mynaread, "TRANSCRIPTS_DIR", tx_dir)
    return mynaread.MynaRead(backend="extension")


def test_cuda_models_hidden_by_default_even_if_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps({"model": "whisper_turbo_fp16"}), encoding="utf-8")
    monkeypatch.setattr(mynaread, "SETTINGS_FILE", settings_path)
    monkeypatch.setattr(mynaread, "DICTIONARIES_DIR", tmp_path / "dictionaries")
    monkeypatch.setattr(mynaread, "TRANSCRIPTS_DIR", tmp_path / "transcripts")

    app = mynaread.MynaRead(backend="extension")
    assert app.show_cuda_models is False
    assert app.current_model_key == mynaread.DEFAULT_MODEL
    keys = [m["key"] for m in app.model_list_payload()]
    assert keys == [
        "nemotron_35_int8",
        "nemotron_en_int8",
        "nemotron_en_int4_cpu",
    ]


def test_toggle_show_cuda_models_and_vram_limit(isolated_app: mynaread.MynaRead, monkeypatch: pytest.MonkeyPatch):
    app = isolated_app
    assert app.max_vram_gb == 4.0

    # All built-in CUDA models declare a positive min_vram_gb (2 GB or 4 GB)
    from core.model_manifest import is_cuda_model

    for k, cfg in mynaread.USER_MODELS.items():
        if is_cuda_model(k):
            assert cfg.get("min_vram_gb") in (2.0, 4.0)

    # Add a synthetic 8 GB CUDA model to verify max_vram_gb filtering
    patched_models = dict(mynaread.USER_MODELS)
    patched_models["whisper_large_8gb"] = {
        "label": "Whisper Huge (8GB, CUDA)",
        "engine": "faster_whisper",
        "provider": "cuda",
        "min_vram_gb": 8.0,
    }
    monkeypatch.setattr(mynaread, "USER_MODELS", patched_models)

    # Cannot switch to hidden CUDA model while override is OFF
    asyncio.run(app.handle_command({"type": "set_model", "model": "whisper_turbo_fp16"}))
    assert app.current_model_key == mynaread.DEFAULT_MODEL

    # Enable CUDA models with default 4 GB limit: 2 GB and 4 GB models shown, 8 GB model hidden
    asyncio.run(app.handle_command({"type": "set_show_cuda_models", "enabled": True}))
    assert app.show_cuda_models is True
    keys = [m["key"] for m in app.model_list_payload()]
    assert "whisper_turbo_fp16" in keys
    assert "kotoba_whisper_bilingual_fp16" in keys
    assert "kotoba_whisper_bilingual_int8" in keys
    assert "nemotron_35_fp16" in keys
    assert "nemotron_en_fp16" in keys
    assert "nemotron_en_int4_cuda" in keys
    assert "whisper_large_8gb" not in keys

    # Raise VRAM limit to 8 GB: 8 GB model becomes visible and selectable
    asyncio.run(app.handle_command({"type": "set_max_vram_gb", "value": 8}))
    assert app.max_vram_gb == 8.0
    keys = [m["key"] for m in app.model_list_payload()]
    assert "whisper_large_8gb" in keys
    asyncio.run(app.handle_command({"type": "set_model", "model": "whisper_large_8gb"}))
    assert app.current_model_key == "whisper_large_8gb"

    # Lower VRAM limit to 4 GB: 8 GB active model falls back to non-CUDA default
    asyncio.run(app.handle_command({"type": "set_max_vram_gb", "value": 4}))
    assert app.current_model_key == mynaread.DEFAULT_MODEL
    assert "whisper_large_8gb" not in [m["key"] for m in app.model_list_payload()]

    # Lower VRAM limit to 2 GB: 4 GB CUDA models hidden, 2 GB CUDA model still shown
    asyncio.run(app.handle_command({"type": "set_max_vram_gb", "value": 2}))
    keys_2g = [m["key"] for m in app.model_list_payload()]
    assert keys_2g == [
        "nemotron_35_int8",
        "nemotron_en_int8",
        "nemotron_en_int4_cuda",
        "nemotron_en_int4_cpu",
        "kotoba_whisper_bilingual_int8",
    ]

    # Lower VRAM limit below 2 GB: all CUDA models hidden
    asyncio.run(app.handle_command({"type": "set_max_vram_gb", "value": 1}))
    assert [m["key"] for m in app.model_list_payload()] == [
        "nemotron_35_int8",
        "nemotron_en_int8",
        "nemotron_en_int4_cpu",
    ]

    # Raise back to 4 GB, select 4 GB CUDA model, then disable CUDA toggle
    asyncio.run(app.handle_command({"type": "set_max_vram_gb", "value": 4}))
    asyncio.run(app.handle_command({"type": "set_model", "model": "whisper_turbo_fp16"}))
    assert app.current_model_key == "whisper_turbo_fp16"

    asyncio.run(app.handle_command({"type": "set_show_cuda_models", "enabled": False}))
    assert app.show_cuda_models is False
    assert app.current_model_key == mynaread.DEFAULT_MODEL
    assert [m["key"] for m in app.model_list_payload()] == [
        "nemotron_35_int8",
        "nemotron_en_int8",
        "nemotron_en_int4_cpu",
    ]


def test_keep_server_running_setting_and_reset(isolated_app: mynaread.MynaRead):
    app = isolated_app
    assert app.keep_server_running is False
    assert app.state_payload()["keep_server_running"] is False

    asyncio.run(app.handle_command({"type": "set_keep_server_running", "enabled": True}))
    assert app.keep_server_running is True
    assert app.state_payload()["keep_server_running"] is True

    # Verify /health reflects keep_server_running
    req = SimpleNamespace(remote="127.0.0.1", query={}, cookies={})
    resp = asyncio.run(app.http_health(req))  # type: ignore[arg-type]
    health_data = json.loads(resp.text)
    assert health_data["keep_server_running"] is True

    # Persisted across reload
    reloaded = mynaread.MynaRead(backend="extension")
    assert reloaded.keep_server_running is True

    # Reset reverts both overrides and VRAM limit
    asyncio.run(app.handle_command({"type": "set_show_cuda_models", "enabled": True}))
    asyncio.run(app.handle_command({"type": "set_max_vram_gb", "value": 12}))
    asyncio.run(app.reset_all_settings())
    assert app.keep_server_running is False
    assert app.show_cuda_models is False
    assert app.max_vram_gb == 4.0
    assert app.current_model_key == mynaread.DEFAULT_MODEL


def test_remote_shutdown_authorization(isolated_app: mynaread.MynaRead):
    app = isolated_app
    app.access_token = "654321"

    # Unauthorized remote client is rejected
    unauth_req = SimpleNamespace(remote="100.64.0.5", query={}, cookies={})
    with pytest.raises(web.HTTPForbidden):
        asyncio.run(app.http_shutdown(unauth_req))  # type: ignore[arg-type]
    assert not app._stop_event.is_set()

    # Authorized remote client via auth cookie succeeds
    cookie_req = SimpleNamespace(
        remote="100.64.0.5",
        query={},
        cookies={"mynaread_auth": app._auth_cookie_value()},
    )
    resp = asyncio.run(app.http_shutdown(cookie_req))  # type: ignore[arg-type]
    assert resp.status == 200
    assert json.loads(resp.text) == {"ok": True}
    assert app._stop_event.is_set()

    # Localhost shutdown succeeds even when access_token is configured
    app._stop_event.clear()
    local_req = SimpleNamespace(remote="127.0.0.1", query={}, cookies={})
    resp_local = asyncio.run(app.http_shutdown(local_req))  # type: ignore[arg-type]
    assert resp_local.status == 200
    assert app._stop_event.is_set()


def test_vocal_separator_auto_provider_and_cpu_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from core import vocal_separator

    # macOS never attempts CUDA
    monkeypatch.setattr(vocal_separator.sys, "platform", "darwin")
    assert vocal_separator.detect_cuda_available() is False

    # Auto mode selects CPU when CUDA is unavailable
    monkeypatch.setattr(vocal_separator, "detect_cuda_available", lambda: False)
    sep_cpu = vocal_separator.VocalSeparator(models_dir=tmp_path, provider="auto", cpu_threads=4)
    assert sep_cpu.provider == "cpu"
    assert sep_cpu.num_threads == 4

    # Auto mode selects CUDA when available, and falls back to CPU if CUDA init fails
    monkeypatch.setattr(vocal_separator, "detect_cuda_available", lambda: True)
    sep_gpu = vocal_separator.VocalSeparator(models_dir=tmp_path, provider="auto", cpu_threads=4)
    assert sep_gpu.provider == "cuda"
    assert sep_gpu.num_threads == 1

    fake_model = tmp_path / "UVR-MDX-NET-Voc_FT.onnx"
    fake_model.write_bytes(b"0" * 2_000_000)

    seen_calls: list[tuple[str, int]] = []

    def fake_build(model_path: Path, provider: str, num_threads: int):
        seen_calls.append((provider, num_threads))
        if provider == "cuda":
            raise RuntimeError("CUDAExecutionProvider unavailable")
        return SimpleNamespace(ok=True)

    monkeypatch.setattr(sep_gpu, "_build_separator", fake_build)
    sep_gpu.load()
    assert seen_calls == [("cuda", 1), ("cpu", 4)]
    assert sep_gpu.provider == "cpu"
    assert sep_gpu.num_threads == 4
    assert sep_gpu.is_loaded is True


def test_vocal_separator_cuda_subprocess_isolation_and_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import numpy as np
    from core import vocal_separator

    fake_model = tmp_path / "UVR-MDX-NET-Voc_FT.onnx"
    fake_model.write_bytes(b"0" * 2_000_000)

    # 1. CUDA routes through _SubprocessSeparator; CPU routes in-process
    sub_calls: list[tuple[Path, str, int]] = []
    inproc_calls: list[tuple[Path, str, int]] = []

    class _FakeSubSep:
        def __init__(self, model_path: Path, provider: str, num_threads: int) -> None:
            sub_calls.append((model_path, provider, num_threads))
            self.is_alive = True
            self.closed = False

        def process(self, *, sample_rate: int, samples: np.ndarray):
            return SimpleNamespace(
                stems=[SimpleNamespace(data=samples)],
                sample_rate=sample_rate,
            )

        def close(self) -> None:
            self.closed = True
            self.is_alive = False

    monkeypatch.setattr(vocal_separator, "_SubprocessSeparator", _FakeSubSep)
    monkeypatch.setattr(
        vocal_separator,
        "_build_inprocess_uvr_separator",
        lambda mp, prov, nt: (inproc_calls.append((mp, prov, nt)), SimpleNamespace(ok=True))[1],
    )

    sep_cuda = vocal_separator.VocalSeparator(models_dir=tmp_path, provider="cuda")
    sep_cuda.load()
    assert len(sub_calls) == 1 and sub_calls[0][1] == "cuda"
    assert inproc_calls == []
    assert sep_cuda.is_loaded is True

    # Extraction works through the proxy and unload() closes the worker cleanly
    dummy = np.zeros((1600, 2), dtype=np.float32)
    out_stereo, out_sr = sep_cuda.extract_vocals_raw(dummy, 44100)
    assert out_sr == 44100
    assert out_stereo.shape == (1600, 2)

    proxy = sep_cuda._sep
    sep_cuda.unload()
    assert proxy.closed is True
    assert sep_cuda.is_loaded is False

    # CPU stays in-process
    sep_cpu = vocal_separator.VocalSeparator(models_dir=tmp_path, provider="cpu", cpu_threads=2)
    sep_cpu.load()
    assert len(inproc_calls) == 1 and inproc_calls[0][1:] == ("cpu", 2)
    sep_cpu.unload()

    # 2. If worker dies during process(), VocalSeparator clears _sep cleanly
    class _DyingSubSep(_FakeSubSep):
        def process(self, *, sample_rate: int, samples: np.ndarray):
            self.is_alive = False
            raise RuntimeError("worker crashed")

    monkeypatch.setattr(vocal_separator, "_SubprocessSeparator", _DyingSubSep)
    sep_die = vocal_separator.VocalSeparator(models_dir=tmp_path, provider="cuda")
    sep_die.load()
    with pytest.raises(RuntimeError, match="worker crashed"):
        sep_die.extract_vocals_raw(dummy, 44100)
    assert sep_die.is_loaded is False
    assert sep_die._sep is None

    # 3. Real _SubprocessSeparator cleanly raises RuntimeError on invalid model path
    monkeypatch.undo()
    with pytest.raises(RuntimeError):
        vocal_separator._SubprocessSeparator(tmp_path / "missing.onnx", "cpu", 1)


def test_cross_platform_native_host_and_shell_eol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from native_host import mynaread_launcher

    repo_root = Path(mynaread_launcher.__file__).resolve().parent.parent
    for sh_rel in ("setup.sh", "native_host/mynaread_launcher.sh", "native_host/install_native_host.sh"):
        raw = (repo_root / sh_rel).read_bytes()
        assert b"\r\n" not in raw, f"{sh_rel} must use LF line endings"
        assert raw.startswith(b"#!/usr/bin/env bash\n")

    monkeypatch.setattr(mynaread_launcher.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(mynaread_launcher.sys, "platform", "darwin")
    mac_targets = mynaread_launcher._posix_manifest_targets()
    assert mac_targets == [
        tmp_path / "Library" / "Application Support" / "Google" / "Chrome" / "NativeMessagingHosts" / "com.mynaread.launcher.json"
    ]

    # When Chromium dir exists on Linux, it is included alongside google-chrome
    (tmp_path / ".config" / "chromium").mkdir(parents=True)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(mynaread_launcher.sys, "platform", "linux")
    linux_targets = mynaread_launcher._posix_manifest_targets()
    assert linux_targets == [
        tmp_path / ".config" / "google-chrome" / "NativeMessagingHosts" / "com.mynaread.launcher.json",
        tmp_path / ".config" / "chromium" / "NativeMessagingHosts" / "com.mynaread.launcher.json",
    ]


def test_setup_script_and_audit_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import numpy as np
    import soundfile as sf
    from core import file_player
    import setup_mynaread
    from core import vocal_separator

    # Requirements files exist and include core packages
    req_core = (setup_mynaread.REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "sherpa-onnx" in req_core
    assert "aiohttp" in req_core
    assert (setup_mynaread.REPO_ROOT / "requirements-cuda.txt").is_file()

    # setup_mynaread never reports NVIDIA GPU on macOS
    monkeypatch.setattr(setup_mynaread.sys, "platform", "darwin")
    assert setup_mynaread.detect_nvidia_gpu() is False

    # vocal_separator skips CUDA if sherpa_onnx is CPU-only even when GPU exists
    monkeypatch.setattr(vocal_separator.sys, "platform", "linux")
    monkeypatch.setattr(vocal_separator, "_sherpa_has_cuda_support", lambda: False)
    assert vocal_separator.detect_cuda_available() is False

    # LocalFilePlayer initializes last_chunk_start_sec cleanly (regression for typo bug)
    wav_path = tmp_path / "tone.wav"
    sf.write(str(wav_path), np.zeros((1600, 1), dtype=np.float32), 16000)
    player = file_player.LocalFilePlayer(wav_path, on_data=lambda _b: None)
    try:
        assert player.last_chunk_start_sec == 0.0
    finally:
        player.close()


def test_cross_platform_guards_in_mynaread_and_file_player(isolated_app: mynaread.MynaRead, monkeypatch: pytest.MonkeyPatch):
    import os
    from core import file_player

    app = isolated_app

    # CUDA models stay hidden on macOS even if show_cuda_models is True
    app.show_cuda_models = True
    monkeypatch.setattr(mynaread.sys, "platform", "darwin")
    assert app._is_model_visible("whisper_turbo_fp16") is False
    assert app._is_model_visible("nemotron_35_int8") is True

    # proctap fails gracefully on non-Windows without trying to import proctap
    posix_os = SimpleNamespace(**{k: getattr(os, k) for k in dir(os) if not k.startswith("__")})
    posix_os.name = "posix"
    monkeypatch.setattr(mynaread, "os", posix_os)
    app.capture_backend = "proctap"
    app.start_audio_capture()
    assert app.status_kind == "err"
    assert "Windows-only" in app.status

    # file_player uses subprocess/osascript on macOS instead of in-process tkinter
    monkeypatch.setattr(file_player, "os", posix_os)
    monkeypatch.setattr(file_player.sys, "platform", "darwin")
    monkeypatch.setattr(file_player, "_browse_tkinter_subprocess", lambda d: (False, None))
    monkeypatch.setattr(file_player, "_browse_macos_osascript", lambda d: "/tmp/book.m4b")
    assert file_player.browse_local_audio_file() == "/tmp/book.m4b"


def test_autosave_stays_on_when_playback_pauses(isolated_app: mynaread.MynaRead, tmp_path: Path):
    import numpy as np
    import soundfile as sf
    from core import file_player

    app = isolated_app
    app.caption_history.append({
        "type": "caption",
        "id": 1,
        "epoch": 1,
        "start_time": 0.5,
        "end_time": 1.5,
        "text": "First line",
        "model": app.current_model_key,
    })

    # Enable autosave
    asyncio.run(app.handle_command({"type": "set_autosave", "enabled": True, "file_name": "session.json"}))
    assert app.autosave_enabled is True
    saved_file = tmp_path / "transcripts" / "session.json"
    assert saved_file.is_file()

    # Add a new unsaved caption, then pause via browser telemetry -> flushes & stays ON
    app.caption_history.append({
        "type": "caption",
        "id": 2,
        "epoch": 1,
        "start_time": 2.0,
        "end_time": 3.0,
        "text": "Second line",
        "model": app.current_model_key,
    })
    app._autosave_dirty = True
    asyncio.run(app._handle_player_telemetry({"event": "pause", "paused": True, "time": 3.0, "duration": 60.0, "rate": 1.0}))
    assert app.autosave_enabled is True
    assert app._autosave_dirty is False
    data = json.loads(saved_file.read_text(encoding="utf-8"))
    assert len(data["captions"]) == 2

    # Pause via local file_player toggle -> flushes & stays ON
    wav_path = tmp_path / "sample.wav"
    sf.write(str(wav_path), np.zeros((16000, 1), dtype=np.float32), 16000)
    fp = file_player.LocalFilePlayer(wav_path, on_data=lambda _b: None)
    if not fp.is_playing:
        fp.toggle()
    app.file_player = fp
    try:
        app.caption_history.append({
            "type": "caption",
            "id": 3,
            "epoch": 1,
            "start_time": 4.0,
            "end_time": 5.0,
            "text": "Third line",
            "model": app.current_model_key,
        })
        app._autosave_dirty = True
        asyncio.run(app.handle_command({"type": "toggle"}))
        assert fp.is_playing is False
        assert app.autosave_enabled is True
        assert app._autosave_dirty is False
        data = json.loads(saved_file.read_text(encoding="utf-8"))
        assert len(data["captions"]) == 3
    finally:
        fp.close()

    # Manual disable turns autosave OFF
    asyncio.run(app.handle_command({"type": "set_autosave", "enabled": False}))
    assert app.autosave_enabled is False


def test_localhost_proxy_headers_host_allowlist_and_browse_auth(
    isolated_app: mynaread.MynaRead, monkeypatch: pytest.MonkeyPatch
):
    app = isolated_app
    app.access_token = "654321"
    app.phone_access_ip = "100.64.1.20"

    # 1. Host header allowlist blocks DNS rebinding while permitting loopback and active server IPs
    assert app._host_allowed(SimpleNamespace(host="127.0.0.1:8765")) is True
    assert app._host_allowed(SimpleNamespace(host="localhost:8765")) is True
    assert app._host_allowed(SimpleNamespace(host="[::1]:8765")) is True
    assert app._host_allowed(SimpleNamespace(host="100.64.1.20:8765")) is True
    assert app._host_allowed(SimpleNamespace(host="evil.example:8765")) is False
    assert app._host_allowed(SimpleNamespace(host="")) is False

    async def _ok_handler(_req):
        return web.json_response({"ok": True})

    rebind_req = SimpleNamespace(
        remote="127.0.0.1",
        host="evil.example:8765",
        path="/api/file/browse",
        method="POST",
        headers={"Origin": "http://evil.example:8765"},
        content_length=0,
        content_type="",
    )
    rebind_resp = asyncio.run(app.security_middleware(rebind_req, _ok_handler))  # type: ignore[arg-type]
    assert rebind_resp.status == 403

    # 2. Proxy forwarding headers disqualify loopback requests from direct-localhost privileges
    proxied_req = SimpleNamespace(
        remote="127.0.0.1",
        host="127.0.0.1:8765",
        headers={"X-Forwarded-For": "203.0.113.5"},
        query={},
        cookies={},
    )
    assert app._is_direct_localhost(proxied_req) is False  # type: ignore[arg-type]
    assert app._authorized(proxied_req) is False  # type: ignore[arg-type]

    browse_resp = asyncio.run(app.http_file_browse(proxied_req))  # type: ignore[arg-type]
    assert browse_resp.status == 403

    remote_req = SimpleNamespace(
        remote="192.168.1.99",
        host="192.168.1.10:8765",
        headers={},
        query={},
        cookies={},
    )
    remote_browse = asyncio.run(app.http_file_browse(remote_req))  # type: ignore[arg-type]
    assert remote_browse.status == 403

    # 3. Localhost-only endpoints also enforce PIN when REQUIRE_PIN_ON_LOCALHOST is enabled
    monkeypatch.setattr(mynaread, "REQUIRE_PIN_ON_LOCALHOST", True)
    unauth_local = SimpleNamespace(
        remote="127.0.0.1",
        host="127.0.0.1:8765",
        headers={},
        query={},
        cookies={},
    )
    assert asyncio.run(app.http_file_browse(unauth_local)).status == 403  # type: ignore[arg-type]
    assert asyncio.run(app.http_phone_access(unauth_local)).status == 403  # type: ignore[arg-type]
    assert asyncio.run(app.http_qr(unauth_local)).status == 403  # type: ignore[arg-type]
    with pytest.raises(web.HTTPForbidden):
        asyncio.run(app.http_qr_png(unauth_local))  # type: ignore[arg-type]


def test_save_transcript_defaults_to_current_track_with_advanced_override(
    isolated_app: mynaread.MynaRead,
):
    app = isolated_app
    assert app.save_all_tracks is False
    assert app.state_payload()["save_all_tracks"] is False

    app.chapter_titles = {1: "Track 1", 2: "Track 2"}
    app.track_epoch = 2
    app.caption_history.append({
        "id": 1,
        "epoch": 1,
        "start_time": 0.0,
        "end_time": 1.0,
        "text": "Earlier track line",
        "model": "nemotron_35_int8",
    })

    # When current track has no captions yet, default save rejects and autosave skips
    assert app._has_saveable_captions() is False
    req = SimpleNamespace(
        remote="127.0.0.1",
        host="127.0.0.1:8765",
        headers={},
        query={},
        cookies={},
        content_length=0,
    )
    resp = asyncio.run(app.http_transcript_save(req))  # type: ignore[arg-type]
    assert resp.status == 400
    assert "current track" in json.loads(resp.text)["error"]

    # Add a caption for the current track (epoch 2)
    app.caption_history.append({
        "id": 2,
        "epoch": 2,
        "start_time": 0.5,
        "end_time": 2.0,
        "text": "Current track line",
        "model": "nemotron_35_int8",
    })
    assert app._has_saveable_captions() is True

    # Default save writes only epoch 2
    saved_cur = app.save_transcript_to_path("cur_only.json")
    data_cur = json.loads(saved_cur.read_text(encoding="utf-8"))
    assert data_cur["chapters"] == {"2": "Track 2"}
    assert [c["text"] for c in data_cur["captions"]] == ["Current track line"]

    # Enable Advanced override: save_all_tracks -> saves both tracks and persists across reload
    asyncio.run(app.handle_command({"type": "set_save_all_tracks", "enabled": True}))
    assert app.save_all_tracks is True
    assert app.state_payload()["save_all_tracks"] is True

    saved_all = app.save_transcript_to_path("all_tracks.json")
    data_all = json.loads(saved_all.read_text(encoding="utf-8"))
    assert data_all["chapters"] == {"1": "Track 1", "2": "Track 2"}
    assert [c["text"] for c in data_all["captions"]] == [
        "Earlier track line",
        "Current track line",
    ]

    reloaded = mynaread.MynaRead(backend="extension")
    assert reloaded.save_all_tracks is True

    # Reset reverts save_all_tracks back to False
    asyncio.run(app.reset_all_settings())
    assert app.save_all_tracks is False


def test_dictionary_language_warning_self_audit(isolated_app: mynaread.MynaRead):
    from core.model_languages import check_dictionary_language_compatibility

    app = isolated_app
    # Default model is nemotron_en_int4_cpu (English-only)
    assert app.current_model_key == "nemotron_en_int4_cpu"

    # Dictionary without language metadata produces no warning and does not crash
    app.dicts.create("no_lang")
    assert app.dictionary_language_warning() == ""
    assert app.state_payload()["dict_warning"] == ""

    # English dictionary on English-only model -> no warning
    asyncio.run(app.handle_command({
        "type": "set_dict_meta",
        "meta": {"title": "Sample", "author": "Author", "publication_year": "2020", "language": "en"},
    }))
    assert app.dictionary_language_warning() == ""
    assert app.state_payload()["dict_meta"]["publication_year"] == "2020"

    # Non-English dictionary on English-only model -> warning shown!
    asyncio.run(app.handle_command({
        "type": "set_dict_meta",
        "meta": {"language": "ja"},
    }))
    warn_en_only = app.state_payload()["dict_warning"]
    assert "English-only" in warn_en_only
    assert "Japanese" in warn_en_only
    assert "won't work as intended" in warn_en_only

    # Switching to multilingual Nemotron 3.5 (default language 'auto') clears warning for Japanese
    asyncio.run(app.handle_command({"type": "set_model", "model": "nemotron_35_int8"}))
    assert app.current_language == "auto"
    assert app.state_payload()["dict_warning"] == ""

    # Pinning Nemotron 3.5 to en-US while a Japanese dictionary is active triggers a language mismatch warning
    asyncio.run(app.handle_command({"type": "set_language", "language": "en-US"}))
    warn_pinned = app.state_payload()["dict_warning"]
    assert "Japanese" in warn_pinned
    assert "en-US" in warn_pinned

    # Switching Nemotron 3.5 to ja-JP clears the mismatch warning
    asyncio.run(app.handle_command({"type": "set_language", "language": "ja-JP"}))
    assert app.state_payload()["dict_warning"] == ""

    # Language unsupported by Nemotron 3.5 (e.g. Chinese 'zh') warns even on 'auto'
    asyncio.run(app.handle_command({"type": "set_language", "language": "auto"}))
    asyncio.run(app.handle_command({"type": "set_dict_meta", "meta": {"language": "zh"}}))
    warn_unsup = app.state_payload()["dict_warning"]
    assert "Chinese" in warn_unsup
    assert "not supported" in warn_unsup

    # Whisper supports Chinese on 'auto'
    assert (
        check_dictionary_language_compatibility("zh", mynaread.USER_MODELS["whisper_turbo_fp16"], "auto")
        is None
    )

    # Turning dictionary Off clears warning
    asyncio.run(app.handle_command({"type": "set_dict", "name": ""}))
    assert app.state_payload()["dict_warning"] == ""
    assert app.state_payload()["dict_meta"] == {}


def test_refresh_dicts_command_reloads_external_changes_and_audits(
    isolated_app: mynaread.MynaRead, tmp_path: Path
):
    app = isolated_app
    # Default model is English-only (nemotron_en_int4_cpu)
    app.dicts.create("custom")
    assert app.state_payload()["dict_warning"] == ""

    # User edits custom.json externally to Japanese and adds a new file on disk
    dicts_dir = tmp_path / "dictionaries"
    (dicts_dir / "custom.json").write_text(
        json.dumps({
            "_meta": {"title": "Edited On Disk", "language": "ja"},
            "hotwords": {"Sakura": 3.0},
            "replacements": {},
        }),
        encoding="utf-8",
    )
    (dicts_dir / "extra.json").write_text(
        json.dumps({"hotwords": {}, "replacements": {}}),
        encoding="utf-8",
    )

    asyncio.run(app.handle_command({"type": "refresh_dicts"}))
    payload = app.state_payload()
    assert "extra" in payload["dicts"]
    assert payload["dict_meta"]["title"] == "Edited On Disk"
    assert payload["dict_meta"]["language"] == "ja"
    assert payload["dict_hotwords"] == {"Sakura": 3.0}
    assert "English-only" in payload["dict_warning"]


def test_manage_models_hide_show_delete_and_already_hidden_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(mynaread, "SETTINGS_FILE", settings_path)
    monkeypatch.setattr(mynaread, "DICTIONARIES_DIR", tmp_path / "dictionaries")
    monkeypatch.setattr(mynaread, "TRANSCRIPTS_DIR", tmp_path / "transcripts")

    dir_a = tmp_path / "models" / "cpu_a"
    dir_b = tmp_path / "models" / "cpu_b"
    dir_shared = tmp_path / "models" / "shared_int4"
    for d, sz in ((dir_a, 128), (dir_b, 256), (dir_shared, 512)):
        d.mkdir(parents=True)
        (d / "encoder.onnx").write_bytes(b"z" * sz)

    patched_models = {
        "cpu_a": {
            "label": "CPU A",
            "engine": "nemotron_onnx_streaming",
            "local_dir": dir_a,
            "encoder": "encoder.onnx",
            "provider": "cpu",
            "language": None,
        },
        "cpu_b": {
            "label": "CPU B",
            "engine": "nemotron_onnx_streaming",
            "local_dir": dir_b,
            "encoder": "encoder.onnx",
            "provider": "cpu",
            "language": None,
        },
        "int4_cpu": {
            "label": "INT4 CPU",
            "engine": "nemotron_onnx_streaming",
            "local_dir": dir_shared,
            "encoder": "encoder.onnx",
            "provider": "cpu",
            "language": None,
        },
        "int4_cuda": {
            "label": "INT4 CUDA",
            "engine": "nemotron_onnx_streaming",
            "local_dir": dir_shared,
            "encoder": "encoder.onnx",
            "provider": "cuda",
            "min_vram_gb": 2.0,
            "language": None,
        },
    }
    monkeypatch.setattr(mynaread, "USER_MODELS", patched_models)
    monkeypatch.setattr(mynaread, "DEFAULT_MODEL", "cpu_a")

    app = mynaread.MynaRead(backend="extension")
    assert app.current_model_key == "cpu_a"
    # Manage models lists only hardware-visible models (CUDA OFF -> excludes int4_cuda)
    mgr_keys = [m["key"] for m in app.state_payload()["manage_models"]]
    assert mgr_keys == ["cpu_a", "cpu_b", "int4_cpu"]
    assert all(m["hidden"] is False for m in app.state_payload()["manage_models"])

    # Hide cpu_b (does NOT delete from disk)
    asyncio.run(app.handle_command({"type": "set_model_hidden", "model": "cpu_b", "hidden": True}))
    assert "cpu_b" in app.hidden_models
    assert [m["key"] for m in app.model_list_payload()] == ["cpu_a", "int4_cpu"]
    assert (dir_b / "encoder.onnx").exists()

    # Persists across reload
    reloaded = mynaread.MynaRead(backend="extension")
    assert "cpu_b" in reloaded.hidden_models
    assert [m["key"] for m in reloaded.model_list_payload()] == ["cpu_a", "int4_cpu"]

    # Deleting an ALREADY-hidden model a second time MUST still delete its files from disk!
    asyncio.run(app.handle_command({"type": "delete_model", "model": "cpu_b"}))
    assert "cpu_b" in app.hidden_models
    assert not dir_b.exists()
    mgr_by_key = {m["key"]: m for m in app.state_payload()["manage_models"]}
    assert mgr_by_key["cpu_b"]["hidden"] is True
    assert mgr_by_key["cpu_b"]["downloaded"] is False
    assert mgr_by_key["cpu_b"]["disk_bytes"] == 0

    # Deleting a currently shown & active model hides it, deletes files, and switches to fallback
    asyncio.run(app.handle_command({"type": "delete_model", "model": "cpu_a"}))
    assert "cpu_a" in app.hidden_models
    assert not dir_a.exists()
    assert app.current_model_key == "int4_cpu"
    assert [m["key"] for m in app.model_list_payload()] == ["int4_cpu"]

    # Cannot hide or delete the last remaining visible model
    asyncio.run(app.handle_command({"type": "set_model_hidden", "model": "int4_cpu", "hidden": True}))
    assert "int4_cpu" not in app.hidden_models
    asyncio.run(app.handle_command({"type": "delete_model", "model": "int4_cpu"}))
    assert "int4_cpu" not in app.hidden_models
    assert (dir_shared / "encoder.onnx").exists()

    # Show cpu_a again, enable CUDA, verify shared files protected while int4_cuda is visible,
    # then deleted once int4_cuda is hidden and delete_model is invoked on already-hidden int4_cpu
    asyncio.run(app.handle_command({"type": "set_model_hidden", "model": "cpu_a", "hidden": False}))
    asyncio.run(app.handle_command({"type": "set_show_cuda_models", "enabled": True}))
    assert "int4_cuda" in [m["key"] for m in app.state_payload()["manage_models"]]

    asyncio.run(app.handle_command({"type": "delete_model", "model": "int4_cpu"}))
    assert "int4_cpu" in app.hidden_models
    assert (dir_shared / "encoder.onnx").exists()  # kept because int4_cuda is still visible

    asyncio.run(app.handle_command({"type": "set_model_hidden", "model": "int4_cuda", "hidden": True}))
    # Now delete already-hidden int4_cpu a second time -> files are removed!
    asyncio.run(app.handle_command({"type": "delete_model", "model": "int4_cpu"}))
    assert not dir_shared.exists()

    # Disabling CUDA when all CPU models were hidden automatically unhides fallback
    asyncio.run(app.handle_command({"type": "set_model_hidden", "model": "int4_cuda", "hidden": False}))
    asyncio.run(app.handle_command({"type": "set_model_hidden", "model": "cpu_a", "hidden": True}))
    assert [m["key"] for m in app.model_list_payload()] == ["int4_cuda"]
    asyncio.run(app.handle_command({"type": "set_show_cuda_models", "enabled": False}))
    assert app.current_model_key == "cpu_a"
    assert [m["key"] for m in app.model_list_payload()] == ["cpu_a"]

    # Reset clears hidden_models
    asyncio.run(app.reset_all_settings())
    assert app.hidden_models == set()

    # /static/models_panel.js serves JS and enforces remote auth
    local_req = SimpleNamespace(remote="127.0.0.1", query={}, cookies={}, headers={})
    resp = asyncio.run(app.http_models_panel_js(local_req))  # type: ignore[arg-type]
    assert resp.status == 200
    assert resp.content_type == "application/javascript"
    assert "window.MynaReadModelsPanel" in resp.text

    app.access_token = "123456"
    remote_req = SimpleNamespace(remote="192.168.1.50", query={}, cookies={}, headers={})
    with pytest.raises(web.HTTPForbidden):
        asyncio.run(app.http_models_panel_js(remote_req))  # type: ignore[arg-type]


def test_state_payload_exposes_model_translation_metadata(isolated_app: mynaread.MynaRead):
    app = isolated_app

    # Default Nemotron model cannot translate; enabling translation is ignored
    tx_default = app.state_payload()["model_translation"]
    assert tx_default["capable"] is False
    assert tx_default["mode"] == "none"
    assert app.state_payload()["translation_enabled"] is False
    assert app.state_payload()["translation_active"] is False

    asyncio.run(app.handle_command({"type": "set_translation_enabled", "enabled": True}))
    assert app.translation_enabled is False
    assert app.state_payload()["translation_active"] is False

    # Enable CUDA & switch to Kotoba Whisper Bilingual (int8, 2 GB CUDA) -> bidirectional EN <-> JA
    asyncio.run(app.handle_command({"type": "set_show_cuda_models", "enabled": True}))
    asyncio.run(app.handle_command({"type": "set_model", "model": "kotoba_whisper_bilingual_int8"}))
    payload_kotoba = app.state_payload()
    assert payload_kotoba["supported_languages"] == ["auto", "ja", "en"]
    tx_kotoba = payload_kotoba["model_translation"]
    assert tx_kotoba["capable"] is True
    assert tx_kotoba["mode"] == "bidirectional"
    assert tx_kotoba["one_way"] is False
    assert tx_kotoba["bidirectional"] is True
    assert tx_kotoba["target_languages"] == ["en", "ja"]
    assert tx_kotoba["language_token_role"] == "target"

    # Turn translation ON and switch output language EN <-> JA (persisted across reload)
    asyncio.run(app.handle_command({"type": "set_translation_enabled", "enabled": True}))
    st = app.state_payload()
    assert st["translation_enabled"] is True
    assert st["translation_active"] is True
    assert st["translation_target"] == "en"
    assert st["translation_same_language"] is False
    assert st["translation_warning"] == ""

    asyncio.run(app.handle_command({"type": "set_translation_target", "language": "ja"}))
    assert app.state_payload()["translation_target"] == "ja"

    # Same input & output language -> warning shown and translation_active becomes False
    asyncio.run(app.handle_command({"type": "set_language", "language": "ja"}))
    st_same = app.state_payload()
    assert st_same["translation_enabled"] is True
    assert st_same["translation_same_language"] is True
    assert st_same["translation_active"] is False
    assert "not translating" in st_same["translation_warning"].lower()

    # Switching input language to 'en' or 'auto' clears warning and re-activates translation
    asyncio.run(app.handle_command({"type": "set_language", "language": "en"}))
    st_diff = app.state_payload()
    assert st_diff["translation_same_language"] is False
    assert st_diff["translation_active"] is True
    assert st_diff["translation_warning"] == ""

    # Persists translation_enabled and per-model target across reload
    reloaded = mynaread.MynaRead(backend="extension")
    assert reloaded.translation_enabled is True
    assert reloaded.translation_target == "ja"

    # Switch to Whisper Large v3 Turbo -> one-way (* -> en), locked to 'en'
    asyncio.run(app.handle_command({"type": "set_model", "model": "whisper_turbo_fp16"}))
    st_whisper = app.state_payload()
    tx_whisper = st_whisper["model_translation"]
    assert tx_whisper["capable"] is True
    assert tx_whisper["mode"] == "one_way"
    assert tx_whisper["one_way"] is True
    assert tx_whisper["bidirectional"] is False
    assert tx_whisper["target_languages"] == ["en"]
    assert tx_whisper["language_token_role"] == "source"
    assert st_whisper["translation_target"] == "en"

    # Attempting to set target to 'ja' on one-way Whisper remains locked to 'en'
    asyncio.run(app.handle_command({"type": "set_translation_target", "language": "ja"}))
    assert app.state_payload()["translation_target"] == "en"

    # Same-language warning also fires on Whisper when input language is 'en'
    asyncio.run(app.handle_command({"type": "set_language", "language": "en"}))
    st_w_same = app.state_payload()
    assert st_w_same["translation_same_language"] is True
    assert st_w_same["translation_active"] is False
    assert st_w_same["translation_warning"] != ""

    # Switching back to non-translating model turns translation_enabled OFF
    asyncio.run(app.handle_command({"type": "set_model", "model": "nemotron_en_int4_cpu"}))
    st_nem = app.state_payload()
    assert st_nem["translation_enabled"] is False
    assert st_nem["translation_active"] is False
    assert st_nem["translation_warning"] == ""

    # Saving & loading transcripts preserves both translated text and original_text
    app.caption_history.append({
        "type": "caption",
        "id": 1,
        "epoch": 1,
        "start_time": 0.5,
        "end_time": 2.0,
        "text": "Hello world!",
        "original_text": "こんにちは！",
        "model": "kotoba_whisper_bilingual_int8",
    })
    saved = app.save_transcript_to_path("bilingual.json")
    raw = json.loads(saved.read_text(encoding="utf-8"))
    assert raw["captions"][0]["text"] == "Hello world!"
    assert raw["captions"][0]["original_text"] == "こんにちは！"

    loaded_count = app.load_transcript_data(raw, source_name="bilingual.json")
    assert loaded_count == 1
    assert len(app.caption_history) == 1
    assert app.caption_history[0]["text"] == "Hello world!"
    assert app.caption_history[0]["original_text"] == "こんにちは！"

    # manage_models items also carry translation capability info
    mgr_by_key = {m["key"]: m for m in app.state_payload()["manage_models"]}
    assert mgr_by_key["kotoba_whisper_bilingual_fp16"]["translation"]["bidirectional"] is True
    assert mgr_by_key["kotoba_whisper_bilingual_int8"]["translation"]["bidirectional"] is True
    assert mgr_by_key["whisper_turbo_fp16"]["translation"]["one_way"] is True
    assert mgr_by_key["nemotron_en_int4_cpu"]["translation"]["capable"] is False

    # Reset clears translation settings
    asyncio.run(app.reset_all_settings())
    assert app.translation_enabled is False
    assert app.translation_targets_by_model == {}


def test_autosave_turns_off_on_track_change_unless_save_all_tracks(
    isolated_app: mynaread.MynaRead, tmp_path: Path
):
    import numpy as np
    import soundfile as sf

    app = isolated_app
    assert app.save_all_tracks is False

    sent_states: list[dict] = []

    class _FakeWS:
        async def send_str(self, raw: str) -> None:
            sent_states.append(json.loads(raw))

    app.ws_clients.add(_FakeWS())  # type: ignore[arg-type]

    # Enable autosave before first track telemetry arrives
    asyncio.run(app.handle_command({"type": "set_autosave", "enabled": True, "file_name": "track1.json"}))
    assert app.autosave_enabled is True

    # First track telemetry establishes the initial chapter signature -> NOT a track change, stays ON
    asyncio.run(app._handle_player_telemetry({
        "event": "play",
        "paused": False,
        "time": 0.5,
        "duration": 120.0,
        "rate": 1.0,
        "src": "https://example.test/ch1.mp3",
        "page": "https://example.test/book",
        "title": "Chapter 1",
    }))
    assert app.track_epoch == 1
    assert app.autosave_enabled is True

    # Add an unsaved caption on Track 1
    app.caption_history.append({
        "type": "caption",
        "id": 1,
        "epoch": 1,
        "start_time": 1.0,
        "end_time": 2.5,
        "text": "Chapter one line",
        "model": app.current_model_key,
    })
    app._autosave_dirty = True
    sent_states.clear()

    # Track changes to Chapter 2 while save_all_tracks is OFF -> flushes Track 1 and turns autosave OFF
    asyncio.run(app._handle_player_telemetry({
        "event": "loadedmetadata",
        "paused": False,
        "time": 0.0,
        "duration": 180.0,
        "rate": 1.0,
        "src": "https://example.test/ch2.mp3",
        "page": "https://example.test/book",
        "title": "Chapter 2",
    }))
    assert app.track_epoch == 2
    assert app.autosave_enabled is False
    assert app._autosave_dirty is False
    assert app.state_payload()["autosave"] is False
    assert any(
        msg.get("type") == "state" and msg.get("autosave") is False and msg.get("track_epoch") == 2
        for msg in sent_states
    )

    saved_file = tmp_path / "transcripts" / "track1.json"
    assert saved_file.is_file()
    data = json.loads(saved_file.read_text(encoding="utf-8"))
    assert [c["text"] for c in data["captions"]] == ["Chapter one line"]
    assert data["chapters"] == {"1": "Chapter 1"}

    # Captions on Track 2 are not autosaved into track1.json
    app.caption_history.append({
        "type": "caption",
        "id": 2,
        "epoch": 2,
        "start_time": 0.5,
        "end_time": 2.0,
        "text": "Chapter two line",
        "model": app.current_model_key,
    })
    app._autosave_dirty = True
    asyncio.run(app._flush_autosave_if_dirty())
    data_after = json.loads(saved_file.read_text(encoding="utf-8"))
    assert [c["text"] for c in data_after["captions"]] == ["Chapter one line"]

    # Now enable Save All Tracks + autosave -> track change keeps autosave ON
    asyncio.run(app.handle_command({"type": "set_save_all_tracks", "enabled": True}))
    asyncio.run(app.handle_command({"type": "set_autosave", "enabled": True, "file_name": "all_session.json"}))
    assert app.save_all_tracks is True
    assert app.autosave_enabled is True

    asyncio.run(app._handle_player_telemetry({
        "event": "loadedmetadata",
        "paused": False,
        "time": 0.0,
        "duration": 210.0,
        "rate": 1.0,
        "src": "https://example.test/ch3.mp3",
        "page": "https://example.test/book",
        "title": "Chapter 3",
    }))
    assert app.track_epoch == 3
    assert app.autosave_enabled is True

    app.caption_history.append({
        "type": "caption",
        "id": 3,
        "epoch": 3,
        "start_time": 1.0,
        "end_time": 2.0,
        "text": "Chapter three line",
        "model": app.current_model_key,
    })
    app._autosave_dirty = True
    asyncio.run(app._flush_autosave_if_dirty())
    all_file = tmp_path / "transcripts" / "all_session.json"
    all_data = json.loads(all_file.read_text(encoding="utf-8"))
    assert [c["text"] for c in all_data["captions"]] == [
        "Chapter one line",
        "Chapter two line",
        "Chapter three line",
    ]

    # Local file player track change also respects save_all_tracks
    wav1 = tmp_path / "local1.wav"
    wav2 = tmp_path / "local2.wav"
    sf.write(str(wav1), np.zeros((16000, 1), dtype=np.float32), 16000)
    sf.write(str(wav2), np.zeros((16000, 1), dtype=np.float32), 16000)

    try:
        # With save_all_tracks ON, loading a new file keeps autosave ON
        app.load_audio_file(str(wav1))
        assert app.autosave_enabled is True
        ep_wav1 = app.track_epoch

        # Turn save_all_tracks OFF, set autosave for wav1, add dirty caption, then load wav2
        asyncio.run(app.handle_command({"type": "set_save_all_tracks", "enabled": False}))
        asyncio.run(app.handle_command({"type": "set_autosave", "enabled": True, "file_name": "local1.json"}))
        app.caption_history.append({
            "type": "caption",
            "id": 4,
            "epoch": ep_wav1,
            "start_time": 0.2,
            "end_time": 0.8,
            "text": "Local file one line",
            "model": app.current_model_key,
        })
        app._autosave_dirty = True

        app.load_audio_file(str(wav2))
        assert app.track_epoch == ep_wav1 + 1
        assert app.autosave_enabled is False
        assert app._autosave_dirty is False
        local1_data = json.loads((tmp_path / "transcripts" / "local1.json").read_text(encoding="utf-8"))
        assert [c["text"] for c in local1_data["captions"]] == ["Local file one line"]
    finally:
        if app.file_player is not None:
            app.file_player.stop()
            app.file_player.close()





