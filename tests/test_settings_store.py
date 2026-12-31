from pathlib import Path

from core import settings_store as ss


def test_load_and_save_settings_roundtrip(tmp_path: Path):
    cfg_path = tmp_path / "settings.json"
    assert ss.load_settings_file(cfg_path) == {}

    ss.save_settings_file(cfg_path, {"port": 9001, "music_mode": True})
    assert ss.load_settings_file(cfg_path) == {"port": 9001, "music_mode": True}

    # Invalid JSON falls back safely to {}
    cfg_path.write_text("{broken", encoding="utf-8")
    assert ss.load_settings_file(cfg_path) == {}


def test_port_vram_delay_and_music_mode_validation():
    assert ss.validate_port(9123) == 9123
    assert ss.validate_port(80) == ss.SERVER_PORT
    assert ss.validate_port("bad") == ss.SERVER_PORT

    assert ss.parse_max_vram_gb(8.126) == 8.13
    assert ss.parse_max_vram_gb(-1) == 4.0
    assert ss.parse_max_vram_gb("nan") == 4.0

    # Legacy lyrics_mode fallback when music_mode is absent
    assert ss.parse_music_mode({"lyrics_mode": True}) is True
    assert ss.parse_music_mode({"music_mode": False, "lyrics_mode": True}) is False

    # Model delay resolution: explicit map > model default > legacy delay_seconds > global default
    models = {"m1": {"default_delay": 4.5}, "m2": {}}
    assert ss.resolve_delay_for_model("m1", delay_by_model={"m1": 3.0}, settings={}, models=models) == 3.0
    assert ss.resolve_delay_for_model("m1", delay_by_model={}, settings={"delay_seconds": 6.0}, models=models) == 4.5
    assert ss.resolve_delay_for_model("m2", delay_by_model={}, settings={"delay_seconds": 6.0}, models=models) == 6.0
    assert ss.resolve_delay_for_model("m2", delay_by_model={}, settings={}, models=models) == ss.DEFAULT_DELAY_SECONDS


def test_clamp_vad_params_rounds_and_bounds():
    clamped = ss.clamp_vad_params({
        "threshold": 0.99,
        "pre_roll_ms": 263,
        "min_silence_ms": 50,
        "min_speech_ms": 1200,
        "hard_max_sec": 7.3,
    })
    assert clamped == {
        "threshold": 0.9,
        "pre_roll_ms": 275,
        "min_silence_ms": 100,
        "min_speech_ms": 1000,
        "hard_max_sec": 7.5,
    }


def test_parse_hidden_models_filters_unknown_and_non_strings():
    catalog = {"m1": {}, "m2": {}}
    assert ss.parse_hidden_models(["m1", "unknown", 123, "m1"], models=catalog) == {"m1"}
    assert ss.parse_hidden_models("not-a-list", models=catalog) == set()
    assert ss.parse_hidden_models(None, models=catalog) == set()
