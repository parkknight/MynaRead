"""
MynaRead — Settings Validation & Persistence

Centralizes settings.json loading/atomic saving, value clamping, legacy key
fallbacks, and per-model setting lookups (delay, language, chunk max duration,
and Silero VAD parameters).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional

from core.audio_pipeline import (
    CHUNK_MAX_SEC,
    VAD_HARD_MAX_SEC,
    VAD_MIN_SILENCE_MS,
    VAD_MIN_SPEECH_MS,
    VAD_PRE_ROLL_MS,
    VAD_THRESHOLD,
)
from core.dict_hub import sanitize_folder_path
from core.model_languages import get_model_languages, normalize_language
from core.model_manifest import DEFAULT_MAX_VRAM_GB, USER_MODELS, model_translation_info

# ------------------------------------------------------------------------------
# Default Network, Timing & Gate Settings
# ------------------------------------------------------------------------------

SERVER_PORT = 8765

MIN_DELAY_SECONDS = 0.5
MAX_DELAY_SECONDS = 12.0
DEFAULT_DELAY_SECONDS = 2.5      # Audio delay behind live playback (0.5 - 12.0 s)

DEFAULT_CAPTION_LEAD = -0.50     # Default caption sync lead (positive = earlier, negative = later)
MIN_CAPTION_LEAD = -1.5
MAX_CAPTION_LEAD = 1.5

VOCAL_RMS_GATE = 0.012           # For vocal extraction: drop separated chunks quieter than this (0.008-0.02)


# ------------------------------------------------------------------------------
# File I/O
# ------------------------------------------------------------------------------

def load_settings_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_settings_file(path: Path, data: Mapping[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(dict(data), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        print(f"[warn] Could not save settings to {path.name}: {exc}", flush=True)


# ------------------------------------------------------------------------------
# Field Validators & Resolvers
# ------------------------------------------------------------------------------

def validate_port(raw: Any, fallback: int = SERVER_PORT) -> int:
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return int(fallback)
    if 1024 <= val <= 65535:
        return val
    return int(fallback)


def parse_max_vram_gb(raw: Any, default: float = DEFAULT_MAX_VRAM_GB) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return float(default)
    if math.isfinite(val) and 0.0 <= val <= 256.0:
        return round(val, 2)
    return float(default)


def parse_hidden_models(
    raw: Any,
    *,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
) -> set[str]:
    catalog = USER_MODELS if models is None else models
    out: set[str] = set()
    if isinstance(raw, (list, tuple, set)):
        for item in raw:
            if isinstance(item, str) and item in catalog:
                out.add(item)
    return out


def parse_delays_by_model(raw_map: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(raw_map, dict):
        for k, v in raw_map.items():
            if not isinstance(k, str):
                continue
            try:
                val = float(v)
            except (TypeError, ValueError):
                continue
            if MIN_DELAY_SECONDS <= val <= MAX_DELAY_SECONDS:
                out[k] = round(val, 1)
    return out


def resolve_delay_for_model(
    model_key: str,
    *,
    delay_by_model: Mapping[str, float],
    settings: Mapping[str, Any],
    models: Optional[Mapping[str, dict[str, Any]]] = None,
) -> float:
    if model_key in delay_by_model:
        return delay_by_model[model_key]
    catalog = USER_MODELS if models is None else models
    cfg_default = catalog.get(model_key, {}).get("default_delay")
    if cfg_default is not None:
        try:
            val = float(cfg_default)
            if MIN_DELAY_SECONDS <= val <= MAX_DELAY_SECONDS:
                return round(val, 1)
        except (TypeError, ValueError):
            pass
    raw_legacy = settings.get("delay_seconds")
    try:
        val = float(raw_legacy)
        if MIN_DELAY_SECONDS <= val <= MAX_DELAY_SECONDS:
            return round(val, 1)
    except (TypeError, ValueError):
        pass
    return float(DEFAULT_DELAY_SECONDS)


def parse_caption_lead(raw: Any) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return float(DEFAULT_CAPTION_LEAD)
    if MIN_CAPTION_LEAD <= val <= MAX_CAPTION_LEAD:
        return round(val, 2)
    return float(DEFAULT_CAPTION_LEAD)


def parse_languages_by_model(
    raw_map: Any,
    *,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
) -> dict[str, str]:
    catalog = USER_MODELS if models is None else models
    out: dict[str, str] = {}
    if isinstance(raw_map, dict):
        for k, v in raw_map.items():
            if isinstance(k, str) and isinstance(v, str) and k in catalog:
                supported = get_model_languages(catalog[k])
                if supported:
                    out[k] = normalize_language(v, supported, "auto")
    return out


def resolve_language_for_model(
    model_key: str,
    *,
    languages_by_model: Mapping[str, str],
    models: Optional[Mapping[str, dict[str, Any]]] = None,
) -> str:
    catalog = USER_MODELS if models is None else models
    cfg = catalog.get(model_key, {})
    supported = get_model_languages(cfg)
    if not supported:
        return ""
    if model_key in languages_by_model:
        return normalize_language(languages_by_model[model_key], supported, "auto")
    return normalize_language(cfg.get("language", "auto"), supported, "auto")


def parse_translation_targets_by_model(
    raw_map: Any,
    *,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
) -> dict[str, str]:
    catalog = USER_MODELS if models is None else models
    out: dict[str, str] = {}
    if isinstance(raw_map, dict):
        for k, v in raw_map.items():
            if not isinstance(k, str) or not isinstance(v, str) or k not in catalog:
                continue
            info = model_translation_info(k, models=catalog)
            targets = info.get("target_languages") or []
            if not info.get("capable") or not targets:
                continue
            if info.get("one_way"):
                out[k] = targets[0]
            else:
                norm = v.strip().lower()
                if norm in targets:
                    out[k] = norm
    return out


def resolve_translation_target_for_model(
    model_key: str,
    *,
    translation_targets_by_model: Mapping[str, str],
    models: Optional[Mapping[str, dict[str, Any]]] = None,
) -> str:
    catalog = USER_MODELS if models is None else models
    info = model_translation_info(model_key, models=catalog)
    targets = info.get("target_languages") or []
    if not info.get("capable") or not targets:
        return ""
    if info.get("one_way"):
        return targets[0]
    saved = str(translation_targets_by_model.get(model_key) or "").strip().lower()
    if saved in targets:
        return saved
    return targets[0]


def parse_chunk_max_sec(raw: Any) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return float(CHUNK_MAX_SEC)
    if 2.0 <= val <= 10.0:
        return round(val * 2.0) / 2.0
    return float(CHUNK_MAX_SEC)


def parse_chunk_max_sec_by_model(raw_map: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(raw_map, dict):
        for k, v in raw_map.items():
            if not isinstance(k, str):
                continue
            try:
                val = float(v)
            except (TypeError, ValueError):
                continue
            if 2.0 <= val <= 10.0:
                out[k] = round(val * 2.0) / 2.0
    return out


def resolve_chunk_max_sec_for_model(
    model_key: str,
    *,
    chunk_max_sec_by_model: Mapping[str, float],
    settings: Mapping[str, Any],
    models: Optional[Mapping[str, dict[str, Any]]] = None,
) -> float:
    if model_key in chunk_max_sec_by_model:
        return chunk_max_sec_by_model[model_key]
    catalog = USER_MODELS if models is None else models
    cfg_default = catalog.get(model_key, {}).get("default_chunk_max_sec")
    if cfg_default is not None:
        try:
            val = float(cfg_default)
            if 2.0 <= val <= 10.0:
                return round(val * 2.0) / 2.0
        except (TypeError, ValueError):
            pass
    return parse_chunk_max_sec(settings.get("chunk_max_sec"))


def parse_vocal_rms_gate(raw: Any) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return float(VOCAL_RMS_GATE)
    if 0.0 <= val <= 0.2:
        return round(val, 4)
    return float(VOCAL_RMS_GATE)


def parse_music_mode(settings: Mapping[str, Any]) -> bool:
    if "music_mode" in settings:
        return bool(settings.get("music_mode", False))
    # One-time fallback from legacy setting name
    return bool(settings.get("lyrics_mode", False))


def parse_hub_folder(settings: Mapping[str, Any]) -> str:
    return sanitize_folder_path(settings.get("hub_last_folder", ""))


def default_vad_params() -> dict[str, Any]:
    return {
        "threshold": round(float(VAD_THRESHOLD), 2),
        "pre_roll_ms": int(VAD_PRE_ROLL_MS),
        "min_silence_ms": int(VAD_MIN_SILENCE_MS),
        "min_speech_ms": int(VAD_MIN_SPEECH_MS),
        "hard_max_sec": round(float(VAD_HARD_MAX_SEC), 1),
    }


def clamp_vad_params(
    raw: Mapping[str, Any],
    base: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    out = dict(base) if base is not None else default_vad_params()

    if "threshold" in raw:
        try:
            v = float(raw["threshold"])
            if math.isfinite(v):
                out["threshold"] = round(max(0.10, min(0.90, v)) * 20.0) / 20.0
        except (TypeError, ValueError):
            pass
    if "pre_roll_ms" in raw:
        try:
            v = int(round(float(raw["pre_roll_ms"]) / 25.0) * 25)
            out["pre_roll_ms"] = max(0, min(600, v))
        except (TypeError, ValueError):
            pass
    if "min_silence_ms" in raw:
        try:
            v = int(round(float(raw["min_silence_ms"]) / 50.0) * 50)
            out["min_silence_ms"] = max(100, min(1500, v))
        except (TypeError, ValueError):
            pass
    if "min_speech_ms" in raw:
        try:
            v = int(round(float(raw["min_speech_ms"]) / 25.0) * 25)
            out["min_speech_ms"] = max(50, min(1000, v))
        except (TypeError, ValueError):
            pass
    if "hard_max_sec" in raw:
        try:
            v = float(raw["hard_max_sec"])
            if math.isfinite(v):
                out["hard_max_sec"] = round(max(2.0, min(15.0, v)) * 2.0) / 2.0
        except (TypeError, ValueError):
            pass
    return out


def parse_vad_params(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return clamp_vad_params(raw)
    return default_vad_params()
