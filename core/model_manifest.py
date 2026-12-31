"""
MynaRead — Model Manifest, Filtering & Download Helpers

Centralizes ASR/VAD model definitions, VRAM/platform visibility rules, and
on-demand file downloaders so both the server (mynaread.py) and setup scripts
(setup_mynaread.py) share a single source of truth without pulling in heavy
server dependencies.
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Any, Collection, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent

# Default model key from USER_MODELS below
DEFAULT_MODEL = "nemotron_en_int4_cpu"
DEFAULT_MAX_VRAM_GB = 4.0

# Where models & silero_vad.onnx are stored
MODELS_DIR = REPO_ROOT / "models"
SILERO_VAD_PATH = MODELS_DIR / "silero_vad.onnx"
SILERO_VAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)

# Default language passed to Nemotron 3.5 ("auto", "en", "en-US", "ja", "es", etc.)
# Set to None for English-only models without prompt conditioning.
DEFAULT_LANGUAGE = "auto"

# Add, remove, or edit transcription models here.
NEMOTRON_35_REPO = "Masterx/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-2026-06-11"
NEMOTRON_35_DIR = MODELS_DIR / "nemotron_35_1120ms"

NEMOTRON_EN_FP16_REPO = "shameez/nemotron-speech-streaming-en-0.6b-onnx-1120ms"
NEMOTRON_EN_FP16_DIR = MODELS_DIR / "nemotron_en_1120ms_fp16"

NEMOTRON_EN_INT8_REPO = "potgieterdl/nemotron-speech-streaming-en-0.6b-onnx-int8"
NEMOTRON_EN_INT8_DIR = MODELS_DIR / "nemotron_en_int8"

NEMOTRON_EN_INT4_REPO = "valoomba/nemotron-speech-en-0.6b-onnx-1120ms-int4"
NEMOTRON_EN_INT4_DIR = MODELS_DIR / "nemotron_en_1120ms_int4"

KOTOBA_WHISPER_BILINGUAL_REPO = "onnx-community/kotoba-whisper-bilingual-v1.0-ONNX"
KOTOBA_WHISPER_BILINGUAL_DIR = MODELS_DIR / "kotoba_whisper_bilingual_v1"

USER_MODELS: dict[str, dict[str, Any]] = {
    "nemotron_35_fp16": {
        "label": "Nemotron 3.5 0.6B Streaming (fp16, CUDA)",
        "engine": "sherpa_online_transducer",
        "repo_id": NEMOTRON_35_REPO,
        "local_dir": NEMOTRON_35_DIR,
        "encoder": "encoder.fp16.onnx",
        "decoder": "decoder.fp16.onnx",
        "joiner": "joiner.fp16.onnx",
        "tokens": "tokens.txt",
        "feature_dim": 128,
        "provider": "cuda",
        "min_vram_gb": 4.0,
        "language": DEFAULT_LANGUAGE,
        "strip_lang_tag": True,
        "translation": None,
        "tail_pad_sec": 1.2,
        "default_delay": 2.5,
        "default_chunk_max_sec": 2.5,
    },
    "nemotron_35_int8": {
        "label": "Nemotron 3.5 0.6B Streaming (int8, lightweight)",
        "engine": "sherpa_online_transducer",
        "repo_id": NEMOTRON_35_REPO,
        "local_dir": NEMOTRON_35_DIR,
        "encoder": "encoder.int8.onnx",
        "decoder": "decoder.int8.onnx",
        "joiner": "joiner.int8.onnx",
        "tokens": "tokens.txt",
        "feature_dim": 128,
        "provider": "cpu",
        "language": DEFAULT_LANGUAGE,
        "strip_lang_tag": True,
        "translation": None,
        "tail_pad_sec": 1.2,
        "default_delay": 2.5,
        "default_chunk_max_sec": 2.5,
    },
    "nemotron_en_fp16": {
        "label": "Nemotron Speech EN 0.6B Streaming (fp16, CUDA · 1120ms)",
        "engine": "nemotron_onnx_streaming",
        "repo_id": NEMOTRON_EN_FP16_REPO,
        "local_dir": NEMOTRON_EN_FP16_DIR,
        "encoder": "fp16/encoder_model.onnx",
        "decoder": "fp16/decoder_model.onnx",
        "tokens": "shared/tokens.txt",
        "filterbank": "shared/filterbank.bin",
        "config": "config.json",
        "extra_files": (
            "fp16/encoder_model.onnx.data",
            "fp16/decoder_model.onnx.data",
        ),
        "chunk_mel_frames": 112,
        "pre_encode_cache_frames": 9,
        "feature_dim": 128,
        "provider": "cuda",
        "min_vram_gb": 4.0,
        "language": None,
        "fixed_language": "en",
        "translation": None,
        "tail_pad_sec": 1.2,
        "default_delay": 2.5,
        "default_chunk_max_sec": 2.5,
    },
    "nemotron_en_int8": {
        "label": "Nemotron Speech EN 0.6B Streaming (int8, CPU · 560ms)",
        "engine": "nemotron_onnx_streaming",
        "repo_id": NEMOTRON_EN_INT8_REPO,
        "local_dir": NEMOTRON_EN_INT8_DIR,
        "encoder": "encoder.onnx",
        "decoder": "decoder_joint.onnx",
        "tokens": "tokenizer.model",
        "extra_files": ("encoder.onnx.data",),
        "chunk_mel_frames": 56,
        "pre_encode_cache_frames": 9,
        "feature_dim": 128,
        "provider": "cpu",
        "language": None,
        "fixed_language": "en",
        "translation": None,
        "tail_pad_sec": 1.0,
        "default_delay": 2.5,
        "default_chunk_max_sec": 2.5,
    },
    "nemotron_en_int4_cuda": {
        "label": "Nemotron Speech EN 0.6B Streaming (int4, CUDA · 1120ms)",
        "engine": "nemotron_onnx_streaming",
        "repo_id": NEMOTRON_EN_INT4_REPO,
        "local_dir": NEMOTRON_EN_INT4_DIR,
        "encoder": "encoder_model.onnx",
        "decoder": "decoder_model.onnx",
        "tokens": "tokens.txt",
        "extra_files": (
            "encoder_model.onnx.data",
            "decoder_model.onnx.data",
        ),
        "chunk_mel_frames": 112,
        "pre_encode_cache_frames": 9,
        "feature_dim": 128,
        "provider": "cuda",
        "min_vram_gb": 2.0,
        "language": None,
        "fixed_language": "en",
        "translation": None,
        "tail_pad_sec": 1.2,
        "default_delay": 2.5,
        "default_chunk_max_sec": 2.5,
    },
    "nemotron_en_int4_cpu": {
        "label": "Nemotron Speech EN 0.6B Streaming (int4, CPU · 1120ms)",
        "engine": "nemotron_onnx_streaming",
        "repo_id": NEMOTRON_EN_INT4_REPO,
        "local_dir": NEMOTRON_EN_INT4_DIR,
        "encoder": "encoder_model.onnx",
        "decoder": "decoder_model.onnx",
        "tokens": "tokens.txt",
        "extra_files": (
            "encoder_model.onnx.data",
            "decoder_model.onnx.data",
        ),
        "chunk_mel_frames": 112,
        "pre_encode_cache_frames": 9,
        "feature_dim": 128,
        "provider": "cpu",
        "language": None,
        "fixed_language": "en",
        "translation": None,
        "tail_pad_sec": 1.2,
        "default_delay": 2.5,
        "default_chunk_max_sec": 2.5,
    },
    "whisper_turbo_fp16": {
        "label": "Whisper Large v3 Turbo (fp16, CUDA · Lyrics/Speech)",
        "engine": "faster_whisper",
        "model_id": "large-v3-turbo",
        "local_dir": MODELS_DIR / "faster_whisper",
        "provider": "cuda",
        "min_vram_gb": 4.0,
        "compute_type": "float16",
        "language": "auto",
        "beam_size": 5,
        "translation": {
            "mode": "one_way",
            "directions": (
                {"source": "*", "target": "en"},
            ),
            "language_token_role": "source",
        },
        "default_delay": 5.0,
        "default_chunk_max_sec": 5.0,
    },
    "kotoba_whisper_bilingual_fp16": {
        "label": "Kotoba Whisper Bilingual v1.0 (fp16, CUDA · EN↔JA)",
        "engine": "whisper_onnx",
        "repo_id": KOTOBA_WHISPER_BILINGUAL_REPO,
        "local_dir": KOTOBA_WHISPER_BILINGUAL_DIR,
        "encoder": "onnx/encoder_model_fp16.onnx",
        "decoder": "onnx/decoder_model_merged_fp16.onnx",
        "tokens": "tokenizer.json",
        "config": "config.json",
        "extra_files": (
            "generation_config.json",
            "preprocessor_config.json",
        ),
        "provider": "cuda",
        "min_vram_gb": 4.0,
        "language": "auto",
        "languages": ("ja", "en"),
        "pinned_languages": ("ja", "en"),
        "translation": {
            "mode": "bidirectional",
            "directions": (
                {"source": "ja", "target": "en"},
                {"source": "en", "target": "ja"},
            ),
            "language_token_role": "target",
        },
        "default_delay": 5.0,
        "default_chunk_max_sec": 5.0,
    },
    "kotoba_whisper_bilingual_int8": {
        "label": "Kotoba Whisper Bilingual v1.0 (int8, CUDA · EN↔JA)",
        "engine": "whisper_onnx",
        "repo_id": KOTOBA_WHISPER_BILINGUAL_REPO,
        "local_dir": KOTOBA_WHISPER_BILINGUAL_DIR,
        "encoder": "onnx/encoder_model_int8.onnx",
        "decoder": "onnx/decoder_model_merged_int8.onnx",
        "tokens": "tokenizer.json",
        "config": "config.json",
        "extra_files": (
            "generation_config.json",
            "preprocessor_config.json",
        ),
        "provider": "cuda",
        "min_vram_gb": 2.0,
        "language": "auto",
        "languages": ("ja", "en"),
        "pinned_languages": ("ja", "en"),
        "translation": {
            "mode": "bidirectional",
            "directions": (
                {"source": "ja", "target": "en"},
                {"source": "en", "target": "ja"},
            ),
            "language_token_role": "target",
        },
        "default_delay": 5.0,
        "default_chunk_max_sec": 5.0,
    },
}


# ------------------------------------------------------------------------------
# Model Metadata & Visibility Helpers
# ------------------------------------------------------------------------------

def is_cuda_model(
    model_key: str,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
) -> bool:
    catalog = USER_MODELS if models is None else models
    cfg = catalog.get(model_key) or {}
    return str(cfg.get("provider") or "cpu").strip().lower() == "cuda"


def model_min_vram_gb(
    model_key: str,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
) -> float:
    catalog = USER_MODELS if models is None else models
    cfg = catalog.get(model_key) or {}
    raw = cfg.get("min_vram_gb")
    if raw is None:
        return 0.0
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, val) if math.isfinite(val) else 0.0


def _norm_translation_lang(raw: Any) -> str:
    s = str(raw or "").strip().lower().replace("_", "-")
    if not s or s in ("*", "any", "auto"):
        return "*"
    if s in ("jp", "jpn"):
        return "ja"
    if s == "eng":
        return "en"
    return s.split("-", 1)[0]


def model_translation_info(
    model_key: str,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
) -> dict[str, Any]:
    """
    Return normalized translation capability metadata for a model key:
      - capable: whether the model can translate speech to another language
      - mode: 'none' | 'one_way' | 'bidirectional' | 'many_to_many'
      - one_way: True when translation only targets a single direction/language
      - bidirectional: True when translation supports both directions between a pair
      - directions: list of {'source': <lang|'*'>, 'target': <lang|'*'>}
      - target_languages: unique target language codes in declared order
      - language_token_role: 'source' (standard Whisper) or 'target' (Kotoba bilingual) or ''
    """
    catalog = USER_MODELS if models is None else models
    cfg = catalog.get(model_key) or {}
    raw = cfg.get("translation")
    if not isinstance(raw, Mapping):
        return {
            "capable": False,
            "mode": "none",
            "one_way": False,
            "bidirectional": False,
            "directions": [],
            "target_languages": [],
            "language_token_role": "",
        }

    directions: list[dict[str, str]] = []
    targets: list[str] = []
    seen_targets: set[str] = set()
    for entry in raw.get("directions") or ():
        if not isinstance(entry, Mapping):
            continue
        src = _norm_translation_lang(entry.get("source", "*"))
        tgt = _norm_translation_lang(entry.get("target", ""))
        if not tgt or tgt == "*":
            continue
        directions.append({"source": src, "target": tgt})
        if tgt not in seen_targets:
            seen_targets.add(tgt)
            targets.append(tgt)

    if not directions:
        return {
            "capable": False,
            "mode": "none",
            "one_way": False,
            "bidirectional": False,
            "directions": [],
            "target_languages": [],
            "language_token_role": "",
        }

    raw_mode = str(raw.get("mode") or "").strip().lower()
    if raw_mode in ("one_way", "bidirectional", "many_to_many"):
        mode = raw_mode
    elif len(targets) == 1:
        mode = "one_way"
    elif (
        len(directions) == 2
        and directions[0]["source"] == directions[1]["target"]
        and directions[0]["target"] == directions[1]["source"]
    ):
        mode = "bidirectional"
    else:
        mode = "many_to_many"

    role = str(raw.get("language_token_role") or "source").strip().lower()
    if role not in ("source", "target"):
        role = "source"

    return {
        "capable": True,
        "mode": mode,
        "one_way": mode == "one_way",
        "bidirectional": mode == "bidirectional",
        "directions": directions,
        "target_languages": targets,
        "language_token_role": role,
    }


def can_model_translate(
    model_key: str,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
) -> bool:
    return bool(model_translation_info(model_key, models=models)["capable"])


def can_model_translate_to(
    model_key: str,
    target_lang: str,
    source_lang: str = "*",
    *,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
) -> bool:
    """Return True if `model_key` supports translating `source_lang` -> `target_lang`."""
    info = model_translation_info(model_key, models=models)
    if not info["capable"]:
        return False
    tgt = _norm_translation_lang(target_lang)
    src = _norm_translation_lang(source_lang)
    if not tgt or tgt == "*":
        return False
    for pair in info["directions"]:
        if pair["target"] != tgt:
            continue
        if src == "*" or pair["source"] == "*" or pair["source"] == src:
            if src != "*" and src == tgt:
                continue
            return True
    return False


def is_model_hardware_visible(
    model_key: str,
    *,
    show_cuda_models: bool,
    max_vram_gb: float,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
    platform: Optional[str] = None,
) -> bool:
    catalog = USER_MODELS if models is None else models
    if model_key not in catalog:
        return False
    if not is_cuda_model(model_key, catalog):
        return True
    plat = sys.platform if platform is None else platform
    if plat == "darwin":
        return False
    if not show_cuda_models:
        return False
    return model_min_vram_gb(model_key, catalog) <= max_vram_gb


def hardware_visible_model_keys(
    *,
    show_cuda_models: bool,
    max_vram_gb: float,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
    platform: Optional[str] = None,
) -> list[str]:
    catalog = USER_MODELS if models is None else models
    return [
        k
        for k in catalog
        if is_model_hardware_visible(
            k,
            show_cuda_models=show_cuda_models,
            max_vram_gb=max_vram_gb,
            models=catalog,
            platform=platform,
        )
    ]


def is_model_visible(
    model_key: str,
    *,
    show_cuda_models: bool,
    max_vram_gb: float,
    hidden_models: Optional[Collection[str]] = None,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
    platform: Optional[str] = None,
) -> bool:
    if not is_model_hardware_visible(
        model_key,
        show_cuda_models=show_cuda_models,
        max_vram_gb=max_vram_gb,
        models=models,
        platform=platform,
    ):
        return False
    if hidden_models is not None and model_key in hidden_models:
        return False
    return True


def visible_model_keys(
    *,
    show_cuda_models: bool,
    max_vram_gb: float,
    hidden_models: Optional[Collection[str]] = None,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
    platform: Optional[str] = None,
) -> list[str]:
    catalog = USER_MODELS if models is None else models
    hidden_set = set(hidden_models) if hidden_models is not None else None
    return [
        k
        for k in catalog
        if is_model_visible(
            k,
            show_cuda_models=show_cuda_models,
            max_vram_gb=max_vram_gb,
            hidden_models=hidden_set,
            models=catalog,
            platform=platform,
        )
    ]


def fallback_model_key(
    *,
    show_cuda_models: bool,
    max_vram_gb: float,
    hidden_models: Optional[Collection[str]] = None,
    default_model: str = DEFAULT_MODEL,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
    platform: Optional[str] = None,
) -> str:
    catalog = USER_MODELS if models is None else models
    visible = visible_model_keys(
        show_cuda_models=show_cuda_models,
        max_vram_gb=max_vram_gb,
        hidden_models=hidden_models,
        models=catalog,
        platform=platform,
    )
    if default_model in visible:
        return default_model
    if visible:
        return visible[0]
    hw_visible = hardware_visible_model_keys(
        show_cuda_models=show_cuda_models,
        max_vram_gb=max_vram_gb,
        models=catalog,
        platform=platform,
    )
    if default_model in hw_visible:
        return default_model
    if hw_visible:
        return hw_visible[0]
    return default_model if default_model in catalog else next(iter(catalog))


def build_model_list_payload(
    *,
    show_cuda_models: bool,
    max_vram_gb: float,
    hidden_models: Optional[Collection[str]] = None,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
    platform: Optional[str] = None,
) -> list[dict[str, str]]:
    catalog = USER_MODELS if models is None else models
    return [
        {"key": k, "label": catalog[k].get("label", k)}
        for k in visible_model_keys(
            show_cuda_models=show_cuda_models,
            max_vram_gb=max_vram_gb,
            hidden_models=hidden_models,
            models=catalog,
            platform=platform,
        )
    ]


# ------------------------------------------------------------------------------
# Model Disk Inspection & Safe Deletion Helpers
# ------------------------------------------------------------------------------

_NAMED_MODEL_FILE_KEYS = ("encoder", "decoder", "joiner", "tokens", "filterbank", "config")

_FASTER_WHISPER_REPOS: dict[str, str] = {
    "tiny.en": "Systran/faster-whisper-tiny.en",
    "tiny": "Systran/faster-whisper-tiny",
    "base.en": "Systran/faster-whisper-base.en",
    "base": "Systran/faster-whisper-base",
    "small.en": "Systran/faster-whisper-small.en",
    "small": "Systran/faster-whisper-small",
    "medium.en": "Systran/faster-whisper-medium.en",
    "medium": "Systran/faster-whisper-medium",
    "large-v1": "Systran/faster-whisper-large-v1",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large": "Systran/faster-whisper-large-v3",
    "distil-large-v2": "Systran/faster-distil-whisper-large-v2",
    "distil-medium.en": "Systran/faster-distil-whisper-medium.en",
    "distil-small.en": "Systran/faster-distil-whisper-small.en",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
    "distil-large-v3.5": "distil-whisper/distil-large-v3.5-ct2",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}


def _faster_whisper_cache_dir_name(model_id: str) -> Optional[str]:
    clean = str(model_id or "").strip()
    if not clean:
        return None
    repo_id: Optional[str] = None
    try:
        import faster_whisper.utils as fw_utils

        repo_id = getattr(fw_utils, "_MODELS", {}).get(clean)
    except Exception:
        repo_id = None
    if not repo_id:
        repo_id = _FASTER_WHISPER_REPOS.get(clean)
    if not repo_id and "/" in clean:
        repo_id = clean
    if not repo_id:
        return None
    return f"models--{repo_id.replace('/', '--')}"


def _dir_size_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    total = 0
    seen_inodes: set[tuple[int, int]] = set()
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            fp = Path(dirpath) / fname
            try:
                if fp.is_symlink():
                    continue
                st = fp.lstat()
            except OSError:
                continue
            if st.st_ino:
                key = (st.st_dev, st.st_ino)
                if key in seen_inodes:
                    continue
                seen_inodes.add(key)
            total += int(st.st_size)
    return total


def _model_configured_file_map(cfg: Mapping[str, Any]) -> dict[str, Path]:
    local_dir_raw = cfg.get("local_dir")
    if not local_dir_raw:
        return {}
    local_dir = Path(local_dir_raw)
    out: dict[str, Path] = {}
    for k in _NAMED_MODEL_FILE_KEYS:
        raw_name = cfg.get(k)
        if raw_name:
            rel = str(raw_name)
            out[rel] = (local_dir / rel).resolve()
    for raw_extra in cfg.get("extra_files") or ():
        if raw_extra:
            rel = str(raw_extra)
            out[rel] = (local_dir / rel).resolve()
    return out


def model_disk_usage(
    model_key: str,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
) -> tuple[bool, int]:
    """Return (present_on_disk, total_bytes) for a single model key."""
    catalog = USER_MODELS if models is None else models
    cfg = catalog.get(model_key)
    if not cfg:
        return False, 0

    local_dir_raw = cfg.get("local_dir")
    if not local_dir_raw:
        return False, 0
    local_dir = Path(local_dir_raw)

    if str(cfg.get("engine") or "").strip().lower() == "faster_whisper":
        cache_name = _faster_whisper_cache_dir_name(str(cfg.get("model_id") or ""))
        if not cache_name:
            return False, 0
        cache_dir = local_dir / cache_name
        if not cache_dir.exists():
            return False, 0
        size = _dir_size_bytes(cache_dir)
        return size > 0, size

    file_map = _model_configured_file_map(cfg)
    if not file_map:
        return False, 0

    target_paths = set(file_map.values())
    other_paths: set[Path] = set()
    for ok, ocfg in catalog.items():
        if ok == model_key:
            continue
        if str(ocfg.get("engine") or "").strip().lower() == "faster_whisper":
            continue
        other_paths.update(_model_configured_file_map(ocfg).values())

    exclusive_paths = target_paths - other_paths
    if exclusive_paths:
        # Only consider downloaded if at least one exclusive weight/file exists on disk
        has_exclusive = any(p.is_file() and p.stat().st_size > 0 for p in exclusive_paths if p.exists())
        if not has_exclusive:
            return False, 0

    total = 0
    found = False
    for p in target_paths:
        try:
            if p.is_file():
                sz = int(p.stat().st_size)
                if sz > 0:
                    found = True
                    total += sz
        except OSError:
            continue
    return found, total


def _prune_empty_subdirs(root: Path) -> None:
    if not root.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        cur = Path(dirpath)
        if cur == root:
            continue
        if not dirnames and not filenames:
            try:
                cur.rmdir()
            except OSError:
                pass


def delete_model_files(
    model_key: str,
    *,
    models: Optional[Mapping[str, dict[str, Any]]] = None,
    protected_model_keys: Optional[Collection[str]] = None,
) -> dict[str, Any]:
    """
    Delete local disk files for `model_key` while keeping files still required
    by other models in `protected_model_keys` (or shared tokens still used by
    sibling models whose exclusive weights remain on disk).
    """
    catalog = USER_MODELS if models is None else models
    cfg = catalog.get(model_key)
    if not cfg:
        return {"deleted_files": 0, "deleted_bytes": 0, "kept_shared_by": [], "errors": []}

    protected_set = set(protected_model_keys or ())
    protected_set.discard(model_key)

    local_dir_raw = cfg.get("local_dir")
    if not local_dir_raw:
        return {"deleted_files": 0, "deleted_bytes": 0, "kept_shared_by": [], "errors": []}
    local_dir = Path(local_dir_raw)

    deleted_files = 0
    deleted_bytes = 0
    kept_shared_by: list[str] = []
    errors: list[str] = []

    engine = str(cfg.get("engine") or "").strip().lower()
    if engine == "faster_whisper":
        cache_name = _faster_whisper_cache_dir_name(str(cfg.get("model_id") or ""))
        if not cache_name:
            return {"deleted_files": 0, "deleted_bytes": 0, "kept_shared_by": [], "errors": []}

        cache_dir = local_dir / cache_name
        # Check if another protected faster_whisper model uses the exact same cache dir
        for ok in protected_set:
            ocfg = catalog.get(ok) or {}
            if str(ocfg.get("engine") or "").strip().lower() != "faster_whisper":
                continue
            olocal = ocfg.get("local_dir")
            if not olocal:
                continue
            ocache = _faster_whisper_cache_dir_name(str(ocfg.get("model_id") or ""))
            if ocache == cache_name and Path(olocal).resolve() == local_dir.resolve():
                if cache_dir.exists():
                    kept_shared_by.append(ok)

        if kept_shared_by:
            return {
                "deleted_files": 0,
                "deleted_bytes": 0,
                "kept_shared_by": kept_shared_by,
                "errors": errors,
            }

        if cache_dir.exists():
            deleted_bytes += _dir_size_bytes(cache_dir)
            try:
                file_count = sum(len(fs) for _, _, fs in os.walk(cache_dir))
                shutil.rmtree(cache_dir)
                deleted_files += max(1, file_count)
            except OSError as exc:
                errors.append(str(exc))

        lock_dir = local_dir / ".locks" / cache_name
        if lock_dir.exists():
            try:
                shutil.rmtree(lock_dir)
            except OSError:
                pass

        # Clean up empty faster_whisper container if no other models--* remain
        if local_dir.is_dir() and local_dir.resolve() != MODELS_DIR.resolve():
            remaining_models = [
                p for p in local_dir.iterdir()
                if p.is_dir() and p.name.startswith("models--")
            ]
            if not remaining_models and not errors:
                for aux in (local_dir / ".locks", local_dir / "CACHEDIR.TAG"):
                    try:
                        if aux.is_dir():
                            shutil.rmtree(aux)
                        elif aux.is_file():
                            aux.unlink()
                    except OSError:
                        pass
                try:
                    if not any(local_dir.iterdir()):
                        local_dir.rmdir()
                except OSError:
                    pass

        return {
            "deleted_files": deleted_files,
            "deleted_bytes": deleted_bytes,
            "kept_shared_by": kept_shared_by,
            "errors": errors,
        }

    # ONNX / Sherpa models
    target_map = _model_configured_file_map(cfg)
    target_paths = set(target_map.values())

    other_maps: dict[str, set[Path]] = {}
    other_has_exclusive_on_disk: dict[str, bool] = {}
    for ok, ocfg in catalog.items():
        if ok == model_key:
            continue
        if str(ocfg.get("engine") or "").strip().lower() == "faster_whisper":
            continue
        opaths = set(_model_configured_file_map(ocfg).values())
        other_maps[ok] = opaths
        exclusive = opaths - target_paths
        other_has_exclusive_on_disk[ok] = any(p.is_file() for p in exclusive)

    kept_set: set[str] = set()
    for rel, path in target_map.items():
        blocking_protected = [
            ok for ok in protected_set if path in other_maps.get(ok, ())
        ]
        if blocking_protected:
            if path.exists():
                kept_set.update(blocking_protected)
            continue

        blocking_sibling = [
            ok for ok, opaths in other_maps.items()
            if path in opaths and other_has_exclusive_on_disk.get(ok, False)
        ]
        if blocking_sibling:
            continue

        if path.is_file() or path.is_symlink():
            try:
                sz = int(path.stat().st_size) if not path.is_symlink() else 0
            except OSError:
                sz = 0
            try:
                path.unlink()
                deleted_files += 1
                deleted_bytes += sz
            except OSError as exc:
                errors.append(str(exc))

        # Clean up matching HF Hub download metadata sidecars
        meta_base = local_dir / ".cache" / "huggingface" / "download"
        for suffix in (".metadata", ".lock"):
            meta_file = meta_base / f"{rel}{suffix}"
            if meta_file.is_file():
                try:
                    meta_file.unlink()
                except OSError:
                    pass

    kept_shared_by = [k for k in catalog if k in kept_set]

    # Clean up directory if safe to remove completely
    if local_dir.is_dir() and local_dir.resolve() != MODELS_DIR.resolve() and not errors:
        resolved_local = local_dir.resolve()
        siblings_same_dir = [
            ok
            for ok, ocfg in catalog.items()
            if ok != model_key
            and ocfg.get("local_dir")
            and Path(ocfg["local_dir"]).resolve() == resolved_local
        ]
        can_remove_dir = False
        if not siblings_same_dir:
            can_remove_dir = True
        else:
            any_sibling_protected = any(ok in protected_set for ok in siblings_same_dir)
            any_sibling_files_exist = any(
                p.is_file()
                for ok in siblings_same_dir
                for p in other_maps.get(ok, ())
            )
            if not any_sibling_protected and not any_sibling_files_exist:
                can_remove_dir = True

        if can_remove_dir:
            try:
                shutil.rmtree(local_dir)
            except OSError as exc:
                errors.append(str(exc))
        else:
            _prune_empty_subdirs(local_dir)

    return {
        "deleted_files": deleted_files,
        "deleted_bytes": deleted_bytes,
        "kept_shared_by": kept_shared_by,
        "errors": errors,
    }


# ------------------------------------------------------------------------------
# Model Auto-Downloaders
# ------------------------------------------------------------------------------

def ensure_silero_vad_onnx(
    dest: Path = SILERO_VAD_PATH,
    url: str = SILERO_VAD_URL,
) -> Path:
    """Download silero_vad.onnx atomically if it is not already present."""
    if dest.exists() and dest.stat().st_size > 100_000:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".onnx.tmp")
    print(f"[MynaRead] Downloading silero_vad.onnx from {url} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "MynaRead/2.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            while True:
                chunk = resp.read(64 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = (downloaded / total) * 100.0
                    print(
                        f"\r[MynaRead] silero_vad.onnx: {pct:5.1f}% "
                        f"({downloaded // 1024} / {total // 1024} KB)",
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


def ensure_model_files(
    cfg: dict[str, Any],
    status_cb: Optional[Any] = None,
) -> dict[str, Path]:
    """
    Selectively download only the required ONNX/tokenizer/data files configured on `cfg`
    (skips unused weights like 2.45 GB fp32 encoder.data).
    """
    local_dir = Path(cfg["local_dir"])
    local_dir.mkdir(parents=True, exist_ok=True)

    # Named file keys returned in `resolved` (joiner/filterbank/config included when configured)
    named_keys = ("encoder", "decoder", "joiner", "tokens", "filterbank", "config")
    resolved: dict[str, Path] = {}
    missing: list[str] = []

    for k in named_keys:
        raw_name = cfg.get(k)
        if not raw_name:
            continue
        fname = str(raw_name)
        path = local_dir / fname
        resolved[k] = path
        if not path.exists() or path.stat().st_size == 0:
            missing.append(fname)

    # Sidecar files such as external ONNX weights (*.onnx.data)
    extra_files = cfg.get("extra_files") or ()
    for raw_extra in extra_files:
        if not raw_extra:
            continue
        fname = str(raw_extra)
        path = local_dir / fname
        if not path.exists() or path.stat().st_size == 0:
            if fname not in missing:
                missing.append(fname)

    if missing:
        repo_id = cfg.get("repo_id")
        if not repo_id:
            raise FileNotFoundError(f"Missing model files in {local_dir}: {missing}")
        from huggingface_hub import hf_hub_download

        for fname in missing:
            if status_cb:
                status_cb(f"Downloading {fname}...", "loading")
            print(f"[MynaRead] Downloading {fname} from {repo_id} ...")
            hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(local_dir))

    return resolved
