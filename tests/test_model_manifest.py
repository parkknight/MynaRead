from pathlib import Path
import pytest

from core import model_manifest as mm


def test_manifest_paths_resolve_to_repo_models_dir():
    repo_root = Path(__file__).resolve().parent.parent
    assert mm.REPO_ROOT == repo_root
    assert mm.MODELS_DIR == repo_root / "models"
    assert mm.SILERO_VAD_PATH == repo_root / "models" / "silero_vad.onnx"
    assert mm.DEFAULT_MODEL in mm.USER_MODELS


def test_cuda_and_vram_visibility_rules():
    catalog = {
        "cpu_model": {"label": "CPU Model", "provider": "cpu"},
        "cuda_4g": {"label": "CUDA 4G", "provider": "cuda", "min_vram_gb": 4.0},
        "cuda_8g": {"label": "CUDA 8G", "provider": "cuda", "min_vram_gb": 8.0},
        "cuda_bad_vram": {"label": "CUDA Bad", "provider": "cuda", "min_vram_gb": "nan"},
    }

    assert mm.is_cuda_model("cpu_model", catalog) is False
    assert mm.is_cuda_model("cuda_4g", catalog) is True
    assert mm.model_min_vram_gb("cuda_8g", catalog) == 8.0
    assert mm.model_min_vram_gb("cuda_bad_vram", catalog) == 0.0

    # CUDA hidden when disabled
    assert mm.visible_model_keys(
        show_cuda_models=False, max_vram_gb=8.0, models=catalog, platform="win32"
    ) == ["cpu_model"]

    # CUDA filtered by max_vram_gb on Windows/Linux
    assert mm.visible_model_keys(
        show_cuda_models=True, max_vram_gb=4.0, models=catalog, platform="linux"
    ) == ["cpu_model", "cuda_4g", "cuda_bad_vram"]

    # CUDA always hidden on macOS
    assert mm.visible_model_keys(
        show_cuda_models=True, max_vram_gb=16.0, models=catalog, platform="darwin"
    ) == ["cpu_model"]

    # Fallback prefers default_model when visible
    assert mm.fallback_model_key(
        show_cuda_models=False,
        max_vram_gb=4.0,
        default_model="cpu_model",
        models=catalog,
        platform="win32",
    ) == "cpu_model"

    payload = mm.build_model_list_payload(
        show_cuda_models=False, max_vram_gb=4.0, models=catalog, platform="win32"
    )
    assert payload == [{"key": "cpu_model", "label": "CPU Model"}]


def test_ensure_model_files_uses_existing_and_errors_without_repo(tmp_path: Path):
    cfg = {
        "local_dir": tmp_path,
        "encoder": "enc.onnx",
        "decoder": "dec.onnx",
        "joiner": "joi.onnx",
        "tokens": "tokens.txt",
    }

    with pytest.raises(FileNotFoundError):
        mm.ensure_model_files(cfg)

    for fname in ("enc.onnx", "dec.onnx", "joi.onnx", "tokens.txt"):
        (tmp_path / fname).write_bytes(b"ok")

    resolved = mm.ensure_model_files(cfg)
    assert set(resolved.keys()) == {"encoder", "decoder", "joiner", "tokens"}
    assert all(p.is_file() for p in resolved.values())


def test_ensure_model_files_supports_nested_and_extra_data_files(tmp_path: Path):
    cfg = {
        "local_dir": tmp_path,
        "encoder": "fp16/encoder_model.onnx",
        "decoder": "fp16/decoder_model.onnx",
        "tokens": "shared/tokens.txt",
        "filterbank": "shared/filterbank.bin",
        "config": "config.json",
        "extra_files": ("fp16/encoder_model.onnx.data", "fp16/decoder_model.onnx.data"),
    }

    # Missing extra_files triggers FileNotFoundError when no repo_id is set
    for rel in ("fp16/encoder_model.onnx", "fp16/decoder_model.onnx", "shared/tokens.txt", "shared/filterbank.bin", "config.json"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ok")

    with pytest.raises(FileNotFoundError):
        mm.ensure_model_files(cfg)

    for rel in cfg["extra_files"]:
        (tmp_path / rel).write_bytes(b"weights")

    resolved = mm.ensure_model_files(cfg)
    assert set(resolved.keys()) == {"encoder", "decoder", "tokens", "filterbank", "config"}
    assert all(p.is_file() for p in resolved.values())


def test_nemotron_en_models_registered_with_expected_metadata():
    fp16 = mm.USER_MODELS["nemotron_en_fp16"]
    assert fp16["engine"] == "nemotron_onnx_streaming"
    assert fp16["provider"] == "cuda"
    assert fp16["min_vram_gb"] == 4.0
    assert fp16["language"] is None

    int8 = mm.USER_MODELS["nemotron_en_int8"]
    assert int8["engine"] == "nemotron_onnx_streaming"
    assert int8["provider"] == "cpu"
    assert int8["language"] is None

    int4_cuda = mm.USER_MODELS["nemotron_en_int4_cuda"]
    int4_cpu = mm.USER_MODELS["nemotron_en_int4_cpu"]
    assert int4_cuda["engine"] == "nemotron_onnx_streaming"
    assert int4_cuda["provider"] == "cuda"
    assert int4_cuda["min_vram_gb"] == 2.0
    assert int4_cuda["language"] is None
    assert int4_cpu["engine"] == "nemotron_onnx_streaming"
    assert int4_cpu["provider"] == "cpu"
    assert int4_cpu["language"] is None
    assert int4_cuda["repo_id"] == int4_cpu["repo_id"]
    assert int4_cuda["local_dir"] == int4_cpu["local_dir"]


def test_user_hidden_models_filtering_and_fallback():
    catalog = {
        "cpu_a": {"label": "CPU A", "provider": "cpu"},
        "cpu_b": {"label": "CPU B", "provider": "cpu"},
        "cuda_4g": {"label": "CUDA 4G", "provider": "cuda", "min_vram_gb": 4.0},
    }

    # Hardware visibility ignores user-hidden models
    assert mm.hardware_visible_model_keys(
        show_cuda_models=False, max_vram_gb=4.0, models=catalog, platform="win32"
    ) == ["cpu_a", "cpu_b"]

    # User visibility excludes hidden_models
    assert mm.visible_model_keys(
        show_cuda_models=False,
        max_vram_gb=4.0,
        hidden_models={"cpu_a"},
        models=catalog,
        platform="win32",
    ) == ["cpu_b"]

    # Fallback skips hidden default and picks remaining visible model
    assert mm.fallback_model_key(
        show_cuda_models=False,
        max_vram_gb=4.0,
        hidden_models={"cpu_a"},
        default_model="cpu_a",
        models=catalog,
        platform="win32",
    ) == "cpu_b"

    # If all hardware-visible models are hidden, fallback still picks a hardware-visible model
    assert mm.fallback_model_key(
        show_cuda_models=False,
        max_vram_gb=4.0,
        hidden_models={"cpu_a", "cpu_b"},
        default_model="cpu_a",
        models=catalog,
        platform="win32",
    ) == "cpu_a"


def test_delete_model_files_shared_dirs_and_faster_whisper(tmp_path: Path):
    shared_35 = tmp_path / "nemotron_35"
    shared_int4 = tmp_path / "nemotron_int4"
    exclusive_dir = tmp_path / "nemotron_en"
    fw_dir = tmp_path / "faster_whisper"

    catalog = {
        "n35_fp16": {
            "label": "N35 FP16",
            "engine": "sherpa_online_transducer",
            "local_dir": shared_35,
            "encoder": "encoder.fp16.onnx",
            "decoder": "decoder.fp16.onnx",
            "tokens": "tokens.txt",
        },
        "n35_int8": {
            "label": "N35 INT8",
            "engine": "sherpa_online_transducer",
            "local_dir": shared_35,
            "encoder": "encoder.int8.onnx",
            "decoder": "decoder.int8.onnx",
            "tokens": "tokens.txt",
        },
        "int4_cuda": {
            "label": "INT4 CUDA",
            "engine": "nemotron_onnx_streaming",
            "local_dir": shared_int4,
            "encoder": "encoder.onnx",
            "extra_files": ("encoder.onnx.data",),
        },
        "int4_cpu": {
            "label": "INT4 CPU",
            "engine": "nemotron_onnx_streaming",
            "local_dir": shared_int4,
            "encoder": "encoder.onnx",
            "extra_files": ("encoder.onnx.data",),
        },
        "exclusive": {
            "label": "Exclusive",
            "engine": "nemotron_onnx_streaming",
            "local_dir": exclusive_dir,
            "encoder": "fp16/encoder.onnx",
        },
        "whisper_turbo": {
            "label": "Whisper Turbo",
            "engine": "faster_whisper",
            "model_id": "large-v3-turbo",
            "local_dir": fw_dir,
        },
    }

    # Populate disk files
    shared_35.mkdir(parents=True)
    for fn, sz in (
        ("encoder.fp16.onnx", 100),
        ("decoder.fp16.onnx", 50),
        ("encoder.int8.onnx", 80),
        ("decoder.int8.onnx", 40),
        ("tokens.txt", 10),
    ):
        (shared_35 / fn).write_bytes(b"x" * sz)

    shared_int4.mkdir(parents=True)
    (shared_int4 / "encoder.onnx").write_bytes(b"a" * 20)
    (shared_int4 / "encoder.onnx.data").write_bytes(b"b" * 200)

    (exclusive_dir / "fp16").mkdir(parents=True)
    (exclusive_dir / "fp16" / "encoder.onnx").write_bytes(b"c" * 300)
    (exclusive_dir / ".cache" / "huggingface").mkdir(parents=True)
    (exclusive_dir / ".cache" / "huggingface" / "meta").write_bytes(b"m")

    turbo_cache = fw_dir / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo" / "snapshots" / "rev1"
    turbo_cache.mkdir(parents=True)
    (turbo_cache / "model.bin").write_bytes(b"w" * 500)
    other_fw = fw_dir / "models--Systran--faster-whisper-tiny" / "snapshots" / "rev1"
    other_fw.mkdir(parents=True)
    (other_fw / "model.bin").write_bytes(b"t" * 50)

    # 1. Shared dir with distinct weights: deleting n35_fp16 keeps n35_int8 & tokens.txt
    assert mm.model_disk_usage("n35_fp16", catalog) == (True, 160)
    res1 = mm.delete_model_files("n35_fp16", models=catalog, protected_model_keys={"n35_int8"})
    assert res1["deleted_bytes"] == 150
    assert not (shared_35 / "encoder.fp16.onnx").exists()
    assert not (shared_35 / "decoder.fp16.onnx").exists()
    assert (shared_35 / "encoder.int8.onnx").exists()
    assert (shared_35 / "tokens.txt").exists()
    # n35_fp16 should now report not downloaded even though shared tokens.txt remains
    assert mm.model_disk_usage("n35_fp16", catalog) == (False, 0)

    # Deleting n35_int8 next cleans up everything including shared_35 folder
    res2 = mm.delete_model_files("n35_int8", models=catalog, protected_model_keys=set())
    assert res2["deleted_bytes"] == 130
    assert not shared_35.exists()

    # 2. Identical shared files: protected when sibling is visible, deleted when not
    res3 = mm.delete_model_files("int4_cuda", models=catalog, protected_model_keys={"int4_cpu"})
    assert res3["deleted_bytes"] == 0
    assert res3["kept_shared_by"] == ["int4_cpu"]
    assert (shared_int4 / "encoder.onnx.data").exists()

    res4 = mm.delete_model_files("int4_cuda", models=catalog, protected_model_keys=set())
    assert res4["deleted_bytes"] == 220
    assert not shared_int4.exists()

    # 3. Exclusive directory removed cleanly
    res5 = mm.delete_model_files("exclusive", models=catalog, protected_model_keys=set())
    assert res5["deleted_bytes"] == 300
    assert not exclusive_dir.exists()

    # 4. faster_whisper deletes only its own repo cache dir and preserves sibling whisper models
    assert mm.model_disk_usage("whisper_turbo", catalog) == (True, 500)
    res6 = mm.delete_model_files("whisper_turbo", models=catalog, protected_model_keys=set())
    assert res6["deleted_bytes"] == 500
    assert not (fw_dir / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo").exists()
    assert (other_fw / "model.bin").exists()
    assert mm.model_disk_usage("whisper_turbo", catalog) == (False, 0)


def test_kotoba_whisper_bilingual_manifest_and_language_compatibility():
    from core.model_languages import (
        check_dictionary_language_compatibility,
        get_model_languages,
    )

    fp16 = mm.USER_MODELS["kotoba_whisper_bilingual_fp16"]
    int8 = mm.USER_MODELS["kotoba_whisper_bilingual_int8"]

    assert fp16["engine"] == "whisper_onnx"
    assert fp16["repo_id"] == "onnx-community/kotoba-whisper-bilingual-v1.0-ONNX"
    assert fp16["provider"] == "cuda"
    assert fp16["min_vram_gb"] == 4.0
    assert fp16["encoder"] == "onnx/encoder_model_fp16.onnx"
    assert fp16["decoder"] == "onnx/decoder_model_merged_fp16.onnx"

    assert int8["engine"] == "whisper_onnx"
    assert int8["repo_id"] == fp16["repo_id"]
    assert int8["local_dir"] == fp16["local_dir"]
    assert int8["provider"] == "cuda"
    assert int8["min_vram_gb"] == 2.0
    assert int8["encoder"] == "onnx/encoder_model_int8.onnx"
    assert int8["decoder"] == "onnx/decoder_model_merged_int8.onnx"

    assert get_model_languages(fp16) == ["auto", "ja", "en"]
    assert get_model_languages(int8) == ["auto", "ja", "en"]

    # Dictionary compatibility: ja & en allowed, es warns
    assert check_dictionary_language_compatibility("ja", int8, "auto") is None
    assert check_dictionary_language_compatibility("en", int8, "auto") is None
    warn_es = check_dictionary_language_compatibility("es", int8, "auto")
    assert warn_es is not None and "not supported" in warn_es


def test_model_translation_capabilities():
    # 1. ASR-only Nemotron models cannot translate
    for key in ("nemotron_35_fp16", "nemotron_35_int8", "nemotron_en_int4_cpu"):
        info = mm.model_translation_info(key)
        assert info == {
            "capable": False,
            "mode": "none",
            "one_way": False,
            "bidirectional": False,
            "directions": [],
            "target_languages": [],
            "language_token_role": "",
        }
        assert mm.can_model_translate(key) is False
        assert mm.can_model_translate_to(key, "en", "ja") is False

    # 2. Whisper Large v3 Turbo: one-way (* -> en) only
    w_info = mm.model_translation_info("whisper_turbo_fp16")
    assert w_info["capable"] is True
    assert w_info["mode"] == "one_way"
    assert w_info["one_way"] is True
    assert w_info["bidirectional"] is False
    assert w_info["directions"] == [{"source": "*", "target": "en"}]
    assert w_info["target_languages"] == ["en"]
    assert w_info["language_token_role"] == "source"
    assert mm.can_model_translate("whisper_turbo_fp16") is True
    assert mm.can_model_translate_to("whisper_turbo_fp16", "en", "ja") is True
    assert mm.can_model_translate_to("whisper_turbo_fp16", "en", "*") is True
    assert mm.can_model_translate_to("whisper_turbo_fp16", "ja", "en") is False
    assert mm.can_model_translate_to("whisper_turbo_fp16", "en", "en") is False

    # 3. Kotoba Whisper Bilingual: bidirectional (ja <-> en)
    for key in ("kotoba_whisper_bilingual_fp16", "kotoba_whisper_bilingual_int8"):
        k_info = mm.model_translation_info(key)
        assert k_info["capable"] is True
        assert k_info["mode"] == "bidirectional"
        assert k_info["one_way"] is False
        assert k_info["bidirectional"] is True
        assert k_info["directions"] == [
            {"source": "ja", "target": "en"},
            {"source": "en", "target": "ja"},
        ]
        assert k_info["target_languages"] == ["en", "ja"]
        assert k_info["language_token_role"] == "target"
        assert mm.can_model_translate(key) is True
        assert mm.can_model_translate_to(key, "en", "ja") is True
        assert mm.can_model_translate_to(key, "ja", "en") is True
        assert mm.can_model_translate_to(key, "en", "jp") is True
        assert mm.can_model_translate_to(key, "ja", "en-US") is True
        assert mm.can_model_translate_to(key, "fr", "en") is False
        assert mm.can_model_translate_to(key, "ja", "ja") is False

    # 4. Synthetic one-way non-English translation model (en -> ja only)
    custom_catalog = {
        "en_to_ja_only": {
            "label": "EN->JA Only",
            "translation": {
                "directions": ({"source": "en", "target": "ja"},),
                "language_token_role": "target",
            },
        }
    }
    c_info = mm.model_translation_info("en_to_ja_only", models=custom_catalog)
    assert c_info["capable"] is True
    assert c_info["mode"] == "one_way"
    assert c_info["one_way"] is True
    assert c_info["bidirectional"] is False
    assert c_info["target_languages"] == ["ja"]
    assert mm.can_model_translate_to("en_to_ja_only", "ja", "en", models=custom_catalog) is True
    assert mm.can_model_translate_to("en_to_ja_only", "en", "ja", models=custom_catalog) is False
    assert mm.can_model_translate_to("en_to_ja_only", "ja", "fr", models=custom_catalog) is False


def test_kotoba_shared_dir_deletion_preserves_sibling_weights(tmp_path: Path):
    shared_dir = tmp_path / "kotoba_whisper_bilingual_v1"
    (shared_dir / "onnx").mkdir(parents=True)
    for rel, sz in (
        ("onnx/encoder_model_fp16.onnx", 400),
        ("onnx/decoder_model_merged_fp16.onnx", 100),
        ("onnx/encoder_model_int8.onnx", 200),
        ("onnx/decoder_model_merged_int8.onnx", 80),
        ("tokenizer.json", 20),
        ("config.json", 10),
        ("generation_config.json", 10),
        ("preprocessor_config.json", 10),
    ):
        (shared_dir / rel).write_bytes(b"k" * sz)

    catalog = {
        "kotoba_fp16": {
            **mm.USER_MODELS["kotoba_whisper_bilingual_fp16"],
            "local_dir": shared_dir,
        },
        "kotoba_int8": {
            **mm.USER_MODELS["kotoba_whisper_bilingual_int8"],
            "local_dir": shared_dir,
        },
    }

    assert mm.model_disk_usage("kotoba_fp16", catalog) == (True, 550)
    res_fp16 = mm.delete_model_files("kotoba_fp16", models=catalog, protected_model_keys={"kotoba_int8"})
    assert res_fp16["deleted_bytes"] == 500
    assert not (shared_dir / "onnx/encoder_model_fp16.onnx").exists()
    assert not (shared_dir / "onnx/decoder_model_merged_fp16.onnx").exists()
    assert (shared_dir / "onnx/encoder_model_int8.onnx").exists()
    assert (shared_dir / "tokenizer.json").exists()
    assert (shared_dir / "generation_config.json").exists()
    assert mm.model_disk_usage("kotoba_fp16", catalog) == (False, 0)

    res_int8 = mm.delete_model_files("kotoba_int8", models=catalog, protected_model_keys=set())
    assert res_int8["deleted_bytes"] == 330
    assert not shared_dir.exists()

