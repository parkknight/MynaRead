from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from core import audio_pipeline
from core.model_manifest import USER_MODELS
from core.whisper_onnx_backend import (
    ASR_SAMPLE_RATE,
    WhisperOnnxBackend,
    WhisperTokenizer,
    _has_repetition_loop,
    _trim_repetition_loop,
    build_whisper_mel_filters,
    compute_whisper_log_mel,
)


def _write_fake_tokenizer_json(path: Path) -> None:
    # Minimal Whisper-compatible tokenizer.json supporting both `tokenizers` and fallback
    data = {
        "version": "1.0",
        "added_tokens": [
            {"id": 50257, "content": "<|endoftext|>", "special": True},
            {"id": 50258, "content": "<|startoftranscript|>", "special": True},
            {"id": 50259, "content": "<|en|>", "special": True},
            {"id": 50266, "content": "<|ja|>", "special": True},
            {"id": 50359, "content": "<|translate|>", "special": True},
            {"id": 50360, "content": "<|transcribe|>", "special": True},
            {"id": 50363, "content": "<|nospeech|>", "special": True},
            {"id": 50364, "content": "<|notimestamps|>", "special": True},
            {"id": 50365, "content": "<|0.00|>", "special": True},
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "Hello": 100,
                "Ġworld": 101,
                "!": 102,
                # UTF-8 bytes for "こんにちは" mapped via GPT-2 byte-to-unicode
                "ãģĵ": 200,
                "ãĤĵ": 201,
                "ãģ«": 202,
                "ãģ¡": 203,
                "ãģ¯": 204,
            },
            "merges": [],
        },
    }
    path.write_text(json.dumps(data), encoding="utf-8")


class _FakeEncoderSession:
    def __init__(self, hidden_dim: int = 8) -> None:
        self.hidden_dim = hidden_dim
        self.calls: list[dict[str, np.ndarray]] = []

    def get_inputs(self) -> list[Any]:
        return [SimpleNamespace(name="input_features", type="tensor(float)")]

    def run(self, _out_names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append(feed)
        return [np.ones((1, 4, self.hidden_dim), dtype=np.float32)]


class _FakeMergedDecoderSession:
    """
    Simulates HuggingFace Optimum merged Whisper decoder with KV cache:
    - Records every step's `input_ids`, `use_cache_branch`, and encoder KV shapes.
    - Returns empty `present.0.encoder.*` on `use_cache_branch=True` steps (matching Optimum).
    """

    def __init__(
        self,
        *,
        vocab_size: int = 50400,
        detected_lang_id: int = 50266,
        generated_tokens: list[int] = (100, 101, 102, 50257),
        branch_tokens: dict[int, list[int]] | None = None,
        high_nospeech: bool = False,
        num_heads: int = 2,
        head_dim: int = 4,
    ) -> None:
        self.vocab_size = vocab_size
        self.detected_lang_id = detected_lang_id
        self.generated_tokens = list(generated_tokens)
        self.branch_tokens = {k: list(v) for k, v in (branch_tokens or {}).items()}
        self.high_nospeech = high_nospeech
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.step_records: list[dict[str, Any]] = []
        self._gen_idx = 0
        self._active_tokens: list[int] = list(self.generated_tokens)

    def get_inputs(self) -> list[Any]:
        return [
            SimpleNamespace(name="input_ids", type="tensor(int64)"),
            SimpleNamespace(name="encoder_hidden_states", type="tensor(float)"),
            SimpleNamespace(name="use_cache_branch", type="tensor(bool)"),
            SimpleNamespace(name="past_key_values.0.decoder.key", type="tensor(float)"),
            SimpleNamespace(name="past_key_values.0.decoder.value", type="tensor(float)"),
            SimpleNamespace(name="past_key_values.0.encoder.key", type="tensor(float)"),
            SimpleNamespace(name="past_key_values.0.encoder.value", type="tensor(float)"),
        ]

    def get_outputs(self) -> list[Any]:
        return [
            SimpleNamespace(name="logits"),
            SimpleNamespace(name="present.0.decoder.key"),
            SimpleNamespace(name="present.0.decoder.value"),
            SimpleNamespace(name="present.0.encoder.key"),
            SimpleNamespace(name="present.0.encoder.value"),
        ]

    def run(self, _out_names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        ids = feed["input_ids"]
        use_cache = bool(feed["use_cache_branch"][0])
        past_enc_k = feed["past_key_values.0.encoder.key"]
        past_dec_k = feed["past_key_values.0.decoder.key"]

        self.step_records.append(
            {
                "input_ids": ids[0].tolist(),
                "use_cache": use_cache,
                "past_enc_len": int(past_enc_k.shape[2]),
                "past_dec_len": int(past_dec_k.shape[2]),
            }
        )

        seq_len = int(ids.shape[1])
        logits = np.full((1, seq_len, self.vocab_size), -20.0, dtype=np.float32)

        if self.high_nospeech and not use_cache:
            logits[0, 0, 50363] = 30.0
            logits[0, -1, 50363] = 30.0
        elif not use_cache and seq_len == 1 and int(ids[0, 0]) == 50258:
            # Language detection step after <|startoftranscript|>
            logits[0, 0, self.detected_lang_id] = 15.0
        elif seq_len == 1 and int(ids[0, 0]) in (50259, 50266, 50359, 50360):
            # Intermediate prompt token feeding before <|notimestamps|>
            tok_in = int(ids[0, 0])
            if tok_in in self.branch_tokens:
                self._active_tokens = self.branch_tokens[tok_in]
                self._gen_idx = 0
            logits[0, 0, 50364] = 5.0
        else:
            # Decoding step (after full prefix prefill or after <|notimestamps|> / prev token)
            if not use_cache and seq_len >= 3:
                task_tok = int(ids[0, 2])
                if task_tok in self.branch_tokens:
                    self._active_tokens = self.branch_tokens[task_tok]
                    self._gen_idx = 0
            tok = (
                self._active_tokens[self._gen_idx]
                if self._gen_idx < len(self._active_tokens)
                else 50257
            )
            self._gen_idx += 1
            logits[0, -1, tok] = 15.0

        new_dec_len = (int(past_dec_k.shape[2]) if use_cache else 0) + seq_len
        dec_k = np.ones((1, self.num_heads, new_dec_len, self.head_dim), dtype=np.float32)
        dec_v = np.ones((1, self.num_heads, new_dec_len, self.head_dim), dtype=np.float32)

        if use_cache:
            # Simulate Optimum merged graph returning empty encoder KV on cached steps
            enc_k = np.empty((1, self.num_heads, 0, self.head_dim), dtype=np.float32)
            enc_v = np.empty((1, self.num_heads, 0, self.head_dim), dtype=np.float32)
        else:
            enc_k = np.ones((1, self.num_heads, 4, self.head_dim), dtype=np.float32)
            enc_v = np.ones((1, self.num_heads, 4, self.head_dim), dtype=np.float32)

        return [logits, dec_k, dec_v, enc_k, enc_v]


def _make_wired_backend(
    tmp_path: Path,
    *,
    cfg_overrides: dict[str, Any] | None = None,
    decoder_kwargs: dict[str, Any] | None = None,
) -> tuple[WhisperOnnxBackend, _FakeEncoderSession, _FakeMergedDecoderSession]:
    tok_path = tmp_path / "tokenizer.json"
    _write_fake_tokenizer_json(tok_path)

    cfg = dict(USER_MODELS["kotoba_whisper_bilingual_int8"])
    cfg["local_dir"] = tmp_path
    if cfg_overrides:
        cfg.update(cfg_overrides)

    backend = WhisperOnnxBackend(cfg)
    backend.tokenizer = WhisperTokenizer(tok_path)
    backend.tokenizer._hf_tokenizer = None  # deterministically exercise pure-Python decoder
    backend.mel_filters = build_whisper_mel_filters(128)
    backend.decoder_layers = 1
    backend.decoder_heads = 2
    backend.head_dim = 4
    backend.max_length = 32

    enc = _FakeEncoderSession(hidden_dim=8)
    dec = _FakeMergedDecoderSession(**(decoder_kwargs or {}))
    backend.encoder_sess = enc
    backend.decoder_sess = dec
    backend._inspect_sessions()
    backend.reset_stream()
    return backend, enc, dec


def test_whisper_log_mel_shape_and_numerical_parity():
    mf = build_whisper_mel_filters(128)
    assert mf.shape == (128, 201)
    assert mf.dtype == np.float32
    assert np.isfinite(mf).all()

    t = np.arange(ASR_SAMPLE_RATE, dtype=np.float32) / ASR_SAMPLE_RATE
    audio = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    mel = compute_whisper_log_mel(audio, mf)
    assert mel.shape == (1, 128, 3000)
    assert mel.dtype == np.float32
    assert np.isfinite(mel).all()

    # If faster-whisper is installed in this env, confirm near-exact parity
    try:
        from faster_whisper.feature_extractor import FeatureExtractor
    except ImportError:
        return
    fe = FeatureExtractor(feature_size=128)
    ref = fe(np.pad(audio, (0, 480000 - audio.size)))[:, :3000]
    assert float(np.max(np.abs(ref - mel[0]))) < 1e-5


def test_whisper_tokenizer_pure_python_fallback_decodes_ascii_and_japanese(tmp_path: Path):
    tok_path = tmp_path / "tokenizer.json"
    _write_fake_tokenizer_json(tok_path)
    tok = WhisperTokenizer(tok_path)
    tok._hf_tokenizer = None  # force pure-Python GPT-2 byte-level fallback

    assert tok.token_id("<|ja|>") == 50266
    assert tok.token_id("<|en|>") == 50259
    assert tok.token_id("<|translate|>") == 50359
    assert tok.decode([50258, 100, 101, 102, 50257]) == "Hello world!"
    assert tok.decode([200, 201, 202, 203, 204]) == "こんにちは"


def test_explicit_language_transcribe_and_kv_cache_preservation(tmp_path: Path):
    backend, enc, dec = _make_wired_backend(
        tmp_path,
        cfg_overrides={"language": "ja", "task": "transcribe"},
        decoder_kwargs={"generated_tokens": [200, 201, 202, 203, 204, 50257]},
    )

    audio = np.full(ASR_SAMPLE_RATE, 0.2, dtype=np.float32)
    backend.accept_audio(audio)
    text = backend.finish_utterance()

    assert text == "こんにちは"
    assert len(enc.calls) == 1
    assert enc.calls[0]["input_features"].shape == (1, 128, 3000)

    # Step 0 prefill: [sot, <|ja|>, <|transcribe|>, <|notimestamps|>]
    assert dec.step_records[0]["use_cache"] is False
    assert dec.step_records[0]["input_ids"] == [50258, 50266, 50360, 50364]
    assert dec.step_records[0]["past_enc_len"] == 0

    # Subsequent cached steps reuse Step-0 encoder KV (length 4) even though mock returns empty
    for idx, rec in enumerate(dec.step_records[1:], start=1):
        assert rec["use_cache"] is True
        assert rec["past_enc_len"] == 4
        assert rec["past_dec_len"] == 4 + (idx - 1)


def test_kotoba_bidirectional_translate_explicit_and_auto(tmp_path: Path):
    audio = np.full(ASR_SAMPLE_RATE, 0.2, dtype=np.float32)

    # 1. Explicit target language 'en' + task 'translate' => JA audio -> EN text
    backend_ja_en, _, dec_ja_en = _make_wired_backend(
        tmp_path,
        cfg_overrides={"language": "en", "task": "translate"},
        decoder_kwargs={"generated_tokens": [100, 101, 102, 50257]},
    )
    backend_ja_en.accept_audio(audio)
    assert backend_ja_en.finish_utterance() == "Hello world!"
    assert dec_ja_en.step_records[0]["input_ids"] == [50258, 50259, 50359, 50364]

    # 2. Explicit target language 'ja' + task 'translate' => EN audio -> JA text
    backend_en_ja, _, dec_en_ja = _make_wired_backend(
        tmp_path,
        cfg_overrides={"language": "ja", "task": "translate"},
        decoder_kwargs={"generated_tokens": [200, 201, 202, 203, 204, 50257]},
    )
    backend_en_ja.accept_audio(audio)
    assert backend_en_ja.finish_utterance() == "こんにちは"
    assert dec_en_ja.step_records[0]["input_ids"] == [50258, 50266, 50359, 50364]

    # 3. Auto language detection + translate: detects JA (50266) -> flips prompt target to EN (50259)
    backend_auto_ja, _, dec_auto_ja = _make_wired_backend(
        tmp_path,
        cfg_overrides={"language": "auto", "task": "translate"},
        decoder_kwargs={"detected_lang_id": 50266, "generated_tokens": [100, 101, 50257]},
    )
    backend_auto_ja.accept_audio(audio)
    assert backend_auto_ja.finish_utterance() == "Hello world"
    prompt_ids = [r["input_ids"][0] for r in dec_auto_ja.step_records[:4]]
    assert prompt_ids == [50258, 50259, 50359, 50364]

    # 4. Auto language detection + translate: detects EN (50259) -> flips prompt target to JA (50266)
    backend_auto_en, _, dec_auto_en = _make_wired_backend(
        tmp_path,
        cfg_overrides={"language": "auto", "task": "translate"},
        decoder_kwargs={"detected_lang_id": 50259, "generated_tokens": [200, 201, 202, 203, 204, 50257]},
    )
    backend_auto_en.accept_audio(audio)
    assert backend_auto_en.finish_utterance() == "こんにちは"
    prompt_ids_en = [r["input_ids"][0] for r in dec_auto_en.step_records[:4]]
    assert prompt_ids_en == [50258, 50266, 50359, 50364]


def test_nospeech_gating_repetition_guard_and_unload(tmp_path: Path):
    audio = np.full(ASR_SAMPLE_RATE, 0.2, dtype=np.float32)

    # High no_speech probability suppresses output immediately
    backend_ns, _, dec_ns = _make_wired_backend(
        tmp_path,
        cfg_overrides={"language": "en", "task": "transcribe"},
        decoder_kwargs={"high_nospeech": True},
    )
    backend_ns.accept_audio(audio)
    assert backend_ns.finish_utterance() == ""
    assert len(dec_ns.step_records) == 1

    # Repetition loop helper & cutoff
    assert _has_repetition_loop([100, 101, 100, 101, 100, 101]) is True
    assert _trim_repetition_loop([100, 101, 100, 101, 100, 101]) == [100, 101]

    backend_rep, _, _ = _make_wired_backend(
        tmp_path,
        cfg_overrides={"language": "en", "task": "transcribe"},
        decoder_kwargs={"generated_tokens": [100, 101] * 10},
    )
    backend_rep.accept_audio(audio)
    assert backend_rep.finish_utterance() == "Hello world"

    # Unload releases sessions cleanly
    backend_rep.unload()
    assert backend_rep.encoder_sess is None
    assert backend_rep.decoder_sess is None
    assert backend_rep.tokenizer is None


def test_build_backend_constructs_whisper_onnx():
    cfg = {**USER_MODELS["kotoba_whisper_bilingual_int8"], "language": "ja"}
    backend = audio_pipeline.build_backend(cfg)
    assert isinstance(backend, WhisperOnnxBackend)
    assert backend.language == "ja"
    assert backend.translation_info["bidirectional"] is True
    assert backend.translation_info["language_token_role"] == "target"


def test_kotoba_dual_output_translation_reuses_encoder_and_handles_same_language(tmp_path: Path):
    audio = np.full(ASR_SAMPLE_RATE, 0.2, dtype=np.float32)

    # 1. Explicit source 'ja' + target 'en': encoder runs ONCE, decoder runs transcribe(ja) + translate(en)
    b1, enc1, dec1 = _make_wired_backend(
        tmp_path,
        cfg_overrides={"language": "ja"},
        decoder_kwargs={
            "branch_tokens": {
                50360: [200, 201, 202, 203, 204, 50257],  # transcribe -> こんにちは
                50359: [100, 101, 102, 50257],            # translate  -> Hello world!
            }
        },
    )
    b1.set_translation(True, "en")
    b1.accept_audio(audio)
    out1 = b1.finish_utterance()
    assert out1 == "Hello world!"
    assert b1.last_original_text == "こんにちは"
    assert len(enc1.calls) == 1
    prefills = [r["input_ids"] for r in dec1.step_records if not r["use_cache"]]
    assert prefills == [
        [50258, 50266, 50360, 50364],  # Branch 1: transcribe JA
        [50258, 50259, 50359, 50364],  # Branch 2: translate -> EN
    ]

    # 2. Auto source detection: detects JA while target is EN -> emits both languages
    b2, enc2, _ = _make_wired_backend(
        tmp_path,
        cfg_overrides={"language": "auto"},
        decoder_kwargs={
            "detected_lang_id": 50266,  # JA
            "branch_tokens": {
                50360: [200, 201, 202, 203, 204, 50257],
                50359: [100, 101, 102, 50257],
            },
        },
    )
    b2.set_translation(True, "en")
    b2.accept_audio(audio)
    assert b2.finish_utterance() == "Hello world!"
    assert b2.last_original_text == "こんにちは"
    assert len(enc2.calls) == 1

    # 3. Auto source detection: detects EN while target is EN -> skips redundant translate pass
    b3, enc3, dec3 = _make_wired_backend(
        tmp_path,
        cfg_overrides={"language": "auto"},
        decoder_kwargs={
            "detected_lang_id": 50259,  # EN
            "branch_tokens": {
                50360: [100, 101, 102, 50257],
                50359: [200, 201, 202, 203, 204, 50257],
            },
        },
    )
    b3.set_translation(True, "en")
    b3.accept_audio(audio)
    assert b3.finish_utterance() == "Hello world!"
    assert b3.last_original_text == ""
    assert len(enc3.calls) == 1
    assert not any(50359 in r["input_ids"] for r in dec3.step_records)

    # 4. Explicit same-language (input='en', target='en') -> single-pass transcribe, no original_text
    b4, enc4, dec4 = _make_wired_backend(
        tmp_path,
        cfg_overrides={"language": "en"},
        decoder_kwargs={
            "branch_tokens": {
                50360: [100, 101, 102, 50257],
                50359: [200, 201, 202, 203, 204, 50257],
            }
        },
    )
    b4.set_translation(True, "en")
    b4.accept_audio(audio)
    assert b4.finish_utterance() == "Hello world!"
    assert b4.last_original_text == ""
    assert len(enc4.calls) == 1
    assert dec4.step_records[0]["input_ids"] == [50258, 50259, 50360, 50364]
