from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from core import faster_whisper_backend as fwb
from core import whisper_common as wc
from core import whisper_onnx_backend as wob


def test_shared_regex_patterns_and_normalization():
    # PURE_TAG_RE matches punctuation / music tags only, never words
    assert wc.PURE_TAG_RE.match("  ♪ ♫ ... [] ()  ") is not None
    assert wc.PURE_TAG_RE.match("Hello") is None

    # HARD_PHANTOM_RE matches universal attribution phantoms, never empty or normal speech
    assert wc.HARD_PHANTOM_RE.match("") is None
    assert wc.HARD_PHANTOM_RE.match("Hello world") is None
    for phrase in (
        "by. h",
        "By H.",
        "Subtitles by Amara.org",
        "Transcribed by Jane Doe",
        "Captions by Team",
        "amara.org.",
    ):
        assert wc.HARD_PHANTOM_RE.match(phrase) is not None, phrase

    # Outro phrases belong in backend-specific SOFT_PHANTOM_RE, not shared HARD_PHANTOM_RE
    assert wc.HARD_PHANTOM_RE.match("Thanks for watching!") is None
    assert wc.HARD_PHANTOM_RE.match("ご視聴ありがとうございました。") is None

    # NORM_RE / _NORM_RE / normalize_text_for_echo
    assert wc.NORM_RE is wc._NORM_RE
    assert wc.normalize_text_for_echo("  Hello,   WORLD!!  ") == "hello world"

    # normalize_whisper_task
    assert wc.normalize_whisper_task("translate") == "translate"
    assert wc.normalize_whisper_task("  TRANSLATE ") == "translate"
    assert wc.normalize_whisper_task("transcribe") == "transcribe"
    assert wc.normalize_whisper_task("") == "transcribe"
    assert wc.normalize_whisper_task(None) == "transcribe"


def test_backend_specific_phantoms_stay_isolated():
    # whisper_onnx_backend keeps its own SOFT_PHANTOM_RE & EXACT_PHANTOMS
    assert wob.SOFT_PHANTOM_RE.match("") is None
    assert wob.SOFT_PHANTOM_RE.match("Hello world") is None
    assert wob.SOFT_PHANTOM_RE.match("Thank you.") is None
    assert wob.SOFT_PHANTOM_RE.match("お疲れ様でした。") is None
    for soft_phrase in (
        "ご視聴ありがとうございました。",
        "次の動画でお会いしましょう。",
        "チャンネル登録よろしくお願いします！",
        "다음 영상에서 만나요~",
        "Thanks for watching!",
        "Please like and subscribe!",
    ):
        assert wob.SOFT_PHANTOM_RE.match(soft_phrase) is not None, soft_phrase

    # Soft phantom passes on clear speech (low no_speech_prob) and rejects on elevated no_speech_prob
    assert (
        wc.should_reject_whisper_segment(
            "Thanks for watching!",
            no_speech_prob=0.10,
            soft_phantom_re=wob.SOFT_PHANTOM_RE,
        )
        is False
    )
    assert (
        wc.should_reject_whisper_segment(
            "Thanks for watching!",
            no_speech_prob=0.45,
            soft_phantom_re=wob.SOFT_PHANTOM_RE,
        )
        is True
    )

    # Exact phantoms are supplied by the backend
    assert wc.is_hard_phantom("次回予告") is False
    assert wc.is_hard_phantom("次回予告", exact_phantoms=wob.EXACT_PHANTOMS) is True
    assert wc.is_hard_phantom("次回予告", exact_phantoms=fwb._EXACT_PHANTOMS) is True


def test_echo_helpers_and_audio_gate_and_buffer():
    assert wc.is_prompt_echo("The quick brown fox.", "the quick brown fox") is True
    assert wc.is_prompt_echo("quick brown fox jumps", "The quick brown fox jumps over") is True
    assert wc.is_prompt_echo("Hello", "Hello world today") is False

    assert wc.is_hotword_echo("Sakura", "Sakura, Tokyo", {"sakura", "tokyo"}, 0.40, -0.2) is True
    assert wc.is_hotword_echo("Sakura", "Sakura, Tokyo", {"sakura", "tokyo"}, 0.10, -0.2) is False

    quiet = np.full(wc.ASR_SAMPLE_RATE, 0.0001, dtype=np.float32)
    loud = np.full(wc.ASR_SAMPLE_RATE, 0.1, dtype=np.float32)
    short = np.full(100, 0.1, dtype=np.float32)
    assert wc.audio_passes_gate(quiet, min_sec=0.5, min_rms=0.003) is False
    assert wc.audio_passes_gate(short, min_sec=0.5, min_rms=0.003) is False
    assert wc.audio_passes_gate(loud, min_sec=0.5, min_rms=0.003) is True

    buf = wc.WhisperAudioBuffer()
    buf.mark_partial_done(now=100.0)
    buf.append(loud)
    assert buf.has_audio is True
    assert buf.total_samples == wc.ASR_SAMPLE_RATE

    # Too soon -> throttled
    assert buf.ready_for_partial(interval_sec=2.0, min_sec=0.5, min_new_sec=0.25, now=101.0) is None
    # After interval -> returns concatenated audio
    part = buf.ready_for_partial(interval_sec=2.0, min_sec=0.5, min_new_sec=0.25, now=102.5)
    assert part is not None and part.shape == (wc.ASR_SAMPLE_RATE,)
    buf.mark_partial_done(now=102.5)
    # No new audio yet -> throttled even after interval
    assert buf.ready_for_partial(interval_sec=2.0, min_sec=0.5, min_new_sec=0.25, now=105.0) is None

    consumed = buf.consume()
    assert consumed.shape == (wc.ASR_SAMPLE_RATE,)
    assert buf.has_audio is False
    assert buf.total_samples == 0


def test_faster_whisper_backend_filters_via_whisper_common():
    class _FakeModel:
        def __init__(self, segments: list[Any]) -> None:
            self._segments = segments
            self.last_kwargs: dict[str, Any] = {}

        def transcribe(self, _audio: np.ndarray, **kwargs: Any):
            self.last_kwargs = kwargs
            return self._segments, SimpleNamespace()

    backend = fwb.FasterWhisperBackend({"provider": "cpu", "task": "translate"})
    assert backend.task == "translate"

    segs = [
        SimpleNamespace(text="Subtitles by Amara.org", no_speech_prob=0.05, avg_logprob=-0.1, compression_ratio=1.0),
        SimpleNamespace(text="♪ ♫", no_speech_prob=0.05, avg_logprob=-0.1, compression_ratio=1.0),
        SimpleNamespace(text="次回予告", no_speech_prob=0.05, avg_logprob=-0.1, compression_ratio=1.0),
        SimpleNamespace(text="Thanks for watching!", no_speech_prob=0.45, avg_logprob=-0.2, compression_ratio=1.0),
        SimpleNamespace(text="ご視聴ありがとうございました。", no_speech_prob=0.05, avg_logprob=-0.70, compression_ratio=1.0),
        SimpleNamespace(text="Real spoken line.", no_speech_prob=0.10, avg_logprob=-0.2, compression_ratio=1.2),
        SimpleNamespace(text="Thanks for watching!", no_speech_prob=0.05, avg_logprob=-0.1, compression_ratio=1.0),
    ]
    fake_model = _FakeModel(segs)
    backend.model = fake_model

    audio = np.full(wc.ASR_SAMPLE_RATE, 0.2, dtype=np.float32)
    backend.accept_audio(audio)
    out = backend.finish_utterance()
    assert out == "Real spoken line. Thanks for watching!"
    assert fake_model.last_kwargs["task"] == "translate"


def test_whisper_onnx_backend_filters_hard_and_soft_phantoms(tmp_path):
    from tests.test_whisper_onnx import _make_wired_backend

    audio = np.full(wc.ASR_SAMPLE_RATE, 0.2, dtype=np.float32)

    # 1. Shared hard phantom ("amara.org.") is always rejected
    b_hard, _, _ = _make_wired_backend(
        tmp_path,
        cfg_overrides={"language": "en", "task": "transcribe"},
        decoder_kwargs={"generated_tokens": [300, 50257]},
    )
    b_hard.tokenizer.id_to_token[300] = "amara.org."
    b_hard.accept_audio(audio)
    assert b_hard.finish_utterance() == ""

    # 2. Backend-specific SOFT_PHANTOM_RE ("Thanks for watching!") passes on clear speech
    #    (low no_speech_prob) and is rejected when no_speech_prob > 0.30
    b_soft_clear, _, _ = _make_wired_backend(
        tmp_path,
        cfg_overrides={"language": "en", "task": "transcribe"},
        decoder_kwargs={"generated_tokens": [301, 50257]},
    )
    b_soft_clear.tokenizer.id_to_token[301] = "ThanksĠforĠwatching!"
    b_soft_clear.accept_audio(audio)
    assert b_soft_clear.finish_utterance() == "Thanks for watching!"

    b_soft_noisy, _, _ = _make_wired_backend(
        tmp_path,
        cfg_overrides={"language": "en", "task": "transcribe"},
        decoder_kwargs={"generated_tokens": [301, 50257]},
    )
    b_soft_noisy.tokenizer.id_to_token[301] = "ThanksĠforĠwatching!"
    # Force moderate no_speech_prob (0.50: below 0.75 hard cutoff, above 0.30 soft cutoff)
    b_soft_noisy._softmax_prob = lambda _logits, _tid: 0.50  # type: ignore[method-assign]
    b_soft_noisy.accept_audio(audio)
    assert b_soft_noisy.finish_utterance() == ""


def test_faster_whisper_dual_translation_passes_and_same_language_skip():
    class _DualFakeModel:
        def __init__(self, detected_lang: str, orig_text: str, trans_text: str) -> None:
            self.detected_lang = detected_lang
            self.orig_text = orig_text
            self.trans_text = trans_text
            self.calls: list[dict[str, Any]] = []

        def transcribe(self, _audio: np.ndarray, **kwargs: Any):
            self.calls.append(dict(kwargs))
            text = self.trans_text if kwargs.get("task") == "translate" else self.orig_text
            seg = SimpleNamespace(
                text=text,
                no_speech_prob=0.05,
                avg_logprob=-0.1,
                compression_ratio=1.0,
            )
            return [seg], SimpleNamespace(language=self.detected_lang)

    audio = np.full(wc.ASR_SAMPLE_RATE, 0.2, dtype=np.float32)

    # 1. Auto-detected Japanese with translation ON -> Pass 1 transcribe + Pass 2 translate
    b1 = fwb.FasterWhisperBackend({"provider": "cpu", "language": "auto"})
    m1 = _DualFakeModel("ja", "こんにちは", "Hello")
    b1.model = m1
    b1.set_translation(True, "en")
    b1.accept_audio(audio)
    assert b1.finish_utterance() == "Hello"
    assert b1.last_original_text == "こんにちは"
    assert [c["task"] for c in m1.calls] == ["transcribe", "translate"]
    assert m1.calls[1]["language"] == "ja"

    # 2. Auto-detected English with translation ON -> skips Pass 2 translate
    b2 = fwb.FasterWhisperBackend({"provider": "cpu", "language": "auto"})
    m2 = _DualFakeModel("en", "Already English", "Should not run")
    b2.model = m2
    b2.set_translation(True, "en")
    b2.accept_audio(audio)
    assert b2.finish_utterance() == "Already English"
    assert b2.last_original_text == ""
    assert [c["task"] for c in m2.calls] == ["transcribe"]

    # 3. Explicit English input + English output -> single-pass transcribe
    b3 = fwb.FasterWhisperBackend({"provider": "cpu", "language": "en"})
    m3 = _DualFakeModel("en", "Explicit English", "Should not run")
    b3.model = m3
    b3.set_translation(True, "en")
    b3.accept_audio(audio)
    assert b3.finish_utterance() == "Explicit English"
    assert b3.last_original_text == ""
    assert [c["task"] for c in m3.calls] == ["transcribe"]

