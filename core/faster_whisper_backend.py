"""
Chunked faster-whisper (CTranslate2) ASR backend for MynaRead.
Streams throttled greedy partials and runs full beam-search final decoding
with anti-hallucination filters, live language switching, and optional
rolling initial_prompt conditioning (speech-only, cleared on silence/reset).
"""

from __future__ import annotations

import gc
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np

from core.model_languages import canonical_language_base, language_for_whisper
from core.whisper_common import (
    ASR_SAMPLE_RATE,
    DEFAULT_MIN_AUDIO_SEC,
    DEFAULT_MIN_RMS,
    WhisperAudioBuffer,
    audio_passes_gate,
    is_hotword_echo,
    is_prompt_echo,
    normalize_text_for_echo,
    normalize_whisper_task,
    should_reject_whisper_segment,
)

# Backend-specific phantom overrides (shared HARD_PHANTOM_RE & PURE_TAG_RE live in whisper_common)
# Short phrases that are legitimate in clear speech but common Whisper hallucinations
# when confidence is low or no_speech_prob is elevated.
_SOFT_PHANTOM_RE = re.compile(
    r"^(?:"
    # r"thank(?:s|\s+you)(?:\s+so\s+much)?[.!?…]*|"
    # r"(?:good)?bye[.!?…]*|"
    r"ご?視聴(?:いただき)?ありがとう(?:ございます|ございました)[。！？!?.…]*|"
    r"次の動画でお会いしましょう[。！？!?.…]*|"
    # r"お疲れ様でした[。！？!?.…]*|"
    r"チャンネル登録(?:よろしく)?お願いします[。！？!?.…]*|"
    r"다음\s*영상에서\s*만나요[.!?…~]*|"
    r"thank(?:s|\s+you)(?:\s+so\s+much)?\s+for\s+(?:watching|listening)[.!?…]*|"
    r"please\s+(?:like\s+and\s+)?subscribe[.!?…]*)$",
    re.IGNORECASE,
)

_LOWER_PHANTOM_RE: Optional[re.Pattern[str]] = None

_EXACT_PHANTOMS = frozenset({
    "次回予告",
})


class FasterWhisperBackend:
    """Whisper backend matching SherpaOnlineTransducerBackend's interface."""

    emit_partials: bool = True
    supports_hotwords: bool = True
    hotwords_format: str = "plain"

    def __init__(self, cfg: dict[str, Any], status_cb: Optional[Any] = None) -> None:
        self.cfg = cfg
        self.status_cb = status_cb
        self.model: Optional[Any] = None
        self.vocab: set[str] = set()

        self.model_id: str = str(cfg.get("model_id", "large-v3-turbo"))
        self.device: str = str(cfg.get("provider", "cuda")).lower()
        self.compute_type: str = str(
            cfg.get("compute_type", "float16" if self.device == "cuda" else "int8")
        )
        self.language: Optional[str] = language_for_whisper(cfg.get("language", "auto"))
        self.dual_translation: bool = bool(cfg.get("translation_enabled", False))
        self.task: str = (
            "translate"
            if self.dual_translation
            else normalize_whisper_task(cfg.get("task", "transcribe"))
        )
        self.target_language: str = (
            language_for_whisper(cfg.get("translation_target") or cfg.get("target_language"))
            or "en"
        )
        self.last_original_text: str = ""

        self.beam_size: int = int(cfg.get("beam_size", 5))
        self.min_audio_sec: float = float(cfg.get("min_audio_sec", DEFAULT_MIN_AUDIO_SEC))
        self.min_rms: float = float(cfg.get("min_rms", DEFAULT_MIN_RMS))

        # Live partial settings
        self.partial_interval_sec: float = float(cfg.get("partial_interval_sec", 2.0))
        self.partial_min_sec: float = float(cfg.get("partial_min_sec", 0.5))
        self.partial_min_new_sec: float = float(cfg.get("partial_min_new_sec", 0.25))
        self.partial_beam_size: int = int(cfg.get("partial_beam_size", 1))

        # Rolling initial_prompt settings (speech only; caller clears on silence/music)
        self.rolling_prompt_enabled: bool = bool(cfg.get("rolling_prompt_enabled", True))
        self.max_prompt_words: int = int(cfg.get("max_prompt_words", 18))
        self.prompt_min_sec: float = float(cfg.get("prompt_min_sec", 0.7))
        self._prompt_words: list[str] = []

        # Prompt-based hotwords (flat string, capped to share Whisper's ~224-token prompt budget)
        self.max_hotwords: int = int(cfg.get("max_hotwords", 30))
        self.max_hotwords_chars: int = int(cfg.get("max_hotwords_chars", 220))
        self._hotwords: Optional[str] = None
        self._hotword_norms: set[str] = set()

        self.download_root: Optional[Path] = (
            Path(cfg["local_dir"]) if cfg.get("local_dir") else None
        )

        self._audio_buf = WhisperAudioBuffer(sample_rate=ASR_SAMPLE_RATE)

    def load(self) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            ) from exc

        if self.download_root is not None:
            self.download_root.mkdir(parents=True, exist_ok=True)

        if self.status_cb:
            self.status_cb(f"Loading Whisper ({self.model_id}, {self.compute_type})...", "loading")

        kwargs: dict[str, Any] = {
            "device": self.device,
            "compute_type": self.compute_type,
        }
        if self.download_root is not None:
            kwargs["download_root"] = str(self.download_root)

        self.model = WhisperModel(self.model_id, **kwargs)
        self._hotwords = None
        self._hotword_norms.clear()
        self.clear_prompt()
        self.reset_stream()

    def set_language(self, lang: Optional[str]) -> None:
        self.language = language_for_whisper(lang)
        self.clear_prompt()
        self.reset_stream()

    def set_task(self, task: str) -> None:
        self.task = normalize_whisper_task(task)
        self.clear_prompt()
        self.reset_stream()

    def set_translation(self, enabled: bool, target_language: Optional[str] = None) -> None:
        self.dual_translation = bool(enabled)
        self.task = "translate" if self.dual_translation else "transcribe"
        if target_language is not None:
            self.target_language = language_for_whisper(target_language) or "en"
        self.clear_prompt()
        self.reset_stream()

    def set_rolling_prompt_enabled(self, enabled: bool) -> None:
        self.rolling_prompt_enabled = bool(enabled)
        if not self.rolling_prompt_enabled:
            self.clear_prompt()

    def set_hotwords(self, hotwords: Optional[str]) -> None:
        raw = str(hotwords or "")
        seen: set[str] = set()
        kept: list[str] = []
        norms: set[str] = set()
        total_chars = 0

        for part in re.split(r"[,\n]+", raw):
            term = " ".join(part.split()).strip()
            if not term:
                continue
            key = term.lower()
            if key in seen:
                continue
            add_len = len(term) + (2 if kept else 0)
            if len(kept) >= self.max_hotwords:
                break
            if kept and (total_chars + add_len) > self.max_hotwords_chars:
                break
            seen.add(key)
            kept.append(term)
            total_chars += add_len
            norm = normalize_text_for_echo(term)
            if norm:
                norms.add(norm)

        self._hotwords = ", ".join(kept) if kept else None
        self._hotword_norms = norms

    def clear_prompt(self) -> None:
        self._prompt_words.clear()

    def update_prompt(self, text: str) -> None:
        if not self.rolling_prompt_enabled:
            return
        words = str(text or "").strip().split()
        if not words:
            self.clear_prompt()
            return
        self._prompt_words = (self._prompt_words + words)[-self.max_prompt_words:]

    def _build_initial_prompt(self, audio_sec: float) -> Optional[str]:
        if not self.rolling_prompt_enabled or not self._prompt_words:
            return None
        if audio_sec < self.prompt_min_sec:
            return None
        return " ".join(self._prompt_words)

    def _is_prompt_echo(self, text: str, prompt: str) -> bool:
        return is_prompt_echo(text, prompt)

    def _is_hotword_echo(
        self,
        text: str,
        max_no_speech: float,
        min_avg_lp: float,
    ) -> bool:
        return is_hotword_echo(
            text,
            self._hotwords,
            self._hotword_norms,
            max_no_speech,
            min_avg_lp,
        )

    def reset_stream(self, hotwords: Optional[str] = None) -> None:
        # Keep _prompt_words across consecutive speech utterances (caller clears explicitly).
        # Only update _hotwords when caller explicitly passes a string (including "").
        if hotwords is not None:
            self.set_hotwords(hotwords)
        self._audio_buf.reset()
        self.last_original_text = ""

    def _run_transcribe_pass(
        self,
        audio: np.ndarray,
        *,
        task: str,
        language: Optional[str],
        beam_size: int,
        temperature: float | tuple[float, ...],
        initial_prompt: Optional[str],
        active_hotwords: Optional[str],
        clear_on_echo: bool = False,
    ) -> tuple[str, Optional[str]]:
        assert self.model is not None
        transcribe_kwargs: dict[str, Any] = {
            "task": task,
            "language": language,
            "beam_size": beam_size,
            "vad_filter": False,
            "condition_on_previous_text": False,
            "temperature": temperature,
            "no_speech_threshold": 0.6,
            "log_prob_threshold": -1.0,
            "compression_ratio_threshold": 2.4,
            "without_timestamps": True,
        }
        if initial_prompt:
            transcribe_kwargs["initial_prompt"] = initial_prompt
        if active_hotwords:
            transcribe_kwargs["hotwords"] = active_hotwords

        segments, info = self.model.transcribe(audio, **transcribe_kwargs)
        detected_lang = getattr(info, "language", None)
        if not isinstance(detected_lang, str) or not detected_lang.strip():
            detected_lang = None

        parts: list[str] = []
        max_no_speech = 0.0
        min_avg_lp = 0.0
        for seg in segments:
            text = (seg.text or "").strip()
            no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            avg_lp = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
            comp_ratio = float(getattr(seg, "compression_ratio", 0.0) or 0.0)

            if should_reject_whisper_segment(
                text,
                no_speech_prob=no_speech,
                avg_logprob=avg_lp,
                compression_ratio=comp_ratio,
                lower_phantom_re=_LOWER_PHANTOM_RE,
                exact_phantoms=_EXACT_PHANTOMS,
                soft_phantom_re=_SOFT_PHANTOM_RE,
            ):
                continue

            if not parts:
                max_no_speech = no_speech
                min_avg_lp = avg_lp
            else:
                max_no_speech = max(max_no_speech, no_speech)
                min_avg_lp = min(min_avg_lp, avg_lp)
            parts.append(text)

        result = " ".join(parts).strip()
        if result and initial_prompt and self._is_prompt_echo(result, initial_prompt):
            if clear_on_echo:
                self.clear_prompt()
            return "", detected_lang
        if result and active_hotwords and self._is_hotword_echo(result, max_no_speech, min_avg_lp):
            return "", detected_lang
        return result, detected_lang

    def _decode_filtered(
        self,
        audio: np.ndarray,
        *,
        beam_size: int,
        temperature: float | tuple[float, ...],
        min_sec: float,
        clear_on_echo: bool = False,
    ) -> str:
        self.last_original_text = ""
        if self.model is None or not audio_passes_gate(
            audio, min_sec=min_sec, min_rms=self.min_rms
        ):
            return ""

        audio_sec = audio.size / float(ASR_SAMPLE_RATE)
        target_base = canonical_language_base(self.target_language) or "en"
        src_base = canonical_language_base(self.language) if self.language else ""
        effective_task = self.task
        if effective_task == "translate" and src_base and src_base == target_base:
            effective_task = "transcribe"

        if effective_task == "translate" and self.dual_translation:
            # Pass 1: original transcription (avoid cross-language rolling prompt bleed)
            orig_text, detected_lang = self._run_transcribe_pass(
                audio,
                task="transcribe",
                language=self.language,
                beam_size=beam_size,
                temperature=temperature,
                initial_prompt=None,
                active_hotwords=self._hotwords,
                clear_on_echo=False,
            )
            det_base = canonical_language_base(detected_lang) if detected_lang else ""
            if det_base and det_base == target_base:
                return orig_text

            # Pass 2: translated text (Whisper one-way -> EN)
            trans_text, _ = self._run_transcribe_pass(
                audio,
                task="translate",
                language=self.language or detected_lang,
                beam_size=beam_size,
                temperature=temperature,
                initial_prompt=None,
                active_hotwords=None,
                clear_on_echo=False,
            )
            if not trans_text:
                return ""
            if orig_text:
                self.last_original_text = orig_text
            return trans_text

        initial_prompt = self._build_initial_prompt(audio_sec)
        result, _ = self._run_transcribe_pass(
            audio,
            task=effective_task,
            language=self.language,
            beam_size=beam_size,
            temperature=temperature,
            initial_prompt=initial_prompt,
            active_hotwords=self._hotwords,
            clear_on_echo=clear_on_echo,
        )
        return result

    def accept_audio(self, samples_16k: np.ndarray) -> str:
        self._audio_buf.append(samples_16k)
        if self.model is None:
            return ""

        audio = self._audio_buf.ready_for_partial(
            interval_sec=self.partial_interval_sec,
            min_sec=self.partial_min_sec,
            min_new_sec=self.partial_min_new_sec,
        )
        if audio is None:
            return ""

        text = self._decode_filtered(
            audio,
            beam_size=self.partial_beam_size,
            temperature=0.0,
            min_sec=self.partial_min_sec,
            clear_on_echo=False,
        )
        # Stamp cooldown after decode finishes so slow GPUs don't queue up back-to-back
        self._audio_buf.mark_partial_done()
        return text

    def finish_utterance(self, next_hotwords: Optional[str] = None) -> str:
        if self.model is None or not self._audio_buf.has_audio:
            self.reset_stream(hotwords=next_hotwords)
            return ""

        # Consume buffered audio without wiping _hotwords before decoding this utterance
        audio = self._audio_buf.consume()

        result = self._decode_filtered(
            audio,
            beam_size=self.beam_size,
            temperature=(0.0, 0.2, 0.4),
            min_sec=self.min_audio_sec,
            clear_on_echo=True,
        )
        if next_hotwords is not None:
            self.set_hotwords(next_hotwords)
        return result

    def unload(self) -> None:
        self._hotwords = None
        self._hotword_norms.clear()
        self.clear_prompt()
        self.reset_stream()
        self.model = None
        self.vocab = set()
        gc.collect()