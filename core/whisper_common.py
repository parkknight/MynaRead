"""
Shared Whisper anti-hallucination (phantom) filters, audio chunk buffering,
task normalization, and echo detection helpers.

Single source of truth imported by `faster_whisper_backend`, `whisper_onnx_backend`,
and any other Whisper-family backend or script in MynaRead.
"""

from __future__ import annotations

import re
import time
from typing import Any, Collection, Optional

import numpy as np

ASR_SAMPLE_RATE = 16000
DEFAULT_MIN_AUDIO_SEC = 0.5
DEFAULT_MIN_RMS = 0.003
DEFAULT_NO_SPEECH_THRESHOLD = 0.75

# ------------------------------------------------------------------------------
# Shared Whisper Regex Patterns (Single Source of Truth)
# ------------------------------------------------------------------------------

PURE_TAG_RE = re.compile(r"^[\s♪♫♬♩*._\-\[\]()]+$")

HARD_PHANTOM_RE = re.compile(
    r"^(?:by\.?\s*h[.!?…]*|"
    r"subtitles?\s+by\s+.+|"
    r"transcribed\s+by\s+.+|"
    r"captions?\s+by\s+.+|"
    r"amara\.org[.!?…]*)$",
    re.IGNORECASE,
)

NORM_RE = re.compile(r"[^\w\s]+")
_NORM_RE = NORM_RE  # Backwards-compatible alias

# ------------------------------------------------------------------------------
# Shared Normalization, Phantom and Echo Helpers
# ------------------------------------------------------------------------------


def normalize_whisper_task(raw: Any) -> str:
    """Normalize a Whisper decoding task to 'transcribe' or 'translate'."""
    s = str(raw or "transcribe").strip().lower()
    return "translate" if s == "translate" else "transcribe"


def normalize_text_for_echo(text: str) -> str:
    """Strip punctuation and collapse whitespace/casing for prompt/hotword echo checks."""
    return " ".join(NORM_RE.sub("", text.lower()).split())


def is_hard_phantom(
    text: str,
    *,
    lower_phantom_re: Optional[re.Pattern[str]] = None,
    exact_phantoms: Collection[str] = (),
) -> bool:
    """
    Return True if `text` is empty, punctuation/music tags only, matches the shared
    HARD_PHANTOM_RE, or matches caller-supplied backend-specific phantom rules.
    """
    s = (text or "").strip()
    if not s or PURE_TAG_RE.match(s):
        return True
    if HARD_PHANTOM_RE.match(s):
        return True
    if lower_phantom_re and lower_phantom_re.match(s):
        return True
    if exact_phantoms and s in exact_phantoms:
        return True
    return False


def is_soft_phantom(
    text: str,
    soft_phantom_re: Optional[re.Pattern[str]] = None,
) -> bool:
    """Return True if `text` matches a caller-supplied low-confidence soft phantom pattern."""
    if soft_phantom_re is None:
        return False
    s = (text or "").strip()
    return bool(s and soft_phantom_re.match(s))


def should_reject_whisper_segment(
    text: str,
    *,
    no_speech_prob: float = 0.0,
    avg_logprob: Optional[float] = None,
    compression_ratio: Optional[float] = None,
    no_speech_threshold: float = DEFAULT_NO_SPEECH_THRESHOLD,
    lower_phantom_re: Optional[re.Pattern[str]] = None,
    exact_phantoms: Collection[str] = (),
    soft_phantom_re: Optional[re.Pattern[str]] = None,
) -> bool:
    """
    Unified Whisper segment filter combining shared hard phantoms with optional
    backend-specific phantoms and confidence metrics (`no_speech_prob`,
    `avg_logprob`, `compression_ratio`).
    """
    s = (text or "").strip()
    if is_hard_phantom(
        s,
        lower_phantom_re=lower_phantom_re,
        exact_phantoms=exact_phantoms,
    ):
        return True
    if no_speech_prob > no_speech_threshold:
        return True
    if avg_logprob is not None:
        if no_speech_prob > 0.55 and avg_logprob < -0.6:
            return True
        if avg_logprob < -1.1:
            return True
    if compression_ratio is not None and compression_ratio > 2.4:
        return True
    if is_soft_phantom(s, soft_phantom_re) and (
        no_speech_prob > 0.30 or (avg_logprob is not None and avg_logprob < -0.55)
    ):
        return True
    return False


def is_prompt_echo(text: str, prompt: str) -> bool:
    """Detect when Whisper merely parrots back its rolling initial_prompt."""
    norm_out = normalize_text_for_echo(text)
    norm_prompt = normalize_text_for_echo(prompt)
    if not norm_out or not norm_prompt:
        return False
    out_words = norm_out.split()
    if len(out_words) >= 3 and norm_out == norm_prompt:
        return True
    if len(out_words) >= 4 and norm_out in norm_prompt:
        return True
    return False


def is_hotword_echo(
    text: str,
    hotwords: Optional[str],
    hotword_norms: set[str],
    max_no_speech: float,
    min_avg_lp: float,
) -> bool:
    """Detect when Whisper hallucinates injected prompt hotwords on noise/silence."""
    if not hotwords:
        return False
    norm_out = normalize_text_for_echo(text)
    norm_hw = normalize_text_for_echo(hotwords)
    if not norm_out or not norm_hw:
        return False
    out_words = norm_out.split()
    if len(out_words) >= 3 and (norm_out == norm_hw or norm_out in norm_hw):
        return True
    if norm_out in hotword_norms and (max_no_speech > 0.35 or min_avg_lp < -0.55):
        return True
    return False


def audio_passes_gate(
    audio_16k: np.ndarray,
    *,
    min_sec: float,
    min_rms: float,
    sample_rate: int = ASR_SAMPLE_RATE,
) -> bool:
    """Return True if audio meets minimum duration and RMS energy thresholds."""
    if audio_16k.size < int(min_sec * sample_rate):
        return False
    rms = float(np.sqrt(np.mean(np.square(audio_16k))))
    return rms >= min_rms


# ------------------------------------------------------------------------------
# Shared Chunked Audio Buffer & Partial Throttler
# ------------------------------------------------------------------------------


class WhisperAudioBuffer:
    """
    Accumulates 16 kHz float32 audio chunks for chunked Whisper backends and
    throttles live partial decodes cleanly across both CPU and GPU hardware.
    """

    def __init__(self, sample_rate: int = ASR_SAMPLE_RATE) -> None:
        self.sample_rate: int = int(sample_rate)
        self._chunks: list[np.ndarray] = []
        self._total_samples: int = 0
        self._last_partial_samples: int = 0
        self._last_partial_ts: float = time.monotonic()

    @property
    def has_audio(self) -> bool:
        return bool(self._chunks)

    @property
    def total_samples(self) -> int:
        return self._total_samples

    def reset(self) -> None:
        self._chunks.clear()
        self._total_samples = 0
        self._last_partial_samples = 0
        # Stamp cooldown so rapid reset -> accept -> finish sequences don't double-decode
        self._last_partial_ts = time.monotonic()

    def append(self, samples_16k: np.ndarray) -> None:
        if samples_16k.size > 0:
            chunk = np.ascontiguousarray(samples_16k, dtype=np.float32)
            self._chunks.append(chunk)
            self._total_samples += chunk.size

    def ready_for_partial(
        self,
        *,
        interval_sec: float,
        min_sec: float,
        min_new_sec: float,
        now: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """Return concatenated audio if a live partial decode is due, else None."""
        if not self._chunks:
            return None
        ts = time.monotonic() if now is None else float(now)
        if (ts - self._last_partial_ts) < interval_sec:
            return None
        if self._total_samples < int(min_sec * self.sample_rate):
            return None
        if (self._total_samples - self._last_partial_samples) < int(
            min_new_sec * self.sample_rate
        ):
            return None
        return np.concatenate(self._chunks).astype(np.float32, copy=False)

    def mark_partial_done(self, now: Optional[float] = None) -> None:
        """Stamp cooldown after decode finishes so slow devices don't queue back-to-back."""
        self._last_partial_ts = time.monotonic() if now is None else float(now)
        self._last_partial_samples = self._total_samples

    def consume(self) -> np.ndarray:
        """Return all buffered audio as a single float32 array and reset the buffer."""
        if not self._chunks:
            self.reset()
            return np.empty(0, dtype=np.float32)
        audio = np.concatenate(self._chunks).astype(np.float32, copy=False)
        self.reset()
        return audio
