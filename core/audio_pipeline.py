"""
MynaRead — Audio DSP, Speech Gating & Streaming ASR Backends

Contains self-contained real-time audio processing primitives:
  - WAV stream header helper (make_infinite_wav_header)
  - StreamingResampler (keeps fractional sample tail across packets)
  - SherpaOnlineTransducerBackend & build_backend factory
  - StreamingVADGate (Silero VAD ONNX via sherpa-onnx)
  - ChunkGate (VAD-free RMS-gated chunker)
"""

from __future__ import annotations

import collections
import re
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from core.model_manifest import ensure_model_files
from core.dictionary_manager import load_tokens_vocab

if TYPE_CHECKING:
    import sherpa_onnx

# ------------------------------------------------------------------------------
# Audio / VAD / Chunk Gate Defaults
# ------------------------------------------------------------------------------

ASR_SAMPLE_RATE = 16000          # Required by Silero VAD & Nemotron
ASR_NUM_THREADS = 4              # CPU threads used by sherpa-onnx (when provider="cpu")

# Silero VAD (ONNX) segmentation defaults
VAD_THRESHOLD = 0.35             # Speech probability threshold (0.0 - 1.0)
VAD_PRE_ROLL_MS = 250            # Audio kept before speech started (prevents clipped first word)
VAD_MIN_SILENCE_MS = 300         # Pause duration that ends a caption phrase
VAD_MIN_SPEECH_MS = 250          # Speech needed before VAD triggers active state
VAD_HARD_MAX_SEC = 6.0           # Roll continuous speech into #history after this duration

# Chunk Gate defaults (used whenever VAD is turned off, or for live Music Mode chunking)
CHUNK_MAX_SEC = 5.0              # Default max chunk duration before decoding (adjustable in Advanced Menu)
CHUNK_PRE_ROLL_MS = 250          # Keep onset audio before sound exceeds RMS floor
CHUNK_END_SILENCE_MS = 1200      # Flush final line promptly after quiet break
CHUNK_RMS_SILENCE = 0.004        # Dead-silence threshold (skips empty intros/outros)

_LANG_TAG_RE = re.compile(r"\s*<[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{2,4})?>\s*$")


# ------------------------------------------------------------------------------
# Small Helpers
# ------------------------------------------------------------------------------

def strip_trailing_lang_tag(text: str) -> str:
    return _LANG_TAG_RE.sub("", text).strip()


def make_infinite_wav_header(
    sample_rate: int, channels: int = 1, bits_per_sample: int = 16
) -> bytes:
    """Standard 44-byte RIFF/WAVE header with max-size payload for live streaming <audio>."""
    data_size = 0x7FFFF000
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        data_size + 36,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )


# ------------------------------------------------------------------------------
# Streaming Resampler (keeps fractional tail across packets)
# ------------------------------------------------------------------------------

class StreamingResampler:
    def __init__(self, target_rate: int):
        self.target_rate = target_rate
        self._buf = np.empty(0, dtype=np.float32)
        self._src_rate = 0

    def reset(self) -> None:
        self._buf = np.empty(0, dtype=np.float32)

    def push(self, mono_float32: np.ndarray, src_rate: int) -> np.ndarray:
        if mono_float32.size == 0:
            return mono_float32
        if src_rate != self._src_rate:
            self._src_rate = src_rate
            self._buf = np.empty(0, dtype=np.float32)

        if src_rate == self.target_rate:
            return mono_float32

        combined = np.concatenate([self._buf, mono_float32]) if self._buf.size else mono_float32

        # Fast exact integer decimation (e.g. 48kHz -> 24kHz or 48kHz -> 16kHz)
        if src_rate % self.target_rate == 0:
            factor = src_rate // self.target_rate
            usable = (combined.size // factor) * factor
            if usable == 0:
                self._buf = combined
                return np.empty(0, dtype=np.float32)
            out = combined[:usable].reshape(-1, factor).mean(axis=1).astype(np.float32, copy=False)
            self._buf = combined[usable:].copy()
            return out

        # General linear fallback (e.g. 44.1kHz -> 16kHz / 24kHz)
        ratio = src_rate / float(self.target_rate)
        n_out = int((combined.size - 1) / ratio)
        if n_out <= 0:
            self._buf = combined
            return np.empty(0, dtype=np.float32)
        positions = np.arange(n_out, dtype=np.float64) * ratio
        idx = np.floor(positions).astype(np.int64)
        frac = (positions - idx).astype(np.float32)
        out = combined[idx] * (1.0 - frac) + combined[idx + 1] * frac
        consumed = int(np.floor(n_out * ratio))
        self._buf = combined[consumed:].copy()
        return out.astype(np.float32, copy=False)


# ------------------------------------------------------------------------------
# Streaming ASR Backend (sherpa-onnx OnlineRecognizer)
# ------------------------------------------------------------------------------

class SherpaOnlineTransducerBackend:
    """Cache-aware streaming backend for Nemotron 3.5 (multilingual) and Nemotron 3 (EN)."""

    def __init__(self, cfg: dict[str, Any], status_cb: Optional[Any] = None):
        self.cfg = cfg
        self.status_cb = status_cb
        self.recognizer: Optional[sherpa_onnx.OnlineRecognizer] = None
        self.stream: Optional[sherpa_onnx.OnlineStream] = None
        self.vocab: set[str] = set()
        self.language: Optional[str] = cfg.get("language")
        self.strip_lang_tag: bool = bool(cfg.get("strip_lang_tag", True))
        self.tail_pad_samples: int = int(float(cfg.get("tail_pad_sec", 1.2)) * ASR_SAMPLE_RATE)

    def load(self) -> None:
        import sherpa_onnx

        paths = ensure_model_files(self.cfg, status_cb=self.status_cb)
        self.vocab = load_tokens_vocab(paths["tokens"])
        decoding_method = str(self.cfg.get("decoding_method", "modified_beam_search"))
        kwargs: dict[str, Any] = {
            "tokens": str(paths["tokens"]),
            "encoder": str(paths["encoder"]),
            "decoder": str(paths["decoder"]),
            "joiner": str(paths["joiner"]),
            "num_threads": int(self.cfg.get("num_threads", ASR_NUM_THREADS)),
            "sample_rate": ASR_SAMPLE_RATE,
            "feature_dim": int(self.cfg.get("feature_dim", 128)),
            "provider": str(self.cfg.get("provider", "cpu")),
            "decoding_method": decoding_method,
            "max_active_paths": int(self.cfg.get("max_active_paths", 8)),
            "hotwords_score": float(self.cfg.get("hotwords_score", 2.0)),
        }
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(**kwargs)
        self.reset_stream()

    def _clean_text(self, text: str) -> str:
        text = text.strip()
        if self.strip_lang_tag and text:
            text = strip_trailing_lang_tag(text)
        return text

    def reset_stream(self, hotwords: Optional[str] = None) -> None:
        if self.recognizer is None:
            self.stream = None
            return
        if hotwords:
            self.stream = self.recognizer.create_stream(hotwords=hotwords)
        else:
            self.stream = self.recognizer.create_stream()
        if self.language and hasattr(self.stream, "set_option"):
            self.stream.set_option("language", self.language)

    def set_language(self, lang: Optional[str]) -> None:
        self.language = lang if lang else None
        self.reset_stream()

    def accept_audio(self, samples_16k: np.ndarray) -> str:
        if self.recognizer is None:
            return ""
        if self.stream is None:
            self.reset_stream()
        assert self.stream is not None
        if samples_16k.size > 0:
            self.stream.accept_waveform(
                ASR_SAMPLE_RATE, np.ascontiguousarray(samples_16k, dtype=np.float32)
            )
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        return self._clean_text(self.recognizer.get_result(self.stream))

    def finish_utterance(self, next_hotwords: Optional[str] = None) -> str:
        if self.recognizer is None or self.stream is None:
            return ""
        if self.tail_pad_samples > 0:
            self.stream.accept_waveform(
                ASR_SAMPLE_RATE, np.zeros(self.tail_pad_samples, dtype=np.float32)
            )
        self.stream.input_finished()
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        text = self._clean_text(self.recognizer.get_result(self.stream))
        self.reset_stream(hotwords=next_hotwords)
        return text

    def unload(self) -> None:
        self.stream = None
        self.recognizer = None
        self.vocab = set()


def build_backend(cfg: dict[str, Any], status_cb: Optional[Any] = None) -> Any:
    engine = cfg.get("engine", "").lower()
    if engine == "sherpa_online_transducer":
        return SherpaOnlineTransducerBackend(cfg, status_cb=status_cb)
    if engine == "nemotron_onnx_streaming":
        from core.nemotron_onnx_backend import NemotronOnnxStreamingBackend

        return NemotronOnnxStreamingBackend(cfg, status_cb=status_cb)
    if engine == "faster_whisper":
        from core.faster_whisper_backend import FasterWhisperBackend

        return FasterWhisperBackend(cfg, status_cb=status_cb)
    if engine == "whisper_onnx":
        from core.whisper_onnx_backend import WhisperOnnxBackend

        return WhisperOnnxBackend(cfg, status_cb=status_cb)
    raise ValueError(f"Unknown engine '{engine}' in USER_MODELS")


# ------------------------------------------------------------------------------
# Silero VAD (ONNX via sherpa-onnx) Streaming Gate
# ------------------------------------------------------------------------------

class StreamingVADGate:
    """
    Wraps sherpa_onnx.VoiceActivityDetector (silero_vad.onnx) and emits
    non-overlapping streaming events:
      ("start", utt_id, speech_start_ts, pre_roll_and_chunk)
      ("chunk", utt_id, speech_start_ts, audio_chunk)
      ("end",   utt_id, speech_start_ts, None)
    """

    def __init__(
        self,
        model_path: Path,
        *,
        threshold: float = VAD_THRESHOLD,
        pre_roll_ms: int = VAD_PRE_ROLL_MS,
        min_silence_ms: int = VAD_MIN_SILENCE_MS,
        min_speech_ms: int = VAD_MIN_SPEECH_MS,
        hard_max_sec: float = VAD_HARD_MAX_SEC,
    ) -> None:
        import sherpa_onnx

        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(model_path)
        cfg.silero_vad.threshold = float(threshold)
        cfg.silero_vad.min_silence_duration = float(min_silence_ms) / 1000.0
        cfg.silero_vad.min_speech_duration = float(min_speech_ms) / 1000.0
        cfg.silero_vad.max_speech_duration = float(hard_max_sec)
        cfg.sample_rate = ASR_SAMPLE_RATE
        cfg.debug = False

        self.vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)

        total_preroll_ms = int(pre_roll_ms) + int(min_speech_ms) + 120
        self._max_preroll_samples = int((total_preroll_ms / 1000.0) * ASR_SAMPLE_RATE)
        self._pre_roll: collections.deque[np.ndarray] = collections.deque()
        self._pre_roll_len = 0

        self._in_speech = False
        self._utt_id = 0
        self._speech_start_ts = 0.0

    def _append_preroll(self, samples: np.ndarray) -> None:
        self._pre_roll.append(samples.copy())
        self._pre_roll_len += samples.size
        while self._pre_roll_len > self._max_preroll_samples and self._pre_roll:
            oldest = self._pre_roll.popleft()
            self._pre_roll_len -= oldest.size

    def _consume_preroll(self) -> np.ndarray:
        if not self._pre_roll:
            return np.empty(0, dtype=np.float32)
        out = np.concatenate(list(self._pre_roll)).astype(np.float32, copy=False)
        self._pre_roll.clear()
        self._pre_roll_len = 0
        if out.size > self._max_preroll_samples:
            out = out[-self._max_preroll_samples:]
        return out

    def reset(self) -> None:
        self.vad.reset()
        self._pre_roll.clear()
        self._pre_roll_len = 0
        self._in_speech = False
        self._speech_start_ts = 0.0

    def push(
        self, samples_16k: np.ndarray, packet_ts: float
    ) -> list[tuple[str, int, float, Optional[np.ndarray]]]:
        events: list[tuple[str, int, float, Optional[np.ndarray]]] = []
        if samples_16k.size == 0:
            return events

        samples = np.ascontiguousarray(samples_16k, dtype=np.float32)
        self.vad.accept_waveform(samples)

        completed_segment = False
        while not self.vad.empty():
            self.vad.pop()
            completed_segment = True

        speaking_now = self.vad.is_speech_detected()

        if not self._in_speech:
            if speaking_now:
                pre = self._consume_preroll()
                combined = np.concatenate([pre, samples]) if pre.size else samples
                self._in_speech = True
                self._utt_id += 1
                self._speech_start_ts = packet_ts - (combined.size / float(ASR_SAMPLE_RATE))
                events.append(("start", self._utt_id, self._speech_start_ts, combined))
            else:
                self._append_preroll(samples)
        else:
            if completed_segment:
                events.append(("end", self._utt_id, self._speech_start_ts, None))
                self._in_speech = False
                self._speech_start_ts = 0.0
                if speaking_now:
                    self._in_speech = True
                    self._utt_id += 1
                    self._speech_start_ts = packet_ts - (samples.size / float(ASR_SAMPLE_RATE))
                    events.append(("start", self._utt_id, self._speech_start_ts, samples.copy()))
                else:
                    self._append_preroll(samples)
            elif not speaking_now:
                events.append(("end", self._utt_id, self._speech_start_ts, None))
                self._in_speech = False
                self._speech_start_ts = 0.0
                self._append_preroll(samples)
            else:
                events.append(("chunk", self._utt_id, self._speech_start_ts, samples.copy()))

        return events

    def extract_speech(self, samples_16k: np.ndarray) -> np.ndarray:
        """
        Filter a complete chunk through Silero VAD and return concatenated speech samples.
        Returns an empty float32 array if no speech is detected.
        """
        if samples_16k.size == 0:
            return np.empty(0, dtype=np.float32)

        self.vad.reset()
        samples = np.ascontiguousarray(samples_16k, dtype=np.float32)
        self.vad.accept_waveform(samples)
        self.vad.flush()

        segments: list[np.ndarray] = []
        while not self.vad.empty():
            seg = self.vad.front
            self.vad.pop()
            seg_samples = np.asarray(seg.samples, dtype=np.float32)
            if seg_samples.size > 0:
                segments.append(seg_samples)

        if not segments:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(segments).astype(np.float32, copy=False)


# ------------------------------------------------------------------------------
# VAD-Free RMS Chunk Gate
# ------------------------------------------------------------------------------

class ChunkGate:
    """
    VAD-free chunker. Uses a very low RMS threshold only to skip dead silence
    and flush phrases after quiet breaks.
    """

    def __init__(self, max_sec: float = CHUNK_MAX_SEC) -> None:
        self._max_samples = int(float(max_sec) * ASR_SAMPLE_RATE)
        self._max_preroll_samples = int((float(CHUNK_PRE_ROLL_MS) / 1000.0) * ASR_SAMPLE_RATE)
        self._end_silence_samples = int((float(CHUNK_END_SILENCE_MS) / 1000.0) * ASR_SAMPLE_RATE)
        self._silence_rms = float(CHUNK_RMS_SILENCE)

        self._pre_roll: collections.deque[np.ndarray] = collections.deque()
        self._pre_roll_len = 0
        self._in_chunk = False
        self._utt_id = 0
        self._start_ts = 0.0
        self._utt_samples = 0
        self._silence_samples = 0

    def set_max_sec(self, max_sec: float) -> None:
        clamped = max(2.0, min(10.0, float(max_sec)))
        self._max_samples = int(clamped * ASR_SAMPLE_RATE)

    def _append_preroll(self, samples: np.ndarray) -> None:
        self._pre_roll.append(samples.copy())
        self._pre_roll_len += samples.size
        while self._pre_roll_len > self._max_preroll_samples and self._pre_roll:
            oldest = self._pre_roll.popleft()
            self._pre_roll_len -= oldest.size

    def _consume_preroll(self) -> np.ndarray:
        if not self._pre_roll:
            return np.empty(0, dtype=np.float32)
        out = np.concatenate(list(self._pre_roll)).astype(np.float32, copy=False)
        self._pre_roll.clear()
        self._pre_roll_len = 0
        if out.size > self._max_preroll_samples:
            out = out[-self._max_preroll_samples:]
        return out

    def reset(self) -> None:
        self._pre_roll.clear()
        self._pre_roll_len = 0
        self._in_chunk = False
        self._start_ts = 0.0
        self._utt_samples = 0
        self._silence_samples = 0

    def push(
        self, samples_16k: np.ndarray, packet_ts: float
    ) -> list[tuple[str, int, float, Optional[np.ndarray]]]:
        events: list[tuple[str, int, float, Optional[np.ndarray]]] = []
        if samples_16k.size == 0:
            return events

        samples = np.ascontiguousarray(samples_16k, dtype=np.float32)
        rms = float(np.sqrt(np.mean(np.square(samples))))
        is_silent = rms < self._silence_rms

        if not self._in_chunk:
            if not is_silent:
                pre = self._consume_preroll()
                combined = np.concatenate([pre, samples]) if pre.size else samples.copy()
                self._in_chunk = True
                self._utt_id += 1
                self._start_ts = packet_ts - (combined.size / float(ASR_SAMPLE_RATE))
                self._utt_samples = combined.size
                self._silence_samples = 0
                events.append(("start", self._utt_id, self._start_ts, combined))
            else:
                self._append_preroll(samples)
            return events

        if is_silent:
            self._silence_samples += samples.size
            if self._silence_samples >= self._end_silence_samples:
                events.append(("end", self._utt_id, self._start_ts, None))
                self._in_chunk = False
                self._start_ts = 0.0
                self._utt_samples = 0
                self._silence_samples = 0
                self._append_preroll(samples)
                return events
        else:
            self._silence_samples = 0

        if self._utt_samples + samples.size >= self._max_samples:
            events.append(("end", self._utt_id, self._start_ts, None))
            self._in_chunk = False
            self._start_ts = 0.0
            self._utt_samples = 0
            self._silence_samples = 0
            if not is_silent:
                self._in_chunk = True
                self._utt_id += 1
                self._start_ts = packet_ts - (samples.size / float(ASR_SAMPLE_RATE))
                self._utt_samples = samples.size
                events.append(("start", self._utt_id, self._start_ts, samples.copy()))
            else:
                self._append_preroll(samples)
            return events

        self._utt_samples += samples.size
        events.append(("chunk", self._utt_id, self._start_ts, samples.copy()))
        return events
