"""
ONNX Runtime Whisper ASR & Translation Backend for MynaRead.

Runs HuggingFace Optimum / onnx-community Whisper ONNX checkpoints
(such as onnx-community/kotoba-whisper-bilingual-v1.0-ONNX) using only
`numpy` and `onnxruntime` — no PyTorch or Transformers dependency required.

Matches the MynaRead ASR backend interface (`load`, `unload`, `set_language`,
`reset_stream`, `accept_audio`, `finish_utterance`, etc.) and supports both
transcription and speech-to-text translation (one-way or bidirectional).
"""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from core.model_languages import canonical_language_base, language_for_whisper
from core.model_manifest import ensure_model_files, model_translation_info
from core.whisper_common import (
    ASR_SAMPLE_RATE,
    DEFAULT_MIN_AUDIO_SEC,
    DEFAULT_MIN_RMS,
    DEFAULT_NO_SPEECH_THRESHOLD,
    WhisperAudioBuffer,
    audio_passes_gate,
    normalize_whisper_task,
    should_reject_whisper_segment,
)

WHISPER_N_FFT = 400
WHISPER_HOP_LENGTH = 160
WHISPER_CHUNK_SAMPLES = 30 * ASR_SAMPLE_RATE  # 480,000 samples (30s)
WHISPER_NB_FRAMES = 3000

# Backend-specific phantom overrides (shared HARD_PHANTOM_RE & PURE_TAG_RE live in whisper_common)
# Short phrases that are legitimate in clear speech but common Whisper hallucinations
# when confidence is low or no_speech_prob is elevated.
SOFT_PHANTOM_RE = re.compile(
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

LOWER_PHANTOM_RE: Optional[re.Pattern[str]] = None

EXACT_PHANTOMS = frozenset({
    "次回予告",
})


# ------------------------------------------------------------------------------
# Whisper Log-Mel Spectrogram (Exact Slaney 128-bin / 80-bin Match in NumPy)
# ------------------------------------------------------------------------------

def _hz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray:
    f = np.asarray(freq, dtype=np.float64)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        f >= min_log_hz,
        min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep,
        f / f_sp,
    )


def _mel_to_hz_slaney(mel: np.ndarray | float) -> np.ndarray:
    m = np.asarray(mel, dtype=np.float64)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        m >= min_log_mel,
        min_log_hz * np.exp(logstep * (m - min_log_mel)),
        m * f_sp,
    )


def build_whisper_mel_filters(
    n_mels: int = 128,
    n_fft: int = WHISPER_N_FFT,
    sample_rate: int = ASR_SAMPLE_RATE,
) -> np.ndarray:
    """Build Slaney-normalized mel filterbank matching OpenAI Whisper & librosa."""
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)

    mel_min = float(_hz_to_mel_slaney(0.0))
    mel_max = float(_hz_to_mel_slaney(sample_rate / 2.0))
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    f_pts = _mel_to_hz_slaney(mel_pts)
    f_diff = np.diff(f_pts)

    slopes = f_pts[np.newaxis, :] - fftfreqs[:, np.newaxis]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    weights = np.maximum(0.0, np.minimum(down, up)).T  # (n_mels, n_freqs)

    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights.astype(np.float32)


def compute_whisper_log_mel(
    audio_16k: np.ndarray,
    mel_filters: np.ndarray,
    *,
    n_fft: int = WHISPER_N_FFT,
    hop_length: int = WHISPER_HOP_LENGTH,
    n_samples: int = WHISPER_CHUNK_SAMPLES,
    nb_frames: int = WHISPER_NB_FRAMES,
) -> np.ndarray:
    """
    Compute Whisper log-mel spectrogram of shape `(1, n_mels, nb_frames)` float32.
    Matches OpenAI Whisper / WhisperFeatureExtractor (periodic Hann, reflect center pad).
    """
    wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if wav.size >= n_samples:
        padded = wav[:n_samples]
    else:
        padded = np.zeros(n_samples, dtype=np.float32)
        if wav.size > 0:
            padded[: wav.size] = wav

    pad = n_fft // 2
    reflected = np.pad(padded, (pad, pad), mode="reflect")

    total_frames = 1 + (reflected.size - n_fft) // hop_length
    stride = reflected.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        reflected,
        shape=(total_frames, n_fft),
        strides=(hop_length * stride, stride),
    )[:nb_frames]

    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)).astype(
        np.float32
    )
    stft = np.fft.rfft(frames * window, axis=-1)
    magnitudes = (stft.real ** 2 + stft.imag ** 2).T.astype(np.float32)  # (n_fft//2+1, nb_frames)

    mel_spec = mel_filters @ magnitudes  # (n_mels, nb_frames)
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, float(log_spec.max()) - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec[np.newaxis, :, :].astype(np.float32, copy=False)


# ------------------------------------------------------------------------------
# Whisper Tokenizer Wrapper (uses `tokenizers` when available, pure-Python fallback)
# ------------------------------------------------------------------------------

def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_GPT2_UNICODE_TO_BYTE: dict[str, int] = {v: k for k, v in _gpt2_bytes_to_unicode().items()}


class WhisperTokenizer:
    """Lightweight tokenizer loader for HuggingFace Whisper `tokenizer.json`."""

    def __init__(self, tokenizer_json_path: Path) -> None:
        raw = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        self.special_token_to_id: dict[str, int] = {}
        self.special_ids: set[int] = set()
        self.id_to_token: dict[int, str] = {}

        vocab = (raw.get("model") or {}).get("vocab") or {}
        for tok, idx in vocab.items():
            if isinstance(idx, int):
                self.id_to_token[idx] = tok

        for entry in raw.get("added_tokens") or ():
            content = entry.get("content")
            idx = entry.get("id")
            if isinstance(content, str) and isinstance(idx, int):
                self.id_to_token[idx] = content
                if entry.get("special", False) or (
                    content.startswith("<|") and content.endswith("|>")
                ):
                    self.special_token_to_id[content] = idx
                    self.special_ids.add(idx)

        self._hf_tokenizer: Optional[Any] = None
        try:
            from tokenizers import Tokenizer  # type: ignore

            self._hf_tokenizer = Tokenizer.from_file(str(tokenizer_json_path))
        except Exception:
            self._hf_tokenizer = None

    def token_id(self, token: str, default: Optional[int] = None) -> Optional[int]:
        return self.special_token_to_id.get(token, default)

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        ids = [
            int(tid)
            for tid in token_ids
            if not (skip_special_tokens and int(tid) in self.special_ids)
        ]
        if not ids:
            return ""
        if self._hf_tokenizer is not None:
            return str(self._hf_tokenizer.decode(ids, skip_special_tokens=skip_special_tokens))

        # Pure-Python GPT-2 byte-level BPE decoder fallback
        pieces = [self.id_to_token.get(tid, "") for tid in ids]
        joined = "".join(pieces)
        buf = bytearray()
        out_parts: list[str] = []
        for ch in joined:
            b = _GPT2_UNICODE_TO_BYTE.get(ch)
            if b is not None:
                buf.append(b)
            else:
                if buf:
                    out_parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                out_parts.append(ch)
        if buf:
            out_parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(out_parts)


def _trim_repetition_loop(token_ids: list[int]) -> list[int]:
    """Detect trailing repeated n-grams (1..8 tokens) and trim runaway loops."""
    n = len(token_ids)
    if n < 6:
        return token_ids
    for span in range(1, 9):
        reps = 4 if span == 1 else 3
        need = span * reps
        if n < need:
            continue
        unit = token_ids[-span:]
        matches = 0
        pos = n
        while pos >= span and token_ids[pos - span : pos] == unit:
            matches += 1
            pos -= span
        if matches >= reps:
            return token_ids[: pos + span]
    return token_ids


def _has_repetition_loop(token_ids: list[int]) -> bool:
    n = len(token_ids)
    if n < 6:
        return False
    for span in range(1, 9):
        reps = 4 if span == 1 else 3
        need = span * reps
        if n < need:
            continue
        unit = token_ids[-span:]
        ok = True
        for k in range(1, reps):
            start = n - (k + 1) * span
            if token_ids[start : start + span] != unit:
                ok = False
                break
        if ok:
            return True
    return False


# ------------------------------------------------------------------------------
# WhisperOnnxBackend
# ------------------------------------------------------------------------------

class WhisperOnnxBackend:
    """
    ONNX Runtime backend for HuggingFace Optimum / onnx-community Whisper models
    (including onnx-community/kotoba-whisper-bilingual-v1.0-ONNX).
    """

    emit_partials: bool = True
    supports_hotwords: bool = False
    hotwords_format: str = "plain"

    def __init__(self, cfg: dict[str, Any], status_cb: Optional[Any] = None) -> None:
        self.cfg = cfg
        self.status_cb = status_cb
        self.vocab: set[str] = set()

        self.provider: str = str(cfg.get("provider", "cpu")).strip().lower()
        self.num_threads: int = int(cfg.get("num_threads", 4))
        self.language: Optional[str] = language_for_whisper(cfg.get("language", "auto"))
        self.dual_translation: bool = bool(cfg.get("translation_enabled", False))
        self.task: str = (
            "translate"
            if self.dual_translation
            else normalize_whisper_task(cfg.get("task", "transcribe"))
        )
        self.target_language: Optional[str] = language_for_whisper(
            cfg.get("translation_target") or cfg.get("target_language")
        )
        self.last_original_text: str = ""
        self.rolling_prompt_enabled: bool = bool(cfg.get("rolling_prompt_enabled", False))

        self.min_audio_sec: float = float(cfg.get("min_audio_sec", DEFAULT_MIN_AUDIO_SEC))
        self.min_rms: float = float(cfg.get("min_rms", DEFAULT_MIN_RMS))
        self.no_speech_threshold: float = float(
            cfg.get("no_speech_threshold", DEFAULT_NO_SPEECH_THRESHOLD)
        )

        # Live partial settings
        self.partial_interval_sec: float = float(cfg.get("partial_interval_sec", 2.0))
        self.partial_min_sec: float = float(cfg.get("partial_min_sec", 0.6))
        self.partial_min_new_sec: float = float(cfg.get("partial_min_new_sec", 0.35))

        # Allowed languages (e.g. ("ja", "en") for Kotoba bilingual)
        raw_langs = cfg.get("languages")
        self.allowed_languages: Optional[tuple[str, ...]] = (
            tuple(str(x).strip().lower() for x in raw_langs if str(x).strip())
            if isinstance(raw_langs, (list, tuple, set))
            else None
        )

        # Normalized translation capability metadata
        self.translation_info: dict[str, Any] = model_translation_info(
            "__self__", models={"__self__": dict(cfg)}
        )

        # Runtime state (initialized in load())
        self.encoder_sess: Optional[Any] = None
        self.decoder_sess: Optional[Any] = None
        self.tokenizer: Optional[WhisperTokenizer] = None
        self.mel_filters: Optional[np.ndarray] = None

        self.num_mel_bins: int = 128
        self.decoder_layers: int = 2
        self.decoder_heads: int = 20
        self.head_dim: int = 64
        self.max_length: int = 128

        self.sot_id: int = 50258
        self.eos_id: int = 50257
        self.transcribe_id: int = 50360
        self.translate_id: int = 50359
        self.notimestamps_id: int = 50364
        self.nospeech_id: int = 50363
        self.timestamp_begin_id: int = 50365
        self.lang_to_id: dict[str, int] = {"en": 50259, "ja": 50266}
        self.suppress_tokens: np.ndarray = np.empty(0, dtype=np.int64)
        self.begin_suppress_tokens: np.ndarray = np.empty(0, dtype=np.int64)

        self._enc_input_name: str = "input_features"
        self._enc_input_dtype: np.dtype[Any] = np.dtype(np.float32)
        self._dec_input_dtypes: dict[str, np.dtype[Any]] = {}
        self._dec_output_names: list[str] = []
        self._past_kv_names: list[str] = []

        self._audio_buf = WhisperAudioBuffer(sample_rate=ASR_SAMPLE_RATE)

    @staticmethod
    def _normalize_task(raw: Any) -> str:
        return normalize_whisper_task(raw)

    @staticmethod
    def _ort_type_to_numpy(ort_type: str) -> np.dtype[Any]:
        t = str(ort_type or "").lower()
        if "float16" in t:
            return np.dtype(np.float16)
        if "int64" in t:
            return np.dtype(np.int64)
        if "int32" in t:
            return np.dtype(np.int32)
        if "bool" in t:
            return np.dtype(np.bool_)
        return np.dtype(np.float32)

    def _build_session_options(self, ort: Any) -> tuple[Any, list[str]]:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        if self.provider != "cuda":
            sess_opts.intra_op_num_threads = max(1, self.num_threads)
            sess_opts.inter_op_num_threads = 1
            return sess_opts, ["CPUExecutionProvider"]

        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            return sess_opts, ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return sess_opts, ["CPUExecutionProvider"]

    def _load_metadata(self, local_dir: Path, config_path: Optional[Path]) -> None:
        cfg_json: dict[str, Any] = {}
        if config_path is not None and config_path.is_file():
            cfg_json = json.loads(config_path.read_text(encoding="utf-8"))

        gen_path = local_dir / "generation_config.json"
        gen_json: dict[str, Any] = {}
        if gen_path.is_file():
            gen_json = json.loads(gen_path.read_text(encoding="utf-8"))

        pre_path = local_dir / "preprocessor_config.json"
        pre_json: dict[str, Any] = {}
        if pre_path.is_file():
            pre_json = json.loads(pre_path.read_text(encoding="utf-8"))

        self.num_mel_bins = int(
            pre_json.get("feature_size") or cfg_json.get("num_mel_bins") or 128
        )
        d_model = int(cfg_json.get("d_model") or 1280)
        self.decoder_layers = int(cfg_json.get("decoder_layers") or 2)
        self.decoder_heads = int(cfg_json.get("decoder_attention_heads") or 20)
        self.head_dim = d_model // max(1, self.decoder_heads)
        self.max_length = int(
            self.cfg.get("max_length")
            or gen_json.get("max_length")
            or cfg_json.get("max_target_positions")
            or 128
        )

        tok = self.tokenizer
        assert tok is not None
        self.sot_id = int(
            gen_json.get("decoder_start_token_id")
            or cfg_json.get("decoder_start_token_id")
            or tok.token_id("<|startoftranscript|>", 50258)
            or 50258
        )
        self.eos_id = int(
            gen_json.get("eos_token_id")
            or cfg_json.get("eos_token_id")
            or tok.token_id("<|endoftext|>", 50257)
            or 50257
        )
        task_to_id = gen_json.get("task_to_id") or {}
        self.transcribe_id = int(
            task_to_id.get("transcribe") or tok.token_id("<|transcribe|>", 50360) or 50360
        )
        self.translate_id = int(
            task_to_id.get("translate") or tok.token_id("<|translate|>", 50359) or 50359
        )
        self.notimestamps_id = int(
            gen_json.get("no_timestamps_token_id")
            or tok.token_id("<|notimestamps|>", 50364)
            or 50364
        )
        self.nospeech_id = int(tok.token_id("<|nospeech|>", 50363) or 50363)
        self.timestamp_begin_id = int(tok.token_id("<|0.00|>", 50365) or 50365)

        lang_map: dict[str, int] = {}
        raw_lang_to_id = gen_json.get("lang_to_id") or {}
        for k, v in raw_lang_to_id.items():
            if isinstance(k, str) and isinstance(v, int):
                clean = k.strip().removeprefix("<|").removesuffix("|>").lower()
                if clean:
                    lang_map[clean] = v
        if not lang_map:
            for k, v in tok.special_token_to_id.items():
                if k.startswith("<|") and k.endswith("|>"):
                    inner = k[2:-2].lower()
                    if 2 <= len(inner) <= 3 and inner.isalpha():
                        lang_map[inner] = v
        if lang_map:
            self.lang_to_id = lang_map

        suppress = [
            int(x) for x in (gen_json.get("suppress_tokens") or ()) if isinstance(x, int)
        ]
        # Suppress special tokens (>= sot_id) and timestamp tokens during text decoding
        self.suppress_tokens = np.array(sorted(set(suppress)), dtype=np.int64)
        begin_sup = [
            int(x)
            for x in (gen_json.get("begin_suppress_tokens") or ())
            if isinstance(x, int)
        ]
        self.begin_suppress_tokens = np.array(sorted(set(begin_sup)), dtype=np.int64)

    def _inspect_sessions(self) -> None:
        assert self.encoder_sess is not None and self.decoder_sess is not None
        enc_in = self.encoder_sess.get_inputs()[0]
        self._enc_input_name = enc_in.name
        self._enc_input_dtype = self._ort_type_to_numpy(enc_in.type)

        self._dec_input_dtypes = {
            inp.name: self._ort_type_to_numpy(inp.type)
            for inp in self.decoder_sess.get_inputs()
        }
        self._dec_output_names = [out.name for out in self.decoder_sess.get_outputs()]
        self._past_kv_names = [
            name for name in self._dec_input_dtypes if name.startswith("past_key_values.")
        ]

    def load(self) -> None:
        if self.provider == "cuda":
            from core.nemotron_onnx_backend import _register_nvidia_dlls_if_needed

            _register_nvidia_dlls_if_needed()

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is not installed. Run: pip install onnxruntime"
            ) from exc

        paths = ensure_model_files(self.cfg, status_cb=self.status_cb)
        local_dir = Path(self.cfg["local_dir"])
        self.tokenizer = WhisperTokenizer(paths["tokens"])
        self._load_metadata(local_dir, paths.get("config"))
        self.mel_filters = build_whisper_mel_filters(n_mels=self.num_mel_bins)

        sess_opts, providers = self._build_session_options(ort)
        label = self.cfg.get("label", "Whisper ONNX")
        if self.status_cb:
            self.status_cb(f"Loading {label}...", "loading")

        self.encoder_sess = ort.InferenceSession(
            str(paths["encoder"]), sess_options=sess_opts, providers=providers
        )
        self.decoder_sess = ort.InferenceSession(
            str(paths["decoder"]), sess_options=sess_opts, providers=providers
        )
        self._inspect_sessions()
        self.reset_stream()

    def set_language(self, lang: Optional[str]) -> None:
        self.language = language_for_whisper(lang)
        self.reset_stream()

    def set_task(self, task: str, target_language: Optional[str] = None) -> None:
        self.task = self._normalize_task(task)
        if target_language is not None:
            self.target_language = language_for_whisper(target_language)
        self.reset_stream()

    def set_translation(self, enabled: bool, target_language: Optional[str] = None) -> None:
        self.dual_translation = bool(enabled)
        self.task = "translate" if self.dual_translation else "transcribe"
        if target_language is not None:
            self.target_language = language_for_whisper(target_language)
        self.reset_stream()

    def set_rolling_prompt_enabled(self, enabled: bool) -> None:
        self.rolling_prompt_enabled = bool(enabled)

    def clear_prompt(self) -> None:
        pass

    def update_prompt(self, text: str) -> None:
        pass

    def reset_stream(self, hotwords: Optional[str] = None) -> None:
        self._audio_buf.reset()
        self.last_original_text = ""

    def _candidate_lang_ids(self) -> list[tuple[str, int]]:
        if self.allowed_languages:
            pairs = [
                (code, self.lang_to_id[code])
                for code in self.allowed_languages
                if code in self.lang_to_id
            ]
            if pairs:
                return pairs
        return list(self.lang_to_id.items())

    def _resolve_opposite_target_lang(self, detected_code: str) -> Optional[str]:
        """For auto-detected bidirectional translation, map detected source -> target."""
        det = detected_code.lower()
        for pair in self.translation_info.get("directions") or ():
            src = pair.get("source", "*")
            tgt = pair.get("target", "")
            if not tgt or tgt == det:
                continue
            if src == det or src == "*":
                return tgt
        return None

    def _run_decoder_step(
        self,
        input_ids: np.ndarray,
        encoder_hidden_states: np.ndarray,
        *,
        use_cache: bool,
        decoder_kv: Mapping[str, np.ndarray],
        encoder_kv: Mapping[str, np.ndarray],
    ) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
        assert self.decoder_sess is not None
        feed: dict[str, np.ndarray] = {
            "input_ids": input_ids.astype(np.int64, copy=False),
        }
        if "encoder_hidden_states" in self._dec_input_dtypes:
            ehs_dtype = self._dec_input_dtypes["encoder_hidden_states"]
            feed["encoder_hidden_states"] = encoder_hidden_states.astype(ehs_dtype, copy=False)
        if "use_cache_branch" in self._dec_input_dtypes:
            feed["use_cache_branch"] = np.array([use_cache], dtype=np.bool_)

        for past_name in self._past_kv_names:
            dtype = self._dec_input_dtypes[past_name]
            if use_cache:
                if ".encoder." in past_name and past_name in encoder_kv:
                    feed[past_name] = encoder_kv[past_name]
                elif past_name in decoder_kv:
                    feed[past_name] = decoder_kv[past_name]
                else:
                    feed[past_name] = np.empty(
                        (1, self.decoder_heads, 0, self.head_dim), dtype=dtype
                    )
            else:
                feed[past_name] = np.empty(
                    (1, self.decoder_heads, 0, self.head_dim), dtype=dtype
                )

        outputs = self.decoder_sess.run(None, feed)
        out_map = dict(zip(self._dec_output_names, outputs))
        logits = np.asarray(out_map.get("logits", outputs[0]), dtype=np.float32)

        next_dec_kv = dict(decoder_kv)
        next_enc_kv = dict(encoder_kv)
        for out_name, arr in out_map.items():
            if not out_name.startswith("present."):
                continue
            past_key = "past_key_values." + out_name[len("present.") :]
            if ".encoder." in out_name:
                # Encoder cross-attention KV is computed once on prefill (use_cache=False);
                # merged Optimum graphs may return empty tensors on subsequent steps.
                if not use_cache or (past_key not in next_enc_kv and arr.size > 0):
                    next_enc_kv[past_key] = arr
            else:
                next_dec_kv[past_key] = arr

        return logits, next_dec_kv, next_enc_kv

    @staticmethod
    def _softmax_prob(logits_1d: np.ndarray, token_id: int) -> float:
        if token_id < 0 or token_id >= logits_1d.shape[0]:
            return 0.0
        shifted = logits_1d - float(np.max(logits_1d))
        exps = np.exp(shifted)
        denom = float(np.sum(exps))
        if denom <= 0.0:
            return 0.0
        return float(exps[token_id] / denom)

    def _select_next_token(self, logits_1d: np.ndarray, *, is_first: bool) -> int:
        scores = logits_1d.astype(np.float32, copy=True)
        vocab_size = scores.shape[0]
        if self.suppress_tokens.size > 0:
            valid = self.suppress_tokens[self.suppress_tokens < vocab_size]
            scores[valid] = -np.inf
        if is_first and self.begin_suppress_tokens.size > 0:
            valid = self.begin_suppress_tokens[self.begin_suppress_tokens < vocab_size]
            scores[valid] = -np.inf
        # Suppress non-EOS special tokens & timestamps (>= sot_id)
        if self.sot_id < vocab_size:
            scores[self.sot_id :] = -np.inf
        return int(np.argmax(scores))

    def _decode_branch(
        self,
        encoder_hidden_states: np.ndarray,
        *,
        prompt_lang_id: int,
        task_id: int,
        prefill_sot_state: Optional[
            tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], float]
        ] = None,
    ) -> str:
        """Run the decoder KV-cache loop for a single (language, task) branch."""
        assert self.tokenizer is not None
        if prefill_sot_state is not None:
            sot_logits, base_dec_kv, base_enc_kv, no_speech_prob = prefill_sot_state
            dec_kv = dict(base_dec_kv)
            enc_kv = dict(base_enc_kv)
            step_logits = sot_logits
            for tok_id in (prompt_lang_id, task_id, self.notimestamps_id):
                logits, dec_kv, enc_kv = self._run_decoder_step(
                    np.array([[tok_id]], dtype=np.int64),
                    encoder_hidden_states,
                    use_cache=True,
                    decoder_kv=dec_kv,
                    encoder_kv=enc_kv,
                )
                step_logits = logits[0, -1]
        else:
            dec_kv = {}
            enc_kv = {}
            prefix = np.array(
                [[self.sot_id, prompt_lang_id, task_id, self.notimestamps_id]],
                dtype=np.int64,
            )
            logits, dec_kv, enc_kv = self._run_decoder_step(
                prefix,
                encoder_hidden_states,
                use_cache=False,
                decoder_kv=dec_kv,
                encoder_kv=enc_kv,
            )
            no_speech_prob = self._softmax_prob(logits[0, 0], self.nospeech_id)
            if no_speech_prob > self.no_speech_threshold:
                return ""
            step_logits = logits[0, -1]

        max_new = max(1, self.max_length - 4)
        generated: list[int] = []
        for step in range(max_new):
            next_tok = self._select_next_token(step_logits, is_first=(step == 0))
            if next_tok == self.eos_id:
                break
            generated.append(next_tok)
            if _has_repetition_loop(generated):
                generated = _trim_repetition_loop(generated)
                break
            if step + 1 >= max_new:
                break
            logits, dec_kv, enc_kv = self._run_decoder_step(
                np.array([[next_tok]], dtype=np.int64),
                encoder_hidden_states,
                use_cache=True,
                decoder_kv=dec_kv,
                encoder_kv=enc_kv,
            )
            step_logits = logits[0, -1]

        if not generated:
            return ""

        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        if should_reject_whisper_segment(
            text,
            no_speech_prob=no_speech_prob,
            no_speech_threshold=self.no_speech_threshold,
            lower_phantom_re=LOWER_PHANTOM_RE,
            exact_phantoms=EXACT_PHANTOMS,
            soft_phantom_re=SOFT_PHANTOM_RE,
        ):
            return ""
        return text

    def _detect_language_step0(
        self,
        encoder_hidden_states: np.ndarray,
    ) -> Optional[
        tuple[str, int, tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], float]]
    ]:
        """Run Step-0 <|startoftranscript|> prefill to detect spoken language and no_speech_prob."""
        sot_arr = np.array([[self.sot_id]], dtype=np.int64)
        logits, dec_kv, enc_kv = self._run_decoder_step(
            sot_arr,
            encoder_hidden_states,
            use_cache=False,
            decoder_kv={},
            encoder_kv={},
        )
        sot_logits = logits[0, -1]
        no_speech_prob = self._softmax_prob(sot_logits, self.nospeech_id)
        if no_speech_prob > self.no_speech_threshold:
            return None
        candidates = self._candidate_lang_ids()
        det_code, det_id = max(candidates, key=lambda pair: float(sot_logits[pair[1]]))
        return det_code, det_id, (sot_logits, dec_kv, enc_kv, no_speech_prob)

    def _decode_audio(self, audio_16k: np.ndarray, *, min_sec: float) -> str:
        self.last_original_text = ""
        if (
            self.encoder_sess is None
            or self.decoder_sess is None
            or self.tokenizer is None
            or self.mel_filters is None
        ):
            return ""
        if not audio_passes_gate(audio_16k, min_sec=min_sec, min_rms=self.min_rms):
            return ""

        mel = compute_whisper_log_mel(audio_16k, self.mel_filters)
        enc_in = mel.astype(self._enc_input_dtype, copy=False)
        enc_outputs = self.encoder_sess.run(None, {self._enc_input_name: enc_in})
        encoder_hidden_states = enc_outputs[0]

        use_translate = self.task == "translate" and bool(self.translation_info.get("capable"))
        lang_token_role = self.translation_info.get("language_token_role", "source")

        # Same explicit input & output language -> normal single-pass transcription (no-op translation)
        if use_translate and self.language and self.target_language:
            if canonical_language_base(self.language) == canonical_language_base(
                self.target_language
            ):
                use_translate = False

        # Dual-output translation mode: run encoder ONCE, lightweight decoder twice
        # (original transcription + translated text).
        if use_translate and self.dual_translation:
            sot_state = None
            if self.language and self.language.lower() in self.lang_to_id:
                src_code = self.language.lower()
                src_id = self.lang_to_id[src_code]
            else:
                detected = self._detect_language_step0(encoder_hidden_states)
                if detected is None:
                    return ""
                src_code, src_id, sot_state = detected

            tgt_code = (
                self.target_language.lower()
                if self.target_language
                else self._resolve_opposite_target_lang(src_code)
            )
            tgt_id = self.lang_to_id.get(tgt_code) if tgt_code else None

            # Branch 1: original-language transcription
            orig_text = self._decode_branch(
                encoder_hidden_states,
                prompt_lang_id=src_id,
                task_id=self.transcribe_id,
                prefill_sot_state=sot_state,
            )

            # If spoken language already matches output language (e.g. auto detected EN -> EN),
            # skip redundant translation pass and emit transcription directly.
            if not tgt_code or tgt_id is None or canonical_language_base(src_code) == canonical_language_base(tgt_code):
                return orig_text

            # Branch 2: translated text reusing the same encoder_hidden_states
            trans_prompt_lang_id = tgt_id if lang_token_role == "target" else src_id
            trans_text = self._decode_branch(
                encoder_hidden_states,
                prompt_lang_id=trans_prompt_lang_id,
                task_id=self.translate_id,
            )
            if not trans_text:
                return ""
            if orig_text:
                self.last_original_text = orig_text
            return trans_text

        # Single-pass path (normal transcription or single-stream translation)
        task_id = self.translate_id if use_translate else self.transcribe_id
        explicit_lang_code: Optional[str] = None
        if use_translate and lang_token_role == "target":
            explicit_lang_code = self.target_language or self.language
        else:
            explicit_lang_code = self.language

        explicit_lang_id = (
            self.lang_to_id.get(explicit_lang_code.lower()) if explicit_lang_code else None
        )

        if explicit_lang_id is None:
            detected = self._detect_language_step0(encoder_hidden_states)
            if detected is None:
                return ""
            det_code, det_id, sot_state = detected
            if use_translate and lang_token_role == "target":
                tgt_code = self._resolve_opposite_target_lang(det_code)
                prompt_lang_id = self.lang_to_id.get(tgt_code, det_id) if tgt_code else det_id
            else:
                prompt_lang_id = det_id
            return self._decode_branch(
                encoder_hidden_states,
                prompt_lang_id=prompt_lang_id,
                task_id=task_id,
                prefill_sot_state=sot_state,
            )

        return self._decode_branch(
            encoder_hidden_states,
            prompt_lang_id=explicit_lang_id,
            task_id=task_id,
        )

    def accept_audio(self, samples_16k: np.ndarray) -> str:
        self._audio_buf.append(samples_16k)
        if self.encoder_sess is None:
            return ""

        audio = self._audio_buf.ready_for_partial(
            interval_sec=self.partial_interval_sec,
            min_sec=self.partial_min_sec,
            min_new_sec=self.partial_min_new_sec,
        )
        if audio is None:
            return ""

        text = self._decode_audio(audio, min_sec=self.partial_min_sec)
        self._audio_buf.mark_partial_done()
        return text

    def finish_utterance(self, next_hotwords: Optional[str] = None) -> str:
        if self.encoder_sess is None or not self._audio_buf.has_audio:
            self.reset_stream(hotwords=next_hotwords)
            return ""

        audio = self._audio_buf.consume()
        return self._decode_audio(audio, min_sec=self.min_audio_sec)

    def unload(self) -> None:
        self.reset_stream()
        self.encoder_sess = None
        self.decoder_sess = None
        self.tokenizer = None
        self.mel_filters = None
        self.vocab = set()
        gc.collect()
