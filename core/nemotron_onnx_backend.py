"""
Direct ONNX Runtime cache-aware streaming backend for NVIDIA Nemotron
FastConformer-RNNT models (e.g. nvidia/nemotron-speech-streaming-en-0.6b).

Supports raw NeMo 2-file ONNX exports (encoder + fused decoder_joint) with:
  - Pure-Python SentencePiece tokenizer.model protobuf parser & tokens.txt loader
  - Pure-NumPy NeMo-exact streaming log-mel spectrogram frontend (Slaney mel)
  - Auto-detection of encoder input names and cache layouts (batch-first vs layers-first)
  - Reusable batched Modified Beam Search + Hotword ContextGraph (core/rnnt_beam_search.py)
"""

from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

from core.model_manifest import ensure_model_files
from core.rnnt_beam_search import ContextGraph, RNNTModifiedBeamSearch

ASR_SAMPLE_RATE = 16000
_LOG_ZERO_GUARD = float(2.0 ** -24)
_SPIECE_UNDERLINE = "\u2581"


# ------------------------------------------------------------------------------
# Pure-Python SentencePiece / tokens.txt Loaders (Zero External Dependencies)
# ------------------------------------------------------------------------------

def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    raise ValueError("Truncated protobuf varint in SentencePiece model.")


def parse_sentencepiece_model_pieces(data: bytes) -> list[str]:
    """
    Extract ordered vocabulary pieces from a SentencePiece .model protobuf file
    without requiring the `sentencepiece` or `protobuf` packages.
    """
    pieces: list[str] = []
    pos = 0
    n = len(data)
    while pos < n:
        tag, pos = _read_varint(data, pos)
        field_num = tag >> 3
        wire_type = tag & 7
        if wire_type == 2:
            length, pos = _read_varint(data, pos)
            end = pos + length
            if end > n:
                raise ValueError("Truncated length-delimited field in SentencePiece model.")
            if field_num == 1:  # ModelProto.pieces (repeated SentencePiece)
                p_pos = pos
                piece_str = ""
                while p_pos < end:
                    p_tag, p_pos = _read_varint(data, p_pos)
                    p_fn = p_tag >> 3
                    p_wt = p_tag & 7
                    if p_wt == 2:
                        p_len, p_pos = _read_varint(data, p_pos)
                        if p_fn == 1:  # SentencePiece.piece (string)
                            piece_str = data[p_pos : p_pos + p_len].decode("utf-8")
                        p_pos += p_len
                    elif p_wt == 0:
                        _, p_pos = _read_varint(data, p_pos)
                    elif p_wt == 5:
                        p_pos += 4
                    elif p_wt == 1:
                        p_pos += 8
                    else:
                        raise ValueError(f"Unsupported protobuf wire type {p_wt} in SentencePiece.")
                pieces.append(piece_str)
            pos = end
        elif wire_type == 0:
            _, pos = _read_varint(data, pos)
        elif wire_type == 5:
            pos += 4
        elif wire_type == 1:
            pos += 8
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type} in ModelProto.")
    return pieces


def load_vocab_pieces(path: str | Path) -> list[str]:
    """
    Load ordered token piece list [id -> piece] from either:
      - a SentencePiece binary `.model` file, or
      - a sherpa/NeMo `tokens.txt` file ('piece id' per line).
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Tokenizer/vocab file not found: {p}")

    if p.suffix.lower() == ".model":
        pieces = parse_sentencepiece_model_pieces(p.read_bytes())
        if not pieces:
            raise ValueError(f"No vocabulary pieces parsed from {p}")
        return pieces

    indexed: list[tuple[int, str]] = []
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        if not raw_line:
            continue
        if " " in raw_line:
            piece, raw_id = raw_line.rsplit(" ", 1)
            try:
                tid = int(raw_id)
            except ValueError:
                continue
            indexed.append((tid, piece))
    if not indexed:
        raise ValueError(f"No valid token entries found in {p}")

    max_id = max(tid for tid, _ in indexed)
    pieces = [""] * (max_id + 1)
    for tid, piece in indexed:
        if 0 <= tid <= max_id:
            pieces[tid] = piece
    return pieces


def detokenize_pieces(token_ids: list[int], pieces: list[str]) -> str:
    """Convert SentencePiece token IDs into clean readable text."""
    if not token_ids:
        return ""
    out: list[str] = []
    n_vocab = len(pieces)
    for tid in token_ids:
        if tid <= 0 or tid >= n_vocab:
            continue
        piece = pieces[tid]
        if piece in ("<unk>", "<s>", "</s>", "<blk>", "<blank>"):
            continue
        out.append(piece)
    return "".join(out).replace(_SPIECE_UNDERLINE, " ").strip()


# ------------------------------------------------------------------------------
# Pure-NumPy NeMo Log-Mel Spectrogram Frontend (Slaney Mel, CMVN OFF)
# ------------------------------------------------------------------------------

def build_slaney_mel_filterbank(
    sample_rate: int = ASR_SAMPLE_RATE,
    n_fft: int = 512,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
) -> np.ndarray:
    """
    Construct a Slaney-normalized mel filterbank matrix of shape [n_mels, n_fft//2 + 1]
    matching librosa / NeMo AudioToMelSpectrogramPreprocessor (max diff ~3.7e-9).
    """
    if fmax is None:
        fmax = float(sample_rate) / 2.0

    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = float(np.log(6.4) / 27.0)

    def _hz_to_mel(freqs: np.ndarray | float) -> np.ndarray:
        f = np.asarray(freqs, dtype=np.float64)
        mels = f / f_sp
        return np.where(
            f >= min_log_hz,
            min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep,
            mels,
        )

    def _mel_to_hz(mels: np.ndarray | float) -> np.ndarray:
        m = np.asarray(mels, dtype=np.float64)
        freqs = f_sp * m
        return np.where(
            m >= min_log_mel,
            min_log_hz * np.exp(logstep * (m - min_log_mel)),
            freqs,
        )

    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2, dtype=np.float64)
    mel_f = _mel_to_hz(mel_pts)
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]

    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


def load_or_build_mel_filterbank(
    filterbank_path: Optional[Path] = None,
    *,
    sample_rate: int = ASR_SAMPLE_RATE,
    n_fft: int = 512,
    n_mels: int = 128,
) -> np.ndarray:
    n_freqs = n_fft // 2 + 1
    if filterbank_path is not None and filterbank_path.is_file():
        arr = np.fromfile(str(filterbank_path), dtype=np.float32)
        if arr.size == n_mels * n_freqs:
            return arr.reshape(n_mels, n_freqs)
    return build_slaney_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
    )


class StreamingNeMoMelFrontend:
    """
    Incremental NeMo AudioToMelSpectrogramPreprocessor (CMVN OFF).

    Matches PyTorch/NeMo center=True zero-padded STFT with periodic Hann window,
    pre-emphasis 0.97, power spectrum (mag_power=2), Slaney 128-mel filterbank,
    and log(x + 2^-24).
    """

    def __init__(
        self,
        filterbank: np.ndarray,
        *,
        sample_rate: int = ASR_SAMPLE_RATE,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        preemph: float = 0.97,
        log_zero_guard: float = _LOG_ZERO_GUARD,
    ) -> None:
        self.filterbank = np.ascontiguousarray(filterbank, dtype=np.float32)
        self.n_mels = int(self.filterbank.shape[0])
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.preemph = float(preemph)
        self.log_zero_guard = float(log_zero_guard)

        # Periodic Hann window centered inside n_fft frame (matches torch.hann_window(periodic=True))
        n = np.arange(self.win_length, dtype=np.float64)
        hann = (0.5 - 0.5 * np.cos((2.0 * np.pi * n) / float(self.win_length))).astype(np.float32)
        win_padded = np.zeros(self.n_fft, dtype=np.float32)
        pad_left = (self.n_fft - self.win_length) // 2
        win_padded[pad_left : pad_left + self.win_length] = hann
        self._window = win_padded

        self._sample_buf = np.empty(0, dtype=np.float32)
        self._has_prev = False
        self._prev_sample = 0.0
        self.reset()

    def reset(self) -> None:
        # Center=True STFT prepends n_fft // 2 zeros before sample 0
        self._sample_buf = np.zeros(self.n_fft // 2, dtype=np.float32)
        self._has_prev = False
        self._prev_sample = 0.0

    def push(self, samples_16k: np.ndarray) -> np.ndarray:
        """
        Ingest raw 16 kHz float32 samples and return newly completed log-mel frames
        of shape [n_mels, n_frames] (band-major, float32).
        """
        if samples_16k.size == 0:
            return np.empty((self.n_mels, 0), dtype=np.float32)

        x = np.ascontiguousarray(samples_16k, dtype=np.float32)
        if self.preemph > 0.0:
            y = np.empty_like(x)
            if self._has_prev:
                y[0] = x[0] - self.preemph * self._prev_sample
            else:
                y[0] = x[0]
            if x.size > 1:
                y[1:] = x[1:] - self.preemph * x[:-1]
            self._prev_sample = float(x[-1])
            self._has_prev = True
        else:
            y = x

        buf = np.concatenate([self._sample_buf, y]) if self._sample_buf.size else y
        if buf.size < self.n_fft:
            self._sample_buf = buf
            return np.empty((self.n_mels, 0), dtype=np.float32)

        n_frames = 1 + (buf.size - self.n_fft) // self.hop_length
        # Build [n_frames, n_fft] strided view cleanly
        stride = buf.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            buf,
            shape=(n_frames, self.n_fft),
            strides=(stride * self.hop_length, stride),
        )
        windowed = frames * self._window[None, :]
        spec = np.fft.rfft(windowed, n=self.n_fft, axis=-1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32, copy=False)
        mel = self.filterbank @ power.T  # [n_mels, n_frames]
        log_mel = np.log(mel + self.log_zero_guard).astype(np.float32, copy=False)

        consumed = n_frames * self.hop_length
        self._sample_buf = buf[consumed:].copy()
        return log_mel

    def flush(self) -> np.ndarray:
        """Emit remaining frames using center=True trailing zero-padding."""
        pad = np.zeros(self.n_fft // 2, dtype=np.float32)
        buf = np.concatenate([self._sample_buf, pad]) if self._sample_buf.size else pad
        if buf.size < self.n_fft:
            return np.empty((self.n_mels, 0), dtype=np.float32)
        n_frames = 1 + (buf.size - self.n_fft) // self.hop_length
        stride = buf.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            buf,
            shape=(n_frames, self.n_fft),
            strides=(stride * self.hop_length, stride),
        )
        windowed = frames * self._window[None, :]
        spec = np.fft.rfft(windowed, n=self.n_fft, axis=-1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32, copy=False)
        mel = self.filterbank @ power.T
        log_mel = np.log(mel + self.log_zero_guard).astype(np.float32, copy=False)
        self._sample_buf = np.empty(0, dtype=np.float32)
        return log_mel


# ------------------------------------------------------------------------------
# ONNX Runtime Helpers
# ------------------------------------------------------------------------------

def _register_nvidia_dlls_if_needed() -> None:
    if os.name != "nt":
        return
    nvidia_dir = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not nvidia_dir.exists():
        return
    for b in nvidia_dir.glob("*/bin"):
        if b.is_dir():
            b_str = str(b)
            if b_str not in os.environ.get("PATH", ""):
                os.environ["PATH"] = b_str + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(b_str)
            except OSError:
                pass


def _resolve_cache_shape(
    raw_shape: list[Any],
    *,
    layers: int,
    left_context: int,
    dim: int,
    conv_context: int,
    is_time_cache: bool,
) -> tuple[int, ...]:
    """
    Resolve an ONNX encoder cache input shape (handling both batch-first
    [1, 24, 70, 1024] / [1, 24, 1024, 8] and layers-first [24, 1, 70, 1024] /
    [24, 1, 1024, 8] exports, even when some axes are symbolic strings).
    """
    if len(raw_shape) != 4:
        if is_time_cache:
            return (1, layers, dim, conv_context)
        return (1, layers, left_context, dim)

    # If all 4 dims are concrete ints, trust the ONNX graph directly
    if all(isinstance(d, int) and d > 0 for d in raw_shape):
        return tuple(int(d) for d in raw_shape)

    # Detect layers-first vs batch-first from whichever axis has concrete `layers`
    layers_first = isinstance(raw_shape[0], int) and int(raw_shape[0]) == layers
    if is_time_cache:
        defaults = (layers, 1, dim, conv_context) if layers_first else (1, layers, dim, conv_context)
    else:
        defaults = (layers, 1, left_context, dim) if layers_first else (1, layers, left_context, dim)

    resolved: list[int] = []
    for raw_d, fallback in zip(raw_shape, defaults):
        resolved.append(int(raw_d) if isinstance(raw_d, int) and raw_d > 0 else int(fallback))
    return tuple(resolved)


def _onnx_type_to_numpy(ort_type: str, default: np.dtype) -> np.dtype:
    t = str(ort_type or "").lower()
    if "int32" in t:
        return np.dtype(np.int32)
    if "int64" in t:
        return np.dtype(np.int64)
    if "float16" in t:
        return np.dtype(np.float16)
    if "float" in t:
        return np.dtype(np.float32)
    return np.dtype(default)


# ------------------------------------------------------------------------------
# Streaming ASR Backend (ONNX Runtime FastConformer-RNNT)
# ------------------------------------------------------------------------------

class NemotronOnnxStreamingBackend:
    """
    Cache-aware streaming FastConformer-RNNT backend running directly on ONNX Runtime.
    Matches SherpaOnlineTransducerBackend / FasterWhisperBackend's MynaRead interface.
    """

    emit_partials: bool = True
    supports_hotwords: bool = True
    hotwords_format: str = "sherpa"

    def __init__(self, cfg: dict[str, Any], status_cb: Optional[Any] = None) -> None:
        self.cfg = cfg
        self.status_cb = status_cb

        self.encoder_sess: Optional[Any] = None
        self.decoder_sess: Optional[Any] = None
        self.frontend: Optional[StreamingNeMoMelFrontend] = None
        self.beam_decoder: Optional[RNNTModifiedBeamSearch] = None

        self.pieces: list[str] = []
        self.token_to_id: dict[str, int] = {}
        self.vocab: set[str] = set()

        self.provider: str = str(cfg.get("provider", "cpu")).strip().lower()
        self.num_threads: int = int(cfg.get("num_threads", 4))
        self.beam_size: int = int(cfg.get("max_active_paths", 8))
        self.hotwords_score: float = float(cfg.get("hotwords_score", 2.0))
        self.max_symbols_per_frame: int = int(cfg.get("max_symbols_per_frame", 10))
        self.tail_pad_samples: int = int(float(cfg.get("tail_pad_sec", 1.2)) * ASR_SAMPLE_RATE)

        # Populated during load() from config.json / cfg / ONNX metadata
        self.chunk_mel_frames: int = int(cfg.get("chunk_mel_frames", 112))
        self.pre_encode_cache_frames: int = int(cfg.get("pre_encode_cache_frames", 9))
        self.blank_id: int = int(cfg.get("blank_id", 1024))
        self.pred_layers: int = int(cfg.get("prediction_layers", 2))
        self.pred_hidden: int = int(cfg.get("prediction_hidden", 640))

        self._enc_in_names: list[str] = []
        self._dec_in_names: list[str] = []
        self._cache_channel_shape: tuple[int, ...] = (1, 24, 70, 1024)
        self._cache_time_shape: tuple[int, ...] = (1, 24, 1024, 8)
        self._len_dtype: np.dtype = np.dtype(np.int64)
        self._cache_len_dtype: np.dtype = np.dtype(np.int64)
        self._target_dtype: np.dtype = np.dtype(np.int32)
        self._target_len_dtype: np.dtype = np.dtype(np.int32)

        # Streaming state per utterance
        self._mel_buf: np.ndarray = np.empty((128, 0), dtype=np.float32)
        self._pre_encode_cache: np.ndarray = np.zeros((128, 9), dtype=np.float32)
        self._cache_last_channel: Optional[np.ndarray] = None
        self._cache_last_time: Optional[np.ndarray] = None
        self._cache_last_channel_len: Optional[np.ndarray] = None
        self._last_hotwords_str: str = ""
        self._cached_context_graph: Optional[ContextGraph] = None

    def load(self) -> None:
        if self.provider == "cuda":
            _register_nvidia_dlls_if_needed()

        try:
            import onnxruntime as ort
        except ImportError as exc:
            pkg = "onnxruntime-gpu<1.27" if self.provider == "cuda" else "onnxruntime"
            raise RuntimeError(
                f"onnxruntime is not installed. Run: pip install \"{pkg}\""
            ) from exc

        paths = ensure_model_files(self.cfg, status_cb=self.status_cb)

        # Merge optional config.json defaults if shipped with the model
        model_cfg: dict[str, Any] = {}
        cfg_path = paths.get("config")
        if cfg_path is not None and cfg_path.is_file():
            try:
                model_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                model_cfg = {}

        enc_meta = model_cfg.get("encoder") or {}
        dec_meta = model_cfg.get("decoder") or {}
        pp_meta = model_cfg.get("preprocessor") or {}

        self.chunk_mel_frames = int(
            self.cfg.get("chunk_mel_frames", enc_meta.get("chunk_mel_frames", self.chunk_mel_frames))
        )
        self.pre_encode_cache_frames = int(
            self.cfg.get(
                "pre_encode_cache_frames",
                enc_meta.get("pre_encode_cache_frames", self.pre_encode_cache_frames),
            )
        )
        self.pred_layers = int(
            self.cfg.get("prediction_layers", dec_meta.get("prediction_layers", self.pred_layers))
        )
        self.pred_hidden = int(
            self.cfg.get("prediction_hidden", dec_meta.get("prediction_hidden", self.pred_hidden))
        )
        self.max_symbols_per_frame = int(
            self.cfg.get(
                "max_symbols_per_frame",
                dec_meta.get("max_symbols_per_frame", self.max_symbols_per_frame),
            )
        )

        # Load vocabulary (tokens.txt or SentencePiece tokenizer.model)
        self.pieces = load_vocab_pieces(paths["tokens"])
        self.token_to_id = {piece: idx for idx, piece in enumerate(self.pieces) if piece}
        self.vocab = set(self.token_to_id.keys())
        self.blank_id = int(
            self.cfg.get("blank_id", dec_meta.get("blank_id", len(self.pieces)))
        )

        # Build NeMo mel frontend
        n_mels = int(self.cfg.get("feature_dim", pp_meta.get("n_mels", 128)))
        n_fft = int(pp_meta.get("n_fft", 512))
        win_length = int(pp_meta.get("win_length", 400))
        hop_length = int(pp_meta.get("hop_length", 160))
        preemph = float(pp_meta.get("preemph", 0.97))
        fb = load_or_build_mel_filterbank(
            paths.get("filterbank"),
            sample_rate=ASR_SAMPLE_RATE,
            n_fft=n_fft,
            n_mels=n_mels,
        )
        self.frontend = StreamingNeMoMelFrontend(
            fb,
            sample_rate=ASR_SAMPLE_RATE,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            preemph=preemph,
        )

        # Create ONNX Runtime sessions
        if self.status_cb:
            self.status_cb(f"Loading {self.cfg.get('label', 'Nemotron ONNX')}...", "loading")

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3  # Suppress noisy ORT memcpy/EP warnings
        if self.provider == "cuda":
            providers = ["CUDAExecutionProvider"]
            sess_opts.intra_op_num_threads = 1
        else:
            providers = ["CPUExecutionProvider"]
            sess_opts.intra_op_num_threads = max(1, self.num_threads)
            sess_opts.inter_op_num_threads = 1

        self.encoder_sess = ort.InferenceSession(
            str(paths["encoder"]), sess_options=sess_opts, providers=providers
        )
        self.decoder_sess = ort.InferenceSession(
            str(paths["decoder"]), sess_options=sess_opts, providers=providers
        )

        if self.provider == "cuda":
            enc_eps = self.encoder_sess.get_providers()
            if "CUDAExecutionProvider" not in enc_eps:
                self.unload()
                raise RuntimeError(
                    "CUDAExecutionProvider is unavailable in onnxruntime. "
                    "Install CUDA 12 onnxruntime-gpu (<1.27) via setup.bat --cuda."
                )

        # Inspect encoder & decoder I/O signatures
        enc_inputs = self.encoder_sess.get_inputs()
        if len(enc_inputs) < 5:
            raise RuntimeError(
                f"Expected cache-aware encoder with 5 inputs, got {len(enc_inputs)}: "
                f"{[i.name for i in enc_inputs]}"
            )
        self._enc_in_names = [inp.name for inp in enc_inputs[:5]]
        self._len_dtype = _onnx_type_to_numpy(enc_inputs[1].type, np.dtype(np.int64))
        self._cache_len_dtype = _onnx_type_to_numpy(enc_inputs[4].type, np.dtype(np.int64))

        layers = int(enc_meta.get("layers", 24))
        dim = int(enc_meta.get("dim", 1024))
        ch_cfg = enc_meta.get("cache_last_channel_shape")
        tm_cfg = enc_meta.get("cache_last_time_shape")
        left_ctx = int(ch_cfg[2]) if isinstance(ch_cfg, list) and len(ch_cfg) == 4 else 70
        conv_ctx = int(tm_cfg[3]) if isinstance(tm_cfg, list) and len(tm_cfg) == 4 else 8

        self._cache_channel_shape = _resolve_cache_shape(
            list(enc_inputs[2].shape),
            layers=layers,
            left_context=left_ctx,
            dim=dim,
            conv_context=conv_ctx,
            is_time_cache=False,
        )
        self._cache_time_shape = _resolve_cache_shape(
            list(enc_inputs[3].shape),
            layers=layers,
            left_context=left_ctx,
            dim=dim,
            conv_context=conv_ctx,
            is_time_cache=True,
        )

        dec_inputs = self.decoder_sess.get_inputs()
        if len(dec_inputs) < 5:
            raise RuntimeError(
                f"Expected fused RNNT decoder_joint with 5 inputs, got {len(dec_inputs)}: "
                f"{[i.name for i in dec_inputs]}"
            )
        self._dec_in_names = [inp.name for inp in dec_inputs[:5]]
        self._target_dtype = _onnx_type_to_numpy(dec_inputs[1].type, np.dtype(np.int32))
        self._target_len_dtype = _onnx_type_to_numpy(dec_inputs[2].type, np.dtype(np.int32))
        st_shape = list(dec_inputs[3].shape)
        if len(st_shape) == 3:
            if isinstance(st_shape[0], int) and st_shape[0] > 0:
                self.pred_layers = int(st_shape[0])
            if isinstance(st_shape[2], int) and st_shape[2] > 0:
                self.pred_hidden = int(st_shape[2])

        self.beam_decoder = RNNTModifiedBeamSearch(
            blank_id=self.blank_id,
            num_layers=self.pred_layers,
            hidden_size=self.pred_hidden,
            beam_size=self.beam_size,
            max_symbols_per_frame=self.max_symbols_per_frame,
            target_dtype=self._target_dtype,
            target_len_dtype=self._target_len_dtype,
        )
        self._last_hotwords_str = ""
        self._cached_context_graph = None
        self.reset_stream()

    def _decoder_step(
        self,
        enc_frame_b: np.ndarray,
        targets: np.ndarray,
        target_lens: np.ndarray,
        h_in: np.ndarray,
        c_in: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.decoder_sess is not None
        names = self._dec_in_names
        out = self.decoder_sess.run(
            None,
            {
                names[0]: enc_frame_b,
                names[1]: targets,
                names[2]: target_lens,
                names[3]: h_in,
                names[4]: c_in,
            },
        )
        logits = out[0]
        # Reshape [B, 1, 1, V] -> [B, V]
        logits_2d = logits.reshape(logits.shape[0], -1)
        return logits_2d, out[2], out[3]

    def _run_encoder_chunk(self, new_mel: np.ndarray) -> None:
        """
        Feed [n_mels, chunk_mel_frames] through cache-aware encoder (with pre-encode
        cache prepended) and advance RNNT beam search over all emitted encoder frames.
        """
        assert self.encoder_sess is not None and self.beam_decoder is not None
        assert (
            self._cache_last_channel is not None
            and self._cache_last_time is not None
            and self._cache_last_channel_len is not None
        )

        # Prepend pre_encode_cache_frames (9) to current chunk -> [1, n_mels, total_frames]
        full_mel = np.concatenate([self._pre_encode_cache, new_mel], axis=1)
        if self.pre_encode_cache_frames > 0:
            self._pre_encode_cache = full_mel[:, -self.pre_encode_cache_frames :].copy()

        total_frames = int(full_mel.shape[1])
        audio_sig = np.ascontiguousarray(full_mel[None, :, :], dtype=np.float32)
        sig_len = np.array([total_frames], dtype=self._len_dtype)

        names = self._enc_in_names
        eo = self.encoder_sess.run(
            None,
            {
                names[0]: audio_sig,
                names[1]: sig_len,
                names[2]: self._cache_last_channel,
                names[3]: self._cache_last_time,
                names[4]: self._cache_last_channel_len,
            },
        )
        encoded = eo[0]  # [1, D, T_out]
        enc_len = int(eo[1][0]) if eo[1].size > 0 else int(encoded.shape[2])
        self._cache_last_channel = eo[2]
        self._cache_last_time = eo[3]
        self._cache_last_channel_len = eo[4]

        valid_t = min(enc_len, int(encoded.shape[2]))
        if valid_t > 0:
            self.beam_decoder.decode_frames(encoded[0, :, :valid_t], self._decoder_step)

    def _drain_full_chunks(self) -> None:
        chunk_frames = self.chunk_mel_frames
        while self._mel_buf.shape[1] >= chunk_frames:
            chunk = self._mel_buf[:, :chunk_frames]
            self._mel_buf = self._mel_buf[:, chunk_frames:]
            self._run_encoder_chunk(chunk)

    def _resolve_context_graph(self, hotwords: Optional[str]) -> Optional[ContextGraph]:
        if hotwords is None:
            return self._cached_context_graph
        hw = str(hotwords or "")
        if hw != self._last_hotwords_str:
            self._last_hotwords_str = hw
            self._cached_context_graph = ContextGraph.from_hotwords_str(
                hw, self.token_to_id, default_score=self.hotwords_score
            )
        return self._cached_context_graph

    def reset_stream(self, hotwords: Optional[str] = None) -> None:
        n_mels = self.frontend.n_mels if self.frontend is not None else 128
        if self.frontend is not None:
            self.frontend.reset()
        self._mel_buf = np.empty((n_mels, 0), dtype=np.float32)
        self._pre_encode_cache = np.zeros(
            (n_mels, self.pre_encode_cache_frames), dtype=np.float32
        )
        self._cache_last_channel = np.zeros(self._cache_channel_shape, dtype=np.float32)
        self._cache_last_time = np.zeros(self._cache_time_shape, dtype=np.float32)
        self._cache_last_channel_len = np.zeros((1,), dtype=self._cache_len_dtype)
        ctx = self._resolve_context_graph(hotwords)
        if self.beam_decoder is not None:
            self.beam_decoder.reset(context_graph=ctx)

    def accept_audio(self, samples_16k: np.ndarray) -> str:
        if (
            self.encoder_sess is None
            or self.decoder_sess is None
            or self.frontend is None
            or self.beam_decoder is None
        ):
            return ""
        if samples_16k.size > 0:
            mel = self.frontend.push(samples_16k)
            if mel.shape[1] > 0:
                self._mel_buf = (
                    np.concatenate([self._mel_buf, mel], axis=1)
                    if self._mel_buf.shape[1] > 0
                    else mel
                )
            self._drain_full_chunks()
        return detokenize_pieces(self.beam_decoder.best_tokens(finalize=False), self.pieces)

    def finish_utterance(self, next_hotwords: Optional[str] = None) -> str:
        if (
            self.encoder_sess is None
            or self.decoder_sess is None
            or self.frontend is None
            or self.beam_decoder is None
        ):
            return ""

        # Append silence tail so right-context lookahead flushes trailing words
        if self.tail_pad_samples > 0:
            tail_mel = self.frontend.push(np.zeros(self.tail_pad_samples, dtype=np.float32))
            if tail_mel.shape[1] > 0:
                self._mel_buf = (
                    np.concatenate([self._mel_buf, tail_mel], axis=1)
                    if self._mel_buf.shape[1] > 0
                    else tail_mel
                )
        flush_mel = self.frontend.flush()
        if flush_mel.shape[1] > 0:
            self._mel_buf = (
                np.concatenate([self._mel_buf, flush_mel], axis=1)
                if self._mel_buf.shape[1] > 0
                else flush_mel
            )

        self._drain_full_chunks()

        # Pad any remaining partial chunk up to chunk_mel_frames
        rem = int(self._mel_buf.shape[1])
        if rem > 0:
            pad_cols = self.chunk_mel_frames - rem
            if pad_cols > 0:
                # Pad with log-silence (matches NeMo pad_value=0 after log guard)
                pad_val = float(np.log(self.frontend.log_zero_guard))
                pad = np.full((self.frontend.n_mels, pad_cols), pad_val, dtype=np.float32)
                final_chunk = np.concatenate([self._mel_buf, pad], axis=1)
            else:
                final_chunk = self._mel_buf[:, : self.chunk_mel_frames]
            self._mel_buf = np.empty((self.frontend.n_mels, 0), dtype=np.float32)
            self._run_encoder_chunk(final_chunk)

        text = detokenize_pieces(self.beam_decoder.best_tokens(finalize=True), self.pieces)
        self.reset_stream(hotwords=next_hotwords)
        return text

    def unload(self) -> None:
        self.encoder_sess = None
        self.decoder_sess = None
        self.frontend = None
        self.beam_decoder = None
        self._cache_last_channel = None
        self._cache_last_time = None
        self._cache_last_channel_len = None
        self._cached_context_graph = None
        self._last_hotwords_str = ""
        self.pieces = []
        self.token_to_id = {}
        self.vocab = set()
        gc.collect()
