import struct

import numpy as np
import pytest

from core import audio_pipeline as ap


def test_strip_trailing_lang_tag():
    assert ap.strip_trailing_lang_tag("Hello world <en-US>") == "Hello world"
    assert ap.strip_trailing_lang_tag("Bonjour <fr>  ") == "Bonjour"
    assert ap.strip_trailing_lang_tag("Plain text") == "Plain text"


def test_make_infinite_wav_header():
    hdr = ap.make_infinite_wav_header(48000, channels=2, bits_per_sample=16)
    assert len(hdr) == 44
    riff, _, wave, fmt, fmt_sz, pcm, ch, sr, br, ba, bps, data, data_sz = struct.unpack(
        "<4sI4s4sIHHIIHH4sI", hdr
    )
    assert riff == b"RIFF"
    assert wave == b"WAVE"
    assert fmt == b"fmt "
    assert fmt_sz == 16
    assert pcm == 1
    assert ch == 2
    assert sr == 48000
    assert br == 48000 * 2 * 2
    assert ba == 4
    assert bps == 16
    assert data == b"data"
    assert data_sz == 0x7FFFF000


def test_streaming_resampler_exact_and_fractional():
    # Exact 3x integer decimation (48 kHz -> 16 kHz) preserves tail across packets
    rs = ap.StreamingResampler(16000)
    out1 = rs.push(np.ones(10, dtype=np.float32), 48000)
    assert out1.size == 3  # 1 sample left in tail
    out2 = rs.push(np.ones(2, dtype=np.float32), 48000)
    assert out2.size == 1  # tail + 2 = 3 -> 1 output sample
    assert np.allclose(out2, 1.0)

    # Fractional fallback (44.1 kHz -> 16 kHz) produces finite float32 output
    rs_frac = ap.StreamingResampler(16000)
    out_frac = rs_frac.push(np.linspace(-0.5, 0.5, 4410, dtype=np.float32), 44100)
    assert out_frac.dtype == np.float32
    assert 1550 <= out_frac.size <= 1610


def test_chunk_gate_start_roll_and_silence_flush():
    gate = ap.ChunkGate(max_sec=2.0)
    silence = np.zeros(1600, dtype=np.float32)  # 0.1 s
    tone = np.full(8000, 0.1, dtype=np.float32)  # 0.5 s

    # Pure silence emits nothing
    assert gate.push(silence, 1.0) == []

    # Speech starts utterance with preroll attached
    ev_start = gate.push(tone, 2.0)
    assert len(ev_start) == 1
    assert ev_start[0][0] == "start"
    utt_id = ev_start[0][1]
    assert ev_start[0][3] is not None
    assert ev_start[0][3].size == silence.size + tone.size

    # Continuous audio rolls when reaching max_sec (2.0 s)
    rolled = False
    t = 2.5
    for _ in range(5):
        evs = gate.push(tone, t)
        t += 0.5
        if any(e[0] == "end" and e[1] == utt_id for e in evs):
            rolled = True
            break
    assert rolled is True

    # Sustained silence flushes active chunk
    flushed = False
    for _ in range(20):
        evs = gate.push(silence, t)
        t += 0.1
        if any(e[0] == "end" for e in evs):
            flushed = True
            break
    assert flushed is True


def test_build_backend_dispatch_and_unknown_engine():
    b = ap.build_backend({"engine": "sherpa_online_transducer"})
    assert isinstance(b, ap.SherpaOnlineTransducerBackend)

    from core.nemotron_onnx_backend import NemotronOnnxStreamingBackend

    b2 = ap.build_backend({"engine": "nemotron_onnx_streaming"})
    assert isinstance(b2, NemotronOnnxStreamingBackend)

    with pytest.raises(ValueError, match="Unknown engine"):
        ap.build_backend({"engine": "nonexistent"})
