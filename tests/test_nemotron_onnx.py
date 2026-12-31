from pathlib import Path

import numpy as np
import pytest

from core.model_languages import get_model_languages
from core.model_manifest import USER_MODELS
from core.nemotron_onnx_backend import (
    StreamingNeMoMelFrontend,
    _resolve_cache_shape,
    build_slaney_mel_filterbank,
    detokenize_pieces,
    load_vocab_pieces,
    parse_sentencepiece_model_pieces,
)
from core.rnnt_beam_search import ContextGraph, RNNTModifiedBeamSearch


def _encode_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _make_fake_sp_model(pieces: list[str]) -> bytes:
    buf = bytearray()
    for p in pieces:
        pb = p.encode("utf-8")
        # SentencePiece: field 1 (string piece) + field 2 (float score = 0.0, wire type 5)
        entry = b"\x0a" + _encode_varint(len(pb)) + pb + b"\x15\x00\x00\x00\x00"
        # ModelProto: field 1 (repeated SentencePiece)
        buf += b"\x0a" + _encode_varint(len(entry)) + entry
    return bytes(buf)


def test_pure_python_sentencepiece_parser_and_tokens_txt(tmp_path: Path):
    expected = ["<unk>", "\u2581hello", "\u2581world", "ing", "!"]
    sp_path = tmp_path / "tokenizer.model"
    sp_path.write_bytes(_make_fake_sp_model(expected))

    assert parse_sentencepiece_model_pieces(sp_path.read_bytes()) == expected
    assert load_vocab_pieces(sp_path) == expected

    txt_path = tmp_path / "tokens.txt"
    txt_path.write_text(
        "\n".join(f"{piece} {i}" for i, piece in enumerate(expected)) + "\n",
        encoding="utf-8",
    )
    assert load_vocab_pieces(txt_path) == expected
    assert detokenize_pieces([1, 2, 4], expected) == "hello world!"
    assert detokenize_pieces([0, 1, 999], expected) == "hello"


def test_streaming_mel_frontend_matches_full_batch():
    rng = np.random.default_rng(42)
    audio = (rng.standard_normal(16000) * 0.25).astype(np.float32)
    fb = build_slaney_mel_filterbank(sample_rate=16000, n_fft=512, n_mels=128)
    assert fb.shape == (128, 257)
    assert fb.dtype == np.float32
    assert np.all(fb >= 0.0)

    # Full one-shot pass
    fe_full = StreamingNeMoMelFrontend(fb)
    m_full = np.concatenate([fe_full.push(audio), fe_full.flush()], axis=1)

    # Chunked 333-sample streaming pass (misaligned with hop_length=160)
    fe_stream = StreamingNeMoMelFrontend(fb)
    parts = []
    for i in range(0, audio.size, 333):
        chunk = fe_stream.push(audio[i : i + 333])
        if chunk.shape[1] > 0:
            parts.append(chunk)
    parts.append(fe_stream.flush())
    m_stream = np.concatenate(parts, axis=1)

    assert m_stream.shape == m_full.shape
    assert np.allclose(m_stream, m_full, atol=1e-5)


def test_resolve_cache_shape_batch_first_and_layers_first():
    # Shameez dynamic batch-first
    assert _resolve_cache_shape(
        ["b", 24, "ctx", 1024], layers=24, left_context=70, dim=1024, conv_context=8, is_time_cache=False
    ) == (1, 24, 70, 1024)
    assert _resolve_cache_shape(
        ["b", 24, 1024, "t"], layers=24, left_context=70, dim=1024, conv_context=8, is_time_cache=True
    ) == (1, 24, 1024, 8)
    # Potgieterdl concrete layers-first
    assert _resolve_cache_shape(
        [24, 1, 70, 1024], layers=24, left_context=70, dim=1024, conv_context=8, is_time_cache=False
    ) == (24, 1, 70, 1024)
    assert _resolve_cache_shape(
        [24, 1, 1024, 8], layers=24, left_context=70, dim=1024, conv_context=8, is_time_cache=True
    ) == (24, 1, 1024, 8)


def test_context_graph_bonus_refund_and_overlap():
    # Phrase [1, 2] weight 2.0 -> total +4.0 banked on full match; partial [1] refunded on mismatch
    cg = ContextGraph([([1, 2], 2.0), ([2, 3], 1.5)])

    # False start: 1 -> 9 (mismatch) -> net bonus must be 0.0
    s = cg.root
    s, d1 = cg.forward_one_step(s, 1)
    assert d1 == pytest.approx(2.0)
    s, d2 = cg.forward_one_step(s, 9)
    assert d1 + d2 == pytest.approx(0.0)
    assert s is cg.root

    # Full match [1, 2] followed by mismatch [9] keeps +4.0 permanently
    s = cg.root
    s, d1 = cg.forward_one_step(s, 1)
    s, d2 = cg.forward_one_step(s, 2)
    s, d3 = cg.forward_one_step(s, 9)
    assert d1 + d2 + d3 == pytest.approx(4.0)

    # Overlapping match [1, 2, 3] earns [1, 2] (+4.0) and [2, 3] (+3.0)
    s = cg.root
    total = 0.0
    for tok in (1, 2, 3):
        s, d = cg.forward_one_step(s, tok)
        total += d
    assert total == pytest.approx(7.0)

    # Uncompleted partial at utterance end gets refunded by finalize()
    s = cg.root
    s, d1 = cg.forward_one_step(s, 1)
    assert d1 + cg.finalize(s) == pytest.approx(0.0)


def test_context_graph_bpe_reencoding_from_sherpa_hotwords():
    # Lower token_id = higher BPE merge priority
    pieces = ["<unk>", "or", "an", "ag", "\u2581T", "\u2581To", "ra", "na", "g", "a"]
    tok2id = {p: i for i, p in enumerate(pieces)}
    # Even if sherpa greedy input says "▁To ra na g a :3", BPE merge order adds [▁T, or, an, ag, a]
    cg = ContextGraph.from_hotwords_str("\u2581To ra na g a :3", tok2id)
    assert cg is not None
    s = cg.root
    total = 0.0
    for piece in ("\u2581T", "or", "an", "ag", "a"):
        s, d = cg.forward_one_step(s, tok2id[piece])
        total += d
    assert total == pytest.approx(15.0)
    assert cg.finalize(s) == pytest.approx(0.0)


def test_rnnt_modified_beam_search_multi_symbol_and_hotword_flip():
    # Vocab: 0=<unk>, 1=A, 2=B, 3=C, 4=blank
    blank_id = 4
    decoder = RNNTModifiedBeamSearch(
        blank_id=blank_id, num_layers=1, hidden_size=2, beam_size=4, max_symbols_per_frame=4
    )

    # Synthetic decoder_joint:
    # Frame 0 emits two symbols in one frame: after blank -> favors 1 (A) slightly over 2 (B);
    # after 1 -> favors 3 (C); after 2 -> favors 3 (C); after 3 -> favors blank.
    def mock_step(enc_b, targets, target_lens, h_in, c_in):
        B = enc_b.shape[0]
        logits = np.full((B, 5), -8.0, dtype=np.float32)
        for i in range(B):
            prev = int(targets[i, 0])
            if prev == blank_id:
                logits[i, 1] = 2.0   # A slightly preferred acoustically
                logits[i, 2] = 1.0   # B is runner-up (-1.0 behind A)
                logits[i, blank_id] = -2.0
            elif prev in (1, 2):
                logits[i, 3] = 2.5   # second symbol C on same frame!
                logits[i, blank_id] = -2.0
            else:
                logits[i, blank_id] = 4.0
        return logits, h_in + 1.0, c_in + 1.0

    enc = np.zeros((1, 4, 1), dtype=np.float32)

    # Without hotwords: picks [1, 3] (both emitted on frame 0!)
    decoder.reset(context_graph=None)
    decoder.decode_frames(enc, mock_step)
    assert decoder.best_tokens(finalize=True) == [1, 3]

    # With hotword [2, 3] weight 2.0: flips cleanly to [2, 3]!
    cg = ContextGraph([([2, 3], 2.0)])
    decoder.reset(context_graph=cg)
    decoder.decode_frames(enc, mock_step)
    assert decoder.best_tokens(finalize=True) == [2, 3]


def test_nemotron_en_models_are_english_only_in_language_selector():
    assert get_model_languages(USER_MODELS["nemotron_en_fp16"]) == []
    assert get_model_languages(USER_MODELS["nemotron_en_int8"]) == []
    assert get_model_languages(USER_MODELS["nemotron_en_int4_cuda"]) == []
    assert get_model_languages(USER_MODELS["nemotron_en_int4_cpu"]) == []
