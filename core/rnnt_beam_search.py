"""
Reusable Modified Beam Search & Hotword Context Graph for RNNT ONNX models.

Implements:
  - ContextGraph: Aho-Corasick prefix trie with failure links and exact
    bonus/refund scoring for subword hotword biasing (matching sherpa-onnx's
    ContextGraph behavior and accepting DictionaryManager.format_sherpa_hotwords
    payloads).
  - RNNTModifiedBeamSearch: Batched modified beam search for fused NeMo
    decoder_joint RNNT models (with stateful streaming across chunks).
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

# step_fn(enc_frame_b, targets, target_lengths, h_in, c_in)
#   -> (logits[B, V], h_out[L, B, H], c_out[L, B, H])
DecoderStepFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]


class ContextNode:
    """Single state in an Aho-Corasick hotword prefix trie."""

    __slots__ = (
        "token",
        "node_score",
        "ancestor_end_score",
        "is_end",
        "next",
        "fail",
    )

    def __init__(self, token: int = -1, node_score: float = 0.0) -> None:
        self.token: int = token
        self.node_score: float = node_score
        self.ancestor_end_score: float = 0.0
        self.is_end: bool = False
        self.next: dict[int, ContextNode] = {}
        self.fail: Optional[ContextNode] = None

    @property
    def credit(self) -> float:
        """Score accumulated since the deepest strict end-node ancestor."""
        return self.node_score - self.ancestor_end_score

    @property
    def refundable(self) -> float:
        """Unbanked partial-match bonus to refund if this match diverges."""
        return 0.0 if self.is_end else self.credit


class ContextGraph:
    """
    Subword prefix trie with Aho-Corasick failure links for RNNT hotword biasing.

    Scoring invariant:
      - Advancing along a hotword prefix adds `+weight` per matched token.
      - Completing a hotword permanently banks its score (`refundable` becomes 0).
      - Diverging from an incomplete prefix refunds the exact unbanked prefix
        score (`-state.refundable`) so false starts gain zero net boost.
      - At utterance end, `finalize(state)` refunds any uncompleted partial match.
    """

    def __init__(self, phrases: list[tuple[list[int], float]]) -> None:
        self.root = ContextNode(token=-1, node_score=0.0)
        self.root.fail = self.root
        self._num_phrases = 0

        # 1. Insert all phrases into the trie
        for token_ids, weight in phrases:
            if not token_ids or weight <= 0.0 or not math.isfinite(weight):
                continue
            cur = self.root
            for tok in token_ids:
                nxt = cur.next.get(tok)
                cand_score = cur.node_score + float(weight)
                if nxt is None:
                    nxt = ContextNode(token=tok, node_score=cand_score)
                    cur.next[tok] = nxt
                elif cand_score > nxt.node_score:
                    nxt.node_score = cand_score
                cur = nxt
            cur.is_end = True
            self._num_phrases += 1

        # 2. Propagate ancestor_end_score top-down and build BFS failure links
        self._build_links()

    def _build_links(self) -> None:
        queue: collections.deque[tuple[ContextNode, float]] = collections.deque()

        for child in self.root.next.values():
            child.ancestor_end_score = 0.0
            child.fail = self.root
            next_anc = child.node_score if child.is_end else 0.0
            queue.append((child, next_anc))

        while queue:
            node, anc_end_score = queue.popleft()
            for tok, child in node.next.items():
                child.ancestor_end_score = anc_end_score
                f = node.fail
                while f is not None and f is not self.root and tok not in f.next:
                    f = f.fail
                if f is not None and tok in f.next:
                    child.fail = f.next[tok]
                else:
                    child.fail = self.root
                next_anc = child.node_score if child.is_end else anc_end_score
                queue.append((child, next_anc))

    @property
    def num_phrases(self) -> int:
        return self._num_phrases

    def forward_one_step(
        self, state: ContextNode, token: int
    ) -> tuple[ContextNode, float]:
        """Advance state by one non-blank token and return (next_state, score_delta)."""
        cur: Optional[ContextNode] = state
        while cur is not None and cur is not self.root and token not in cur.next:
            cur = cur.fail
        if cur is not None and token in cur.next:
            nxt = cur.next[token]
        else:
            nxt = self.root

        delta = nxt.credit - state.refundable
        return nxt, delta

    def finalize(self, state: ContextNode) -> float:
        """Refund any incomplete partial-match bonus at utterance end."""
        return -state.refundable

    def candidate_tokens(self, state: ContextNode) -> set[int]:
        """
        Return outgoing hotword token IDs reachable from `state` (including its
        fail chain up to root) so boosted tokens are evaluated even if their
        unboosted acoustic log-prob is outside top-K.
        """
        tokens: set[int] = set()
        cur: Optional[ContextNode] = state
        while cur is not None:
            if cur.next:
                tokens.update(cur.next.keys())
            if cur is self.root:
                break
            cur = cur.fail
        return tokens

    @staticmethod
    def _bpe_encode_normalized(
        normalized_text: str, token_to_id: dict[str, int]
    ) -> list[int]:
        """
        Pure-Python SentencePiece BPE merge encoding using token ID order
        (lower token_id = earlier BPE merge = higher priority).
        """
        if not normalized_text or not token_to_id:
            return []
        syms = list(normalized_text)
        while len(syms) >= 2:
            best_idx = -1
            best_rank = 10**9
            for i in range(len(syms) - 1):
                merged = syms[i] + syms[i + 1]
                tid = token_to_id.get(merged)
                if tid is not None and tid < best_rank:
                    best_rank = tid
                    best_idx = i
            if best_idx < 0:
                break
            syms[best_idx : best_idx + 2] = [syms[best_idx] + syms[best_idx + 1]]

        ids: list[int] = []
        for sym in syms:
            tid = token_to_id.get(sym)
            if tid is None:
                return []
            ids.append(tid)
        return ids

    @classmethod
    def from_hotwords_str(
        cls,
        hotwords_str: str,
        token_to_id: dict[str, int],
        default_score: float = 2.0,
    ) -> Optional[ContextGraph]:
        """
        Parse sherpa-onnx hotword lines ('▁E mi ko :2.5') into a ContextGraph.

        In addition to the provided subword sequence, reconstructs the normalized
        SentencePiece string and computes its true BPE merge-order tokenization
        so hotwords match the model's exact SentencePiece segmentation.
        Returns None if no valid phrases are present.
        """
        if not hotwords_str or not token_to_id:
            return None

        phrases: list[tuple[list[int], float]] = []
        seen: set[tuple[int, ...]] = set()
        for raw_line in hotwords_str.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split()
            weight = float(default_score)
            if parts and parts[-1].startswith(":"):
                try:
                    w = float(parts[-1][1:])
                    if math.isfinite(w) and w > 0.0:
                        weight = w
                except ValueError:
                    pass
                parts = parts[:-1]

            if not parts:
                continue

            # 1) True SentencePiece BPE merge-order tokenization of the reconstructed phrase
            reconstructed = "".join(parts)
            bpe_ids = cls._bpe_encode_normalized(reconstructed, token_to_id)
            if bpe_ids:
                key = tuple(bpe_ids)
                if key not in seen:
                    seen.add(key)
                    phrases.append((bpe_ids, weight))

            # 2) Also include the explicit piece sequence if it differs (e.g. custom splits)
            raw_ids: list[int] = []
            valid = True
            for piece in parts:
                tid = token_to_id.get(piece)
                if tid is None:
                    valid = False
                    break
                raw_ids.append(tid)
            if valid and raw_ids:
                key = tuple(raw_ids)
                if key not in seen:
                    seen.add(key)
                    phrases.append((raw_ids, weight))

        if not phrases:
            return None
        return cls(phrases)


@dataclass
class Hypothesis:
    """Active beam hypothesis for fused RNNT decoder_joint modified beam search."""

    ys: tuple[int, ...]
    log_prob: float
    h: np.ndarray  # [num_layers, hidden_size] LSTM state BEFORE ys[-1]
    c: np.ndarray  # [num_layers, hidden_size] LSTM state BEFORE ys[-1]
    context_state: Optional[ContextNode] = None


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable log-softmax along the last axis."""
    x = logits.astype(np.float32, copy=False)
    max_x = np.max(x, axis=-1, keepdims=True)
    shifted = x - max_x
    log_sum = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - log_sum


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class RNNTModifiedBeamSearch:
    """
    Stateful streaming Modified Beam Search decoder for fused RNNT decoder_joint graphs.

    Matches sherpa-onnx's modified_beam_search semantics:
      - Evaluates all active beams in a single batched decoder_joint call per encoder frame.
      - Emits at most one non-blank symbol per encoder frame (keeping beams synchronous).
      - Supports exact prefix merging (logaddexp) and hotword ContextGraph biasing.
      - Falls back to standard greedy multi-symbol decoding when beam_size <= 1 and no
        hotwords are active.
    """

    def __init__(
        self,
        *,
        blank_id: int,
        num_layers: int,
        hidden_size: int,
        beam_size: int = 8,
        max_symbols_per_frame: int = 10,
        target_dtype: np.dtype = np.dtype(np.int32),
        target_len_dtype: np.dtype = np.dtype(np.int32),
    ) -> None:
        self.blank_id = int(blank_id)
        self.num_layers = int(num_layers)
        self.hidden_size = int(hidden_size)
        self.beam_size = max(1, int(beam_size))
        self.max_symbols_per_frame = max(1, int(max_symbols_per_frame))
        self.target_dtype = np.dtype(target_dtype)
        self.target_len_dtype = np.dtype(target_len_dtype)

        self.context_graph: Optional[ContextGraph] = None
        self.hyps: list[Hypothesis] = []
        self.reset()

    def reset(self, context_graph: Optional[ContextGraph] = None) -> None:
        self.context_graph = context_graph
        h0 = np.zeros((self.num_layers, self.hidden_size), dtype=np.float32)
        c0 = np.zeros((self.num_layers, self.hidden_size), dtype=np.float32)
        ctx0 = context_graph.root if context_graph is not None else None
        self.hyps = [
            Hypothesis(
                ys=(self.blank_id,),
                log_prob=0.0,
                h=h0,
                c=c0,
                context_state=ctx0,
            )
        ]

    def decode_frames(
        self,
        encoder_outputs: np.ndarray,
        step_fn: DecoderStepFn,
    ) -> None:
        """
        Consume encoder frames of shape [D, T] (or [1, D, T]) and update active beams.
        """
        if encoder_outputs.ndim == 3:
            enc = encoder_outputs[0]
        elif encoder_outputs.ndim == 2:
            enc = encoder_outputs
        else:
            raise ValueError(f"Expected 2D or 3D encoder_outputs, got {encoder_outputs.shape}")

        num_frames = int(enc.shape[1])
        if num_frames <= 0:
            return

        if self.beam_size <= 1 and self.context_graph is None:
            self._decode_greedy(enc, step_fn)
            return

        for t in range(num_frames):
            self._decode_frame_beam(enc[:, t], step_fn)

    def _decode_greedy(self, enc: np.ndarray, step_fn: DecoderStepFn) -> None:
        """Fast single-beam greedy RNNT loop (up to max_symbols_per_frame per frame)."""
        hyp = self.hyps[0]
        ys = list(hyp.ys)
        h = hyp.h
        c = hyp.c
        log_prob = hyp.log_prob

        tlen = np.ones((1,), dtype=self.target_len_dtype)
        num_frames = int(enc.shape[1])

        for t in range(num_frames):
            enc_frame = np.ascontiguousarray(enc[:, t][None, :, None], dtype=np.float32)
            for _ in range(self.max_symbols_per_frame):
                targets = np.array([[ys[-1]]], dtype=self.target_dtype)
                logits, h_out, c_out = step_fn(
                    enc_frame,
                    targets,
                    tlen,
                    h[:, None, :],
                    c[:, None, :],
                )
                row = logits[0]
                tok = int(np.argmax(row))
                if tok == self.blank_id:
                    break
                ys.append(tok)
                h = h_out[:, 0, :]
                c = c_out[:, 0, :]

        self.hyps = [
            Hypothesis(
                ys=tuple(ys),
                log_prob=log_prob,
                h=h,
                c=c,
                context_state=hyp.context_state,
            )
        ]

    def _decode_frame_beam(
        self, enc_frame_1d: np.ndarray, step_fn: DecoderStepFn
    ) -> None:
        """
        Time-synchronous RNNT beam search on a single encoder frame (up to
        `max_symbols_per_frame` non-blank emissions per frame, with early exit
        once no non-blank expansion can beat the blank beam floor).
        """
        beam_size = self.beam_size
        blank_id = self.blank_id
        ctx_graph = self.context_graph
        enc_dim = int(enc_frame_1d.shape[0])
        enc_1 = np.ascontiguousarray(enc_frame_1d, dtype=np.float32)[None, :, None]

        # Active hypotheses still expanding on this frame vs completed (emitted blank)
        active: list[Hypothesis] = list(self.hyps)
        finished: dict[tuple[int, ...], Hypothesis] = {}

        # Small safety margin when hotwords are active so an early prefix token
        # isn't pruned right before completing a boosted multi-subword hotword
        prune_margin = 2.0 if ctx_graph is not None else 0.0

        for _sym_step in range(self.max_symbols_per_frame):
            if not active:
                break

            B = len(active)
            enc_b = np.broadcast_to(enc_1, (B, enc_dim, 1)).copy()
            targets = np.array([[h.ys[-1]] for h in active], dtype=self.target_dtype)
            target_lens = np.ones((B,), dtype=self.target_len_dtype)
            h_in = np.stack([h.h for h in active], axis=1)  # [L, B, H]
            c_in = np.stack([h.c for h in active], axis=1)  # [L, B, H]

            logits, h_out, c_out = step_fn(enc_b, targets, target_lens, h_in, c_in)
            log_probs = _log_softmax(logits)  # [B, V]
            vocab_size = int(log_probs.shape[1])
            top_k = min(beam_size + 1, vocab_size)

            next_active_map: dict[tuple[int, ...], Hypothesis] = {}

            for i, hyp in enumerate(active):
                lp_row = log_probs[i]

                # 1) Blank transition -> moves hypothesis to next encoder frame
                blank_score = hyp.log_prob + float(lp_row[blank_id])
                existing_fin = finished.get(hyp.ys)
                if existing_fin is None:
                    finished[hyp.ys] = Hypothesis(
                        ys=hyp.ys,
                        log_prob=blank_score,
                        h=hyp.h,
                        c=hyp.c,
                        context_state=hyp.context_state,
                    )
                else:
                    existing_fin.log_prob = _logaddexp(existing_fin.log_prob, blank_score)

                # 2) Non-blank candidates: top-K acoustic tokens + active hotword trie tokens
                if top_k < vocab_size:
                    top_indices = np.argpartition(lp_row, -top_k)[-top_k:]
                else:
                    top_indices = np.arange(vocab_size)

                cand_tokens = {int(idx) for idx in top_indices if int(idx) != blank_id}
                if ctx_graph is not None and hyp.context_state is not None:
                    for tok in ctx_graph.candidate_tokens(hyp.context_state):
                        if 0 <= tok < vocab_size and tok != blank_id:
                            cand_tokens.add(tok)

                h_next = h_out[:, i, :]
                c_next = c_out[:, i, :]

                for tok in cand_tokens:
                    score = hyp.log_prob + float(lp_row[tok])
                    next_ctx = hyp.context_state
                    if ctx_graph is not None and hyp.context_state is not None:
                        next_ctx, bonus = ctx_graph.forward_one_step(hyp.context_state, tok)
                        score += bonus

                    new_ys = hyp.ys + (tok,)
                    existing_act = next_active_map.get(new_ys)
                    if existing_act is None:
                        next_active_map[new_ys] = Hypothesis(
                            ys=new_ys,
                            log_prob=score,
                            h=h_next,
                            c=c_next,
                            context_state=next_ctx,
                        )
                    else:
                        existing_act.log_prob = _logaddexp(existing_act.log_prob, score)

            if not next_active_map:
                active = []
                break

            # Determine pruning floor from finished beams collected on this frame
            fin_sorted = sorted(finished.values(), key=lambda h: h.log_prob, reverse=True)
            if len(fin_sorted) >= beam_size:
                floor = fin_sorted[beam_size - 1].log_prob - prune_margin
            else:
                floor = -math.inf

            # Keep only top `beam_size` non-blank expansions that can beat the floor
            act_sorted = sorted(next_active_map.values(), key=lambda h: h.log_prob, reverse=True)
            active = [h for h in act_sorted[:beam_size] if h.log_prob >= floor]

        # If max_symbols_per_frame was hit with strong still-active beams, merge them too
        for hyp in active:
            existing_fin = finished.get(hyp.ys)
            if existing_fin is None:
                finished[hyp.ys] = hyp
            else:
                existing_fin.log_prob = _logaddexp(existing_fin.log_prob, hyp.log_prob)

        next_hyps = sorted(finished.values(), key=lambda h: h.log_prob, reverse=True)
        self.hyps = next_hyps[:beam_size]

    def best_tokens(self, finalize: bool = False) -> list[int]:
        """Return emitted token IDs (excluding initial blank) of the best hypothesis."""
        if not self.hyps:
            return []

        if finalize and self.context_graph is not None:
            best = max(
                self.hyps,
                key=lambda h: (
                    h.log_prob
                    + (
                        self.context_graph.finalize(h.context_state)
                        if h.context_state is not None
                        else 0.0
                    )
                ),
            )
        else:
            best = max(self.hyps, key=lambda h: h.log_prob)

        return list(best.ys[1:])
