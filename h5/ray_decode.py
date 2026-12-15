"""Ray decoding over the whole ray (phase F2-2l): a state sequence from the per-cell probabilities, by Viterbi.

The thresholded decoders read each boundary (head A) or cell (occfrac) on its own. Here the inside/outside
sequence along a ray is the one that maximizes

    sum_c s_c logit(p_c) - kappa * (number of state changes),

with s_c = 1 inside and 0 outside, the states before the first and after the last position fixed to outside, and
the changes at both ends counted. ``p`` is clipped to [1e-4, 1 - 1e-4].

- ``kappa = 0`` is the per-position threshold: inside iff ``p > 0.5``, or ``p == 0.5`` and ``tie_inside``. So
  ``kappa = 0`` gives the thresholds of ``head_a.decode_head_a_pred`` (sign 0.5) and of
  ``occ_binarize.decode_occfrac_binarize`` (``f >= 0.5``) exactly.
- ties of the objective (kappa > 0) go to the sequence with more positions in the state given by ``tie_inside``.

``decode_head_a_ray`` and ``decode_occfrac_ray`` return the hits of csgbox's ``RayHits`` layout, from the states.
The hit rule of the occupancy decoder is shared with ``occ_binarize`` (``binarize_hits``), not copied.

The Viterbi runs over the rays at once, with a loop over the positions (128 here).
"""

from __future__ import annotations

import numpy as np

from csgbox.ceilings import RayHits

from head_a import _sigmoid, decode_head_a, offsets_from_raw
from occ_binarize import binarize_hits

P_CLIP: float = 1e-4


def _lex_better(score1: np.ndarray, cnt1: np.ndarray, score0: np.ndarray, cnt0: np.ndarray) -> np.ndarray:
    """True where candidate 1 is better than candidate 0: higher score, or equal score and more tie-state positions."""
    return (score1 > score0) | ((score1 == score0) & (cnt1 > cnt0))


def viterbi_states(p: np.ndarray, kappa: float, tie_inside: bool = False) -> np.ndarray:
    """Inside (True) / outside (False) states (R, n) maximizing the penalized logit sum. See the module docstring."""
    p = np.clip(np.asarray(p, dtype=np.float64), P_CLIP, 1.0 - P_CLIP)
    if p.ndim != 2:
        raise ValueError("p must be (R, n)")
    R, n = p.shape
    kappa = float(kappa)
    if kappa < 0:
        raise ValueError("kappa must be >= 0")
    if kappa == 0.0:  # the objective decouples: the per-position threshold, with the tie argument
        return (p > 0.5) | ((p == 0.5) & bool(tie_inside))
    if n == 0:
        return np.zeros((R, 0), dtype=bool)
    tie_state = 1 if tie_inside else 0
    g = np.log(p) - np.log1p(-p)  # logit(p)

    # forward pass: score[:, s] and cnt[:, s] are the best (score, tie count) of a prefix ending in state s
    score = np.full((R, 2), -np.inf)
    score[:, 0] = 0.0  # the state before the first position is outside
    cnt = np.zeros((R, 2), dtype=np.int64)
    back = np.zeros((n, R, 2), dtype=np.int8)  # best previous state, per position and new state
    for c in range(n):
        new_score = np.empty((R, 2))
        new_cnt = np.empty((R, 2), dtype=np.int64)
        for s in (0, 1):
            from_0 = score[:, 0] - kappa * (s != 0)
            from_1 = score[:, 1] - kappa * (s != 1)
            pick1 = _lex_better(from_1, cnt[:, 1], from_0, cnt[:, 0])
            new_score[:, s] = np.where(pick1, from_1, from_0) + s * g[:, c]
            new_cnt[:, s] = np.where(pick1, cnt[:, 1], cnt[:, 0]) + (s == tie_state)
            back[c, :, s] = pick1
        score, cnt = new_score, new_cnt
    # the state after the last position is outside: a change from inside costs kappa
    end1 = _lex_better(score[:, 1] - kappa, cnt[:, 1], score[:, 0], cnt[:, 0])
    state = end1.astype(np.int8)
    rows = np.arange(R)
    out = np.zeros((R, n), dtype=bool)
    for c in range(n - 1, -1, -1):
        out[:, c] = state == 1
        state = back[c, rows, state]
    return out


def _hits_from_boundaries(states: np.ndarray, pair: np.ndarray, off_raw: np.ndarray, n: int) -> RayHits:
    """Head-A decode of boundary states ``z_1 .. z_{n-1}`` (z_0 and z_n outside), with the pair bit and offsets."""
    R = states.shape[0]
    outside = np.zeros((R, 1), dtype=bool)
    signs = np.concatenate([outside, states, outside], axis=1)  # (R, n + 1)
    return decode_head_a(signs, pair, offsets_from_raw(np.asarray(off_raw)), n)


def decode_head_a_ray(sign_logits: np.ndarray, pair_logits: np.ndarray, off_raw: np.ndarray, n_cells: int,
                      kappa: float, thr_pair: float) -> RayHits:
    """Head-A hits from the boundary states of ``viterbi_states`` (z_0 and z_n outside), the pair bit thresholded.

    Same inputs as ``head_a.decode_head_a_pred`` without the sign threshold: ``sign_logits`` (R, n) (z_0 is ignored),
    ``pair_logits`` (R, n), ``off_raw`` (R, n, 2). With ``kappa = 0`` and ``thr_pair`` it equals
    ``decode_head_a_pred(..., thr_sign=0.5, thr_pair=thr_pair)``.
    """
    n = int(n_cells)
    sign_logits = np.asarray(sign_logits)
    R = sign_logits.shape[0]
    if sign_logits.shape != (R, n) or np.shape(pair_logits) != (R, n) or np.shape(off_raw) != (R, n, 2):
        raise ValueError("sign_logits and pair_logits (R, n) and off_raw (R, n, 2) are required")
    p = _sigmoid(sign_logits[:, 1:])  # boundaries z_1 .. z_{n-1}; the same sigmoid as decode_head_a_pred
    states = viterbi_states(p, kappa, tie_inside=False)  # the head-A threshold is "> 0.5"
    pair = _sigmoid(np.asarray(pair_logits)) > thr_pair
    return _hits_from_boundaries(states, pair, off_raw, n)


def decode_occfrac_ray(f: np.ndarray, kappa: float) -> RayHits:
    """Binarize hits of ``occfrac_M`` fractions ``f`` (R, M) from the cell states of ``viterbi_states``.

    The hit rule is ``occ_binarize.binarize_hits``. With ``kappa = 0`` it equals ``decode_occfrac_binarize(f)``.
    """
    f = np.asarray(f, dtype=np.float64)
    states = viterbi_states(f, kappa, tie_inside=True)  # occupied iff f >= 0.5 (OCC_BIN_THRESHOLD): ties inside
    return binarize_hits(f, states)
