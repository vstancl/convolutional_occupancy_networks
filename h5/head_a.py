"""Head A targets (phase F2, step 1): dense ray encoding of the hits, and its decoder.

Along a ray, the box is cut into ``n`` cells ``[BOX_LO + k h, BOX_LO + (k+1) h)``, ``h = cell_size(n)``, with the
``csgbox.ceilings.cell_index`` convention. Head A predicts, per ray:

- ``signs`` (n + 1): inside (True) or outside (False) at every cell boundary ``z_k = BOX_LO + k h``;
- ``pair`` (n): the cell holds two kept crossings and its two boundary signs are equal (a wall or a gap thinner than
  the cell); ``pair_mask`` marks the cells where the bit means something (boundary signs equal);
- ``offsets`` (n, 2): the positions of the kept crossings in cell units, ``(t - lo) / h``, sorted, with
  ``offset_mask`` marking the used slots.

Rules (see ``h5/docs/f2-1.md``):

- ``sign_k`` is the state just below ``z_k``: the parity of the number of hits in the cells below ``k``;
- a hit belongs to cell ``cell_index(t, n)``, so a hit exactly on ``z_k`` is in cell ``k`` with offset 0;
- a cell with more than ``CAP_A`` hits keeps its first ``k`` hits by ``t``, with ``k = CAP_A`` if the count is even
  and ``k = 1`` if it is odd (the parity rule), so the kept hits agree with the boundary signs.

Importing this module calls ``_paths.add_external_paths()`` (csgbox on sys.path) and imports torch (for
``offsets_from_raw``, which takes torch tensors or numpy arrays).
"""

from __future__ import annotations

import numpy as np
import torch

from _paths import add_external_paths

add_external_paths()

from csgbox.constants import BOX_LO  # noqa: E402
from csgbox.ceilings import RayHits, cell_rank  # noqa: E402
from csgbox.grid import cell_size  # noqa: E402

# Cells along a ray for head A: the dexel resolution of dexels_128.npz (data.M).
N_CELLS_A: int = 128
# Crossing slots per cell for head A: at most two crossings per cell are stored (one enter-exit pair or one crossing).
CAP_A: int = 2


def _lo(k: np.ndarray, n: int) -> np.ndarray:
    """Lower edge ``BOX_LO + k h`` of cells ``k`` (float64); the same expression in encode and decode."""
    return BOX_LO + k * cell_size(n)


def _check_alternation(hits: RayHits) -> None:
    """Hits sorted by t within each ray, alternating enter/exit starting with enter, and an even count per ray."""
    ray = hits.ray_of()
    same = ray[1:] == ray[:-1]
    if np.any(hits.t[1:][same] < hits.t[:-1][same]):
        raise AssertionError("hits must be sorted by t within each ray")
    if not np.array_equal(hits.enter, hits.rank() % 2 == 0):
        raise AssertionError("hits of a ray must alternate enter/exit and start with enter (rays start outside)")
    if np.any(np.diff(hits.offsets) % 2):
        raise AssertionError("every ray must end outside (even number of hits)")


def _keep_limit(count: np.ndarray) -> np.ndarray:
    """Parity rule (rule c): hits kept in a cell with ``count`` hits."""
    return np.where(count % 2 == 0, CAP_A, 1)


def _csr_from(ray: np.ndarray, t: np.ndarray, enter: np.ndarray, n_rays: int) -> RayHits:
    """CSR ``RayHits`` from per-hit ray indices sorted by ray (and by t within each ray)."""
    counts = np.bincount(ray, minlength=n_rays).astype(np.int64)
    offsets = np.zeros(n_rays + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return RayHits(offsets=offsets, t=np.asarray(t, dtype=np.float64), enter=np.asarray(enter, dtype=bool))


def encode_head_a(hits: RayHits, n_cells: int) -> dict[str, np.ndarray]:
    """Head-A targets of the ``R`` rays of ``hits``, see the module docstring.

    Returns ``signs`` (R, n+1) bool, ``pair`` (R, n) bool, ``pair_mask`` (R, n) bool, ``offsets`` (R, n, 2) float32,
    ``offset_mask`` (R, n, 2) bool and ``kept`` (R, n) int8 (crossings kept in the cell: 0, 1 or 2).
    Vectorized over rays and hits.
    """
    n = int(n_cells)
    _check_alternation(hits)
    R = hits.n_rays
    ray = hits.ray_of()
    cell, rank, count = cell_rank(hits, n)  # cell of each hit, its rank in the cell, hits in the cell

    # boundary signs: state just below z_k = parity of the hits in cells 0 .. k-1
    per_cell = np.bincount(ray * n + cell, minlength=R * n).reshape(R, n)
    signs = np.zeros((R, n + 1), dtype=bool)
    signs[:, 1:] = np.cumsum(per_cell, axis=1) % 2 == 1
    if signs[:, 0].any() or signs[:, n].any():
        raise AssertionError("sign_0 and sign_n must be False")

    # rule c: keep the first hits by t (parity rule), offsets of the kept hits in t order
    keep = rank < _keep_limit(count)
    rk, ck, jk = ray[keep], cell[keep], rank[keep]
    offsets = np.zeros((R, n, CAP_A), dtype=np.float32)
    offset_mask = np.zeros((R, n, CAP_A), dtype=bool)
    h = cell_size(n)
    offsets[rk, ck, jk] = ((hits.t[keep] - _lo(ck, n)) / h).astype(np.float32)
    offset_mask[rk, ck, jk] = True
    kept = np.bincount(rk * n + ck, minlength=R * n).reshape(R, n).astype(np.int8)

    pair = kept == CAP_A
    pair_mask = signs[:, :-1] == signs[:, 1:]
    if np.any(pair & ~pair_mask):  # cannot happen: a cell with two kept hits has an even count
        raise AssertionError("pair set where the boundary signs differ")
    return {"signs": signs, "pair": pair, "pair_mask": pair_mask, "offsets": offsets,
            "offset_mask": offset_mask, "kept": kept}


def decode_head_a(signs: np.ndarray, pair: np.ndarray, offsets: np.ndarray, n_cells: int) -> RayHits:
    """Hits (float64 ``t``, sorted per ray, CSR) from hard head-A values.

    Per cell with left sign ``sL`` and right sign ``sR``: ``sL != sR`` gives one crossing at ``lo + offsets[..., 0] h``,
    an enter iff ``sL`` is False. ``sL == sR`` and ``pair`` give two crossings at ``lo + offsets[..., 0] h`` and
    ``lo + offsets[..., 1] h`` (the smaller first): enter-then-exit if ``sL`` is False (a thin wall), exit-then-enter
    if ``sL`` is True (a thin gap). Other cells give no crossing. Any signs with ``signs[:, 0] == False`` decode to
    alternating sequences.
    """
    n = int(n_cells)
    signs = np.asarray(signs, dtype=bool)
    R = signs.shape[0]
    if signs.shape != (R, n + 1) or np.shape(pair) != (R, n) or np.shape(offsets) != (R, n, CAP_A):
        raise ValueError("signs (R, n+1), pair (R, n) and offsets (R, n, 2) are required")
    h = cell_size(n)
    s_left, s_right = signs[:, :-1], signs[:, 1:]
    changed = s_left != s_right
    two = (~changed) & np.asarray(pair, dtype=bool)

    lo = _lo(np.arange(n, dtype=np.int64), n)
    t_cell = lo[None, :, None] + np.asarray(offsets, dtype=np.float64) * h  # (R, n, 2)
    t0, t1 = t_cell[..., 0], t_cell[..., 1]
    t_slot = np.stack([np.where(two, np.minimum(t0, t1), t0), np.maximum(t0, t1)], axis=2)
    valid = np.stack([changed | two, two], axis=2)
    enter = np.stack([~s_left, s_left], axis=2)  # first crossing enters iff sL is False; the second one is the reverse

    ray_grid = np.broadcast_to(np.arange(R, dtype=np.int64)[:, None, None], valid.shape)
    return _csr_from(ray_grid[valid], t_slot[valid], enter[valid], R)


def parity_capped(hits: RayHits, n_cells: int) -> RayHits:
    """The input hits after the parity rule (rule c), with ``t`` rounded to float32 as ``decode_cells_cap`` does."""
    _check_alternation(hits)
    _cell, rank, count = cell_rank(hits, int(n_cells))
    keep = rank < _keep_limit(count)
    t32 = hits.t.astype(np.float32).astype(np.float64)
    return _csr_from(hits.ray_of()[keep], t32[keep], hits.enter[keep], hits.n_rays)


def _sigmoid(x):
    """Sigmoid for a torch tensor (``torch.sigmoid``) or an array (numerically stable, no overflow warnings)."""
    if isinstance(x, torch.Tensor):
        return torch.sigmoid(x)
    x = np.asarray(x)
    with np.errstate(over="ignore"):
        e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def offsets_from_raw(off_raw):
    """Offsets ``(..., 2)`` in cell units from raw values ``(..., 2)`` (torch tensor or numpy array, same type out).

    ``o1 = sigmoid(a)``, ``o2 = o1 + (1 - o1) sigmoid(b)``, so ``0 <= o1 <= o2 <= 1`` for every finite input.
    """
    a, b = off_raw[..., 0], off_raw[..., 1]
    o1 = _sigmoid(a)
    o2 = o1 + (1.0 - o1) * _sigmoid(b)
    if isinstance(off_raw, torch.Tensor):
        return torch.stack([o1, o2], dim=-1)
    return np.stack([o1, o2], axis=-1)


def decode_head_a_pred(sign_logits: np.ndarray, pair_logits: np.ndarray, off_raw: np.ndarray, n_cells: int,
                       thr_sign: float = 0.5, thr_pair: float = 0.5) -> RayHits:
    """Hits from the head-A predictions of ``R`` rays (numpy inputs), thresholded and decoded by ``decode_head_a``.

    ``sign_logits`` (R, n) are the logits of the boundaries ``z_0 .. z_{n-1}``; the boundary ``z_0`` is ignored and
    ``z_n`` is always outside, so ``signs`` has n + 1 entries. ``pair_logits`` (R, n), ``off_raw`` (R, n, 2).
    """
    n = int(n_cells)
    sign_logits = np.asarray(sign_logits)
    R = sign_logits.shape[0]
    if sign_logits.shape != (R, n) or np.shape(pair_logits) != (R, n) or np.shape(off_raw) != (R, n, CAP_A):
        raise ValueError("sign_logits and pair_logits (R, n) and off_raw (R, n, 2) are required")
    inside = _sigmoid(sign_logits[:, 1:]) > thr_sign  # boundaries z_1 .. z_{n-1}
    outside = np.zeros((R, 1), dtype=bool)
    signs = np.concatenate([outside, inside, outside], axis=1)  # (R, n + 1)
    pair = _sigmoid(np.asarray(pair_logits)) > thr_pair
    offsets = offsets_from_raw(np.asarray(off_raw))
    return decode_head_a(signs, pair, offsets, n)
