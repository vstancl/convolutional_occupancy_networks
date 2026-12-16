"""Precision, recall and F-score of thin features (phase F2-2l), one absolute matching tolerance.

Thin features are the consecutive hit pairs of a ray whose length is below ``GEN_THIN_CELLS h`` (csgbox's
``thin_pairs``). Lengths are binned by ``L / h`` with h = cell_size(128), in the two bins ``[0, 1)`` and ``[1, 2)``.

- GT feature: a thin pair of class wall or gap. Recalled iff both its hits are matched and their partners are
  adjacent hits of the same decoded ray.
- decoded feature: every two consecutive hits of a decoded ray, in the bin of its own length. Correct iff both hits
  are matched and their partners are adjacent hits of the same GT ray. If that GT pair has the third class of
  ``csgbox.thin.CLASSES`` (neither wall nor gap, the grazing one), the decoded feature is ignored: counted neither as
  correct nor as false, and reported as ``n_dec_ignored``.

Matching: ``match_partners`` is csgbox's ``match_optimal`` (one to one, per enter type, within a ray) that also
returns the partner of every GT hit. It was ``h5/scripts/f2h_recall_split.py`` and moved here unchanged.

``prf(counts)`` turns summed counts into recall, precision and F-score per bin, with 0 where undefined.
"""

from __future__ import annotations

import numpy as np

from _paths import add_external_paths

add_external_paths()

from csgbox.ceilings import RayHits, _group_rank, thin_pairs  # noqa: E402
from csgbox.constants import GEN_CHECK_N  # noqa: E402
from csgbox.grid import cell_size  # noqa: E402
from csgbox.thin import CLASSES  # noqa: E402

H_CELL: float = cell_size(GEN_CHECK_N)  # the cell size of the L / h bins (128 cells, as the F2 evaluation)
BIN_EDGES: tuple[float, ...] = (0.0, 1.0, 2.0)  # L / h bins [0, 1) and [1, 2)
BIN_LABELS: tuple[str, ...] = ("[0,1)", "[1,2)")
WALL, GAP = CLASSES.index("wall"), CLASSES.index("gap")
OTHER_CLASSES: tuple[int, ...] = tuple(i for i in range(len(CLASSES)) if i not in (WALL, GAP))  # grazing
COUNT_KEYS: tuple[str, ...] = ("n_gt", "n_gt_recalled", "n_dec", "n_dec_correct", "n_dec_ignored")


def match_partners(gt: RayHits, dec: RayHits, tol: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``csgbox.ceilings.match_optimal`` with the partner of every GT hit: returns ``(gt_matched, dec_matched,
    partner)`` where ``partner[i]`` is the decoded index matched with GT hit i, -1 if none. Same loop as csgbox."""
    R = gt.n_rays
    gt_m = np.zeros(gt.t.size, dtype=bool)
    dec_m = np.zeros(dec.t.size, dtype=bool)
    partner = np.full(gt.t.size, -1, dtype=np.int64)
    gray = gt.ray_of()
    dray = dec.ray_of()
    rows = np.arange(R)
    for enter in (True, False):
        gsel = np.flatnonzero(gt.enter == enter)
        dsel = np.flatnonzero(dec.enter == enter)
        if gsel.size == 0 or dsel.size == 0:
            continue
        grank, gw = _group_rank(gray[gsel], R)
        drank, dw = _group_rank(dray[dsel], R)
        tg = np.zeros((R, gw))
        tolm = np.zeros((R, gw))
        gidx = np.full((R, gw), -1, dtype=np.int64)
        tg[gray[gsel], grank] = gt.t[gsel]
        tolm[gray[gsel], grank] = tol[gsel]
        gidx[gray[gsel], grank] = gsel
        td = np.zeros((R, dw))
        didx = np.full((R, dw), -1, dtype=np.int64)
        td[dray[dsel], drank] = dec.t[dsel]
        didx[dray[dsel], drank] = dsel
        free = gidx >= 0
        for s in range(dw):
            live = didx[:, s] >= 0
            p = td[:, s]
            cand = free & live[:, None] & (np.abs(p[:, None] - tg) <= tolm)
            j = np.argmin(np.where(cand, tg + tolm, np.inf), axis=1)
            ok = cand[rows, j]
            r = rows[ok]
            jj = j[ok]
            free[r, jj] = False
            gt_m[gidx[r, jj]] = True
            dec_m[didx[r, s]] = True
            partner[gidx[r, jj]] = didx[r, s]
    return gt_m, dec_m, partner


def gt_thin_recall(gt: RayHits, dec: RayHits, axis: int, tol: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per GT thin wall or gap of one axis (any length below GEN_THIN_CELLS h): ``(first hit index k, length,
    recalled)`` with the recall rule of ``thin_prf_counts`` (both ends matched within ``tol`` to adjacent hits of one
    decoded ray). Used for the in-cell / across split of the F2-2l report."""
    gm, _dm, partner = match_partners(gt, dec, np.full(gt.t.size, float(tol)))
    k, length, cls = thin_pairs(gt, axis)
    keep = np.isin(cls.astype(np.int64), [WALL, GAP])
    kg, lg = k[keep], length[keep]
    dray = dec.ray_of()
    adj = (partner[kg + 1] == partner[kg] + 1) & (partner[kg] >= 0) & (partner[kg + 1] >= 0)
    adj &= _same_decoded_ray(partner[kg], partner[kg + 1], dray)
    return kg, lg, gm[kg] & gm[kg + 1] & adj


def _bin_of(length: np.ndarray) -> np.ndarray:
    """0 for L/h in [0, 1), 1 for [1, 2), -1 otherwise (``BIN_EDGES``)."""
    lh = np.asarray(length, dtype=np.float64) / H_CELL
    out = np.full(lh.shape, -1, dtype=np.int64)
    out[(lh >= BIN_EDGES[0]) & (lh < BIN_EDGES[1])] = 0
    out[(lh >= BIN_EDGES[1]) & (lh < BIN_EDGES[2])] = 1
    return out


def _same_decoded_ray(pa: np.ndarray, pb: np.ndarray, dray: np.ndarray) -> np.ndarray:
    """Whether the decoded hits ``pa`` and ``pb`` (partner indices, -1 if none) lie on the same ray. False where either is
    -1; indexes ``dray`` only at matched positions, so an empty decoded set (no hits on the axis) gives all False."""
    out = np.zeros(pa.size, dtype=bool)
    ok = np.flatnonzero((pa >= 0) & (pb >= 0))
    out[ok] = dray[pa[ok]] == dray[pb[ok]]
    return out


def thin_prf_counts(gt: RayHits, dec: RayHits, axis: int, tol: float) -> dict[str, np.ndarray]:
    """Counts per L/h bin (index 0: [0, 1), index 1: [1, 2)) for one absolute tolerance ``tol`` (no thickness cap).

    Keys: ``n_gt``, ``n_gt_recalled``, ``n_dec`` (without the ignored), ``n_dec_correct``, ``n_dec_ignored``.
    """
    gm, dm, partner = match_partners(gt, dec, np.full(gt.t.size, float(tol)))
    # the GT pairs: the GT index of the first hit, and the class of every thin GT pair (not the ones of any length)
    k, length, cls = thin_pairs(gt, axis)
    gt_cls = np.full(gt.t.size + 1, -1, dtype=np.int64)  # class of the thin pair starting at a GT hit, -1 if none
    gt_cls[k] = cls  # the last entry stays -1: the index for "not matched to a GT pair" 
    gray = gt.ray_of()
    # the decoded index matched with each GT hit, and the GT index of each decoded hit (-1 if unmatched)
    gt_of_dec = np.full(dec.t.size, -1, dtype=np.int64)
    gt_of_dec[partner[partner >= 0]] = np.flatnonzero(partner >= 0)
    dray = dec.ray_of()

    counts = {key: np.zeros(len(BIN_LABELS), dtype=np.int64) for key in COUNT_KEYS}

    # GT features: thin wall or gap, by their length; recalled iff both ends matched to adjacent hits of one ray
    keep = np.isin(cls.astype(np.int64), [WALL, GAP])
    kg, lg = k[keep], length[keep]
    bg = _bin_of(lg)
    adj = (partner[kg + 1] == partner[kg] + 1) & (partner[kg] >= 0) & (partner[kg + 1] >= 0)
    adj &= _same_decoded_ray(partner[kg], partner[kg + 1], dray)
    rec = gm[kg] & gm[kg + 1] & adj
    for b in range(len(BIN_LABELS)):
        counts["n_gt"][b] += int(np.sum(bg == b))
        counts["n_gt_recalled"][b] += int(np.sum((bg == b) & rec))

    # decoded features: every two consecutive hits of a decoded ray, in the bin of their own length
    j = np.flatnonzero(dray[1:] == dray[:-1])  # the pair (j, j + 1)
    ld = dec.t[j + 1] - dec.t[j]
    bd = _bin_of(ld)
    g0, g1 = gt_of_dec[j], gt_of_dec[j + 1]
    matched = (g0 >= 0) & (g1 >= 0)
    gray_ok = np.zeros(j.size, dtype=bool)  # both matched to the two ends of one GT ray, adjacent
    gray_ok[matched] = (gray[g0[matched]] == gray[g1[matched]]) & (g1[matched] == g0[matched] + 1)
    first = np.where(gray_ok, g0, gt.t.size)
    pair_cls = gt_cls[first]  # -1 where not adjacent, or adjacent but not a thin GT pair
    ignored = np.isin(pair_cls, OTHER_CLASSES)
    correct = gray_ok & np.isin(pair_cls, [WALL, GAP])
    for b in range(len(BIN_LABELS)):
        sel = bd == b
        counts["n_dec"][b] += int(np.sum(sel & ~ignored))
        counts["n_dec_correct"][b] += int(np.sum(sel & correct))
        counts["n_dec_ignored"][b] += int(np.sum(sel & ignored))
    return counts


def add_counts(total: dict | None, part: dict) -> dict:
    """Sum of count dicts (per bin arrays), as ``thin_prf_counts`` returns them."""
    if total is None:
        return {key: np.array(val, dtype=np.int64, copy=True) for key, val in part.items()}
    return {key: total[key] + part[key] for key in COUNT_KEYS}


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b, 0 where b is 0 (no warnings)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b != 0)


def prf(counts: dict) -> dict[str, np.ndarray]:
    """Recall, precision and F-score per bin of summed counts (0 where a denominator is 0, no warnings).

    recall = n_gt_recalled / n_gt; precision = n_dec_correct / n_dec; F = 2 P R / (P + R), 0 if P + R = 0.
    """
    rec = _safe_div(counts["n_gt_recalled"], counts["n_gt"])
    pre = _safe_div(counts["n_dec_correct"], counts["n_dec"])
    f = _safe_div(2.0 * pre * rec, pre + rec)
    return {"recall": rec, "precision": pre, "f_score": f}
