"""Tests of the precision, recall and F-score of thin features (F2-2l, h5/thin_prf.py). CPU, seconds.

    cd ~/PhD/convonet && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest h5/tests/test_p2l_thin_prf.py -q

Scenes are built along axis 0 with explicit normals: a normal with |n_x| = 1 is face-on (wall or gap), with n_x = 0 a
tangent chord (grazing). The GT rays alternate enter/exit; a pair of consecutive hits is thin if shorter than 4 h.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

H5_DIR = Path(__file__).resolve().parents[1]
if str(H5_DIR) not in sys.path:
    sys.path.insert(0, str(H5_DIR))

from _paths import add_external_paths  # noqa: E402

add_external_paths()

from csgbox.ceilings import RayHits  # noqa: E402
from csgbox.constants import BOX_LO  # noqa: E402

from thin_prf import H_CELL, prf, thin_prf_counts, add_counts, match_partners  # noqa: E402

AXIS = 0
TOL = 0.1 * H_CELL
BASE = BOX_LO + 10 * H_CELL


def _rays(rays, face_on: bool = True, normals: bool = True) -> RayHits:
    """``rays``: list of rays, each a list of (position in cells from BASE, enter, normal x) per hit."""
    counts = [len(r) for r in rays]
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    flat = [h for r in rays for h in r]
    t = np.array([BASE + c * H_CELL + 0.0 for c, _e, _n in flat], dtype=np.float64)
    enter = np.array([e for _c, e, _n in flat], dtype=bool)
    if not normals:
        return RayHits(offsets, t, enter, None)
    normal = np.zeros((len(flat), 3))
    normal[:, 0] = [nx for _c, _e, nx in flat]
    return RayHits(offsets, t, enter, normal)


def _gt_scene(nx: float = 1.0) -> RayHits:
    """Ray 0: a wall of 0.5 h, a gap of 10 h (not thin), a wall of 1.5 h. Ray 1: a wall of 0.5 h."""
    r0 = [(0.0, True, nx), (0.5, False, nx), (10.0, True, nx), (11.5, False, nx)]
    r1 = [(3.0, True, nx), (3.5, False, nx)]
    return _rays([r0, r1])


def _dec_of(gt: RayHits, keep=None) -> RayHits:
    """Decoded copy of ``gt`` (no normals), optionally keeping only the hits in ``keep``."""
    sel = np.ones(gt.t.size, dtype=bool) if keep is None else keep
    counts = np.bincount(gt.ray_of()[sel], minlength=gt.n_rays)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return RayHits(offsets, gt.t[sel].copy(), gt.enter[sel].copy(), None)


def _prf_bins(gt, dec):
    c = thin_prf_counts(gt, dec, AXIS, TOL)
    return c, prf(c)


def test_perfect_prediction_is_one_in_both_bins():
    gt = _gt_scene()
    c, p = _prf_bins(gt, _dec_of(gt))
    assert c["n_gt"].tolist() == [2, 1] and c["n_gt_recalled"].tolist() == [2, 1]
    assert c["n_dec"].tolist() == [2, 1] and c["n_dec_correct"].tolist() == [2, 1]
    assert c["n_dec_ignored"].tolist() == [0, 0]
    assert p["recall"].tolist() == [1.0, 1.0] and p["precision"].tolist() == [1.0, 1.0]
    assert p["f_score"].tolist() == [1.0, 1.0]


def test_spurious_thin_wall_lowers_precision_only():
    gt = _gt_scene()
    # ray 1 gets an extra thin wall of 0.5 h where there is no surface, bin [0, 1): two more decoded hits
    r1 = [(3.0, True, 1.0), (3.5, False, 1.0), (40.0, True, 1.0), (40.5, False, 1.0)]
    dec = _rays([[(0.0, True, 1.0), (0.5, False, 1.0), (10.0, True, 1.0), (11.5, False, 1.0)], r1], normals=False)
    _c, p = _prf_bins(gt, dec)
    assert p["recall"].tolist() == [1.0, 1.0]
    assert p["precision"][0] == pytest.approx(2 / 3) and p["precision"][1] == 1.0


def test_removed_thin_wall_lowers_recall_only():
    gt = _gt_scene()
    # GT gets a second thin wall of 0.5 h in its own ray; the decoder finds the first one only
    gt2 = _rays([[(0.0, True, 1.0), (0.5, False, 1.0), (10.0, True, 1.0), (11.5, False, 1.0)],
                 [(3.0, True, 1.0), (3.5, False, 1.0)], [(60.0, True, 1.0), (60.5, False, 1.0)]])
    keep = np.ones(gt2.t.size, dtype=bool)
    keep[gt2.offsets[2]:gt2.offsets[3]] = False  # the third ray is removed
    _c, p = _prf_bins(gt2, _dec_of(gt2, keep))
    assert p["recall"][0] == pytest.approx(2 / 3) and p["recall"][1] == 1.0
    assert p["precision"].tolist() == [1.0, 1.0]
    assert _c["n_gt"].tolist() == [3, 1]


def test_two_correct_ends_with_an_extra_hit_between_do_not_count():
    gt = _rays([[(0.0, True, 1.0), (0.5, False, 1.0)]])
    # decoded: the same two ends with a hit 0.25 h in between (farther than the tolerance from the exit)
    dec = RayHits(np.array([0, 3], dtype=np.int64), BASE + np.array([0.0, 0.25, 0.5]) * H_CELL + 0.0,
                  np.array([True, False, False]), None)
    c, p = _prf_bins(gt, dec)
    assert c["n_gt_recalled"][0] == 0 and p["recall"][0] == 0.0
    assert c["n_dec_correct"][0] == 0 and c["n_dec"][0] == 2 and p["precision"][0] == 0.0


def test_decoded_feature_on_a_tangent_chord_is_ignored():
    gt = _gt_scene(nx=0.0)  # every GT pair is grazing: no wall or gap
    c, p = _prf_bins(gt, _dec_of(gt))
    assert c["n_gt"].tolist() == [0, 0]
    assert c["n_dec"].tolist() == [0, 0] and c["n_dec_correct"].tolist() == [0, 0]
    assert c["n_dec_ignored"].tolist() == [2, 1]  # the three thin decoded pairs, all on tangent chords
    assert p["precision"].tolist() == [0.0, 0.0] and p["f_score"].tolist() == [0.0, 0.0]


def test_prf_is_zero_when_undefined_and_no_warnings():
    empty = {k: np.zeros(2, dtype=np.int64) for k in ("n_gt", "n_gt_recalled", "n_dec", "n_dec_correct", "n_dec_ignored")}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = prf(empty)
    assert all(np.all(p[k] == 0) for k in p)
    total = add_counts(None, thin_prf_counts(_gt_scene(), _dec_of(_gt_scene()), AXIS, TOL))
    total = add_counts(total, thin_prf_counts(_gt_scene(), _dec_of(_gt_scene()), AXIS, TOL))
    assert total["n_gt"].tolist() == [4, 2]


def test_match_partners_flags_are_one_to_one():
    gt = _gt_scene()
    gm, dm, partner = match_partners(gt, _dec_of(gt), np.full(gt.t.size, TOL))
    assert gm.all() and dm.all()
    assert sorted(partner.tolist()) == list(range(gt.t.size))

