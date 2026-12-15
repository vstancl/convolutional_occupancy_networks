"""Tests of the ray decoding over the whole ray (F2-2l, h5/ray_decode.py). CPU, seconds.

    cd ~/PhD/convonet && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest h5/tests/test_p2l_ray_decode.py -q

1. kappa = 0 equals ``decode_head_a_pred`` (sign 0.5, the same pair threshold) and ``decode_occfrac_binarize``, exactly.
2. ``viterbi_states`` equals a brute force over all sequences, for n = 10, several kappa, both tie arguments.
3. a single flip of small amplitude inside solid material disappears at kappa = 0.5 (and stays at kappa = 0), a clear
   gap stays.
4. every decoded ray alternates enter/exit, starts with enter and ends outside (head A and occfrac).
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

H5_DIR = Path(__file__).resolve().parents[1]
if str(H5_DIR) not in sys.path:
    sys.path.insert(0, str(H5_DIR))

from _paths import add_external_paths  # noqa: E402

add_external_paths()

from head_a import decode_head_a_pred, _sigmoid  # noqa: E402
from occ_binarize import decode_occfrac_binarize  # noqa: E402
from ray_decode import decode_head_a_ray, decode_occfrac_ray, viterbi_states  # noqa: E402

N = 128
KAPPAS = (0.2, 0.5, 1.0, 2.5)


def _same_hits(a, b) -> bool:
    return (np.array_equal(a.offsets, b.offsets) and np.array_equal(a.t, b.t) and np.array_equal(a.enter, b.enter))


def _brute(p: np.ndarray, kappa: float, tie_inside: bool) -> np.ndarray:
    """Best sequence of one row by enumeration: maximal (score, number of positions in the tie state)."""
    p = np.clip(p, 1e-4, 1 - 1e-4)
    g = np.log(p) - np.log1p(-p)
    n = p.size
    tie = 1 if tie_inside else 0
    best, best_key = None, None
    for bits in itertools.product([0, 1], repeat=n):
        s = (0,) + bits + (0,)
        changes = sum(s[i] != s[i + 1] for i in range(n + 1))
        score = sum(b * g[i] for i, b in enumerate(bits)) - kappa * changes
        key = (score, sum(b == tie for b in bits))
        if best_key is None or key > best_key:
            best, best_key = bits, key
    return np.array(best, dtype=bool)


def _check_rays(hits) -> None:
    """Enter/exit alternate within each ray, the first hit enters, every ray has an even number of hits."""
    counts = np.diff(hits.offsets)
    assert np.all(counts % 2 == 0)
    rank = hits.rank()
    assert np.array_equal(hits.enter, rank % 2 == 0)


@pytest.mark.parametrize("tie_inside", [False, True])
def test_kappa_zero_is_the_threshold(tie_inside):
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, size=(50, 12))
    p[0, :4] = 0.5  # exact ties
    p[1, :3] = 0.0
    p[1, 3:6] = 1.0
    want = (p > 0.5) | ((p == 0.5) & tie_inside)
    assert np.array_equal(viterbi_states(p, 0.0, tie_inside=tie_inside), want)


def test_head_a_kappa_zero_equals_decode_head_a_pred():
    rng = np.random.default_rng(1)
    R = 300
    sign = rng.normal(0, 2.0, size=(R, N))
    sign[0, :6] = 0.0  # sigmoid = 0.5 exactly: the tie goes to outside, as "> 0.5" in the threshold
    pair = rng.normal(0, 2.0, size=(R, N))
    off = rng.normal(0, 1.5, size=(R, N, 2))
    for thr_pair in (0.3, 0.5, 2.0):
        want = decode_head_a_pred(sign, pair, off, N, thr_sign=0.5, thr_pair=thr_pair)
        got = decode_head_a_ray(sign, pair, off, N, kappa=0.0, thr_pair=thr_pair)
        assert _same_hits(want, got)


def test_occfrac_kappa_zero_equals_binarize():
    rng = np.random.default_rng(2)
    f = rng.uniform(0, 1, size=(300, 64))
    f[0, :5] = 0.5  # exact ties: occupied (f >= 0.5)
    f[1, :4] = 0.0
    f[1, 4:8] = 1.0
    want = decode_occfrac_binarize(f)
    got = decode_occfrac_ray(f, 0.0)
    assert _same_hits(want, got)


@pytest.mark.parametrize("kappa", KAPPAS)
@pytest.mark.parametrize("tie_inside", [False, True])
def test_viterbi_equals_brute_force(kappa, tie_inside):
    rng = np.random.default_rng(3)
    p = rng.uniform(0.01, 0.99, size=(40, 10))
    got = viterbi_states(p, kappa, tie_inside=tie_inside)
    for r in range(p.shape[0]):
        assert np.array_equal(got[r], _brute(p[r], kappa, tie_inside)), (r, kappa)


def test_small_flip_in_solid_material_disappears_and_gap_stays():
    solid = np.full(10, 0.99)
    solid[4] = 0.45  # a flip to outside of small amplitude, inside solid material
    p = solid[None]
    assert not viterbi_states(p, 0.0)[0, 4]  # the threshold keeps the flip
    assert np.all(viterbi_states(p, 0.5))  # two changes cost 2 kappa = 1 > the gain of 0.2: no flip

    gap = np.full(10, 0.99)
    gap[3:6] = 0.01  # a clear gap of three cells
    g = viterbi_states(gap[None], 0.5)[0]
    assert not g[3:6].any() and g[:3].all() and g[6:].all()


def test_viterbi_end_conditions():
    # outside before and after: a single inside cell pays 2 kappa; a run touching the end pays 1 kappa
    p = np.array([[0.9, 0.9, 0.9, 0.2, 0.2]])
    st = viterbi_states(p, 1.0)[0]
    assert st.tolist() == [True, True, True, False, False]  # gain of 3 logits > the change cost 1
    st_hi = viterbi_states(np.array([[0.6]]), 1.0)[0]  # one cell: gain 0.4 < 2 kappa
    assert not st_hi[0]


@pytest.mark.parametrize("kappa", [0.0, 0.5, 2.0])
def test_head_a_rays_alternate(kappa):
    rng = np.random.default_rng(4)
    R = 200
    hits = decode_head_a_ray(rng.normal(0, 3, (R, N)), rng.normal(0, 3, (R, N)),
                             rng.normal(0, 1.5, (R, N, 2)), N, kappa=kappa, thr_pair=0.4)
    _check_rays(hits)
    assert hits.n_rays == R


@pytest.mark.parametrize("kappa", [0.0, 0.5, 2.0])
def test_occfrac_rays_alternate(kappa):
    rng = np.random.default_rng(5)
    hits = decode_occfrac_ray(rng.uniform(0, 1, (200, 64)), kappa)
    _check_rays(hits)
    assert hits.n_rays == 200
