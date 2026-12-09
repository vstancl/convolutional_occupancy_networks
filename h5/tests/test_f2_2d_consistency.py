"""Consistency of the targets of head A, occfrac_128 and binary_128 on the same rays (F2-2d). CPU, seconds.

    cd ~/PhD/convonet && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest h5/tests/test_f2_2d_consistency.py -q

Three train shapes (the first three of ``csg/train.lst``, read-only). For each shape the three targets are built by
``data.build_item`` with a fresh ``Generator`` of the same seed, so they see the same rays.

Checks:

1. same rays: ``ray_axis``, ``ray_index``, ``ray_origin_uv`` equal across the three targets.
2. kept > 0 exactly where 0 < occfrac < 1, per ray and cell. (A hit exactly on a cell boundary is the only case where
   this could fail: head A and the GT assign such a hit to the cell above it, occfrac gives it to neither or to both.)
3. the binary occupancy of cell c equals ``signs[c]`` wherever ``kept[c] == 0``.
4. decoding: on the rays where no cell holds more than one GT crossing and no two adjacent cells are both partial
   (0 < occfrac < 1), ``decode_head_a`` of the head-A targets and ``decode_occfrac`` of the occfrac targets give the same
   hits within 1e-5 h, and ``decode_head_a`` gives the GT hits. The second condition is needed: ``decode_occfrac``
   decides the state of a partial cell from the thresholded states of its two neighbours, so two adjacent partial cells
   can give extra crossings (see ``h5/docs/f2-2d.md``). The number of rays excluded by each condition is asserted to
   leave enough rays for the check to mean something.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

H5_DIR = Path(__file__).resolve().parents[1]
if str(H5_DIR) not in sys.path:
    sys.path.insert(0, str(H5_DIR))

from _paths import add_external_paths  # noqa: E402

add_external_paths()

from csgbox.ceilings import cell_rank, decode_occfrac  # noqa: E402
from csgbox.grid import cell_size  # noqa: E402

import data  # noqa: E402
from head_a import decode_head_a  # noqa: E402
from rays import subset_rays  # noqa: E402

N = 128
H = cell_size(N)
TOL_H: float = 1e-5
N_RAYS: int = 512
N_POINTS: int = 1000
NOISE: float = 0.001
SHAPES: tuple[int, ...] = (0, 1, 2)
MIN_CLEAN_RAYS: int = 10  # the decoding check must cover at least this many rays per shape
RAY_KEYS: tuple[str, ...] = ("ray_axis", "ray_index", "ray_origin_uv")


def _items(index: int) -> dict[str, dict[str, np.ndarray]]:
    shape_dir = data.shape_dir_of("train", index)
    out = {}
    for target in ("head_a", "occfrac_128", "binary_128"):
        rng = np.random.default_rng(1000 + index)  # the same seed for every target
        out[target] = data.build_item(shape_dir, rng, target, n_rays=N_RAYS, n_points=N_POINTS, noise=NOISE)
    return out


def _gt_crossings_per_cell(shape_dir: Path, ray_axis: np.ndarray, ray_index: np.ndarray):
    """Per sampled ray: the GT hits (``RayHits`` over all rays in row order) and whether every cell holds <= 1 hit."""
    axes = data.read_shape_axes(shape_dir)
    n = ray_axis.size
    gt_counts = np.zeros(n, dtype=np.int64)
    one_per_cell = np.ones(n, dtype=bool)
    pieces = []
    for a in range(3):
        rows = np.flatnonzero(ray_axis == a)
        if not rows.size:
            continue
        sub = subset_rays(axes[a], ray_index[rows])
        _cell, _rank, count = cell_rank(sub, N)
        ray_of_hit = np.repeat(np.arange(rows.size), np.diff(sub.offsets))
        bad = np.zeros(rows.size, dtype=bool)
        bad[ray_of_hit[count >= 2]] = True
        one_per_cell[rows] = ~bad
        gt_counts[rows] = np.diff(sub.offsets)
        pieces.append((rows, sub))
    return gt_counts, one_per_cell, pieces


@pytest.mark.parametrize("index", SHAPES)
def test_same_rays_and_kept_matches_partial_occfrac_and_binary_matches_signs(index):
    it = _items(index)
    ha, oc, bi = it["head_a"], it["occfrac_128"], it["binary_128"]

    # 1. same rays
    for key in RAY_KEYS:
        assert np.array_equal(ha[key], oc[key]), f"{key} differs between head_a and occfrac_128"
        assert np.array_equal(ha[key], bi[key]), f"{key} differs between head_a and binary_128"

    # 2. kept > 0 exactly where 0 < occfrac < 1
    f = oc["y"].astype(np.float64)
    partial = (f > 0) & (f < 1)
    kept = ha["kept"].astype(np.int64)
    mismatch = (kept > 0) != partial
    assert not mismatch.any(), f"{int(mismatch.sum())} cells with kept>0 != partial occfrac"

    # 3. binary occupancy equals signs[c] where kept[c] == 0
    signs_left = ha["signs"][:, :N]
    empty = kept == 0
    assert empty.any()
    assert np.array_equal(bi["y"][empty], signs_left[empty]), "binary occupancy differs from signs on empty cells"


@pytest.mark.parametrize("index", SHAPES)
def test_decoders_agree_on_clean_rays(index):
    shape_dir = data.shape_dir_of("train", index)
    it = _items(index)
    ha, oc = it["head_a"], it["occfrac_128"]
    f = oc["y"].astype(np.float64)
    partial = (f > 0) & (f < 1)
    adjacent_partial = np.any(partial[:, :-1] & partial[:, 1:], axis=1)

    _gt_counts, one_per_cell, pieces = _gt_crossings_per_cell(shape_dir, ha["ray_axis"], ha["ray_index"])
    clean = one_per_cell & ~adjacent_partial
    assert clean.sum() >= MIN_CLEAN_RAYS, f"only {int(clean.sum())} clean rays"

    dec_a = decode_head_a(ha["signs"], ha["pair"], ha["offsets"].astype(np.float64), N)
    dec_o = decode_occfrac(f)
    # the GT hits of every sampled ray, in row order (the rows of each axis scattered back)
    gt_t = [None] * ha["ray_axis"].size
    gt_e = [None] * ha["ray_axis"].size
    for rows, sub in pieces:
        for j, r in enumerate(rows):
            gt_t[r] = sub.t[sub.offsets[j]:sub.offsets[j + 1]]
            gt_e[r] = sub.enter[sub.offsets[j]:sub.offsets[j + 1]]

    worst = 0.0
    for r in np.flatnonzero(clean):
        a0, a1 = dec_a.offsets[r], dec_a.offsets[r + 1]
        o0, o1 = dec_o.offsets[r], dec_o.offsets[r + 1]
        assert a1 - a0 == o1 - o0, f"ray {r}: head_a gives {a1 - a0} hits, occfrac {o1 - o0}"
        assert np.array_equal(dec_a.enter[a0:a1], dec_o.enter[o0:o1]), f"ray {r}: enter flags differ"
        if a1 > a0:
            err = np.max(np.abs(dec_a.t[a0:a1] - dec_o.t[o0:o1])) / H
            worst = max(worst, err)
            assert err <= TOL_H, f"ray {r}: |dt| {err:.3g} h"
        # head A decodes the GT hits of a ray with <= 1 crossing per cell
        assert a1 - a0 == gt_t[r].size, f"ray {r}: head_a hits differ from GT"
        assert np.array_equal(dec_a.enter[a0:a1], gt_e[r]), f"ray {r}: enter flags differ from GT"
        if a1 > a0:
            err_gt = np.max(np.abs(dec_a.t[a0:a1] - gt_t[r])) / H
            assert err_gt <= TOL_H + 1e-7, f"ray {r}: head_a vs GT |dt| {err_gt:.3g} h"
    print(f"shape {index}: clean rays {int(clean.sum())} of {clean.size}, max |dt| {worst:.3g} h")
