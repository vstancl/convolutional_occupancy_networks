"""Head-A targets (phase F2, step 1): encode_head_a / decode_head_a / parity_capped (h5/head_a.py).

Run from the ConvONet venv (-s shows the shares of the real-data test):

    cd ~/PhD/convonet && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest h5/tests/test_head_a.py -q -s

The real-data test reads the first two train shapes of ~/PhD/data/csgbox/v1 (read-only).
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

from csgbox.ceilings import RayHits, cell_index, cell_rank, decode_cells_cap, occ_fraction  # noqa: E402
from csgbox.constants import BOX_LO  # noqa: E402
from csgbox.grid import cell_size  # noqa: E402

import data  # noqa: E402
from head_a import CAP_A, N_CELLS_A, decode_head_a, encode_head_a, parity_capped  # noqa: E402

N = N_CELLS_A
H = cell_size(N)
TOL = 1e-6 * H
BOX_HI_LOCAL = BOX_LO + N * H  # upper edge of the box, as the cells cover it


def rayhits(rays: list[list[float]]) -> RayHits:
    """RayHits from per-ray lists of sorted t (the enter flags alternate from enter)."""
    offsets = np.zeros(len(rays) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(r) for r in rays])
    t = np.array([x for r in rays for x in r], dtype=np.float64)
    enter = np.concatenate([np.arange(len(r)) % 2 == 0 for r in rays]) if rays else np.zeros(0, bool)
    return RayHits(offsets=offsets, t=t, enter=enter.astype(bool))


def ray_list(hits: RayHits) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(hits.t[hits.offsets[r]:hits.offsets[r + 1]], hits.enter[hits.offsets[r]:hits.offsets[r + 1]])
            for r in range(hits.n_rays)]


def assert_same_hits(a: RayHits, b: RayHits, float32_ref: bool = False) -> None:
    """Same counts and enter flags, and |dt| <= 1e-6 h. ``float32_ref``: ``b`` is float32-rounded (``parity_capped``,
    ``decode_cells_cap``), whose rounding is up to half a float32 ulp of ``t`` (about 1.7e-6 h at |t| ~ 0.3), so the
    tolerance grows by one float32 ulp of ``b.t`` there."""
    assert np.array_equal(a.offsets, b.offsets), "hit counts per ray differ"
    assert np.array_equal(a.enter, b.enter), "enter flags differ"
    if a.t.size:
        tol = TOL
        if float32_ref:
            tol = TOL + np.spacing(np.abs(b.t).astype(np.float32)).astype(np.float64)
        err = np.abs(a.t - b.t)
        assert np.all(err <= tol), f"max |dt| = {np.max(err / H):.3g} h"


def assert_alternating_from_enter(hits: RayHits) -> None:
    for t, enter in ray_list(hits):
        assert np.all(np.diff(t) >= 0), "decoded hits not sorted"
        assert np.array_equal(enter, np.arange(t.size) % 2 == 0), "decoded ray does not alternate from enter"


def random_small_rays(rng: np.random.Generator, n_rays: int, max_pairs: int = 6) -> RayHits:
    """Rays with at most two hits per cell: uniform walls and gaps (thin ones included), long intervals, empty rays.

    Rays that break the at-most-two rule are redrawn, so the set is only the cap-2 class.
    """
    rays: list[list[float]] = []
    while len(rays) < n_rays:
        kind = rng.integers(0, 4)
        m = int(rng.integers(0, max_pairs + 1))
        if kind == 0:  # uniform walls
            t = rng.uniform(BOX_LO, BOX_LO + N * H, size=2 * m)
        elif kind == 1:  # thin walls and gaps inside one cell
            k = rng.integers(0, N, size=max(m, 1))
            a = BOX_LO + (k + rng.uniform(0.05, 0.6, size=k.size)) * H
            t = np.stack([a, a + rng.uniform(0.01, 0.35, size=k.size) * H], axis=1).ravel()[: 2 * m]
        elif kind == 2:  # walls straddling a cell boundary
            k = rng.integers(1, N, size=max(m, 1))
            a = BOX_LO + k * H - rng.uniform(0.05, 0.45, size=k.size) * H
            t = np.stack([a, a + rng.uniform(0.1, 0.9, size=k.size) * H], axis=1).ravel()[: 2 * m]
        else:  # one long interval over many cells, or an empty ray
            t = np.sort(rng.uniform(BOX_LO, BOX_HI_LOCAL, size=2)) if m > 0 else np.zeros(0)
        t = np.sort(np.asarray(t, dtype=np.float64))
        if t.size % 2:
            t = t[:-1]
        if t.size == 0 or (np.unique(t).size == t.size and np.max(np.bincount(cell_index(t, N))) <= CAP_A):
            rays.append(t.tolist())
    return rayhits(rays)


def test_constants():
    assert N_CELLS_A == 128
    assert CAP_A == 2


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_roundtrip_cap2_rays(seed):
    rng = np.random.default_rng(seed)
    h_rays = random_small_rays(rng, 400)
    enc = encode_head_a(h_rays, N)
    dec = decode_head_a(enc["signs"], enc["pair"], enc["offsets"], N)
    assert_alternating_from_enter(dec)
    assert_same_hits(dec, h_rays)
    assert_same_hits(dec, decode_cells_cap(h_rays, N, 2), float32_ref=True)
    assert_same_hits(parity_capped(h_rays, N), decode_cells_cap(h_rays, N, 2))


def test_thin_wall_and_gap_in_one_cell():
    k = 40
    wall = [BOX_LO + (k + 0.2) * H, BOX_LO + (k + 0.7) * H]  # enter-exit inside cell 40: a thin wall (outside around it)
    k2 = 70
    # a material interval over cells 60 .. 80 with a thin gap inside cell 70: exit at .3 h, enter at .4 h
    gap = [BOX_LO + 60.5 * H, BOX_LO + (k2 + 0.3) * H, BOX_LO + (k2 + 0.4) * H, BOX_LO + 80.5 * H]
    hits = rayhits([wall, gap, []])
    enc = encode_head_a(hits, N)
    assert enc["pair"][0, k] and enc["pair"][1, k2]
    assert not enc["signs"][0, k] and not enc["signs"][0, k + 1]  # the wall: outside on both sides
    assert enc["signs"][1, k2] and enc["signs"][1, k2 + 1]  # the gap: inside on both sides
    dec = decode_head_a(enc["signs"], enc["pair"], enc["offsets"], N)
    assert_same_hits(dec, hits)
    assert_alternating_from_enter(dec)
    t_gap, e_gap = ray_list(dec)[1]
    assert np.array_equal(e_gap, [True, False, True, False])  # enter, exit (gap start), enter (gap end), exit
    assert np.all(np.diff(t_gap[1:3]) > 0)  # the gap is thin but has positive length


def test_three_and_four_hits_per_cell_keep_first():
    k3, k4 = 10, 20
    # ray A: enter, exit, enter inside cell 10 (3 hits, keep the first), then an exit in cell 40
    a = [BOX_LO + (k3 + 0.1) * H, BOX_LO + (k3 + 0.3) * H, BOX_LO + (k3 + 0.5) * H, BOX_LO + 40.5 * H]
    # ray B: four hits inside cell 20 (keep the first two), then the ray is outside again
    b = [BOX_LO + (k4 + 0.1) * H, BOX_LO + (k4 + 0.3) * H, BOX_LO + (k4 + 0.5) * H, BOX_LO + (k4 + 0.7) * H]
    hits = rayhits([a, b])
    enc = encode_head_a(hits, N)
    assert enc["kept"][0, k3] == 1 and enc["kept"][1, k4] == 2
    assert enc["signs"][0, k3 + 1] and not enc["signs"][0, k3]  # the odd cell flips the sign
    dec = decode_head_a(enc["signs"], enc["pair"], enc["offsets"], N)
    assert_alternating_from_enter(dec)
    dec_a, dec_b = ray_list(dec)[0][0], ray_list(dec)[1][0]
    assert np.allclose(dec_a, [BOX_LO + (k3 + 0.1) * H, BOX_LO + 40.5 * H], atol=TOL, rtol=0)
    assert np.allclose(dec_b, [BOX_LO + (k4 + 0.1) * H, BOX_LO + (k4 + 0.3) * H], atol=TOL, rtol=0)
    assert_same_hits(dec, parity_capped(hits, N), float32_ref=True)


def test_hit_on_boundary_is_cell_k_offset_zero_and_round_trips_exactly():
    k = 37  # cell_index(z_37) == 37 in float64 (see the boundary note in h5/docs/f2-1.md)
    z = BOX_LO + k * H
    assert cell_index(np.array([z]), N)[0] == k
    exit_t = BOX_LO + 60.5 * H
    hits = rayhits([[z, exit_t]])
    enc = encode_head_a(hits, N)
    assert enc["kept"][0, k] == 1
    assert enc["offset_mask"][0, k, 0] and enc["offsets"][0, k, 0] == 0.0
    assert not enc["offset_mask"][0, k, 1]
    assert not enc["signs"][0, k] and enc["signs"][0, k + 1]  # the state before the hit is outside
    dec = decode_head_a(enc["signs"], enc["pair"], enc["offsets"], N)
    assert dec.t[0] == z  # exact: offset 0 gives the lower edge, computed as the test computes z_k
    assert np.array_equal(dec.enter, [True, False])
    assert abs(dec.t[1] - exit_t) <= TOL


def test_boundary_float_rounding_lands_in_cell_below():
    # z_1 = BOX_LO + h is cell 0 in float64 (csgbox cell_index): the hit gets offset ~1 in cell 0 and round-trips.
    z1 = BOX_LO + H
    assert cell_index(np.array([z1]), N)[0] == 0
    hits = rayhits([[z1, BOX_LO + 5 * H]])
    enc = encode_head_a(hits, N)
    assert enc["offsets"][0, 0, 0] > 0.999 and enc["kept"][0, 0] == 1
    assert_same_hits(decode_head_a(enc["signs"], enc["pair"], enc["offsets"], N), hits)


def test_cells_without_hits_are_full_or_empty():
    rng = np.random.default_rng(7)
    hits = random_small_rays(rng, 300)
    enc = encode_head_a(hits, N)
    empty = enc["kept"] == 0
    s_left, s_right = enc["signs"][:, :-1], enc["signs"][:, 1:]
    assert np.array_equal(s_left[empty], s_right[empty])
    occ = occ_fraction(hits, N)
    assert np.all(occ[empty & s_left] == 1.0)
    assert np.all(occ[empty & ~s_left] == 0.0)


def test_random_signs_decode_to_alternating_rays():
    rng = np.random.default_rng(11)
    R = 200
    signs = rng.random((R, N + 1)) < 0.5
    signs[:, 0] = False
    pair = (rng.random((R, N)) < 0.3) & (signs[:, :-1] == signs[:, 1:])
    offsets = rng.random((R, N, CAP_A)).astype(np.float32)
    dec = decode_head_a(signs, pair, offsets, N)
    assert_alternating_from_enter(dec)


def test_real_data_first_two_train_shapes():
    rows = []
    for sid in data.shape_ids("train")[:2]:
        for axis, hits in enumerate(data.read_shape_axes(data.DATA_ROOT / "csg" / sid)):
            enc = encode_head_a(hits, N)
            dec = decode_head_a(enc["signs"], enc["pair"], enc["offsets"], N)
            ref = parity_capped(hits, N)
            assert_alternating_from_enter(dec)
            assert_same_hits(dec, ref, float32_ref=True)
            cell, rank, count = cell_rank(hits, N)
            cells_hit = np.unique(hits.ray_of() * N + cell).size
            over = np.unique(hits.ray_of()[count > 2] * N + cell[count > 2]).size
            dropped = hits.t.size - ref.t.size
            rows.append((sid, axis, hits.t.size, cells_hit, over, dropped))
            assert hits.t.size > 0
    tot_hits = sum(r[2] for r in rows)
    tot_cells_all = len(rows) * data.N_AXIS * N
    tot_hit_cells = sum(r[3] for r in rows)
    tot_over = sum(r[4] for r in rows)
    tot_dropped = sum(r[5] for r in rows)
    print(f"\nreal data (2 train shapes, 3 axes, {tot_hits} hits)")
    print(f"  cells with > 2 hits: {tot_over} of {tot_cells_all} cells ({tot_over / tot_cells_all:.4%}), "
          f"{tot_over / max(tot_hit_cells, 1):.4%} of the non-empty cells")
    print(f"  hits dropped by rule c: {tot_dropped} of {tot_hits} ({tot_dropped / max(tot_hits, 1):.4%})")
