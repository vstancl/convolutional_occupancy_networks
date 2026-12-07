"""F1-MIR report (h5/scripts/f1_mir_report.py): the aggregation of the mir counts and of the isolated / crowded split,
on synthetic counts (no dumps, no ground truth needed).

    .venv/bin/python -m pytest h5/tests/test_f1_mir_report.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

H5_DIR = Path(__file__).resolve().parents[1]
if str(H5_DIR) not in sys.path:
    sys.path.insert(0, str(H5_DIR))  # h5/eval_rays.py must win over scripts/eval_rays.py
if str(H5_DIR / "scripts") not in sys.path:
    sys.path.append(str(H5_DIR / "scripts"))

import f1_mir_report as R  # noqa: E402
from csgbox.thin import CLASSES  # noqa: E402

WALL, GAP, GRAZE = CLASSES.index("wall"), CLASSES.index("gap"), CLASSES.index("grazing")
NB = 6  # GATE_BIN_EDGES has 6 bins; the L/h < 1 bins are the first N_SMALL_BINS = 4


def _table(value: int = 1) -> np.ndarray:
    """(class, bin) table with ``value`` everywhere."""
    return np.full((len(CLASSES), NB), value, dtype=np.int64)


def test_small_sum_takes_walls_and_gaps_below_one_cell_height_only():
    t = np.zeros((len(CLASSES), NB), dtype=np.int64)
    t[WALL, 0] = 1  # counted
    t[GAP, 3] = 10  # counted: bin 3 is [1/2, 1)
    t[GAP, 4] = 100  # not: L/h >= 1
    t[GRAZE, 0] = 1000  # not: grazing
    assert R.small_sum(t) == 11


def test_group_masks_partition_the_features():
    sel = np.array([True, True, True, False, True])
    iso = np.array([True, False, False, True, False])
    ge3 = np.array([False, True, False, False, True])
    m = R.group_masks(sel, iso, ge3)
    assert np.array_equal(m["all"], sel)
    assert np.array_equal(m["isolated"], [True, False, False, False, False])
    assert np.array_equal(m["crowded"], [False, True, True, False, True])
    assert np.array_equal(m["crowded_ge3"], [False, True, False, False, True])
    # isolated and crowded partition the selected features; crowded_ge3 is inside crowded
    assert np.array_equal(m["isolated"] | m["crowded"], m["all"])
    assert not np.any(m["isolated"] & m["crowded"])
    assert not np.any(m["crowded_ge3"] & ~m["crowded"])


def _axis(gt_hits, dec_hits, rays, thin_total, recalled, matched, dec_matched, n_ord, matched_ord):
    """One axis of the mir counts in the shape of ``evaluate_axis_mir``."""
    part = {"matched": matched, "dec_matched": dec_matched, "thin_recalled": recalled.tolist(),
            "n_ordinary": n_ord, "matched_ordinary": matched_ord}
    return {"gt_hits": gt_hits, "dec_hits": dec_hits, "rays": rays, "thin_total": thin_total.tolist(),
            "capped": part, "sweep": {str(c): part for c in R.MIR_SWEEP_CELLS}}


def _split(n_all, rec_all, n_iso, rec_iso, n_ge3, rec_ge3):
    g = {"all": [n_all, rec_all], "isolated": [n_iso, rec_iso], "crowded": [n_all - n_iso, rec_all - rec_iso],
         "crowded_ge3": [n_ge3, rec_ge3]}
    return {"old": dict(g), "mir": dict(g)}


def _acc_with(axes: list[dict], splits: list[dict]) -> dict:
    acc = R.new_acc()
    for res, sp in zip(axes, splits):
        res = {"old": {}, "mir": res, "split": sp}
        R.add_axis(acc, res)
    return acc


def test_mir_block_pools_walls_and_gaps_below_one_cell_height():
    thin_total = _table(0)
    thin_total[WALL, :4] = 5  # population of walls below L/h = 1: 20
    thin_total[GAP, :4] = 5  # plus 20 gaps: 40
    thin_total[GRAZE, :4] = 50  # not in the population
    thin_total[WALL, 4] = 99  # not in the population: L/h >= 1
    recalled = np.zeros((len(CLASSES), NB), dtype=np.int64)
    recalled[WALL, :4] = 4  # 16
    recalled[GAP, :4] = 3  # 12: 28 of 40
    recalled[GRAZE, :4] = 50
    ax = _axis(gt_hits=100, dec_hits=80, rays=10, thin_total=thin_total, recalled=recalled,
               matched=60, dec_matched=50, n_ord=40, matched_ord=20)
    acc = _acc_with([ax], [_split(40, 28, 10, 5, 4, 2)])
    block = R.mir_block(acc)
    assert block["capped"]["population"] == 40
    assert block["capped"]["M"] == pytest.approx(28 / 40)
    assert block["capped"]["recall"] == pytest.approx(60 / 100)
    assert block["capped"]["precision"] == pytest.approx(50 / 80)
    assert block["capped"]["ord_recall"] == pytest.approx(20 / 40)


def test_sums_over_axes_are_additive():
    thin_total = _table(0)
    thin_total[WALL, 0] = 10
    rec_a = np.zeros((len(CLASSES), NB), dtype=np.int64)
    rec_a[WALL, 0] = 6
    rec_b = np.zeros((len(CLASSES), NB), dtype=np.int64)
    rec_b[WALL, 0] = 2
    a = _axis(10, 8, 4, thin_total, rec_a, 5, 4, 6, 3)
    b = _axis(20, 12, 4, thin_total, rec_b, 7, 6, 14, 9)
    acc = _acc_with([a, b], [_split(10, 6, 5, 3, 2, 1), _split(10, 2, 5, 1, 2, 1)])
    assert acc["gt_hits"] == 30 and acc["dec_hits"] == 20 and acc["rays"] == 8
    assert acc["mir"]["capped"]["matched"] == 12
    assert acc["mir"]["capped"]["matched_ordinary"] == 12
    # the population is the sum over the axes (here the same thin table is added twice)
    assert R.mir_block(acc)["capped"]["M"] == pytest.approx((6 + 2) / 20)


def test_split_block_gives_the_group_means():
    thin_total = _table(0)
    thin_total[GAP, 1] = 10
    rec = np.zeros((len(CLASSES), NB), dtype=np.int64)
    rec[GAP, 1] = 4
    ax = _axis(10, 10, 1, thin_total, rec, 4, 4, 0, 0)
    acc = _acc_with([ax], [_split(10, 4, 6, 1, 3, 0)])
    blk = R.split_block(acc)
    assert blk["mir"]["all"] == {"n": 10, "recalled": 4, "M": 0.4}
    assert blk["mir"]["isolated"] == {"n": 6, "recalled": 1, "M": pytest.approx(1 / 6)}
    assert blk["mir"]["crowded"]["n"] == 4
    assert blk["mir"]["crowded_ge3"]["M"] == 0.0


def test_sweep_values_are_read_per_tolerance():
    thin_total = _table(0)
    thin_total[WALL, 0] = 4
    rec = np.zeros((len(CLASSES), NB), dtype=np.int64)
    rec[WALL, 0] = 2
    part = {"matched": 0, "dec_matched": 0, "thin_recalled": rec.tolist(), "n_ordinary": 0, "matched_ordinary": 0}
    ax = {"gt_hits": 1, "dec_hits": 1, "rays": 1, "thin_total": thin_total.tolist(), "capped": part,
          "sweep": {str(c): part for c in R.MIR_SWEEP_CELLS}}
    acc = _acc_with([ax], [_split(4, 2, 0, 0, 0, 0)])
    block = R.mir_block(acc)
    assert set(block) == {"capped", *R.SWEEP_KEYS}
    assert all(block[k]["M"] == pytest.approx(0.5) for k in R.SWEEP_KEYS)
