"""F2b scoring core (h5/scripts/f2b_tune.py): additivity, consistency with the F1-MIR report, metrics on hand-made counts.

    .venv/bin/python -m pytest h5/tests/test_f2b_tune.py -q
"""

from __future__ import annotations

import math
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
import f2b_tune as F  # noqa: E402
from data import DATA_ROOT, shape_ids  # noqa: E402
from csgbox.ceilings import gt_hits, occ_fraction, perturb_fraction  # noqa: E402
from csgbox.constants import GEN_CHECK_N  # noqa: E402
from csgbox.tree import from_json  # noqa: E402

SETTING = (0.03, 2.0)
SIGMA = 0.03
SEED = 4242


def _load_gt(shape_id: str) -> list:
    tree = from_json((DATA_ROOT / "csg" / shape_id / "tree.json").read_text(encoding="utf-8"))
    return [gt_hits(tree, a, GEN_CHECK_N) for a in range(3)]


def _val_ids(n: int) -> list[str]:
    if not (DATA_ROOT / "csg" / "val.lst").exists():
        pytest.skip("csgbox data not present")
    return shape_ids("val")[:n]


@pytest.fixture(scope="module")
def two_shapes():
    """Two val shapes: GT per axis and perturbed exact fractions (sigma 0.03, fixed seed), (3, 128^2, 128)."""
    out = []
    for sid in _val_ids(2):
        gt = _load_gt(sid)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, int(sid)]))
        frac = np.stack([perturb_fraction(occ_fraction(g, GEN_CHECK_N), SIGMA, rng) for g in gt])
        out.append((gt, frac))
    return out


def _same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


# ---------------------------------------------------------------- additivity

def test_merge_is_additive_and_grouping_independent(two_shapes):
    (gt_a, fa), (gt_b, fb) = two_shapes
    a = F.score_shape(gt_a, fa, [SETTING])
    b = F.score_shape(gt_b, fb, [SETTING])
    merged = F.merge([a, b])
    for f in F.FIELDS:
        assert merged[0][f] == a[0][f] + b[0][f]
    assert F.merge([F.merge([a]), F.merge([b])]) == merged  # the same as one list, grouped differently
    assert F.merge([b, a]) == merged  # integers: order does not change the sum


def test_merge_rejects_different_settings(two_shapes):
    (gt_a, fa), _ = two_shapes
    a = F.score_shape(gt_a, fa, [SETTING])
    with pytest.raises(ValueError):
        F.merge([a, a + a])


# ---------------------------------------------------------------- consistency with f1_mir_report

def test_metrics_equal_f1_mir_report_on_the_same_decoded_hits(two_shapes):
    from csgbox.ceilings import decode_occfrac_model

    counts = F.merge([F.score_shape(gt, frac, [SETTING]) for gt, frac in two_shapes])[0]
    mine = F.metrics(counts)

    acc = R.new_acc()
    for gt, frac in two_shapes:
        for a in range(3):
            dec = decode_occfrac_model(np.asarray(frac[a], dtype=np.float64), *SETTING)
            R.add_axis(acc, R.axis_result(gt[a], dec, a))
    ref = R.metrics(acc)

    assert mine["M"] == ref["old"]["M"]
    assert mine["M_mir"] == ref["mir"]["capped"]["M"]
    assert mine["F1"] == ref["old"]["F1"]
    assert mine["precision"] == ref["old"]["precision"]
    assert mine["recall"] == ref["old"]["recall"]
    assert mine["ord_recall"] == ref["old"]["ord_recall"]
    assert mine["ratio"] == ref["old"]["dec_gt_ratio"]
    assert counts["gt_hits"] == ref["old"]["gt_hits"]
    assert counts["dec_hits"] == ref["old"]["dec_hits"]
    assert counts["wg_total"] == ref["population"]


# ---------------------------------------------------------------- metrics on hand-made counts

def _counts(**kw) -> dict:
    base = {f: 0 for f in F.FIELDS}
    base.update(kw)
    return base


def test_metrics_formulas_on_hand_made_counts():
    c = _counts(gt_hits=100, dec_hits=80, matched=60, wg_total=40, wg_recalled_old=28, wg_recalled_mir=30,
                ord_n=50, ord_matched=45)
    m = F.metrics(c)
    assert m["M"] == pytest.approx(0.7)
    assert m["M_mir"] == pytest.approx(0.75)
    assert m["precision"] == pytest.approx(0.75)
    assert m["recall"] == pytest.approx(0.6)
    assert m["F1"] == pytest.approx(2 * 0.75 * 0.6 / (0.75 + 0.6))
    assert m["ord_recall"] == pytest.approx(0.9)
    assert m["ratio"] == pytest.approx(0.8)
    assert m["in_band"] is True


@pytest.mark.parametrize("dec, expected", [(80, True), (100, True), (125, True), (124, True),
                                           (79, False), (126, False)])
def test_band_edges_are_inside(dec, expected):
    # gt_hits 100: the ratio is dec / 100; 0.8 and 1.25 are the edges of RATIO_BAND
    c = _counts(gt_hits=100, dec_hits=dec)
    assert F.metrics(c)["in_band"] is expected


def test_band_edges_exact_values():
    assert F.metrics(_counts(gt_hits=4, dec_hits=5))["ratio"] == 1.25
    assert F.metrics(_counts(gt_hits=5, dec_hits=4))["ratio"] == 0.8
    assert F.metrics(_counts(gt_hits=5, dec_hits=4))["in_band"] is True
    assert F.metrics(_counts(gt_hits=4, dec_hits=5))["in_band"] is True


def test_no_division_by_zero():
    m = F.metrics(_counts())  # every count zero
    for k in ("M", "M_mir", "precision", "recall", "F1", "ord_recall", "ratio"):
        assert math.isnan(m[k]), k
    assert m["in_band"] is False
    m = F.metrics(_counts(gt_hits=10, dec_hits=0, matched=0, wg_total=5, ord_n=3))
    assert math.isnan(m["precision"])  # 0 / 0 decoded hits: NaN, as in eval_rays.aggregate
    assert m["recall"] == 0.0
    assert math.isnan(m["F1"])
    assert m["ratio"] == 0.0 and m["in_band"] is False
    assert m["M"] == 0.0


def test_metrics_nan_is_not_in_band_and_formula_matches_aggregate_order():
    c = _counts(gt_hits=7, dec_hits=9, matched=5, wg_total=0)
    m = F.metrics(c)
    assert math.isnan(m["M"])
    prec, rec = 5 / 9, 5 / 7
    assert _same(m["F1"], 2 * prec * rec / (prec + rec))
