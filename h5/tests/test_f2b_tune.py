"""F2b scoring core (h5/scripts/f2b_tune.py): additivity, consistency with the F1-MIR report, metrics on hand-made counts.

    .venv/bin/python -m pytest h5/tests/test_f2b_tune.py -q
"""

from __future__ import annotations

import json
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


# ---------------------------------------------------------------- tune: selection (S_F1, S_M, edge rule)

import train  # noqa: E402


def _rec(sigma_e: float, kappa: float, dec: int, gt: int, f1: float, M: float = 0.5, in_band: bool | None = None) -> dict:
    """A synthetic grid record with the keys the selection reads."""
    ratio = dec / gt
    band = bool(0.8 <= ratio <= 1.25) if in_band is None else in_band
    return {"sigma_e": sigma_e, "kappa": kappa, "dec_hits": dec, "gt_hits": gt, "F1": f1, "M": M, "in_band": band}


def test_s_f1_equals_train_select_when_best_f1_is_out_of_band():
    # the best F1 (0.95) sits at ratio 0.5, out of band: the choice must be the best in-band point, as train._select
    grid = [_rec(0.01, 0.125, 50, 100, 0.95), _rec(0.02, 0.125, 100, 100, 0.40), _rec(0.03, 0.125, 110, 100, 0.60),
            _rec(0.05, 0.125, 200, 100, 0.99)]
    s = F.select_s_f1(grid)
    expected_index = max((i for i, r in enumerate(grid) if r["in_band"]), key=lambda i: grid[i]["F1"])
    assert s["index"] == expected_index == 2
    summaries = [{"dec_hits": r["dec_hits"], "gt_hits": r["gt_hits"], "deltas": {"0.002": {"f1": r["F1"]}}} for r in grid]
    ref = train._select(summaries)
    assert s["index"] == ref["index"] and s["in_band"] is ref["in_band"] is True
    assert s["ratio"] == ref["ratio"] == pytest.approx(1.1)


def test_s_f1_no_point_in_band_is_closest_then_higher_f1():
    # ratios 0.1 (distance 0.7), 0.6 and 0.6 (distance 0.2 each): the nearest ratio wins, ties by the higher F1
    grid = [_rec(0.01, 0.125, 10, 100, 0.9), _rec(0.02, 0.125, 60, 100, 0.2), _rec(0.03, 0.125, 60, 100, 0.5)]
    s = F.select_s_f1(grid)
    assert s["in_band"] is False and s["index"] == 2


def test_s_m_highest_m_among_in_band_ties_by_f1_then_order():
    grid = [_rec(0.01, 0.5, 100, 100, 0.3, M=0.5), _rec(0.02, 0.5, 100, 100, 0.2, M=0.7),
            _rec(0.03, 0.5, 100, 100, 0.4, M=0.7), _rec(0.05, 0.5, 300, 100, 0.9, M=0.99)]
    assert F.select_s_m(grid) == 2  # M 0.7 ties; F1 0.4 beats 0.2; the out-of-band M 0.99 is ignored
    tie = [_rec(0.01, 0.5, 100, 100, 0.4, M=0.7), _rec(0.02, 0.5, 100, 100, 0.4, M=0.7)]
    assert F.select_s_m(tie) == 0  # equal M and F1: the first in grid order


def test_s_m_none_when_nothing_is_in_band():
    grid = [_rec(0.01, 0.5, 300, 100, 0.9, M=0.9), _rec(0.02, 0.5, 10, 100, 0.8, M=0.8)]
    assert F.select_s_m(grid) is None


def test_edge_detection_interior_side_corner():
    assert F.edge_sides(0.05, 1.0) == []
    assert F.edge_sides(0.01, 0.5) == ["sigma_e low"]
    assert F.edge_sides(0.3, 2.0) == ["sigma_e high"]
    assert F.edge_sides(0.2, 0.125) == ["kappa low"]
    assert F.edge_sides(0.01, 8.0) == ["sigma_e low", "kappa high"]  # corner


def test_extension_points_are_the_outward_steps():
    lo, hi = F.EDGE_SIGMA_E
    klo, khi = F.EDGE_KAPPA
    side = F.extension_points(["sigma_e low"])
    assert len(side) == 7 and all(s == lo for s, _ in side) and [k for _, k in side] == list(F.KAPPA_GRID)
    kside = F.extension_points(["kappa high"])
    assert len(kside) == 9 and all(k == khi for _, k in kside) and [s for s, _ in kside] == list(F.SIGMA_E_GRID)
    corner = F.extension_points(["sigma_e high", "kappa low"])
    assert len(corner) == 7 + 9 + 1
    assert (hi, klo) in corner
    assert len(set(corner)) == len(corner)
    assert not set(corner) & set(F.GRID)
    assert F.extension_points([]) == []


def test_extension_happens_at_most_once_and_selections_use_the_union():
    # the base S_F1 is on the sigma_e high edge; the extension makes a point on the new high edge (0.45) the best
    base = [_rec(s, k, 100, 100, 0.1) for s, k in F.GRID]
    base[F.GRID.index((0.3, 2.0))] = _rec(0.3, 2.0, 100, 100, 0.9)
    calls = []

    def score_extra(pts):
        calls.append(list(pts))
        return [_rec(s, k, 100, 100, 0.95 if (s, k) == (0.45, 2.0) else 0.1) for s, k in pts]

    out = F.select_all(base, score_extra)
    assert len(calls) == 1 and len(calls[0]) == 7  # one extension of the 7 points of the sigma_e high side
    e = out["edge"]
    assert e["extended"] and e["sides"] == ["sigma_e high"] and e["n_added"] == 7
    assert e["edge_after_extension"] is True  # the new S_F1 (0.45) is on the edge of the union
    assert out["S_F1"]["sigma_e"] == 0.45 and out["S_F1"]["source"] == "extension"
    assert out["S_M"] is not None and len(out["records"]) == len(base) + 7


def test_no_extension_when_s_f1_is_interior():
    base = [_rec(s, k, 100, 100, 0.1) for s, k in F.GRID]
    base[F.GRID.index((0.05, 1.0))] = _rec(0.05, 1.0, 100, 100, 0.9)
    called = []
    out = F.select_all(base, lambda pts: called.append(pts) or [])
    assert called == []
    assert out["edge"]["extended"] is False and out["edge"]["edge_after_extension"] is None
    assert out["S_F1"]["sigma_e"] == 0.05 and out["S_F1"]["source"] == "base"


def test_hist_quantiles_on_known_data():
    h = np.zeros(1000, dtype=np.int64)
    h[0] = 10   # |error| in [0, 0.001): 10 cells
    h[500] = 90  # |error| in [0.5, 0.501): 90 cells
    assert F.hist_quantile(h, 0.5) == pytest.approx(0.501)
    assert F.hist_quantile(h, 0.9) == pytest.approx(0.501)
    assert F.hist_quantile(h, 0.99) == pytest.approx(0.501)
    assert F.hist_quantile(h, 0.05) == pytest.approx(0.001)  # 5 cells: inside the first bin
    assert math.isnan(F.hist_quantile(np.zeros(1000, dtype=np.int64), 0.5))


def test_hist_index_bounds():
    idx = F._hist_index(np.array([0.0, 0.0005, 0.5, 1.0]))
    assert idx.tolist() == [0, 0, 500, 999]  # an error of exactly 1 falls in the last bin
    with pytest.raises(ValueError):
        F._hist_index(np.array([1.5]))


# ---------------------------------------------------------------- tune: dump checks (exit 2)

def test_dump_under_f1_dumps_is_refused(tmp_path):
    assert F.main(["tune", "--dump", str(F.F1_DUMPS / "k1_1_hits_8")]) == 2
    with pytest.raises(F.StopCheck):
        F.check_dump(F.F1_DUMPS / "anything", DATA_ROOT)


def _manifest(d: Path, **over) -> Path:
    ids = shape_ids("val")[:50]
    man = {"complete": True, "dry_run": False, "split": "val", "start": 200, "n_shapes": 50, "shape_ids": ids,
           "target": "occfrac_128", "run_dir": "x", "checkpoint": "x", "iteration": 1, "training_setting": {},
           "setting_name": "binarize"}
    man.update(over)
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return d


def test_dump_with_wrong_start_exits_2(tmp_path):
    _val_ids(1)  # skips without the csgbox data
    d = _manifest(tmp_path / "wrong_start", start=0)
    assert F.main(["tune", "--dump", str(d)]) == 2


def test_dump_with_wrong_shape_ids_or_incomplete_exits_2(tmp_path):
    _val_ids(1)
    d = _manifest(tmp_path / "bad_ids", shape_ids=shape_ids("val")[:50][::-1])
    with pytest.raises(F.StopCheck):
        F.check_dump(d, DATA_ROOT)
    d2 = _manifest(tmp_path / "incomplete", complete=False)
    assert F.main(["tune", "--dump", str(d2)]) == 2


def test_dump_without_manifest_exits_2(tmp_path):
    _val_ids(1)
    assert F.main(["tune", "--dump", str(tmp_path / "empty")]) == 2


# ---------------------------------------------------------------- report: C0, verdict text, run_dir mapping

def _fake_row(m=0.5, mir=0.4, f1=0.3, prec=0.2, ord_r=0.6, ratio=0.9) -> dict:
    """A row of f1_mir/report.json (only the keys C0 reads)."""
    return {"old": {"M": m, "F1": f1, "precision": prec, "ord_recall": ord_r, "dec_gt_ratio": ratio},
            "mir": {"capped": {"M": mir}}}


def _ours(**kw) -> dict:
    """The metrics of a report row, as ``f1_mir_report.metrics`` lays them out."""
    r = _fake_row(**kw)
    return {"old": {**r["old"], "recall": 0.1}, "mir": {"capped": {"M": r["mir"]["capped"]["M"]}}}


def test_c0_equal_rows_pass():
    c = F.c0_compare(_ours(), _fake_row())
    assert c["pass"] is True and all(v["pass"] for v in c["quantities"].values())
    assert set(c["quantities"]) == set(F.C0_QUANTITIES)


def test_c0_unequal_row_fails_on_the_differing_quantity_only():
    c = F.c0_compare(_ours(mir=0.4000001), _fake_row())
    assert c["pass"] is False
    assert c["quantities"]["M mir"]["pass"] is False
    assert all(v["pass"] for k, v in c["quantities"].items() if k != "M mir")


def test_c0_nan_equals_nan_and_nan_against_number_fails():
    nan = float("nan")
    assert F.c0_compare(_ours(prec=nan), _fake_row(prec=nan))["pass"] is True
    assert F.c0_compare(_ours(prec=nan), _fake_row(prec=0.2))["pass"] is False


def test_verdict_text_for_the_invalid_case():
    lines = F.verdict_section(True, {"k1_1_occfrac_128_binarize": False, "k1_128_occfrac_128_p128": False})
    assert lines == [
        "V1: model-decoder row invalid (no tuning point in the ratio band); the K1-128 verdict of 3 Dec 2026 stands (binarize).",
        "V2 (R3n): not evaluated (model-decoder row invalid).",
    ]


def test_verdict_text_when_c0_failed():
    assert F.verdict_section(False, {"a": False, "b": False}) == ["no verdict: C0 failed"]


def test_verdict_is_an_error_when_a_tuning_point_is_in_band():
    with pytest.raises(F.StopCheck):
        F.verdict_section(True, {"a": True, "b": False})
    with pytest.raises(F.StopCheck):
        F.verdict_section(False, {"a": False, "b": True})


def test_run_dir_mapping_between_tune_and_eval_dumps():
    tune = {"run_dir": "/x/k1_1/occfrac_128", "checkpoint": "model_it120000.pt", "iteration": 120000}
    F.check_mapping(tune, dict(tune))  # equal: no error
    with pytest.raises(F.StopCheck):
        F.check_mapping(tune, {**tune, "run_dir": "/x/k1_128/K1_128_occfrac_128_p128"})
    with pytest.raises(F.StopCheck):
        F.check_mapping(tune, {**tune, "checkpoint": "model_it100000.pt"})
