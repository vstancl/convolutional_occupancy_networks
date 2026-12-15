"""F2-2l report (``h5/scripts/p2l_thin.py report``): the rule on synthetic sums, the paired bootstrap on a toy case with a
known sign, the in-cell / across split of thin GT features on synthetic rays, and the script on 2 shapes with
``--limit`` (writes nothing to ``h5/results/p2l``). CPU.

    cd ~/PhD/convonet && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest h5/tests/test_p2l_report.py -q
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

H5_DIR = Path(__file__).resolve().parents[1]
SCRIPT = H5_DIR / "scripts" / "p2l_thin.py"
REPORT = H5_DIR / "results" / "p2l"
if str(H5_DIR) not in sys.path:
    sys.path.insert(0, str(H5_DIR))

import thin_prf as tp  # noqa: E402  (adds csgbox and dexio to sys.path before any csgbox import)
from csgbox.ceilings import _csr  # noqa: E402
from csgbox.constants import BOX_LO  # noqa: E402
from csgbox.grid import cell_size  # noqa: E402


def _load_script():
    """The script module, loaded once per process: the one in sys.modules if there is one (see test_p2l_thin_script)."""
    if "p2l_thin" in sys.modules:
        return sys.modules["p2l_thin"]
    spec = importlib.util.spec_from_file_location("p2l_thin", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["p2l_thin"] = mod
    spec.loader.exec_module(mod)
    return mod


p2l = _load_script()
H = cell_size(128)


def _counts(n_gt, n_rec, n_dec, n_cor, n_ign=0) -> np.ndarray:
    """A count vector in COUNT_KEYS order."""
    return np.array([n_gt, n_rec, n_dec, n_cor, n_ign], dtype=np.float64)


def _scene(rays, with_normal: bool):
    """RayHits of rays given as lists of (t, enter) sorted by t. Normals along axis 2 (cos 1) for the GT."""
    ray, t, ent = [], [], []
    for r, hits in enumerate(rays):
        for tt, e in hits:
            ray.append(r)
            t.append(tt)
            ent.append(e)
    ray, t, ent = np.array(ray, dtype=np.int64), np.array(t, dtype=np.float64), np.array(ent, dtype=bool)
    normal = None
    if with_normal:
        normal = np.zeros((t.size, 3))
        normal[:, 2] = 1.0
    return _csr(ray, t, ent, len(rays), normal)


# ---------------------------------------------------------------------------------------------------------------------
# 1. the rule on synthetic sums
# ---------------------------------------------------------------------------------------------------------------------


def test_f_from_summed_counts():
    # 100 GT features, 20 recalled; 100 decoded, 20 correct: R = P = 0.2, F = 0.2
    assert p2l._f_of(_counts(100, 20, 100, 20))["f_score"] == pytest.approx(0.2)
    # no decoded features: precision 0, F 0 without a warning
    assert p2l._f_of(_counts(100, 20, 0, 0))["f_score"] == 0.0


def test_rule_passes_both_seeds():
    per_seed = {s: {"f_cur": 0.2, "f_sel": 0.4, "ord_sel": 0.50, "ord_occ": 0.51, "ratio_sel": 1.0, "f_occ": 0.1}
                for s in (0, 1)}
    out = p2l.evaluate_rule(per_seed)
    assert out["D1"] is True and out["T3"] is True
    assert all(v["T3_decoding"] == "selected" for v in out["seeds"].values())
    assert out["seeds"]["0"]["T3_ratio_selected"] == pytest.approx(4.0)
    assert out["seeds"]["0"]["T3_ratio_current"] == pytest.approx(2.0)


def test_D1_fails_in_one_seed_and_T3_uses_current():
    # seed 1: the selected F is below 1.3 x current, so D1 fails; T3 then uses the current decoding
    per_seed = {0: {"f_cur": 0.2, "f_sel": 0.4, "ord_sel": 0.5, "ord_occ": 0.5, "ratio_sel": 1.0, "f_occ": 0.1},
                1: {"f_cur": 0.35, "f_sel": 0.40, "ord_sel": 0.5, "ord_occ": 0.5, "ratio_sel": 1.0, "f_occ": 0.2}}
    out = p2l.evaluate_rule(per_seed)
    assert out["D1"] is False
    assert out["seeds"]["1"]["D1_F_ok"] is False and out["seeds"]["0"]["D1_F_ok"] is True
    assert all(v["T3_decoding"] == "current" for v in out["seeds"].values())
    # the selected decoding would pass T3 in seed 1 (0.40 >= 0.40) and the current one does not (0.35 < 0.40)
    assert out["seeds"]["1"]["T3_f_head"] == pytest.approx(0.35)
    assert out["seeds"]["1"]["T3_ok"] is False and out["T3"] is False


def test_D1_order_and_band_conditions():
    base = {"f_cur": 0.2, "f_sel": 0.4, "ord_sel": 0.5, "ord_occ": 0.5, "ratio_sel": 1.0, "f_occ": 0.1}
    # ordinary recall 0.021 below occfrac: fails the -0.02 slack
    assert p2l.evaluate_rule({0: dict(base, ord_sel=0.479), 1: base})["D1"] is False
    # 0.019 below occfrac passes (away from the boundary, to avoid float rounding at exactly 0.02)
    assert p2l.evaluate_rule({0: dict(base, ord_sel=0.481), 1: base})["D1"] is True
    # decoded/GT outside [0.8, 1.25]
    assert p2l.evaluate_rule({0: dict(base, ratio_sel=1.26), 1: base})["D1"] is False
    assert p2l.evaluate_rule({0: dict(base, ratio_sel=0.79), 1: base})["D1"] is False


# ---------------------------------------------------------------------------------------------------------------------
# 2. the paired bootstrap on a toy case with a known sign
# ---------------------------------------------------------------------------------------------------------------------


def test_paired_bootstrap_known_sign():
    n = 200
    Xa = np.tile(_counts(10, 8, 10, 8), (n, 1))  # F = 0.8 in every shape
    Xb = np.tile(_counts(10, 4, 10, 4), (n, 1))  # F = 0.4 in every shape
    W = p2l.boot_weights(n, 500, seed=3)
    assert W.shape == (500, n) and np.all(W.sum(axis=1) == n)
    d = p2l.paired_boot(W, Xa, Xb, "diff")
    assert d["point"] == pytest.approx(0.4)
    assert d["ci95"][0] == pytest.approx(0.4) and d["ci95"][1] == pytest.approx(0.4)  # identical shapes: no spread
    rng_X = np.stack([_counts(10, k, 10, k) for k in (6, 7, 8, 9)] * 50)  # shapes differ
    Xc = rng_X
    Xd = np.tile(_counts(10, 5, 10, 5), (rng_X.shape[0], 1))
    W2 = p2l.boot_weights(rng_X.shape[0], 2000, seed=0)
    diff = p2l.paired_boot(W2, Xc, Xd, "diff")
    assert diff["ci95"][0] > 0.0  # the known sign: the first row is always better
    ratio = p2l.paired_boot(W2, Xc, Xd, "ratio")
    assert ratio["ci95"][0] > 1.0 and ratio["n_nan"] == 0


def test_bootstrap_resamples_are_shared_and_seeded():
    a = p2l.boot_weights(50, 100, seed=7)
    b = p2l.boot_weights(50, 100, seed=7)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, p2l.boot_weights(50, 100, seed=8))


# ---------------------------------------------------------------------------------------------------------------------
# 3. the in-cell / across split of thin GT features on synthetic rays
# ---------------------------------------------------------------------------------------------------------------------


def test_in_cell_and_across_split():
    # cell k is [BOX_LO + k h, BOX_LO + (k + 1) h). Ray 0 lies in one cell (10.2 h to 10.6 h). Ray 1 crosses the
    # boundary 11 (10.7 h to 11.1 h). Ray 2 has L = 1.5 h, so it must cross a boundary (30.1 h to 31.6 h).
    t = lambda x: BOX_LO + x * H  # noqa: E731
    gt = _scene([[(t(10.2), True), (t(10.6), False)],
                 [(t(10.7), True), (t(11.1), False)],
                 [(t(30.1), True), (t(31.6), False)]], with_normal=True)
    # decoded: the same hits for rays 0 and 2, nothing for ray 1
    dec = _scene([[(t(10.2), True), (t(10.6), False)], [], [(t(30.1), True), (t(31.6), False)]], with_normal=False)
    k, length, rec = tp.gt_thin_recall(gt, dec, 2, H / 2.0)
    assert np.allclose(length / H, [0.4, 0.4, 1.5])
    assert rec.tolist() == [True, False, True]
    from csgbox.ceilings import cell_index
    same = cell_index(gt.t[k], 128) == cell_index(gt.t[k + 1], 128)
    assert same.tolist() == [True, False, False]
    # the recall counts agree with thin_prf_counts on the bins [0, 2)
    c = tp.thin_prf_counts(gt, dec, 2, H / 2.0)
    assert int(c["n_gt"].sum()) == 3 and int(c["n_gt_recalled"].sum()) == int(rec.sum()) == 2


def test_in_cell_split_marks_the_boundary_crossing():
    t = lambda x: BOX_LO + x * H  # noqa: E731
    # a thin wall of 0.4 h from 10.7 h to 11.1 h: its two hits are in cells 10 and 11
    gt = _scene([[(t(10.7), True), (t(11.1), False)]], with_normal=True)
    dec = _scene([[(t(10.7), True), (t(11.1), False)]], with_normal=False)
    k, _length, rec = tp.gt_thin_recall(gt, dec, 2, H / 2.0)
    from csgbox.ceilings import cell_index
    assert (cell_index(gt.t[k], 128) != cell_index(gt.t[k + 1], 128)).tolist() == [True]
    assert rec.tolist() == [True]


# ---------------------------------------------------------------------------------------------------------------------
# 4. the script on 2 shapes with --limit: writes nothing to h5/results/p2l
# ---------------------------------------------------------------------------------------------------------------------


def test_report_script_limit_writes_nothing(capsys):
    before = sorted(p.name for p in REPORT.iterdir()) if REPORT.exists() else []
    rc = p2l.main(["report", "--limit", "2", "--device", "cpu"])
    after = sorted(p.name for p in REPORT.iterdir()) if REPORT.exists() else []
    assert rc == 0
    assert before == after
    out = capsys.readouterr().out
    assert "# F2-2l report" in out and "| row | decoded/GT" in out
    assert "C0 not compared (--limit)" in out
