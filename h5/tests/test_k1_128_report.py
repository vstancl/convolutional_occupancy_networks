"""H5-K1-128: the verdict rule of h5/scripts/k1_128_report.py on synthetic rows (no evaluation files needed).

    .venv/bin/python -m pytest h5/tests/test_k1_128_report.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

H5_DIR = Path(__file__).resolve().parents[1]
if str(H5_DIR) not in sys.path:
    sys.path.insert(0, str(H5_DIR))  # h5/eval_rays.py must win over scripts/eval_rays.py
if str(H5_DIR / "scripts") not in sys.path:
    sys.path.append(str(H5_DIR / "scripts"))

import k1_1_report as K1  # noqa: E402
import k1_128_report as R  # noqa: E402

FINAL = 120000


def _row(M: float, ratio: float = 1.0) -> dict:
    return {"M": M, "in_band": K1.in_band(ratio), "hit_ratio": ratio, "ord_recall": 0.2, "ord_median": 0.005,
            "weighted_thin": 0.05, "precision": 0.2, "F1": 0.2, "setting": "x"}


def _data(h64: float, o64: float, h128: float, o128: float, ratio_h128: float = 1.0, ratio_o128: float = 1.0,
          final: int = FINAL) -> dict:
    rows = {("hits_8", 64): _row(h64), ("occfrac_128", 64): _row(o64),
            ("hits_8", 128): _row(h128, ratio_h128), ("occfrac_128", 128): _row(o128, ratio_o128)}
    return {k: {"rows": {final: v}} for k, v in rows.items()}


def test_holds():
    # R64 = 10, R128 = 10 >= 5, and M(hits_8) rises from 0.03 to 0.04
    v = R.verdict(_data(0.03, 0.003, 0.04, 0.004), FINAL)
    assert v["status"] == "HOLDS"
    assert abs(v["R64"] - 10.0) < 1e-9 and abs(v["R128"] - 10.0) < 1e-9


def test_vanishes():
    # R128 = 1.67 < 2; M(hits_8) falls, so HOLDS is false as well
    v = R.verdict(_data(0.03, 0.003, 0.005, 0.003), FINAL)
    assert v["status"] == "VANISHES"


def test_undecided_when_neither_holds():
    # R128 = 10, but M(hits_8) falls (0.02 < 0.03), so HOLDS is false; R128 >= 2 so VANISHES is false
    v = R.verdict(_data(0.03, 0.003, 0.02, 0.002), FINAL)
    assert v["status"] == "UNDECIDED"


def test_conflict_is_undecided():
    # R64 = 1.5 (R64/2 = 0.75); R128 = 1.8: HOLDS (>= 0.75 and M up) and VANISHES (< 2) both hold
    v = R.verdict(_data(0.03, 0.02, 0.04, 0.0222222), FINAL)
    assert v["conditions"]["R128_ge_R64_over_2"]["holds"] and v["conditions"]["M_hits_128_gt_M_hits_64"]["holds"]
    assert v["status"] == "UNDECIDED" and "conflict" in v["reason"]


def test_invalid_when_a_128_run_is_out_of_band():
    # the numbers say HOLDS, but occfrac_128 at 128^2 has a decoded/GT ratio of 1.5 (out of [0.8, 1.25])
    v = R.verdict(_data(0.03, 0.003, 0.04, 0.004, ratio_o128=1.5), FINAL)
    assert v["status"] == "INVALID" and "occfrac_128" in v["reason"]


def test_not_evaluable_when_a_row_is_missing():
    data = _data(0.03, 0.003, 0.04, 0.004)
    data[("hits_8", 128)]["rows"][FINAL] = None
    v = R.verdict(data, FINAL)
    assert v["status"] == "NOT EVALUABLE" and "hits_8 128^2" in v["reason"]


def test_descriptive_ratios_per_checkpoint():
    data = _data(0.03, 0.003, 0.04, 0.004)
    for k in data:  # add 40000 with the same rows
        data[k]["rows"][40000] = data[k]["rows"][FINAL]
    v = R.verdict(data, FINAL)
    assert set(v["R_by_checkpoint"]) == {40000, FINAL}
