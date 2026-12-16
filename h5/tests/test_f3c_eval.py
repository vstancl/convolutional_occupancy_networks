"""F3c-3 evaluation (``h5/scripts/f3c_eval.py``): the rule on synthetic sums (each condition failing alone), the checkpoint
choice from a synthetic tune.jsonl, the selection with the base limit and one extension, and both subcommands on the
first 2 shapes with ``--limit`` and the smoke checkpoint (``h5_runs/f3c_smoke``, read only), which write nothing.
CPU only; the subcommand tests take about a minute.

    cd ~/PhD/convonet && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest h5/tests/test_f3c_eval.py -q
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

H5_DIR = Path(__file__).resolve().parents[1]
SCRIPT = H5_DIR / "scripts" / "f3c_eval.py"
REPORT = H5_DIR / "results" / "f3c"
SMOKE = Path("~/PhD/data/csgbox/h5_runs/f3c_smoke").expanduser()


def _load_script():
    """The script module, loaded once per process and registered in sys.modules (dataclasses need that)."""
    if "f3c_eval" in sys.modules:
        return sys.modules["f3c_eval"]
    if str(H5_DIR) not in sys.path:
        sys.path.insert(0, str(H5_DIR))
    spec = importlib.util.spec_from_file_location("f3c_eval", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["f3c_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


f3c = _load_script()
p2l = f3c.p2l


def _f_of_sums(n_gt: int, recalled: int, n_dec: int, correct: int) -> float:
    """F-score from summed counts (the metric of p2l_thin): the count vector in COUNT_KEYS order."""
    return p2l._f_of([n_gt, recalled, n_dec, correct, 0])["f_score"]


# ---------------------------------------------------------------------------------------------------------------------
# 1. The rule on synthetic sums
# ---------------------------------------------------------------------------------------------------------------------


def _rule_inputs(**changes) -> dict:
    """A context head that passes every condition. F values come from synthetic summed counts (100 GT features,
    precision = recall, so F = the recall); the other numbers are direct."""
    f_ctx02 = _f_of_sums(100, 30, 100, 30)  # 0.30
    f_base02 = _f_of_sums(100, 20, 100, 20)  # 0.20: gain 0.10
    f_ctx01 = _f_of_sums(100, 25, 100, 25)  # 0.25
    f_base01 = _f_of_sums(100, 24, 100, 24)  # 0.24
    f_ctx12 = _f_of_sums(100, 20, 100, 20)  # 0.20
    v = {"F02_ctx": f_ctx02, "F02_base": f_base02, "ci_lo": 0.01, "F01_ctx": f_ctx01, "F01_base": f_base01,
         "F12_ctx": f_ctx12, "ord_ctx": 0.36, "ord_occ": 0.37, "ratio_ctx": 1.0}
    v.update(changes)
    return v


def _failing(verdict: dict) -> list[str]:
    return [c["name"] for c in verdict["conditions"] if not c["ok"]]


def test_rule_all_conditions_hold():
    r = f3c.evaluate_f3c_rule(_rule_inputs())
    assert r["E1"] is True and r["E2"]["ok"] is True
    assert _failing(r) == []


@pytest.mark.parametrize("changes, failing", [
    ({"F02_ctx": _f_of_sums(100, 21, 100, 21)}, "F[0,2) context - base >= 0.02"),  # gain 0.01
    ({"ci_lo": -0.001}, "95 % paired bootstrap interval of F[0,2) context - base entirely above 0"),
    ({"ci_lo": 0.0}, "95 % paired bootstrap interval of F[0,2) context - base entirely above 0"),  # not strictly above
    ({"F01_ctx": _f_of_sums(100, 22, 100, 22)}, "F[0,1) context - base >= -0.01"),  # -0.02
    ({"ord_ctx": 0.34}, "ordinary recall context - occfrac s0 >= -0.02"),  # -0.03
    ({"ratio_ctx": 1.30}, "decoded/GT context in [0.8, 1.25]"),
    ({"ratio_ctx": 0.75}, "decoded/GT context in [0.8, 1.25]"),
])
def test_rule_each_e1_condition_failing_alone(changes, failing):
    r = f3c.evaluate_f3c_rule(_rule_inputs(**changes))
    assert r["E1"] is False
    assert _failing(r) == [failing]
    assert r["E2"]["ok"] is True  # E2 is not touched by the E1 conditions


def test_rule_e2_failing_alone():
    r = f3c.evaluate_f3c_rule(_rule_inputs(F12_ctx=_f_of_sums(100, 9, 100, 9)))
    assert r["E2"]["ok"] is False and r["E2"]["threshold"] == 0.10
    assert r["E1"] is True
    assert _failing(r) == []


def test_rule_boundaries_are_inclusive_where_the_text_says_so():
    # F[0,2) gain exactly 0.02 and F[0,1) drop exactly 0.01 are inside the rule; the ratio band is inclusive
    r = f3c.evaluate_f3c_rule(_rule_inputs(F02_ctx=0.22, F02_base=0.20, F01_ctx=0.25, F01_base=0.26,
                                           ord_ctx=0.35, ord_occ=0.37, ratio_ctx=0.8))
    ok = {c["name"]: c["ok"] for c in r["conditions"]}
    assert ok["F[0,2) context - base >= 0.02"] is True
    assert ok["F[0,1) context - base >= -0.01"] is True
    assert ok["ordinary recall context - occfrac s0 >= -0.02"] is True
    assert ok["decoded/GT context in [0.8, 1.25]"] is True


# ---------------------------------------------------------------------------------------------------------------------
# 2. The checkpoint choice
# ---------------------------------------------------------------------------------------------------------------------


def _tune_log():
    return [
        {"iteration": 2000, "tune_nll_grammar": 3.0, "tune_nll_context": 2.0},
        {"iteration": 4000, "tune_nll_grammar": 1.0, "tune_nll_context": 2.5},  # grammar minimum, file missing
        {"iteration": 6000, "tune_nll_grammar": 2.0, "tune_nll_context": 1.5},
        {"iteration": 8000, "tune_nll_grammar": 2.0, "tune_nll_context": 1.5},  # ties with 6000
    ]


def test_checkpoint_is_lowest_nll_of_the_head():
    assert f3c.choose_checkpoint(_tune_log(), "context") == (6000, 1.5)  # first of the tie
    assert f3c.choose_checkpoint(_tune_log(), "grammar") == (4000, 1.0)


def test_checkpoint_skips_iterations_without_a_file():
    existing = {2000, 6000, 8000}
    assert f3c.choose_checkpoint(_tune_log(), "grammar", exists=lambda i: i in existing) == (6000, 2.0)
    with pytest.raises(ValueError):
        f3c.choose_checkpoint(_tune_log(), "grammar", exists=lambda i: False)


# ---------------------------------------------------------------------------------------------------------------------
# 3. The selection: base limit, ratio band, ties, one extension
# ---------------------------------------------------------------------------------------------------------------------


def _rec(name, f, ord_recall=0.5, in_band=True, params=None):
    return {"name": name, "head": "h", "params": params or {}, "in_band": in_band, "ord_recall": ord_recall,
            "f_pool_h2": f, "setting": {}}


def test_selection_base_limit_is_inclusive_at_minus_001():
    base = 0.50
    recs = [_rec("low", 0.9, ord_recall=0.489), _rec("edge", 0.5, ord_recall=0.49)]
    assert f3c.select_f3c(recs, base)["name"] == "edge"  # 0.49 >= 0.50 - 0.01; 0.489 is below


def test_selection_ratio_band_and_ties():
    recs = [_rec("out", 0.9, in_band=False), _rec("a", 0.4), _rec("b", 0.4), _rec("c", 0.3)]
    assert f3c.select_f3c(recs, 0.5)["name"] == "a"  # the ties keep the first in order
    assert f3c.select_f3c([_rec("out", 0.9, in_band=False)], 0.5) is None


def test_selection_takes_the_highest_pooled_f():
    # select_f3c reads f_pool_h2 (the pooled F of record_of); here the records carry it directly
    recs = [_rec("x", 0.2), _rec("y", 0.25)]
    assert f3c.select_f3c(recs, 0.5)["name"] == "y"


def _fake_run(calls):
    """A scorer that returns records from parameters: the context head peaks on the lower edge of beta_pair (-1, 0 in
    beta_switch) so that the extension (beta_pair -2) is better; the grammar head peaks in the interior."""

    def run(cands):
        calls.append([c["name"] for c in cands])
        out = []
        for c in cands:
            if c["head"] == "base":
                out.append(_rec("base", 0.0, ord_recall=0.5, params={}))
                out[-1]["head"] = "base"
                continue
            bp, bs = c["params"]["beta_pair"], c["params"]["beta_switch"]
            if c["head"] == "context":
                f = -(bp + 2.0) ** 2 - bs ** 2
            else:
                f = -(bp - 0.5) ** 2 - (bs - 0.25) ** 2
            out.append({"name": c["name"], "head": c["head"], "params": c["params"], "setting": c["setting"],
                        "in_band": True, "ord_recall": 0.5, "f_pool_h2": f})
        return out

    return run


def test_select_all_extends_once_on_an_edge_and_not_in_the_interior():
    calls = []
    res = f3c.select_all({"kappa": 0.25, "thr_pair": 0.25}, _fake_run(calls))
    # the grid pass (base + 84 candidates), then one extension pass for the context head only
    assert len(calls) == 2 and len(calls[0]) == 1 + 2 * 42
    ctx = res["heads"]["context"]
    assert ctx["extended"] is True
    assert ctx["selected"]["params"] == {"beta_pair": -2.0, "beta_switch": 0.0}  # the extension is better
    assert all(n.startswith("context beta_pair=-2") or "beta_switch=1.5" in n for n in ctx["extension"])
    gr = res["heads"]["grammar"]
    assert gr["extended"] is False and gr["selected"]["params"] == {"beta_pair": 0.5, "beta_switch": 0.25}
    assert len(calls[1]) == len(ctx["extension"])  # no grammar candidates in the second pass


def test_selection_nothing_qualifies_gives_default_betas_without_extension():
    def run(cands):
        out = []
        for c in cands:
            if c["head"] == "base":
                out.append({"name": "base", "head": "base", "params": {}, "setting": {}, "in_band": True,
                            "ord_recall": 0.5, "f_pool_h2": 0.0})
            else:
                out.append({"name": c["name"], "head": c["head"], "params": c["params"], "setting": c["setting"],
                            "in_band": False, "ord_recall": 0.5, "f_pool_h2": 0.9})
        return out

    res = f3c.select_all({"kappa": 0.25, "thr_pair": 0.25}, run)
    for h in f3c.HEADS:
        assert res["heads"][h]["selected"] is None and res["heads"][h]["extended"] is False


def test_crf_extension_only_for_edges():
    assert f3c.crf_extension("context", {"beta_pair": 0.0, "beta_switch": 0.0}) == []
    assert f3c.crf_extension("context", {"beta_pair": 2.0, "beta_switch": -0.25}) != []  # beta_pair up to 3
    ext = f3c.crf_extension("context", {"beta_pair": 2.0, "beta_switch": -0.25})
    assert all(c["params"]["beta_pair"] == 3.0 for c in ext)
    corner = f3c.crf_extension("context", {"beta_pair": -1.0, "beta_switch": 1.0})
    names = {c["name"] for c in corner}
    assert "context beta_pair=-2, beta_switch=1.5" in names  # the corner crosses both extensions
    assert len(names) == len(corner) == 14


# ---------------------------------------------------------------------------------------------------------------------
# 3b. F3c-5b: the fallback of the occfrac selection (only for --frozen occfrac_128): the criterion, then the band only,
#     then (0, 0) with the learned offsets; one extension for a selection on an edge, the full criterion first.
# ---------------------------------------------------------------------------------------------------------------------

OCC = f3c.OCC_CRF


def _occ_run(score, calls=None):
    """A scorer of the occfrac head: ``score(beta_pair, beta_switch, source)`` gives (F at h/2, ordinary recall, in band)
    for each candidate; the base row has ordinary recall 0.5 (the limit is 0.49)."""

    def run(cands):
        if calls is not None:
            calls.append([c["name"] for c in cands])
        out = []
        for c in cands:
            if c["head"] == "base":
                out.append({"name": "base", "head": "base", "params": {}, "setting": {}, "in_band": True,
                            "ord_recall": 0.5, "f_pool_h2": 0.0})
                continue
            p = c["params"]
            f, ordr, band = score(p["beta_pair"], p["beta_switch"], p["source"])
            out.append({"name": c["name"], "head": c["head"], "params": p, "setting": c["setting"],
                        "in_band": band, "ord_recall": ordr, "f_pool_h2": f})
        return out

    return run


BASE_CAND = {"name": "base", "head": "base", "net": "occ", "role": "base", "params": {}, "setting": {}, "is_current": True}


def test_fallback_criterion_wins_when_it_finds_something():
    # one setting meets the criterion with a low F; the band-only fallback would take the F 0.9 setting instead
    def score(bp, bs, src):
        if (bp, bs, src) == (0.5, 0.25, "fraction"):
            return 0.3, 0.5, True
        return 0.9, 0.3, True

    res = f3c.select_groups(BASE_CAND, {OCC: f3c.OFFSET_SOURCES}, _occ_run(score), fallback=True)
    hd = res["heads"][OCC]
    assert hd["case"] == f3c.CASE_CRITERION and hd["extended"] is False
    assert hd["selected"]["params"] == {"beta_pair": 0.5, "beta_switch": 0.25, "source": "fraction"}


def test_fallback_band_only_takes_the_highest_f_in_band_and_ties_to_first():
    calls = []

    def score(bp, bs, src):  # nothing meets the ordinary-recall limit; beta_pair 2 is out of the band
        return -(bp - 0.5) ** 2 - (bs - 0.25) ** 2, 0.4, bp != 2.0

    res = f3c.select_groups(BASE_CAND, {OCC: f3c.OFFSET_SOURCES}, _occ_run(score, calls), fallback=True)
    hd = res["heads"][OCC]
    assert hd["case"] == f3c.CASE_BAND and hd["extended"] is False
    # interior optimum, in both sources: the tie goes to the first in order (learned)
    assert hd["selected"]["params"] == {"beta_pair": 0.5, "beta_switch": 0.25, "source": "learned"}
    assert len(calls) == 1  # interior: no extension pass


def test_fallback_disabled_gives_the_default_as_for_head_a():
    def score(bp, bs, src):
        return -(bp - 0.5) ** 2, 0.4, True

    res = f3c.select_groups(BASE_CAND, {OCC: f3c.OFFSET_SOURCES}, _occ_run(score), fallback=False)
    assert res["heads"][OCC]["selected"] is None and res["heads"][OCC]["case"] == f3c.CASE_DEFAULT
    res_all = f3c.select_all({"kappa": 0.25, "thr_pair": 0.25}, _fake_run([]))  # head-A path: no fallback argument
    assert res_all["heads"]["context"]["case"] == f3c.CASE_CRITERION


def test_fallback_nothing_in_band_is_the_default_with_learned_offsets_and_no_extension():
    calls = []

    def score(bp, bs, src):  # the best F is out of the band everywhere
        return 0.9, 0.9, False

    res = f3c.select_groups(BASE_CAND, {OCC: f3c.OFFSET_SOURCES}, _occ_run(score, calls), fallback=True)
    hd = res["heads"][OCC]
    assert hd["selected"] is None and hd["case"] == f3c.CASE_DEFAULT and hd["extended"] is False
    assert len(calls) == 1


def test_fallback_on_an_edge_extends_once_then_the_fallback_on_the_union():
    calls = []

    def score(bp, bs, src):  # no setting meets the limit; the best band F is at beta_pair -1 (edge) with beta_switch 0
        return -(bp + 2.0) ** 2 - bs ** 2, 0.4, True

    res = f3c.select_groups(BASE_CAND, {OCC: f3c.OFFSET_SOURCES}, _occ_run(score, calls), fallback=True)
    hd = res["heads"][OCC]
    assert len(calls) == 2 and len(calls[1]) == len(hd["extension"]) > 0  # one extension pass, extension only
    assert hd["extended"] is True and hd["case"] == f3c.CASE_BAND
    assert hd["selected"]["params"] == {"beta_pair": -2.0, "beta_switch": 0.0, "source": "learned"}
    # beta_switch is not on an edge (0), so the extension is beta_pair -2 only, for both sources
    assert len(hd["extension"]) == 2 * len(f3c.BETA_SWITCH_GRID)
    assert all(" beta_pair=-2, " in n for n in hd["extension"])


def test_fallback_on_an_edge_the_union_criterion_is_tried_first():
    def score(bp, bs, src):
        if bp == -2.0:  # the extension: meets the criterion with a lower F than the grid's best
            return -1.0, 0.5, True
        return -(bp + 1.0) ** 2 - bs ** 2, 0.4, True  # the grid: the best band F at the edge beta_pair -1

    res = f3c.select_groups(BASE_CAND, {OCC: f3c.OFFSET_SOURCES}, _occ_run(score), fallback=True)
    hd = res["heads"][OCC]
    assert hd["extended"] is True and hd["case"] == f3c.CASE_CRITERION  # the criterion on the union, not the fallback
    assert hd["selected"]["params"]["beta_pair"] == -2.0


def test_tune_markdown_says_which_case_applied_for_occfrac():
    rec = {"name": "ctx_occ learned beta_pair=0.5, beta_switch=0.25", "head": OCC, "params": {}, "setting": {},
           "in_band": True, "ord_recall": 0.4, "f_pool_h2": 0.7, "decoded_gt": 1.0,
           "thin_prf": {"h/2": {"f_score": (0.6, 0.7)}}}
    doc = {"groups": [OCC], "frozen": f3c.FROZEN_OCC, "n_shapes": 2, "device": "cpu", "code_head": "x",
           "run_seconds": 1.0, "run_dir": "r", "base": {"ord_recall": 0.5, "setting": {}}, "base_ord": 0.5,
           "base_label": "b", "checkpoints": {OCC: {"iteration": 2, "nll": 0.1, "path": "p"}},
           "nll_curve": [{"iteration": 2, "tune_nll_context": 0.1, "tune_offset_l1": 0.2}],
           "heads": {OCC: {"selected": rec, "case": f3c.CASE_BAND, "extended": False, "extension": [], "records": [rec]}}}
    md = f3c.to_markdown_tune(doc)
    assert "Case band_fallback" in md and "Case criterion" not in md
    doc["heads"][OCC]["case"] = f3c.CASE_DEFAULT
    doc["heads"][OCC]["selected"] = None
    md = f3c.to_markdown_tune(doc)
    assert "Case default" in md and "learned offsets" in md


# ---------------------------------------------------------------------------------------------------------------------
# 4. The subcommands on 2 shapes, with the smoke checkpoint, writing nothing
# ---------------------------------------------------------------------------------------------------------------------


def _smoke_ready() -> bool:
    return (SMOKE / "model_it300.pt").exists() and (SMOKE / "tune.jsonl").exists() and f3c.head_a_path().exists()


def _listing(path: Path) -> list:
    return sorted(p.name for p in path.iterdir()) if path.exists() else []


def test_tune_limit2_prints_and_writes_nothing(capsys):
    if not _smoke_ready():
        pytest.skip("smoke run or head-A checkpoint not available on this machine")
    before = _listing(REPORT)
    assert f3c.main(["tune", "--device", "cpu", "--limit", "2", "--run-dir", str(SMOKE)]) == 0
    out = capsys.readouterr().out
    assert "## Selection: grammar" in out and "## Selection: context" in out
    assert "## NLL curve" in out
    assert _listing(REPORT) == before


def test_report_limit2_runs_c0_and_writes_nothing(capsys, tmp_path):
    if not _smoke_ready():
        pytest.skip("smoke run or head-A checkpoint not available on this machine")
    ckpt = (SMOKE / "model_it300.pt").as_posix()
    selected = {"base": {"net": "head_a_s0", "setting": {"kappa": 0.25, "thr_pair": 0.25}}, "run_dir": SMOKE.as_posix()}
    for h in f3c.HEADS:
        selected[h] = {"checkpoint": ckpt, "iteration": 300, "tune_nll": 0.0, "beta_pair": 0.0, "beta_switch": 0.0,
                       "name": "default (0, 0)", "kept_default": True, "extended": False}
    path = tmp_path / "selected.json"
    path.write_text(json.dumps(selected), encoding="utf-8")
    before = _listing(REPORT)
    rc = f3c.main(["report", "--device", "cpu", "--limit", "2", "--selected", str(path)])
    out = capsys.readouterr()
    # C0 is exact only on the device of the reference (cuda): on cpu the float flips of the networks' outputs at the
    # thresholds change dec_hits (occfrac s0 on shape 10000: 93958 on cpu, 93944 in the reference). The run must then
    # stop at C0 (status 2) and write nothing; a pass is also accepted.
    assert rc in (0, 2), out.err
    if rc == 0:
        assert "C0 PASS" in out.out and "## Rule E1" in out.out and "## 5a." in out.out
    else:
        assert "C0 failed; nothing written" in out.err and "## Rule E1" not in out.out
    assert _listing(REPORT) == before
