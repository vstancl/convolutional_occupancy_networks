"""F2-2l tuning script (``h5/scripts/p2l_thin.py``): the selection rule and the one-time extension on synthetic records,
and the script on 2 shapes with ``--limit`` (writes nothing to ``h5/results``). CPU; the script test takes a minute.

    cd ~/PhD/convonet && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest h5/tests/test_p2l_thin_script.py -q

Checks:

1. selection: the ratio band, the ordinary limit (current - 0.02, inclusive), ties to the first in order, nothing
   qualifies (the current setting is kept, no extension);
2. extension: an edge selection extends the grid once (kappa up to 1.5, thr_pair down to 0.07 and up to 0.4, the corner
   crosses them), the selection is repeated on the union, and a selection on the extended edge does not extend again;
   kappa = 0 and interior values do not extend;
3. the script on the first 2 tuning shapes with ``--limit 2 --device cpu``: the built-in checks pass, the summary is
   printed, and nothing is written to ``h5/results/p2l``.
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


def _load_script():
    """The script module, loaded once per process: the one in sys.modules if there is one (other test files load it
    too; pickling needs the functions to be those of sys.modules["p2l_thin"])."""
    if "p2l_thin" in sys.modules:
        return sys.modules["p2l_thin"]
    if str(H5_DIR) not in sys.path:
        sys.path.insert(0, str(H5_DIR))
    spec = importlib.util.spec_from_file_location("p2l_thin", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["p2l_thin"] = mod  # registered before execution, as the import system does
    spec.loader.exec_module(mod)
    return mod


p2l = _load_script()


def _rec(name, f, in_band=True, ord_recall=0.5, params=None, is_current=False):
    """A synthetic record in the form ``select_setting`` and ``tune_network`` read."""
    return {"name": name, "params": params or {}, "setting": {"name": name}, "is_current": is_current,
            "in_band": in_band, "ord_recall": ord_recall, "f_h2_0": f}


def test_selection_band_excludes_out_of_band_best():
    recs = [_rec("cur", 0.1, is_current=True), _rec("out", 0.9, in_band=False), _rec("in", 0.2)]
    assert p2l.select_setting(recs, "cur")["name"] == "in"


def test_selection_ordinary_limit_is_inclusive_at_minus_slack():
    cur = _rec("cur", 0.1, ord_recall=0.50, is_current=True)
    just_below = _rec("below", 0.9, ord_recall=0.50 - 0.02 - 1e-6)
    at_limit = _rec("at", 0.3, ord_recall=0.50 - 0.02)
    assert p2l.select_setting([cur, just_below, at_limit], "cur")["name"] == "at"
    assert p2l.select_setting([cur, just_below], "cur")["name"] == "cur"


def test_selection_tie_goes_to_first_in_order():
    recs = [_rec("cur", 0.1, is_current=True), _rec("first", 0.4), _rec("second", 0.4)]
    assert p2l.select_setting(recs, "cur")["name"] == "first"


def test_selection_nothing_qualifies_is_none():
    recs = [_rec("cur", 0.1, in_band=False, is_current=True), _rec("other", 0.9, in_band=False)]
    assert p2l.select_setting(recs, "cur") is None


def _head_net():
    return next(n for n in p2l.networks() if n.name == "head_a")


def _runner(net, score, ord_of=None, in_band_of=None):
    """A ``run_fn`` with a score per candidate (F at h/2, bin [0,1)); counts the calls."""
    calls = []

    def run(cands):
        calls.append([c["name"] for c in cands])
        recs = []
        for c in cands:
            p = c["params"]
            ordr = 0.5 if ord_of is None else ord_of(p)
            band = True if in_band_of is None else in_band_of(p)
            recs.append(_rec(c["name"], score(p), in_band=band, ord_recall=ordr, params=p, is_current=c["is_current"]))
        return recs

    return run, calls


def test_candidates_put_current_first_and_grid_order():
    net = _head_net()
    cands = p2l.candidates(net)
    assert cands[0]["is_current"] and cands[0]["name"] == "sign=0.5, pair=0.3"
    assert len(cands) == 1 + 5 * 5
    assert cands[1]["name"] == "kappa=0, pair=0.1"  # kappa is the outer axis
    hits = next(n for n in p2l.networks() if n.name == "hits_8")
    cands = p2l.candidates(hits)
    assert [c["name"] for c in cands] == [f"thr={t:g}" for t in p2l.HITS_THRS]  # the current thr = 0.5 is in the grid
    assert sum(c["is_current"] for c in cands) == 1


def test_edge_extension_once_with_corner_and_union():
    net = _head_net()
    # F peaks at the corner kappa = 1, thr_pair = 0.3 (both edges); the extension peaks at kappa 1.5, thr_pair 0.4
    def score(p):
        if np.isclose(p["kappa"], 1.5) and np.isclose(p["thr_pair"], 0.4):
            return 0.9
        if np.isclose(p["kappa"], 1.0) and np.isclose(p["thr_pair"], 0.3):
            return 0.5
        return 0.1
    run, calls = _runner(net, score)
    out = p2l.tune_network(net, run)
    assert len(calls) == 2  # one extension round, no further one
    assert out["extended"] and not out["kept_current"]
    assert out["selected"] == "kappa=1.5, pair=0.4"
    added = set(out["extension_settings"])
    assert "kappa=1.5, pair=0.1" in added and "kappa=1, pair=0.4" in added and "kappa=1.5, pair=0.4" in added
    assert "kappa=0, pair=0.4" in added  # the thr_pair up-edge crossed with all kappa values
    assert not any("pair=0.07" in n for n in added)  # thr_pair 0.3 is the top of its axis, not the bottom
    assert "kappa=0, pair=0.3" not in added  # original points are not added again


def test_extension_down_only_for_lower_thr_pair_edge():
    net = _head_net()
    def score(p):
        return 0.8 if np.isclose(p["kappa"], 0.5) and np.isclose(p["thr_pair"], 0.1) else 0.1
    run, calls = _runner(net, score)
    out = p2l.tune_network(net, run)
    assert len(calls) == 2
    assert out["selected"] == "kappa=0.5, pair=0.1"
    # only thr_pair = 0.1 is an edge here: the new value 0.07 crossed with all five kappa values
    assert sorted(out["extension_settings"]) == sorted(f"kappa={k:g}, pair=0.07" for k in p2l.KAPPAS)


def test_no_extension_for_kappa_zero_or_interior():
    net = _head_net()
    def score(p):
        return 0.8 if np.isclose(p["kappa"], 0.0) and np.isclose(p["thr_pair"], 0.2) else 0.1
    run, calls = _runner(net, score)
    out = p2l.tune_network(net, run)
    assert len(calls) == 1
    assert out["extended"] is False and out["extension_settings"] == []
    assert out["selected"] == "kappa=0, pair=0.2"


def test_hits8_edge_extends_once_and_keeps_current_when_nothing_qualifies():
    hits = next(n for n in p2l.networks() if n.name == "hits_8")
    run, calls = _runner(hits, lambda p: 0.9 if np.isclose(p["thr"], 0.1) else 0.1)
    out = p2l.tune_network(hits, run)
    assert len(calls) == 2
    assert out["selected"] == "thr=0.1"  # the extension (down to 0.05) does not beat it
    assert out["extension_settings"] == ["thr=0.05"]
    # nothing in band: the current setting is kept, the grid is not extended
    run, calls = _runner(hits, lambda p: 0.9, in_band_of=lambda p: False)
    out = p2l.tune_network(hits, run)
    assert len(calls) == 1 and out["kept_current"] and out["selected"] == "thr=0.5" and not out["extended"]


def test_script_limit2_passes_checks_and_writes_nothing(capsys):
    if not (p2l.HEAD_PATH.exists() and p2l.OCC_PATH.exists() and p2l.HITS8_PATH.exists()):
        pytest.skip("checkpoints not available on this machine")
    before = sorted(REPORT.iterdir()) if REPORT.exists() else []
    assert p2l.main(["tune", "--device", "cpu", "--limit", "2"]) == 0
    out = capsys.readouterr().out
    assert "head_a: kappa=0, pair=0.3 vs current sign=0.5, pair=0.3: equal" in out
    assert "occfrac_128: binarize, kappa=0 vs current binarize: equal" in out
    assert "## Selection" in out
    after = sorted(REPORT.iterdir()) if REPORT.exists() else []
    assert before == after  # nothing written under h5/results/p2l
