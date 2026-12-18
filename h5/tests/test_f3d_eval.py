"""F3d-2 evaluation (h5/scripts/f3d_eval.py), CPU only, nothing written to h5/results.

The rule and its borders; the ordinary-recall limit shared by both networks; tune and report on 2 shapes with untrained
checkpoints written to tmp_path (``--limit`` prints and writes nothing).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

H5_DIR = Path(__file__).resolve().parents[1]
CONFIGS = H5_DIR / "configs"


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    if str(H5_DIR) not in sys.path:
        sys.path.insert(0, str(H5_DIR))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


f3c = _load("f3c_eval", H5_DIR / "scripts" / "f3c_eval.py")
f3d = _load("f3d_eval", H5_DIR / "scripts" / "f3d_eval.py")
import train  # noqa: E402  (h5/train.py: load_config)
from models import build_model  # noqa: E402
from ray_crf import ContextHead  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------
# The rule and its borders
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("T, B, verdict", [
    (0.0, 0.0, "one stage holds"),
    (-0.005, -0.009, "one stage holds"),
    (-0.01, -0.01, "one stage holds"),            # both on the border of "holds": holds
    (-0.0100001, 0.0, "between"),                  # just below the holds border, above the stays border
    (-0.0299, -0.0299, "between"),
    (-0.03, 0.0, "two stages stay"),               # on the stays border: stays
    (0.0, -0.03, "two stages stay"),
    (-0.04, 0.02, "two stages stay"),              # T alone decides
    (0.02, -0.0300001, "two stages stay"),         # B alone decides
    (-0.02, -0.02, "between"),
])
def test_rule_outcomes_and_borders(T, B, verdict):
    assert f3d.evaluate_f3d_rule(T, B) == verdict


def test_rule_has_no_gap_and_no_overlap_on_a_grid():
    vals = np.round(np.linspace(-0.05, 0.05, 101), 6)
    for T in vals:
        for B in vals:
            v = f3d.evaluate_f3d_rule(float(T), float(B))
            holds = T >= -0.01 and B >= -0.01
            stays = T <= -0.03 or B <= -0.03
            assert v == ("one stage holds" if holds else "two stages stay" if stays else "between")
            assert not (holds and stays)


def test_constants_match_the_spec():
    assert (f3d.T_HOLDS, f3d.T_STAYS) == (-0.01, -0.03)
    assert f3c.BASE_ORD_SLACK == 0.01
    assert f3d.C0_MAPPING == {"two120": "ctx"}
    assert f3d.ONE != f3d.TWO and {f3d.ONE, f3d.TWO, f3d.TWO120, f3d.HEAD30, f3d.OC30} == {
        "one30", "two30", "two120", "head30", "oc30"}


def test_ordinary_recall_diff_bootstrap_of_equal_networks_is_zero():
    rng = np.random.default_rng(1)
    n = 30
    num = rng.integers(0, 50, n).astype(float)
    den = num + rng.integers(1, 50, n)
    W = f3d.p2l.boot_weights(n, 200, 0)
    out = f3d.ord_boot_diff(W, num, den, num, den)
    assert out["point"] == 0.0 and out["ci95"] == [0.0, 0.0] and out["n_nan"] == 0


# ---------------------------------------------------------------------------------------------------------------------
# The shared ordinary-recall limit
# ---------------------------------------------------------------------------------------------------------------------


def test_limit_is_base_minus_slack():
    assert f3d.f3d_ord_limit(0.5) == pytest.approx(0.49)


def _fake_run(cands: list[dict]) -> list[dict]:
    """Scores of the candidates for the shared-limit test: every candidate of ``one30`` has ordinary recall 0.495 at
    betas (0, 0) and 0.48 otherwise; every candidate of ``two30`` has 0.48; the base row has 0.5. All in the band."""
    recs = []
    for c in cands:
        if c["head"] == "base":
            ord_r = 0.5
        elif c["head"] == f3d.ONE and c["params"]["beta_pair"] == 0.0 and c["params"]["beta_switch"] == 0.0:
            ord_r = 0.495
        else:
            ord_r = 0.48
        f = 0.3 if c["head"] == f3d.ONE else 0.2
        recs.append({"name": c["name"], "head": c["head"], "params": c["params"], "in_band": True,
                     "ord_recall": ord_r, "f_pool_h2": f, "decoded_gt": 1.0})
    return recs


def test_one_limit_for_both_networks():
    base = {"name": "base", "head": "base", "net": f3d.HEAD30, "role": "base", "params": {},
            "setting": dict(f3d.BASE_SETTING), "is_current": True}
    sel = f3c.select_groups(base, {f3d.ONE: (None,), f3d.TWO: (None,)}, _fake_run, fallback=True)
    assert sel["base_ord"] == 0.5
    # one-stage: (0, 0) with 0.495 meets the limit 0.49; the criterion applies
    assert sel["heads"][f3d.ONE]["case"] == f3c.CASE_CRITERION
    assert sel["heads"][f3d.ONE]["selected"]["params"] == {"beta_pair": 0.0, "beta_switch": 0.0}
    # two-stage: every candidate is at 0.48 < 0.49, so the criterion finds nothing: the band-only fallback applies
    assert sel["heads"][f3d.TWO]["case"] == f3c.CASE_BAND


# ---------------------------------------------------------------------------------------------------------------------
# Tune and report on 2 shapes, untrained checkpoints, nothing written
# ---------------------------------------------------------------------------------------------------------------------


def _skip_without_data():
    if not f3d.p2l.HEAD_PATH.exists() or not f3c.F3C_SELECTED.exists():
        pytest.skip("head A 120k or the F3c selection not available on this machine")
    ctx120 = json.loads(f3c.F3C_SELECTED.read_text(encoding="utf-8"))["context"]["checkpoint"]
    if not Path(ctx120).exists():
        pytest.skip("the F3c context checkpoint is not available on this machine")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Untrained checkpoints in the formats of the training runs: head A 30k, the one-stage crf_128 30k, occfrac 30k,
    and a two-stage context run with two saved checkpoints (tuning NLL at 6000 lower, but not saved)."""
    _skip_without_data()
    root = tmp_path_factory.mktemp("f3d_tiny")
    cfg = train.load_config(CONFIGS / "crf_128_p128.yaml", {"out_dir": str(root / "unused")}).get("model") or None

    def save(name: str, target: str, blob_extra: dict) -> Path:
        torch.manual_seed(0)
        m = build_model(target, cfg)
        path = root / name / "model_it30000.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"target": target, "model_cfg": cfg, "state_dict": m.state_dict(), "iteration": 30000,
                    **blob_extra}, path)
        return path

    head30 = save("head30", "head_a", {})
    one = save("one", "crf_128", {})
    occ = save("occ", "occfrac_128", {})
    head30_model, _ = f3d.load_trained(head30, torch.device("cpu"), "head_a")
    run = root / "two"
    run.mkdir()
    torch.manual_seed(1)
    ctx = ContextHead()
    for it in (2000, 4000):  # saved
        torch.save({"iteration": it, "grammar": None, "context": ctx.state_dict(), "frozen_target": "head_a",
                    "head_a_checkpoint": str(head30), "head_a_sha256": f3c.f3c_train.state_hash(head30_model),
                    "config": {}}, run / f"model_it{it}.pt")
    lines = [{"iteration": 2000, "tune_nll_context": 3.0}, {"iteration": 4000, "tune_nll_context": 2.0},
             {"iteration": 6000, "tune_nll_context": 1.0}]  # 6000 is not saved: not a candidate
    (run / "tune.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    return {"root": root, "head30": head30, "one": one, "occ": occ, "run": run}


@pytest.fixture
def small_grid(monkeypatch):
    """A 2 x 2 grid for the tests (the full grid of F3c takes minutes on CPU)."""
    monkeypatch.setattr(f3c, "BETA_PAIR_GRID", (0.0, 1.0))
    monkeypatch.setattr(f3c, "BETA_SWITCH_GRID", (0.0, 0.5))


@pytest.fixture
def no_results(monkeypatch, tmp_path):
    """The report directory of the test: the tests check that nothing is written to it."""
    out = tmp_path / "f3d_results"
    monkeypatch.setattr(f3d, "REPORT_F3D", out)
    return out


def test_one_stage_checkpoint_must_be_iteration_30000(tiny, no_results, capsys):
    bad = tiny["root"] / "one_it1000.pt"
    blob = torch.load(tiny["one"], map_location="cpu", weights_only=False)
    blob["iteration"] = 1000
    torch.save(blob, bad)
    _skip_without_data()
    with pytest.raises(ValueError, match="not 30000"):
        f3d.main(["tune", "--device", "cpu", "--limit", "2", "--one-ckpt", str(bad), "--two-run", str(tiny["run"]),
                  "--head30", str(tiny["head30"]), "--occ30", str(tiny["occ"])])
    assert not no_results.exists()


def test_tune_on_2_shapes_writes_nothing(tiny, no_results, small_grid, capsys):
    rc = f3d.main(["tune", "--device", "cpu", "--limit", "2", "--one-ckpt", str(tiny["one"]),
                   "--two-run", str(tiny["run"]), "--head30", str(tiny["head30"]), "--occ30", str(tiny["occ"])])
    out = capsys.readouterr().out
    assert rc == 0
    assert "## Selection: one-stage crf_128" in out and "## Selection: two-stage context on head A 30k" in out
    assert "Ordinary-recall limit, shared by both networks" in out
    assert "model_it4000.pt" in out  # the checkpoint with the lowest saved tuning NLL
    assert "model_it6000.pt" not in out  # not saved: not a candidate
    assert not no_results.exists()  # --limit writes nothing


def test_report_on_2_shapes_writes_nothing(tiny, no_results, capsys, tmp_path):
    _skip_without_data()
    sel = {"base": {"net": f3d.HEAD30, "setting": dict(f3d.BASE_SETTING)}, "ord_limit": 0.0,
           "head30": str(tiny["head30"]), "oc30": str(tiny["occ"]),
           "one": {"checkpoint": str(tiny["one"]), "iteration": 30000, "beta_pair": 1.0, "beta_switch": 0.5,
                   "name": "test one", "kept_default": False, "case": "criterion", "extended": False,
                   "extension": []},
           "two": {"checkpoint": str(tiny["run"] / "model_it4000.pt"), "iteration": 4000, "tune_nll": 2.0,
                   "run_dir": str(tiny["run"]), "beta_pair": 2.0, "beta_switch": 0.5, "name": "test two",
                   "kept_default": False, "case": "criterion", "extended": False, "extension": []}}
    path = tmp_path / "selected.json"
    path.write_text(json.dumps(sel), encoding="utf-8")
    rc = f3d.main(["report", "--device", "cpu", "--limit", "2", "--selected", str(path)])
    res = capsys.readouterr()
    assert "report f3d: 2 shapes" in res.out
    assert "C0 PASS" in res.out or "C0 FAIL" in res.out
    assert rc in (0, 2), res.err  # untrained checkpoints do not reproduce C0; status 2 stops the run (as in F3c)
    if rc == 0:
        assert "## Rule F3d-2" in res.out and "verdict:" in res.out
    else:
        assert "C0 failed; nothing written" in res.err and "## Rule F3d-2" not in res.out
    assert not no_results.exists()  # --limit writes nothing
