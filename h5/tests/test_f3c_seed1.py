"""F3c-4 (head-A seed 1): the config, the seed helpers, ``transfer`` on a synthetic tune.jsonl, and ``report`` for seed 1 on
2 shapes. CPU only.

    cd ~/PhD/convonet && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest h5/tests/test_f3c_seed1.py -q

The seed-1 report needs heads trained on the seed-1 frozen head A (the state hash and the checkpoint path are checked).
The fixture trains them for 2 iterations on CPU into a temporary directory (``f3c_train.run``, the seed-1 config with
small overrides); nothing is mocked. The smoke heads of seed 0 are refused for seed 1.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

H5_DIR = Path(__file__).resolve().parents[1]
CONFIGS = H5_DIR / "configs"
REPORT_S0 = H5_DIR / "results" / "f3c"
REPORT_S1 = H5_DIR / "results" / "f3c_s1"
SMOKE = Path("~/PhD/data/csgbox/h5_runs/f3c_smoke").expanduser()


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
train = _load("f3c_train", H5_DIR / "scripts" / "f3c_train.py")
p2l = f3c.p2l


# ---------------------------------------------------------------------------------------------------------------------
# 1. The config
# ---------------------------------------------------------------------------------------------------------------------


def test_seed1_config_differs_from_seed0_only_in_checkpoint_out_dir_and_seed():
    a = yaml.safe_load((CONFIGS / "f3c_head_a_s0.yaml").read_text(encoding="utf-8"))
    b = yaml.safe_load((CONFIGS / "f3c_head_a_s1.yaml").read_text(encoding="utf-8"))
    assert set(a) == set(b)
    differing = sorted(k for k in a if a[k] != b[k])
    assert differing == ["checkpoint", "out_dir", "seed"]
    assert b["seed"] == 1
    assert b["checkpoint"] == "~/PhD/data/csgbox/h5_runs/head_a_p128_wpair003_s1/model_it120000.pt"
    assert b["out_dir"] == "~/PhD/data/csgbox/h5_runs/f3c_head_a_s1"


def test_seed1_config_loads_and_trains_on_the_same_shapes():
    cfg1 = train.load_config(CONFIGS / "f3c_head_a_s1.yaml")
    cfg0 = train.load_config(CONFIGS / "f3c_head_a_s0.yaml")
    assert cfg1["target"] == "head_a" and cfg1["max_it"] == 20000
    assert train.train_shape_ids(cfg1) == train.train_shape_ids(cfg0)


# ---------------------------------------------------------------------------------------------------------------------
# 2. The seed helpers (seed 0 unchanged)
# ---------------------------------------------------------------------------------------------------------------------


def test_seed_helpers_seed0_is_unchanged_and_seed1_is_separate():
    assert f3c.head_net(0) == "head_a_s0" == f3c.HEAD_NET
    assert f3c.head_net(1) == "head_a_s1"
    assert f3c.is_head_a("head_a_s1") and not f3c.is_head_a("grammar")
    assert f3c.out_dir_of(0) == REPORT_S0
    assert f3c.out_dir_of(1) == REPORT_S1
    assert f3c.run_dir_of(1).name == "f3c_head_a_s1"
    assert f3c.c0_rows(0) == {"base": "ha0_sel", "oc0": "oc0", "h8": "h8_sel"}
    assert f3c.c0_rows(1) == {"base": "ha1_sel", "oc0": "oc1", "h8": "h8_sel"}
    # the seed-1 names exist in the F2-2l reference and in the report networks
    names = {str(x) for x in np.load(p2l.REPORT_DIR / "per_shape.npz")["rows"]}
    assert set(f3c.c0_rows(1).values()) <= names
    assert {"head_a_s1", "occfrac_s1", "hits_8_s0"} <= set(p2l.report_networks())


def test_head_a_path_per_seed():
    assert f3c.head_a_path(1).as_posix().endswith("h5_runs/head_a_p128_wpair003_s1/model_it120000.pt")
    assert f3c.head_a_path(0).as_posix().endswith("h5_runs/head_a_p128_wpair003/model_it120000.pt")


def test_tune_refuses_seed1_and_transfer_refuses_seed0(capsys):
    assert f3c.main(["tune", "--head-seed", "1", "--device", "cpu", "--limit", "1"]) == 2
    assert "transfer" in capsys.readouterr().err
    assert f3c.main(["transfer", "--head-seed", "0", "--device", "cpu"]) == 2
    assert "seed" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------------------------------
# 3. transfer: checkpoint from a synthetic tune.jsonl, betas from the seed-0 selection
# ---------------------------------------------------------------------------------------------------------------------


SEED0_BETAS = {
    "base": {"net": "head_a_s0", "setting": {"kappa": 0.25, "thr_pair": 0.25}},
    "grammar": {"checkpoint": "x", "iteration": 12000, "tune_nll": 3.7, "beta_pair": 0.0, "beta_switch": 0.0,
                "name": "default (0, 0)", "kept_default": True, "extended": False},
    "context": {"checkpoint": "y", "iteration": 20000, "tune_nll": 3.2, "beta_pair": 2.0, "beta_switch": 0.5,
                "name": "context beta_pair=2, beta_switch=0.5", "kept_default": False, "extended": True},
}


def _write_tune(run_dir: Path, rows: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "tune.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_transfer_picks_lowest_nll_checkpoint_that_exists_and_copies_betas(tmp_path):
    rows = [
        {"iteration": 2000, "tune_nll_grammar": 3.9, "tune_nll_context": 3.4},
        {"iteration": 4000, "tune_nll_grammar": 3.6, "tune_nll_context": 3.1},  # grammar minimum, no file
        {"iteration": 6000, "tune_nll_grammar": 3.7, "tune_nll_context": 3.0},  # context minimum, file exists
        {"iteration": 8000, "tune_nll_grammar": 3.7, "tune_nll_context": 3.0},  # tie: the first wins
    ]
    _write_tune(tmp_path, rows)
    existing = {2000, 6000, 8000}
    sel = f3c.transfer_selection(tmp_path, SEED0_BETAS, "seed0/selected.json", 1, {"kappa": 0.25, "thr_pair": 0.25},
                                 exists=lambda it: it in existing)
    assert sel["base"]["net"] == "head_a_s1"
    assert sel["grammar"]["iteration"] == 6000 and sel["grammar"]["tune_nll"] == 3.7  # 4000 (3.6) has no file
    assert sel["context"]["iteration"] == 6000 and sel["context"]["tune_nll"] == 3.0  # the first of the tie
    assert sel["context"]["checkpoint"] == (tmp_path / "model_it6000.pt").as_posix()
    assert (sel["context"]["beta_pair"], sel["context"]["beta_switch"]) == (2.0, 0.5)
    assert (sel["grammar"]["beta_pair"], sel["grammar"]["beta_switch"]) == (0.0, 0.0)
    assert sel["context"]["extended"] is True and sel["grammar"]["kept_default"] is True
    assert sel["betas_from"] == "seed0/selected.json"


def test_transfer_with_no_checkpoint_file_is_an_error(tmp_path):
    _write_tune(tmp_path, [{"iteration": 2000, "tune_nll_grammar": 1.0, "tune_nll_context": 1.0}])
    with pytest.raises(ValueError):
        f3c.transfer_selection(tmp_path, SEED0_BETAS, "s", 1, {"kappa": 0.25, "thr_pair": 0.25},
                               exists=lambda it: False)


# ---------------------------------------------------------------------------------------------------------------------
# 4. report for seed 1 on 2 shapes, with heads trained on the seed-1 head A (CPU, 2 iterations)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def seed1_run(tmp_path_factory):
    """Heads trained for 2 iterations on the seed-1 frozen head A, into a temporary run directory."""
    out = tmp_path_factory.mktemp("f3c_s1_tiny")
    cfg = train.load_config(CONFIGS / "f3c_head_a_s1.yaml", {
        "out_dir": str(out), "max_it": 2, "eval_every": 2, "save_every": 2, "log_every": 1, "batch_size": 2,
        "n_rays": 64, "n_points": 2000, "tune_count": 1, "tune_rays": 256, "train_count": 4, "num_workers": 0})
    res = train.run(cfg, resume=False, device=torch.device("cpu"))
    assert res["frozen_unchanged"] is True
    return out


def test_tiny_seed1_run_has_the_files_transfer_reads(seed1_run):
    assert (seed1_run / "model_it2.pt").exists()
    assert (seed1_run / "tune.jsonl").exists()
    assert json.loads((seed1_run / "frozen.json").read_text())["unchanged"] is True


def test_report_seed1_on_2_shapes_uses_seed1_networks(seed1_run, tmp_path, capsys):
    ckpt = (seed1_run / "model_it2.pt").as_posix()
    selected = {"base": {"net": "head_a_s1", "setting": {"kappa": 0.25, "thr_pair": 0.25}},
                "run_dir": seed1_run.as_posix()}
    for h in f3c.HEADS:
        selected[h] = {"checkpoint": ckpt, "iteration": 2, "tune_nll": 0.0, "beta_pair": 2.0, "beta_switch": 0.5,
                       "name": "test", "kept_default": False, "extended": False}
    path = tmp_path / "selected.json"
    path.write_text(json.dumps(selected), encoding="utf-8")
    before = sorted(p.name for p in REPORT_S1.iterdir()) if REPORT_S1.exists() else []
    rc = f3c.main(["report", "--head-seed", "1", "--device", "cpu", "--limit", "2", "--selected", str(path)])
    out = capsys.readouterr()
    # the head-A check passed (the heads were trained on the seed-1 network); C0 on cpu may stop the run (status 2)
    assert "report: seed 1, 2 shapes" in out.out
    assert rc in (0, 2), out.err
    if rc == 0:
        assert "head A s1" in out.out and "occfrac s1 binarize" in out.out
        assert "C0 PASS" in out.out and "## Rule E1" in out.out
    else:
        assert "C0 failed; nothing written" in out.err and "## Rule E1" not in out.out
    after = sorted(p.name for p in REPORT_S1.iterdir()) if REPORT_S1.exists() else []
    assert before == after  # --limit writes nothing


def test_seed0_smoke_heads_are_refused_for_seed1(tmp_path):
    smoke = SMOKE / "model_it300.pt"
    if not smoke.exists():
        pytest.skip("smoke checkpoint not available on this machine")
    device = torch.device("cpu")
    head_a, _ = f3c.load_head_a(device, 1)
    grammar, blob = f3c.load_crf(smoke, "grammar", device)
    with pytest.raises(ValueError, match="trained on"):
        f3c.check_frozen(head_a, blob, f3c.head_a_path(1), "grammar")
