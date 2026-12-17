"""F3c-6 tests: the context head with offsets on the frozen hits_8 trunk.

1. decode_with_trunk for hits_8 gives the outputs of decode (and the trunk features); plane targets are still refused.
2. Rule H of F3c-6: the four outcomes and their borders; R (the ordinary-recall border).
3. The config loads and differs from the occfrac config only in checkpoint, out_dir and frozen_target.
4. The fraction offsets need occupancy logits: refused for hits_8.
5. The training, tune and report on 2 shapes with a limit option (CPU; the report may stop at C0 on cpu, status 2, which
   the test accepts as F3c-3 and F3c-5 do).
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
REPORT_H8 = H5_DIR / "results" / "f3c_hits8"
REPORT_OCC = H5_DIR / "results" / "f3c_occfrac"
H8_CKPT = Path("~/PhD/runs/k1_128/K1_128_hits_8_p128/model_it120000.pt").expanduser()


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
from models import H5RayModel, ray_sample_points  # noqa: E402
import ray_crf as crf  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------
# 1. decode_with_trunk for hits_8
# ---------------------------------------------------------------------------------------------------------------------


def test_decode_with_trunk_hits8_equals_decode():
    torch.manual_seed(0)
    model = H5RayModel("hits_8", {"plane_resolution": 128}).eval()
    rng = np.random.default_rng(7)
    inputs = torch.as_tensor(rng.uniform(-0.5, 0.5, size=(1, 500, 3)), dtype=torch.float32)
    ray_axis = torch.as_tensor(rng.integers(0, 3, size=(1, 24)), dtype=torch.int64)
    ray_origin_uv = torch.as_tensor(rng.uniform(-0.5, 0.5, size=(1, 24, 2)), dtype=torch.float32)
    with torch.no_grad():
        planes = model.encode(inputs)
        out_a = model.decode(planes, ray_axis, ray_origin_uv)
        out_b, feats = model.decode_with_trunk(planes, ray_axis, ray_origin_uv)
    assert feats.shape == (1, 24, 32, 64)
    assert set(out_a) == set(out_b) == {"s_pred", "mask_logits"}
    assert torch.equal(out_a["s_pred"], out_b["s_pred"]) and torch.equal(out_a["mask_logits"], out_b["mask_logits"])


def test_decode_with_trunk_hits8_features_are_the_trunk_of_decode():
    torch.manual_seed(1)
    model = H5RayModel("hits_8", {"plane_resolution": 128}).eval()
    rng = np.random.default_rng(3)
    inputs = torch.as_tensor(rng.uniform(-0.5, 0.5, size=(1, 300, 3)), dtype=torch.float32)
    ray_axis = torch.as_tensor(rng.integers(0, 3, size=(1, 8)), dtype=torch.int64)
    ray_origin_uv = torch.as_tensor(rng.uniform(-0.5, 0.5, size=(1, 8, 2)), dtype=torch.float32)
    with torch.no_grad():
        planes = model.encode(inputs)
        _out, feats = model.decode_with_trunk(planes, ray_axis, ray_origin_uv)
        ref = model.trunk(ray_sample_points(ray_axis, ray_origin_uv), planes)
    assert torch.equal(feats, ref)


def test_decode_with_trunk_still_refuses_plane_targets():
    model = H5RayModel("hits_8_plane", {"plane_resolution": 128}).eval()
    with pytest.raises(ValueError, match="head-A, dense and hits"):
        model.decode_with_trunk({}, torch.zeros(1, 1, dtype=torch.int64), torch.zeros(1, 1, 2))


# ---------------------------------------------------------------------------------------------------------------------
# 2. Rule H of F3c-6
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("d, ci, r, verdict", [
    (0.03, (0.01, 0.05), True, "lead holds"),
    (0.03, (0.01, 0.05), False, "lead holds"),  # R does not matter once D and the interval say so
    (0.02, (0.001, 0.03), True, "lead holds"),  # D exactly 0.02 and the interval entirely above 0
    (0.02, (0.0, 0.03), True, "undecided"),  # the interval touches 0: not entirely above 0
    (0.02, (-0.01, 0.03), False, "undecided"),
    (0.019, (-0.01, 0.02), True, "slots suffice"),
    (0.019, (0.0, 0.02), True, "slots suffice"),  # lower end exactly 0 is not above 0
    (0.0, (-0.05, 0.05), True, "slots suffice"),
    (0.019, (-0.01, 0.02), False, "ordinary surfaces only"),
    (0.0, (-0.05, 0.05), False, "ordinary surfaces only"),
    (-0.05, (-0.10, -0.01), False, "ordinary surfaces only"),  # hits_8 better on the reference: nothing from the head
    (0.019, (0.001, 0.02), True, "undecided"),  # D below 0.02 but the interval entirely above 0
    (0.019, (0.001, 0.02), False, "undecided"),
    (0.03, (-0.01, 0.05), True, "undecided"),  # D above 0.02 but the interval includes 0
])
def test_h8_rule_outcomes_and_borders(d, ci, r, verdict):
    assert f3c.evaluate_h8_rule(d, ci, r) == verdict


def test_ordinary_recall_border_is_inclusive_at_minus_002():
    assert f3c.ord_holds(0.3477, 0.3677) is True  # difference -0.0200 exactly
    assert f3c.ord_holds(0.3476, 0.3677) is False  # difference -0.0201
    assert f3c.ord_holds(0.3677, 0.3677) is True
    assert f3c.H8_ORD_SLACK == 0.02 and f3c.H8_D_OWN == 0.02


def test_h8_rule_labels_are_the_four_outcomes():
    outs = {f3c.evaluate_h8_rule(*a) for a in [(0.03, (0.01, 0.05), True), (0.0, (-0.1, 0.1), True),
                                               (0.0, (-0.1, 0.1), False), (0.03, (-0.1, 0.1), True)]}
    assert outs == {"lead holds", "slots suffice", "ordinary surfaces only", "undecided"}


# ---------------------------------------------------------------------------------------------------------------------
# 3. The config, and the offset fraction
# ---------------------------------------------------------------------------------------------------------------------


def test_hits8_config_is_the_occfrac_config_with_the_hits8_frozen_network():
    o = train.load_config(CONFIGS / "f3c_occfrac_s0.yaml")
    h = train.load_config(CONFIGS / "f3c_hits8_s0.yaml")
    assert h["frozen_target"] == "hits_8" and o["frozen_target"] == "occfrac_128"
    assert Path(h["checkpoint"]) == H8_CKPT
    assert Path(h["out_dir"]).name == "f3c_hits8_s0"
    assert Path(h["out_dir"]) == Path("~/PhD/data/csgbox/h5_runs/f3c_hits8_s0").expanduser()
    assert {k for k in set(h) | set(o) if h.get(k) != o.get(k)} == {"frozen_target", "checkpoint", "out_dir"}
    assert h["max_it"] == 20000 and h["seed"] == 0
    assert train.train_shape_ids(h) == train.train_shape_ids(o)


def test_frozen_target_hits8_is_known_and_others_still_refused():
    assert "hits_8" in train.FROZEN_TARGETS
    with pytest.raises(ValueError, match="frozen_target"):
        train.load_config(CONFIGS / "f3c_head_a_s0.yaml", {"frozen_target": "hits_16"})


def test_fraction_offsets_are_refused_without_occupancy_logits():
    occp = f3c.OccPass(torch.zeros(1, 128, 6), np.zeros((1, 128, 2)), None)
    with pytest.raises(ValueError, match="occupancy logits"):
        f3c.occ_decs(occp, "fraction", 0.0, 0.0, np.zeros(1, dtype=np.int64))


def test_hits_head_names_and_sources():
    assert f3c.H8_CRF in f3c.HEAD_MODULES and f3c.HEAD_MODULES[f3c.H8_CRF][0] is crf.ContextOffsetHead
    assert f3c.H8_SOURCES == ("learned",)
    assert f3c.FROZEN_H8 == "hits_8" and f3c.FROZEN_H8 in f3c.FROZEN_CHOICES


# ---------------------------------------------------------------------------------------------------------------------
# 5. The run, tune and report on 2 shapes
# ---------------------------------------------------------------------------------------------------------------------


def _h8_tiny_run(out: Path) -> Path:
    cfg = train.load_config(CONFIGS / "f3c_hits8_s0.yaml", {
        "out_dir": str(out), "max_it": 2, "eval_every": 2, "save_every": 2, "log_every": 1, "batch_size": 2,
        "n_rays": 64, "n_points": 2000, "tune_count": 1, "tune_rays": 256, "train_count": 4, "num_workers": 0})
    res = train.run(cfg, resume=False, device=torch.device("cpu"))
    assert res["frozen_unchanged"] is True
    return out


@pytest.fixture(scope="module")
def h8_tiny_run(tmp_path_factory):
    if not H8_CKPT.exists():
        pytest.skip("hits_8 checkpoint not available on this machine")
    return _h8_tiny_run(tmp_path_factory.mktemp("f3c_hits8_tiny"))


def test_tiny_hits8_run_trains_only_the_offset_head(h8_tiny_run):
    blob = torch.load(h8_tiny_run / "model_it2.pt", map_location="cpu", weights_only=False)
    assert blob["grammar"] is None and blob["frozen_target"] == "hits_8"
    assert tuple(blob["context"]["conv3.weight"].shape) == (16, 64, 1)
    log = [json.loads(x) for x in (h8_tiny_run / "log.jsonl").read_text().splitlines()]
    assert log and all("offset_l1" in r and "nll_context" in r and "nll_grammar" not in r for r in log)
    assert json.loads((h8_tiny_run / "frozen.json").read_text())["unchanged"] is True


def test_tune_and_report_hits8_on_2_shapes_write_nothing(h8_tiny_run, tmp_path, capsys):
    before = sorted(p.name for p in REPORT_H8.iterdir()) if REPORT_H8.exists() else []
    assert f3c.main(["tune", "--frozen", "hits_8", "--device", "cpu", "--limit", "2",
                     "--run-dir", str(h8_tiny_run)]) == 0
    out = capsys.readouterr().out
    assert "(F3c-6: context on hits_8)" in out and "## Selection: ctx_h8" in out
    assert "learned" in out and "fraction" not in out  # the learned offsets only
    assert "hits_8 s0 thr" in out and "## NLL curve" in out and "offset L1" in out
    selected = {"base": {"net": f3c.H8_NET, "setting": {"thr": 0.8}}, "run_dir": h8_tiny_run.as_posix(),
                "frozen": "hits_8",
                "context": {"checkpoint": (h8_tiny_run / "model_it2.pt").as_posix(), "iteration": 2, "tune_nll": 0.0,
                            "offset_source": "learned", "beta_pair": 2.0, "beta_switch": 0.5, "name": "test",
                            "kept_default": False, "extended": False, "case": "criterion"}}
    path = tmp_path / "selected.json"
    path.write_text(json.dumps(selected), encoding="utf-8")
    rc = f3c.main(["report", "--frozen", "hits_8", "--device", "cpu", "--limit", "2", "--selected", str(path)])
    res = capsys.readouterr()
    assert "report hits_8: 2 shapes" in res.out
    assert rc in (0, 2), res.err  # C0 on cpu may stop the run (status 2), as in F3c-3 and F3c-5
    if rc == 0:
        assert "C0 PASS" in res.out and "## Rule F3c-6" in res.out and "verdict:" in res.out
    else:
        assert "C0 failed; nothing written" in res.err and "## Rule F3c-6" not in res.out
    after = sorted(p.name for p in REPORT_H8.iterdir()) if REPORT_H8.exists() else []
    assert before == after  # --limit writes nothing
