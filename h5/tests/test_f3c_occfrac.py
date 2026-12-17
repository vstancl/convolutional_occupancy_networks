"""F3c-5 tests: the context head with offsets on the frozen occfrac trunk.

1. ContextOffsetHead: shapes, zero last layer, parameter count, the offset term equals head_a_loss's L_off.
2. The fraction offsets of f3c_eval on hand-made cells (and clipping).
3. The rule D of F3c-5: the three outcomes and the borders.
4. decode_with_trunk for the dense target equals decode (the trunk features of occfrac).
5. The config loads; the training, tune and report on 2 shapes with a limit option (CPU; the report may stop at C0
   on cpu, status 2, which the test accepts as F3c-3 does).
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
REPORT_OCC = H5_DIR / "results" / "f3c_occfrac"
OCC_CKPT = Path("~/PhD/runs/k1_128/K1_128_occfrac_128_p128/model_it120000.pt").expanduser()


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
from losses import head_a_loss  # noqa: E402
from models import H5RayModel  # noqa: E402
from head_a import N_CELLS_A, decode_head_a  # noqa: E402
from csgbox.grid import cell_size  # noqa: E402
import ray_crf as crf  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------
# 1. The offset head and its loss
# ---------------------------------------------------------------------------------------------------------------------


def test_offset_head_shapes_zero_last_layer_and_parameter_count():
    head = crf.ContextOffsetHead()
    scores, off = head(torch.randn(2, 3, 32, 64))
    assert scores.shape == (2, 3, 128, 6) and off.shape == (2, 3, 128, 2)
    assert torch.count_nonzero(scores) == 0 and torch.count_nonzero(off) == 0, "the last layer is zero-initialized"
    assert crf.n_params(head) == 32 * 64 * 5 + 64 + 64 * 64 * 5 + 64 + 64 * 16 + 16


def test_offset_head_channel_layout_cell_2m_plus_i():
    # the last layer: output channel i * 8 + k of sample m is type k (k < 6) or offset k - 6 (k = 6, 7) of cell 2m + i
    head = crf.ContextOffsetHead()
    with torch.no_grad():
        head.conv3.weight.zero_()
        head.conv3.bias.copy_(torch.arange(16, dtype=torch.float32))
    scores, off = head(torch.zeros(1, 32, 64))
    # the bias alone is the output: sample m, cell 2m + i, type k has value i * 8 + k
    assert scores.shape == (1, 128, 6)
    assert torch.equal(scores[0, 0], torch.arange(6, dtype=torch.float32))  # cell 0: i = 0, types 0..5
    assert torch.equal(scores[0, 1], torch.arange(8, 14, dtype=torch.float32))  # cell 1: i = 1, types 8..13
    assert torch.equal(off[0, 0], torch.tensor([6.0, 7.0]))  # cell 0: offsets are channels 6 and 7
    assert torch.equal(off[0, 1], torch.tensor([14.0, 15.0]))  # cell 1: channels 14 and 15


def test_offset_term_is_head_a_loss_L_off():
    """The training's offset term (f3c_train.offset_l1_sum) is head_a_loss's L_off on the same tensors."""
    torch.manual_seed(0)
    R = 5
    off_raw = torch.randn(R, N_CELLS_A, 2)
    offsets = torch.rand(R, N_CELLS_A, 2)
    offset_mask = torch.rand(R, N_CELLS_A, 2) < 0.4
    out = {"sign_logits": torch.zeros(R, N_CELLS_A + 1), "pair_logits": torch.zeros(R, N_CELLS_A), "off_raw": off_raw}
    tgt = {"signs": torch.zeros(R, N_CELLS_A + 1, dtype=torch.bool), "kept": torch.zeros(R, N_CELLS_A, dtype=torch.int64),
           "pair": torch.zeros(R, N_CELLS_A, dtype=torch.bool), "pair_mask": torch.zeros(R, N_CELLS_A, dtype=torch.bool),
           "offsets": offsets, "offset_mask": offset_mask}
    expected = float(head_a_loss(out, tgt)["L_off"])
    total, n = train.offset_l1_sum(off_raw, offsets, offset_mask)
    assert float(total / n) == pytest.approx(expected, rel=1e-6)


def test_offset_term_is_zero_with_no_masked_slot():
    total, n = train.offset_l1_sum(torch.randn(1, 4, 2), torch.rand(1, 4, 2), torch.zeros(1, 4, 2, dtype=torch.bool))
    assert float(n) == 0.0 and float(total) == 0.0


# ---------------------------------------------------------------------------------------------------------------------
# 2. The fraction offsets on hand-made cells
# ---------------------------------------------------------------------------------------------------------------------

# cells 0..5: enter, exit, hidden wall, enter, hidden gap, exit (boundary signs z_0..z_6, pair bits of the cells)
SIGNS = np.array([[0, 1, 0, 0, 1, 1, 0]], dtype=bool)
PAIR = np.array([[0, 0, 1, 0, 1, 0]], dtype=bool)


def _expected_offsets(frac):
    f = frac
    return np.array([
        [1 - f[0], 0.0],  # enter: 1 - f
        [f[1], 0.0],  # exit: f
        [(1 - f[2]) / 2, (1 + f[2]) / 2],  # hidden wall
        [1 - f[3], 0.0],  # enter
        [f[4] / 2, 1 - f[4] / 2],  # hidden gap
        [f[5], 0.0],  # exit
    ])


def test_fraction_offsets_per_cell_type():
    frac = np.array([[0.2, 0.3, 0.4, 0.5, 0.6, 0.7]])
    off = f3c.offsets_from_fraction(SIGNS, PAIR, frac)
    assert off.shape == (1, 6, 2)
    np.testing.assert_allclose(off[0], _expected_offsets(frac[0]), atol=1e-12)


def test_fraction_offsets_clip_and_are_ordered():
    frac = np.array([[1.2, -0.1, 1.0, 0.0, 0.5, 0.5]])
    off = f3c.offsets_from_fraction(SIGNS, PAIR, frac)
    assert off.min() >= 0.0 and off.max() <= 1.0
    assert off[0, 0, 0] == 0.0  # enter with f clipped to 1: 1 - 1 = 0
    assert off[0, 1, 0] == 0.0  # exit with f clipped to 0
    assert off[0, 2, 0] <= off[0, 2, 1]  # hidden wall: enter before exit
    assert off[0, 4, 0] <= off[0, 4, 1]  # hidden gap: exit before enter


def test_fraction_offsets_decode_to_the_fraction_of_the_cell():
    # z_2 = 1 and z_3 = 0: cell 1 has an enter, cell 2 an exit. With f = 0.25 the enter is at 0.75 of cell 1 and the exit
    # at 0.25 of cell 2, so the two hits are half a cell apart.
    signs = np.zeros((1, 129), dtype=bool)
    signs[0, 2] = True
    pair = np.zeros((1, 128), dtype=bool)
    off = f3c.offsets_from_fraction(signs, pair, np.full((1, 128), 0.25))
    assert off[0, 1, 0] == pytest.approx(0.75) and off[0, 2, 0] == pytest.approx(0.25)
    hits = decode_head_a(signs, pair, off, N_CELLS_A)
    assert hits.t.size == 2
    assert hits.t[1] - hits.t[0] == pytest.approx(0.5 * cell_size(128), rel=1e-6)


# ---------------------------------------------------------------------------------------------------------------------
# 3. The rule D of F3c-5
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("d, ci, verdict", [
    (0.03, (0.01, 0.05), "own contribution"),
    (0.02, (0.001, 0.03), "own contribution"),  # D exactly 0.02 and the interval entirely above 0
    (0.02, (0.0, 0.03), "undecided"),  # the interval touches 0: not entirely above 0
    (0.02, (-0.01, 0.03), "undecided"),
    (0.019, (-0.01, 0.02), "not needed"),
    (0.019, (0.0, 0.02), "not needed"),  # lower end exactly 0 is not above 0
    (0.0, (-0.05, 0.05), "not needed"),
    (0.019, (0.001, 0.02), "undecided"),  # D below 0.02 but the interval entirely above 0
    (0.03, (-0.01, 0.05), "undecided"),  # D above 0.02 but the interval includes 0
    (-0.05, (-0.10, -0.01), "not needed"),  # context on occfrac better: no own contribution
])
def test_occ_rule_outcomes_and_borders(d, ci, verdict):
    assert f3c.evaluate_occ_rule(d, ci) == verdict


# ---------------------------------------------------------------------------------------------------------------------
# 4. decode_with_trunk for the dense target
# ---------------------------------------------------------------------------------------------------------------------


def test_decode_with_trunk_dense_equals_decode():
    torch.manual_seed(0)
    model = H5RayModel("occfrac_128", {"plane_resolution": 128}).eval()
    rng = np.random.default_rng(7)
    inputs = torch.as_tensor(rng.uniform(-0.5, 0.5, size=(1, 500, 3)), dtype=torch.float32)
    ray_axis = torch.as_tensor(rng.integers(0, 3, size=(1, 24)), dtype=torch.int64)
    ray_origin_uv = torch.as_tensor(rng.uniform(-0.5, 0.5, size=(1, 24, 2)), dtype=torch.float32)
    with torch.no_grad():
        planes = model.encode(inputs)
        out_a = model.decode(planes, ray_axis, ray_origin_uv)
        out_b, feats = model.decode_with_trunk(planes, ray_axis, ray_origin_uv)
    assert feats.shape == (1, 24, 32, 64)
    assert set(out_a) == set(out_b) == {"logits"}
    assert torch.equal(out_a["logits"], out_b["logits"])


def test_decode_with_trunk_still_refuses_plane_targets():
    # F3c-6 allows the hits targets with a trunk (test_f3c_hits8.py); the plane targets have no trunk
    model = H5RayModel("hits_8_plane", {"plane_resolution": 128}).eval()
    with pytest.raises(ValueError, match="head-A, dense and hits"):
        model.decode_with_trunk({}, torch.zeros(1, 1, dtype=torch.int64), torch.zeros(1, 1, 2))


# ---------------------------------------------------------------------------------------------------------------------
# 5. The config, and the subcommands on 2 shapes
# ---------------------------------------------------------------------------------------------------------------------


def test_occfrac_config_is_the_head_a_config_with_the_occfrac_frozen_network():
    a = train.load_config(CONFIGS / "f3c_head_a_s0.yaml")
    o = train.load_config(CONFIGS / "f3c_occfrac_s0.yaml")
    assert o["frozen_target"] == "occfrac_128" and a["frozen_target"] == "head_a"
    assert Path(o["checkpoint"]) == OCC_CKPT
    assert Path(o["out_dir"]).name == "f3c_occfrac_s0"
    same = ("seed", "batch_size", "n_rays", "n_points", "lr", "lr_steps", "max_it", "train_split", "train_first",
            "train_count", "tune_first", "tune_count", "tune_rays", "target")
    assert {k: o[k] for k in same} == {k: a[k] for k in same}
    assert o["max_it"] == 20000 and o["seed"] == 0
    assert train.train_shape_ids(o) == train.train_shape_ids(a)


def test_frozen_target_must_be_a_known_network():
    with pytest.raises(ValueError, match="frozen_target"):
        train.load_config(CONFIGS / "f3c_head_a_s0.yaml", {"frozen_target": "tsdf_128"})


def _occ_tiny_run(out: Path) -> Path:
    cfg = train.load_config(CONFIGS / "f3c_occfrac_s0.yaml", {
        "out_dir": str(out), "max_it": 2, "eval_every": 2, "save_every": 2, "log_every": 1, "batch_size": 2,
        "n_rays": 64, "n_points": 2000, "tune_count": 1, "tune_rays": 256, "train_count": 4, "num_workers": 0})
    res = train.run(cfg, resume=False, device=torch.device("cpu"))
    assert res["frozen_unchanged"] is True
    return out


@pytest.fixture(scope="module")
def occ_tiny_run(tmp_path_factory):
    if not OCC_CKPT.exists():
        pytest.skip("occfrac checkpoint not available on this machine")
    return _occ_tiny_run(tmp_path_factory.mktemp("f3c_occfrac_tiny"))


def test_tiny_occfrac_run_trains_only_the_offset_head(occ_tiny_run):
    blob = torch.load(occ_tiny_run / "model_it2.pt", map_location="cpu", weights_only=False)
    assert blob["grammar"] is None and blob["frozen_target"] == "occfrac_128"
    assert set(blob["context"]) == {"conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias", "conv3.weight",
                                    "conv3.bias"}
    assert tuple(blob["context"]["conv3.weight"].shape) == (16, 64, 1)
    log = [json.loads(x) for x in (occ_tiny_run / "log.jsonl").read_text().splitlines()]
    assert log and all("offset_l1" in r and "nll_context" in r and "nll_grammar" not in r for r in log)
    tune = [json.loads(x) for x in (occ_tiny_run / "tune.jsonl").read_text().splitlines()]
    assert "tune_offset_l1" in tune[-1] and "tune_nll_context" in tune[-1] and "tune_nll_grammar" not in tune[-1]
    assert json.loads((occ_tiny_run / "frozen.json").read_text())["unchanged"] is True


def test_tune_and_report_occfrac_on_2_shapes_write_nothing(occ_tiny_run, tmp_path, capsys):
    before = sorted(p.name for p in REPORT_OCC.iterdir()) if REPORT_OCC.exists() else []
    assert f3c.main(["tune", "--frozen", "occfrac_128", "--device", "cpu", "--limit", "2",
                     "--run-dir", str(occ_tiny_run)]) == 0
    out = capsys.readouterr().out
    assert "## Selection: ctx_occ" in out and "learned" in out and "fraction" in out
    assert "## NLL curve" in out and "offset L1" in out
    ckpt = (occ_tiny_run / "model_it2.pt").as_posix()
    selected = {"base": {"net": f3c.OCC_NET, "setting": {"occ_mode": "binarize"}},
                "run_dir": occ_tiny_run.as_posix(), "frozen": "occfrac_128",
                "context": {"checkpoint": ckpt, "iteration": 2, "tune_nll": 0.0, "offset_source": "fraction",
                            "beta_pair": 2.0, "beta_switch": 0.5, "name": "test", "kept_default": False,
                            "extended": False}}
    path = tmp_path / "selected.json"
    path.write_text(json.dumps(selected), encoding="utf-8")
    rc = f3c.main(["report", "--frozen", "occfrac_128", "--device", "cpu", "--limit", "2", "--selected", str(path)])
    res = capsys.readouterr()
    assert "report occfrac: 2 shapes" in res.out
    assert rc in (0, 2), res.err  # C0 on cpu may stop the run (status 2), as in F3c-3
    if rc == 0:
        assert "C0 PASS" in res.out and "## Rule F3c-5" in res.out and "verdict:" in res.out
    else:
        assert "C0 failed; nothing written" in res.err and "## Rule F3c-5" not in res.out
    after = sorted(p.name for p in REPORT_OCC.iterdir()) if REPORT_OCC.exists() else []
    assert before == after  # --limit writes nothing
