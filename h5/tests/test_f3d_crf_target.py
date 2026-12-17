"""F3d-1 tests: the one-stage ray CRF target (crf_128), and the unchanged targets.

1. The batches of crf_128 equal those of head_a for the same seed.
2. compute_loss of crf_128 equals a hand computation (2 shapes x 16 rays), the empty-batch case is finite with a gradient.
3. Every parameter of encoder, trunk and head gets a finite non-zero gradient after two optimizer steps.
4. The loss falls on a fixed batch (2 shapes x 64 rays) within 100 steps.
5. Scores that strongly favour the targets decode to parity_capped of the same rays.
6. Save, load_trained and --resume for the new target (a short CPU run).
7. The configs: the resolved crf config differs from the head-A run's config.json only in the listed keys; the 30k config
   differs from f3c_head_a_s0 only in checkpoint and out_dir.
8. The initial state dict, the outputs and the loss of occfrac_128, hits_8 and head_a equal the reference of commit 8342e16
   (h5/tests/data/f3d_reference_8342e16.json, made by ``fingerprint`` below at that commit).

    cd ~/PhD/convonet && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest h5/tests/test_f3d_crf_target.py -q

CPU only. The shapes are the first training and validation shapes of ~/PhD/data/csgbox/v1 (read-only).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import default_collate

H5_DIR = Path(__file__).resolve().parents[1]
if str(H5_DIR) not in sys.path:
    sys.path.insert(0, str(H5_DIR))

from _paths import add_external_paths  # noqa: E402

add_external_paths()

from csgbox.grid import cell_size  # noqa: E402

import data  # noqa: E402
import train  # noqa: E402
import ray_crf as crf  # noqa: E402
from eval_rays import decode_by_axis, decoding_grid, prepare_fixed, setting_name  # noqa: E402
from head_a import N_CELLS_A, offsets_from_raw, parity_capped  # noqa: E402
from losses import crf_one_stage_loss  # noqa: E402
from models import H5RayModel, build_model, load_trained  # noqa: E402
from rays import subset_rays  # noqa: E402

CONFIGS = H5_DIR / "configs"
N = N_CELLS_A
H = cell_size(N)
TOL_H: float = 1e-5  # in units of h, as test_head_a_wiring.py
CLIP: float = 1e-6
REFERENCE = H5_DIR / "tests" / "data" / "f3d_reference_8342e16.json"
TARGETS_REF = ("occfrac_128", "hits_8", "head_a")
CFG_FILE = {"occfrac_128": "occfrac_128", "hits_8": "hits_8", "head_a": "head_a_p128_wpair003"}
ITEM_KEYS = {"inputs", "ray_axis", "ray_index", "ray_origin_uv", "signs", "pair", "pair_mask", "offsets", "offset_mask",
             "kept"}  # the keys of a head_a item (data.build_item), as in test_head_a_wiring.py


def _train_shapes(k: int = 2) -> list[str]:
    return data.shape_ids("train", data.DATA_ROOT)[:k]


def _batch(target: str, n_rays: int, n_points: int = 1000, shapes=None, seed: int = 0, count: int = 2) -> dict:
    """The training batch of ``target`` from the training loader's dataset (``count`` items, collated)."""
    ds = train.TrainSamples(shapes or _train_shapes(count), target, n_rays, n_points, 0.001, seed)
    return default_collate([ds[g] for g in range(count)])


def _crf_cfg(out: Path, **kw) -> dict:
    over = {"out_dir": str(out), "log_every": 1, "val_every": 2, "val_shapes": 1, "val_rays": 64, "max_it": 2,
            "batch_size": 2, "n_rays": 32, "n_points": 1000, "num_workers": 0}
    over.update(kw)
    return train.load_config(CONFIGS / "crf_128_p128.yaml", over)


def _lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# ------------------------------------------------------------------------------------------- 1. batches

def test_crf_batches_equal_head_a_batches_for_the_same_seed():
    shapes = _train_shapes(2)
    a = train.TrainSamples(shapes, "head_a", 16, 1000, 0.001, 0)
    b = train.TrainSamples(shapes, "crf_128", 16, 1000, 0.001, 0)
    assert len(a) == len(b) == 2
    for g in (0, 1, 3, 6):  # several samples, across the epoch boundary of two shapes
        ia, ib = a[g], b[g]
        assert set(ia) == set(ib) == ITEM_KEYS
        for k in ia:
            assert np.array_equal(ia[k], ib[k]), f"sample {g}, key {k}"
            assert ia[k].dtype == ib[k].dtype


def test_crf_target_is_registered_and_builds_the_one_stage_model():
    assert "crf_128" in train.ALL_TARGETS and train.CRF_TARGET == "crf_128"
    cfg = train.load_config(CONFIGS / "crf_128_p128.yaml", {"out_dir": "/tmp/f3d_unused"})
    model = build_model("crf_128", cfg["model"])
    assert model.kind == "crf" and model.trunk is not None and isinstance(model.head, crf.ContextOffsetHead)
    assert crf.n_params(model.head) == 31888  # the ContextOffsetHead of F3c-5
    names = [n.split(".")[0] for n, _ in model.named_parameters()]
    order = [n for i, n in enumerate(names) if n not in names[:i]]
    assert order == ["encoder", "trunk", "head"]  # the parameter order: encoder, trunk, head


# ------------------------------------------------------------------------------------------- 2. the loss

def _random_scores(shape, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.float32) * 2.0


def test_crf_loss_equals_the_hand_computation_on_2_shapes_x_16_rays():
    batch = _batch("head_a", 16)
    R = batch["ray_axis"].shape[1]
    assert batch["ray_axis"].shape == (2, 16) and R == 16
    e = _random_scores((2, 16, N, 6), 1)
    off_raw = torch.randn(2, 16, N, 2, generator=torch.Generator().manual_seed(2))
    out = {"scores": e.clone().requires_grad_(), "off_raw": off_raw.clone().requires_grad_()}
    parts = crf_one_stage_loss(out, batch, diagnostics=True)

    # hand computation: the CRF NLL of every ray (ray_crf, verified against brute force in test_f3c_ray_crf.py)
    signs = batch["signs"].bool()
    pair = batch["pair"].bool()
    nll = (crf.log_partition(e) - crf.path_score(e, signs, pair)).detach().numpy()
    n_kept = int(batch["offset_mask"].sum())
    l_nll_hand = nll.sum() / max(n_kept, 1)
    # L_off by numpy: offsets_from_raw of the raw values, absolute error, mean over the masked slots
    a, b = off_raw[..., 0].numpy().astype(np.float64), off_raw[..., 1].numpy().astype(np.float64)
    o1 = 1 / (1 + np.exp(-a))
    o2 = o1 + (1 - o1) / (1 + np.exp(-b))
    mask = batch["offset_mask"].numpy()
    err = np.abs(np.stack([o1, o2], -1) - batch["offsets"].numpy().astype(np.float64))
    l_off_hand = err[mask].mean()
    assert float(parts["L_nll"].detach()) == pytest.approx(l_nll_hand, rel=1e-5, abs=1e-6)
    assert float(parts["L_off"].detach()) == pytest.approx(l_off_hand, rel=1e-5, abs=1e-6)
    assert float(parts["total"].detach()) == pytest.approx(l_nll_hand + l_off_hand, rel=1e-5, abs=1e-6)
    assert float(parts["nll_per_ray"]) == pytest.approx(nll.mean(), rel=1e-5)
    # pair_recall: zero betas, the pair bits of the best sequence against the pair targets
    best_signs, best_pair = crf.viterbi_types(e, 0.0, 0.0)
    pos = pair.numpy()
    hand_recall = (best_pair.numpy() & pos).sum() / max(pos.sum(), 1)
    assert float(parts["pair_recall"]) == pytest.approx(hand_recall, abs=1e-7)
    for k in ("nll_per_ray", "pair_recall"):
        assert not parts[k].requires_grad
    parts["total"].backward()
    assert torch.isfinite(out["scores"].grad).all() and torch.isfinite(out["off_raw"].grad).all()


def test_crf_loss_without_diagnostics_has_only_the_loss_terms():
    batch = _batch("head_a", 16)
    out = {"scores": _random_scores((2, 16, N, 6), 3), "off_raw": torch.zeros(2, 16, N, 2)}
    assert set(crf_one_stage_loss(out, batch, diagnostics=False)) == {"total", "L_nll", "L_off"}


def test_crf_empty_batch_without_crossings_is_finite_with_a_gradient():
    batch = _batch("head_a", 16)
    batch = {**batch, "signs": torch.zeros_like(batch["signs"]), "pair": torch.zeros_like(batch["pair"]),
             "offset_mask": torch.zeros_like(batch["offset_mask"]), "offsets": torch.zeros_like(batch["offsets"])}
    e = _random_scores((2, 16, N, 6), 4).requires_grad_()
    raw = torch.zeros(2, 16, N, 2).requires_grad_()
    parts = crf_one_stage_loss({"scores": e, "off_raw": raw}, batch, diagnostics=True)
    for k in ("total", "L_nll", "L_off"):
        assert torch.isfinite(parts[k]).all(), k
    assert float(parts["L_off"]) == 0.0  # no masked slot: the offset term is zero
    parts["total"].backward()
    assert torch.isfinite(e.grad).all() and float(e.grad.abs().sum()) > 0
    assert float(parts["pair_recall"]) == 0.0  # no pair positives


# ------------------------------------------------------------------------------------------- 3. gradients

def test_every_parameter_of_encoder_trunk_and_head_has_a_gradient_after_two_steps():
    torch.manual_seed(0)
    model = H5RayModel("crf_128", {"plane_resolution": 128})
    model.train()
    batch = _batch("head_a", 16)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(2):  # two optimizer steps on the same batch
        parts = train.compute_loss(model, batch, "crf_128", {}, diagnostics=False)
        opt.zero_grad(set_to_none=True)
        parts["total"].backward()
        opt.step()
    # the gradients of the third backward (the parameters have been updated twice)
    opt.zero_grad(set_to_none=True)
    parts = train.compute_loss(model, batch, "crf_128", {}, diagnostics=False)
    parts["total"].backward()
    missing, zero = [], []
    for name, p in model.named_parameters():
        if p.grad is None:
            missing.append(name)
        elif not torch.isfinite(p.grad).all() or float(p.grad.abs().sum()) == 0.0:
            zero.append(name)
    assert not missing, f"no gradient: {missing}"
    assert not zero, f"zero or non-finite gradient: {zero}"


# ------------------------------------------------------------------------------------------- 4. learning

def test_loss_falls_on_a_fixed_batch_within_100_steps():
    torch.manual_seed(0)
    model = H5RayModel("crf_128", {"plane_resolution": 128})
    model.train()
    batch = _batch("head_a", 64, n_points=2000)
    assert batch["ray_axis"].shape == (2, 64)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(100):
        parts = train.compute_loss(model, batch, "crf_128", {}, diagnostics=False)
        opt.zero_grad(set_to_none=True)
        parts["total"].backward()
        opt.step()
        losses.append(float(parts["total"].detach()))
    first, last = float(np.mean(losses[:5])), float(np.mean(losses[-5:]))
    print(f"\ncrf_128 fixed batch, 100 steps: loss {first:.4f} -> {last:.4f}")
    assert np.all(np.isfinite(losses))
    assert last < 0.9 * first, f"loss did not fall clearly: {first:.4f} -> {last:.4f}"


# ------------------------------------------------------------------------------------------- 5. decoding

def same_hits(dec, ref) -> float:
    """Same counts and enter flags, |dt| <= TOL_H h (plus the float32 rounding of the reference). Max |dt| / h."""
    assert np.array_equal(dec.offsets, ref.offsets), "hit counts per ray differ"
    assert np.array_equal(dec.enter, ref.enter), "enter flags differ"
    if dec.t.size == 0:
        return 0.0
    err = np.abs(dec.t - ref.t)
    tol = TOL_H * H + np.spacing(np.abs(ref.t).astype(np.float32)).astype(np.float64)
    assert np.all(err <= tol), f"max |dt| = {np.max(err) / H:.3g} h"
    return float(np.max(err) / H)


def _raw_of_offsets(off: np.ndarray) -> np.ndarray:
    """Raw values with offsets_from_raw(raw) == off (cell units), for the masked slots (others: any finite value)."""
    o1 = np.clip(off[..., 0].astype(np.float64), CLIP, 1 - CLIP)
    o2 = np.clip(np.maximum(off[..., 1].astype(np.float64), o1), CLIP, 1 - CLIP)
    s = np.clip((o2 - o1) / (1 - o1), CLIP, 1 - CLIP)
    logit = lambda p: np.log(p) - np.log1p(-p)  # noqa: E731
    return np.stack([logit(o1), logit(s)], axis=-1).astype(np.float32)


def test_strong_scores_favouring_the_targets_decode_to_parity_capped_per_axis():
    prep = prepare_fixed("val", 0, n_rays=256)
    axes = data.read_shape_axes(data.shape_dir_of("val", 0))
    enc = data.head_a_targets(axes, prep.ray_axis, prep.ray_index)
    types = crf._types_of(torch.as_tensor(enc["signs"]), torch.as_tensor(enc["pair"]))  # (R, 128) target types
    scores = torch.zeros(types.shape + (6,))
    scores.scatter_(-1, types.unsqueeze(-1), 20.0)  # the target type of every cell scores 20, the others 0
    off_raw = _raw_of_offsets(enc["offsets"])
    outs = {"scores": scores.numpy(), "off_raw": off_raw}
    dec = decode_by_axis("crf_128", outs, prep.ray_axis, {"beta_pair": 0.0, "beta_switch": 0.0})
    assert len(dec) == 3
    worst = 0.0
    for a in range(3):
        rows = np.flatnonzero(prep.ray_axis == a)
        if rows.size == 0:
            assert dec[a].n_rays == 0
            continue
        ref = parity_capped(subset_rays(axes[a], prep.ray_index[rows]), N)
        worst = max(worst, same_hits(dec[a], ref))
    print(f"\nstrong scores, validation rays: max |dt| over the axes = {worst:.3g} h")


def test_decoding_grid_and_setting_names_of_crf_128():
    grid = decoding_grid("crf_128")
    assert [(g["beta_pair"], g["beta_switch"]) for g in grid] == [(0.0, 0.0), (1.0, 0.5), (2.0, 0.5)]
    assert [setting_name(g) for g in grid] == ["beta_pair=0, beta_switch=0", "beta_pair=1, beta_switch=0.5",
                                              "beta_pair=2, beta_switch=0.5"]


# ------------------------------------------------------------------------------------------- 6. runs

def test_short_crf_run_saves_loads_and_resumes(tmp_path):
    out = tmp_path / "crf"
    res = train.run(_crf_cfg(out, max_it=2, val_every=2), device=torch.device("cpu"))
    assert res["iteration"] == 2
    log = _lines(out / "log.jsonl")
    assert [r["iteration"] for r in log] == [1, 2]
    assert {"L_nll", "L_off", "nll_per_ray", "pair_recall"} <= set(log[-1]["parts"])
    assert all(np.isfinite(r["loss"]) for r in log)
    for name in ("model_it2.pt", "model_last.pt", "val.jsonl", "config.json"):  # model_best only if F1 improves
        assert (out / name).exists(), name
    model, blob = load_trained(out / "model_it2.pt", torch.device("cpu"), "crf_128")
    assert blob["target"] == "crf_128" and model.target == "crf_128"
    ref = torch.load(out / "model_it2.pt", map_location="cpu", weights_only=False)["state_dict"]
    assert all(torch.equal(ref[k], v) for k, v in model.state_dict().items())
    # resume: the run continues from iteration 2 to 4 with the same logging
    res2 = train.run(_crf_cfg(out, max_it=4, val_every=4), resume=True, device=torch.device("cpu"))
    assert res2["iteration"] == 4
    assert [r["iteration"] for r in _lines(out / "log.jsonl")] == [1, 2, 3, 4]
    assert (out / "model_it4.pt").exists()


def test_crf_run_refuses_a_non_resume_into_an_existing_run(tmp_path):
    out = tmp_path / "again"
    train.run(_crf_cfg(out, max_it=1, val_every=1), device=torch.device("cpu"))
    with pytest.raises(FileExistsError):
        train.run(_crf_cfg(out, max_it=1, val_every=1), device=torch.device("cpu"))


# ------------------------------------------------------------------------------------------- 7. configs

def test_crf_config_differs_from_the_head_a_run_config_only_in_the_listed_keys():
    cfg = train.load_config(CONFIGS / "crf_128_p128.yaml")
    run = json.loads(Path("~/PhD/data/csgbox/h5_runs/head_a_p128_wpair003/config.json").expanduser().read_text())
    diff = {k for k in set(cfg) | set(run) if cfg.get(k) != run.get(k)}
    assert diff <= {"target", "out_dir", "max_it", "val_every", "w_pair"}, diff
    assert {"target", "out_dir", "max_it", "w_pair"} == diff  # val_every is 10000 in both
    assert cfg["lr_steps"] == run["lr_steps"] and cfg["model"] == run["model"]


def test_f3c_30k_config_differs_from_f3c_head_a_s0_only_in_checkpoint_and_out_dir():
    # the F3c configs have keys of f3c_train.load_config (not train.load_config): compare the YAML documents
    a = yaml.safe_load((CONFIGS / "f3c_head_a_s0.yaml").read_text(encoding="utf-8"))
    b = yaml.safe_load((CONFIGS / "f3c_head_a_s0_30k.yaml").read_text(encoding="utf-8"))
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert diff == {"checkpoint", "out_dir"}
    assert Path(b["checkpoint"]).name == "model_it30000.pt"
    assert Path(b["out_dir"]).name == "f3c_head_a_s0_30k"


# ------------------------------------------------------------------------------------------- 8. unchanged targets

def fingerprint(target: str) -> dict:
    """Initial state dict, outputs on fixed inputs, and loss on a fixed batch of an existing target (the same code as
    the reference at commit 8342e16)."""
    torch.manual_seed(0)
    cfg = train.load_config(CONFIGS / f"{CFG_FILE[target]}.yaml", {"out_dir": "/tmp/f3d_unused"})
    model = build_model(target, cfg.get("model") or None)

    def sha(items) -> str:
        h = hashlib.sha256()
        for name, t in items:
            h.update(name.encode("utf-8"))
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    state = sha(model.state_dict().items())
    rng = np.random.default_rng(11)
    inputs = torch.as_tensor(rng.uniform(-0.5, 0.5, (1, 600, 3)).astype(np.float32))
    ray_axis = torch.as_tensor(rng.integers(0, 3, (1, 40)))
    uv = torch.as_tensor(rng.uniform(-0.5, 0.5, (1, 40, 2)).astype(np.float32))
    model.eval()
    with torch.no_grad():
        out = model(inputs, ray_axis, uv)
    outs = sha(sorted(out.items()))
    ds = train.TrainSamples(_train_shapes(2), target, 32, 1000, 0.001, 0)
    batch = default_collate([ds[0], ds[1]])
    model.train()
    parts = train.compute_loss(model, batch, target, cfg)
    return {"state_sha256": state, "outputs_sha256": outs, "loss": {k: float(v.detach()) for k, v in parts.items()}}


@pytest.mark.parametrize("target", TARGETS_REF)
def test_existing_targets_unchanged_against_commit_8342e16(target):
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))[target]
    now = fingerprint(target)
    assert now["state_sha256"] == ref["state_sha256"], "initial state dict changed"
    assert now["outputs_sha256"] == ref["outputs_sha256"], "outputs changed"
    assert set(now["loss"]) == set(ref["loss"])
    for k in ref["loss"]:
        assert now["loss"][k] == pytest.approx(ref["loss"][k], rel=1e-7, abs=0.0), k
