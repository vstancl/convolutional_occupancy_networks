"""Tests of the head-A wiring (F2-2b): data items, training loss, decoding and the decoding grid. CPU, seconds.

    cd ~/PhD/convonet && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest h5/tests/test_head_a_wiring.py -q

The shapes are the first shapes of ~/PhD/data/csgbox/v1 (read-only).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

H5_DIR = Path(__file__).resolve().parents[1]
if str(H5_DIR) not in sys.path:
    sys.path.insert(0, str(H5_DIR))

from _paths import add_external_paths  # noqa: E402

add_external_paths()

from csgbox.grid import cell_size  # noqa: E402

import data  # noqa: E402
import train  # noqa: E402
from eval_rays import decode_by_axis, decoding_grid, grid_summaries, prepare_fixed, run_decoder, setting_name  # noqa: E402
from head_a import encode_head_a, parity_capped  # noqa: E402
from models import H5RayModel  # noqa: E402
from rays import subset_rays  # noqa: E402

N = 128
H = cell_size(N)
TOL_H: float = 1e-5  # the tolerance of test_head_a_model.py (perfect predictions), in units of h
CLIP: float = 1e-6
HEAD_A_KEYS = {"signs", "pair", "pair_mask", "offsets", "offset_mask", "kept"}


def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p) - np.log1p(-p)


def perfect_outputs(enc: dict) -> dict:
    """Head-A outputs of perfect predictions for the targets ``enc`` (as in test_head_a_model.py)."""
    o1 = np.clip(enc["offsets"][..., 0].astype(np.float64), CLIP, 1 - CLIP)
    o2 = np.clip(np.maximum(enc["offsets"][..., 1].astype(np.float64), o1), CLIP, 1 - CLIP)
    s = np.clip((o2 - o1) / (1 - o1), CLIP, 1 - CLIP)
    return {
        "sign_logits": np.where(enc["signs"][:, :N], 20.0, -20.0).astype(np.float32),
        "pair_logits": np.where(enc["pair"], 20.0, -20.0).astype(np.float32),
        "off_raw": np.stack([logit(o1), logit(s)], axis=-1).astype(np.float32),
    }


def same_hits(dec, ref) -> float:
    """Same counts and enter flags, |dt| <= TOL_H h (plus the float32 rounding of the reference). Returns max |dt| / h."""
    assert np.array_equal(dec.offsets, ref.offsets), "hit counts per ray differ"
    assert np.array_equal(dec.enter, ref.enter), "enter flags differ"
    if dec.t.size == 0:
        return 0.0
    err = np.abs(dec.t - ref.t)
    tol = TOL_H * H + np.spacing(np.abs(ref.t).astype(np.float32)).astype(np.float64)
    assert np.all(err <= tol), f"max |dt| = {np.max(err) / H:.3g} h"
    return float(np.max(err) / H)


# ------------------------------------------------------------------ data items

def test_build_item_head_a_keys_shapes_dtypes_and_values():
    shape_dir = data.shape_dir_of("train", 0)
    item = data.build_item(shape_dir, np.random.default_rng(3), "head_a", n_rays=64, n_points=1000, noise=0.001)
    assert set(item) == {"inputs", "ray_axis", "ray_index", "ray_origin_uv"} | HEAD_A_KEYS
    n = 64
    assert item["signs"].shape == (n, N + 1) and item["signs"].dtype == np.bool_
    assert item["pair"].shape == (n, N) and item["pair"].dtype == np.bool_
    assert item["pair_mask"].shape == (n, N) and item["pair_mask"].dtype == np.bool_
    assert item["offsets"].shape == (n, N, 2) and item["offsets"].dtype == np.float32
    assert item["offset_mask"].shape == (n, N, 2) and item["offset_mask"].dtype == np.bool_
    assert item["kept"].shape == (n, N) and item["kept"].dtype == np.int8
    # the rows of each axis are the encoding of those rays, as encode_head_a gives them directly
    axes = data.read_shape_axes(shape_dir)
    covered = 0
    for a in range(3):
        rows = np.flatnonzero(item["ray_axis"] == a)
        covered += rows.size
        if rows.size == 0:
            continue
        enc = encode_head_a(subset_rays(axes[a], item["ray_index"][rows]), N)
        for k in HEAD_A_KEYS:
            assert np.array_equal(item[k][rows], enc[k]), f"{k} of axis {a}"
    assert covered == n


def test_dataset_item_and_collate_for_head_a():
    ds = data.RayShapeDataset("train", "head_a", n_rays=32, n_points=1000, seed=0)
    batch = default_collate([ds[0], ds[1]])
    assert batch["signs"].shape == (2, 32, N + 1) and batch["signs"].dtype == torch.bool
    assert batch["offsets"].dtype == torch.float32 and batch["kept"].dtype == torch.int8


# ------------------------------------------------------------------ training loss

def test_compute_loss_head_a_finite_and_pair_pos_frac_in_range():
    ds = data.RayShapeDataset("train", "head_a", n_rays=32, n_points=1000, seed=0)
    batch = default_collate([ds[0], ds[1]])
    model = H5RayModel("head_a")
    parts = train.compute_loss(model, batch, "head_a", {})
    assert set(parts) == {"total", "L_sign", "L_pair", "L_off", "pair_pos_frac", "pair_recall", "pair_pred_frac"}
    for k, v in parts.items():
        assert torch.isfinite(v).all(), k
    assert 0.0 <= float(parts["pair_pos_frac"]) <= 1.0
    assert 0.0 <= float(parts["pair_recall"]) <= 1.0 and 0.0 <= float(parts["pair_pred_frac"]) <= 1.0
    for k in ("pair_pos_frac", "pair_recall", "pair_pred_frac"):
        assert not parts[k].requires_grad  # diagnostics, detached
    parts["total"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    # the loss terms other than the total are not summed into it: total == L_sign + L_pair + L_off (weights 1)
    tot = parts["total"].detach()
    assert abs(float(tot) - float((parts["L_sign"] + parts["L_pair"] + parts["L_off"]).detach())) < 1e-5


# ------------------------------------------------------------------ decoding and grid

def test_decoding_grid_head_a():
    grid = decoding_grid("head_a")  # F2-2g: sign-major, 3 sign thresholds x 5 pair thresholds
    assert len(grid) == 15
    expected = [(s, p) for s in (0.5, 0.6, 0.7) for p in (0.3, 0.4, 0.5, 0.6, 0.7)]
    assert [(g["thr_sign"], g["thr_pair"]) for g in grid] == expected
    names = [setting_name(s) for s in grid]
    assert len(set(names)) == 15
    assert names[0] == "sign=0.5, pair=0.3" and names[-1] == "sign=0.7, pair=0.7"
    assert names[5] == "sign=0.6, pair=0.3"


def test_perfect_outputs_decode_to_parity_capped_per_axis_on_validation_rays():
    prep = prepare_fixed("val", 0, n_rays=256)
    shape_dir = data.shape_dir_of("val", 0)
    axes = data.read_shape_axes(shape_dir)
    enc = data.head_a_targets(axes, prep.ray_axis, prep.ray_index)
    outs = perfect_outputs(enc)
    dec = decode_by_axis("head_a", outs, prep.ray_axis, {"thr_sign": 0.5, "thr_pair": 0.5})
    assert len(dec) == 3
    worst = 0.0
    for a in range(3):
        rows = np.flatnonzero(prep.ray_axis == a)
        if rows.size == 0:
            assert dec[a].n_rays == 0
            continue
        ref = parity_capped(subset_rays(axes[a], prep.ray_index[rows]), N)
        worst = max(worst, same_hits(dec[a], ref))
    print(f"\nvalidation rays, perfect outputs: max |dt| over the axes = {worst:.3g} h")


def test_run_decoder_and_grid_summaries_on_a_random_head_a_model():
    prep = prepare_fixed("val", 0, n_rays=64)
    model = H5RayModel("head_a").eval()
    outs = run_decoder(model, prep, device="cpu")
    R = prep.ray_axis.size
    assert outs["sign_logits"].shape == (R, N)
    assert outs["pair_logits"].shape == (R, N)
    assert outs["off_raw"].shape == (R, N, 2)
    dec = decode_by_axis("head_a", outs, prep.ray_axis, {"thr_sign": 0.5, "thr_pair": 0.3})
    assert [d.n_rays for d in dec] == [int((prep.ray_axis == a).sum()) for a in range(3)]
    summaries = grid_summaries(model, [prep], decoding_grid("head_a"), device="cpu")
    assert len(summaries) == 15
    assert len({s["setting_name"] for s in summaries}) == 15
    assert all("deltas" in s for s in summaries)


def test_compute_loss_head_a_pair_diagnostics_by_hand():
    # 2 rays x 128 cells; pair_mask on cells 0..3 of both rays (8 cells). Positives: (ray 0, cell 0) and (ray 1, cell 1).
    # Logits > 0 on (ray 0, cell 0) [positive, hit], (ray 0, cell 1) [negative, false alarm]; below 0 elsewhere.
    # Expected: pair_pos_frac = 2/8, pair_recall = 1/2 (one of two positives predicted), pair_pred_frac = 2/8.
    class StubModel:
        def __call__(self, *a):
            lg = torch.full((1, 2, 128), -1.0)
            lg[0, 0, 0], lg[0, 0, 1] = 1.0, 1.0
            out = {"sign_logits": torch.zeros(1, 2, 128, requires_grad=True), "pair_logits": lg.requires_grad_(),
                   "off_raw": torch.zeros(1, 2, 128, 2, requires_grad=True)}
            return out

    pair = torch.zeros(1, 2, 128, dtype=torch.bool)
    pair[0, 0, 0] = True
    pair[0, 1, 1] = True
    pmask = torch.zeros(1, 2, 128, dtype=torch.bool)
    pmask[0, :, :4] = True
    batch = {"inputs": None, "ray_axis": None, "ray_origin_uv": None, "signs": torch.zeros(1, 2, 129, dtype=torch.bool),
             "kept": torch.zeros(1, 2, 128, dtype=torch.int8), "pair": pair, "pair_mask": pmask,
             "offsets": torch.zeros(1, 2, 128, 2), "offset_mask": torch.zeros(1, 2, 128, 2, dtype=torch.bool)}
    parts = train.compute_loss(StubModel(), batch, "head_a", {})
    assert abs(float(parts["pair_pos_frac"]) - 2 / 8) < 1e-6
    assert abs(float(parts["pair_recall"]) - 1 / 2) < 1e-6
    assert abs(float(parts["pair_pred_frac"]) - 2 / 8) < 1e-6
    for k in ("pair_pos_frac", "pair_recall", "pair_pred_frac"):
        assert not parts[k].requires_grad


def test_compute_loss_head_a_diagnostics_zero_without_positives_or_mask():
    class StubModel:
        def __call__(self, *a):
            return {"sign_logits": torch.zeros(1, 1, 128, requires_grad=True),
                    "pair_logits": torch.full((1, 1, 128), 3.0, requires_grad=True),
                    "off_raw": torch.zeros(1, 1, 128, 2, requires_grad=True)}

    base = {"inputs": None, "ray_axis": None, "ray_origin_uv": None,
            "signs": torch.zeros(1, 1, 129, dtype=torch.bool), "kept": torch.zeros(1, 1, 128, dtype=torch.int8),
            "offsets": torch.zeros(1, 1, 128, 2), "offset_mask": torch.zeros(1, 1, 128, 2, dtype=torch.bool)}
    # no positives, mask on 4 cells with logit 3 (predicted on)
    m = torch.zeros(1, 1, 128, dtype=torch.bool)
    m[0, 0, :4] = True
    parts = train.compute_loss(StubModel(), {**base, "pair": torch.zeros(1, 1, 128, dtype=torch.bool),
                                             "pair_mask": m}, "head_a", {})
    assert float(parts["pair_recall"]) == 0.0 and abs(float(parts["pair_pred_frac"]) - 1.0) < 1e-6
    # empty mask: both denominators zero, both diagnostics 0
    parts = train.compute_loss(StubModel(), {**base, "pair": torch.zeros(1, 1, 128, dtype=torch.bool),
                                             "pair_mask": torch.zeros(1, 1, 128, dtype=torch.bool)}, "head_a", {})
    assert float(parts["pair_recall"]) == 0.0 and float(parts["pair_pred_frac"]) == 0.0
