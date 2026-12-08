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
    assert set(parts) == {"total", "L_sign", "L_pair", "L_off", "pair_pos_frac"}
    for k, v in parts.items():
        assert torch.isfinite(v).all(), k
    assert 0.0 <= float(parts["pair_pos_frac"]) <= 1.0
    assert not parts["pair_pos_frac"].requires_grad  # diagnostic, detached
    parts["total"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    # the loss terms other than the total are not summed into it: total == L_sign + L_pair + L_off (weights 1)
    tot = parts["total"].detach()
    assert abs(float(tot) - float((parts["L_sign"] + parts["L_pair"] + parts["L_off"]).detach())) < 1e-5


# ------------------------------------------------------------------ decoding and grid

def test_decoding_grid_head_a():
    grid = decoding_grid("head_a")
    assert len(grid) == 5
    assert all(s["thr_sign"] == 0.5 for s in grid)
    names = [setting_name(s) for s in grid]
    assert len(set(names)) == 5
    assert names[0] == "pair=0.3" and names[-1] == "pair=0.7"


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
    assert len(summaries) == 5
    assert len({s["setting_name"] for s in summaries}) == 5
    assert all("deltas" in s for s in summaries)
