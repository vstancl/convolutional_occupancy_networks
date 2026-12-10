"""Tests of head A as a model and loss (F2-2): HeadAHead, offsets_from_raw, decode_head_a_pred, head_a_loss.

CPU, a few seconds. The perfect-prediction tests use the rays of the x axis of the first train shape (read-only,
~/PhD/data/csgbox/v1):

    cd ~/PhD/convonet && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest h5/tests/test_head_a_model.py -q -s
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import torch

H5_DIR = Path(__file__).resolve().parents[1]
if str(H5_DIR) not in sys.path:
    sys.path.insert(0, str(H5_DIR))

from _paths import add_external_paths  # noqa: E402

add_external_paths()

from csgbox.ceilings import RayHits  # noqa: E402
from csgbox.constants import BOX_LO  # noqa: E402
from csgbox.grid import cell_size  # noqa: E402

import data  # noqa: E402
from head_a import decode_head_a_pred, encode_head_a, offsets_from_raw, parity_capped  # noqa: E402
from losses import FOCAL_ALPHA_A, FOCAL_GAMMA_A, head_a_loss, informative_boundaries  # noqa: E402
SCRIPTS = H5_DIR / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))
from models import H5RayModel, PLANES, TARGET_KIND, TRUNK_HIDDEN, n_params  # noqa: E402

N = 128
H = cell_size(N)

# Tolerance of the perfect-prediction round trip, in units of h. The error sources are: the clip of the offsets to
# [1e-6, 1 - 1e-6] before the inverse (<= 1e-6 cell units = 1e-6 h), the float32 raw values (negligible), and
# parity_capped's float32 rounding of t (<= half a float32 ulp of t, about 4e-6 h for |t| <= 0.55). 1e-5 h covers
# these with a margin of about 2.5 over the last one.
TOL_H: float = 1e-5
CLIP: float = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p) - np.log1p(-p)


def perfect_raw(off: np.ndarray) -> np.ndarray:
    """Raw offsets (..., 2) with ``offsets_from_raw(raw) ~= off`` (float64 inverse, clipped as in the spec)."""
    o1 = np.clip(off[..., 0].astype(np.float64), CLIP, 1 - CLIP)
    o2 = np.clip(np.maximum(off[..., 1].astype(np.float64), o1), CLIP, 1 - CLIP)
    s = np.clip((o2 - o1) / (1 - o1), CLIP, 1 - CLIP)
    return np.stack([logit(o1), logit(s)], axis=-1)


@lru_cache(maxsize=1)
def real_x_rays():
    """Head-A targets of all x-rays of the first train shape (numpy), and the hits they were made from."""
    sid = data.shape_ids("train")[0]
    hits = data.read_shape_axes(data.DATA_ROOT / "csg" / sid)[0]
    return hits, encode_head_a(hits, N)


def perfect_logits(enc: dict, R: int | None = None):
    """Sign, pair logits (+-20) and raw offsets of perfect predictions for the targets ``enc``."""
    sl = np.where(enc["signs"][:, :N], 20.0, -20.0).astype(np.float32)  # sign_logits[c] for boundary z_c
    pl = np.where(enc["pair"], 20.0, -20.0).astype(np.float32)
    raw = perfect_raw(enc["offsets"]).astype(np.float32)
    if R is not None:
        sl, pl, raw = sl[:R], pl[:R], raw[:R]
    return sl, pl, raw


def assert_hits_close(dec: RayHits, ref: RayHits, tol_h: float = TOL_H) -> float:
    """Same counts and enter flags; |dt| <= tol_h * h (plus the float32 rounding of the reference's t)."""
    assert np.array_equal(dec.offsets, ref.offsets), "hit counts per ray differ"
    assert np.array_equal(dec.enter, ref.enter), "enter flags differ"
    if dec.t.size == 0:
        return 0.0
    err = np.abs(dec.t - ref.t)
    tol = tol_h * H + np.spacing(np.abs(ref.t).astype(np.float32)).astype(np.float64)
    assert np.all(err <= tol), f"max |dt| = {np.max(err) / H:.3g} h"
    return float(np.max(err) / H)


def torch_targets(enc: dict) -> dict:
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in enc.items()}


def random_outputs(B: int, R: int, gen: torch.Generator, scale: float = 3.0, requires_grad: bool = True) -> dict:
    out = {
        "sign_logits": (torch.randn(B, R, N, generator=gen) * scale),
        "pair_logits": (torch.randn(B, R, N, generator=gen) * scale),
        "off_raw": (torch.randn(B, R, N, 2, generator=gen) * scale),
    }
    if requires_grad:
        for v in out.values():
            v.requires_grad_(True)
    return out


# ------------------------------------------------------------------ shapes and parameters

def test_target_kind_registered():
    assert TARGET_KIND["head_a"] == ("head_a", 0)


def test_model_shapes_and_head_parameters():
    gen = torch.Generator().manual_seed(0)
    B, R, Npts = 2, 16, 300
    inputs = (torch.rand(B, Npts, 3, generator=gen) - 0.5).float()
    ray_axis = torch.randint(0, 3, (B, R), generator=gen)
    uv = ((torch.rand(B, R, 2, generator=gen) - 0.5) * 1.1).float()
    model = H5RayModel("head_a")
    out = model(inputs, ray_axis, uv)
    assert out["sign_logits"].shape == (B, R, N)
    assert out["pair_logits"].shape == (B, R, N)
    assert out["off_raw"].shape == (B, R, N, 2)
    assert n_params(model.head) == 8 * (TRUNK_HIDDEN + 1) == 264
    small = H5RayModel("head_a", {"hidden": 16})
    assert n_params(small.head) == 8 * (16 + 1)


def test_head_a_trunk_is_the_k1_trunk():
    # The trunk is the one of the dense baselines: same modules, same parameter count.
    assert n_params(H5RayModel("head_a").trunk) == n_params(H5RayModel("occfrac_128").trunk)


# ------------------------------------------------------------------ offsets_from_raw

@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_offsets_ordered_and_in_unit_interval_numpy(dtype):
    rng = np.random.default_rng(0)
    raw = np.concatenate([rng.normal(size=(5000, 2)) * 3,
                          rng.normal(size=(500, 2)) * 1e4]).astype(dtype)  # large values included
    off = offsets_from_raw(raw)
    assert off.shape == raw.shape
    assert np.all(off >= 0) and np.all(off <= 1)
    assert np.all(off[..., 0] <= off[..., 1])


def test_offsets_ordered_and_in_unit_interval_torch_matches_numpy():
    rng = np.random.default_rng(1)
    raw = np.concatenate([rng.normal(size=(5000, 2)) * 3, rng.normal(size=(500, 2)) * 1e4])
    off_t = offsets_from_raw(torch.from_numpy(raw)).numpy()
    off_n = offsets_from_raw(raw)
    assert np.all(off_t >= 0) and np.all(off_t <= 1)
    assert np.all(off_t[..., 0] <= off_t[..., 1])
    np.testing.assert_allclose(off_t, off_n, atol=1e-12)


# ------------------------------------------------------------------ perfect predictions

def test_perfect_predictions_decode_to_parity_capped():
    hits, enc = real_x_rays()
    sl, pl, raw = perfect_logits(enc)
    dec = decode_head_a_pred(sl, pl, raw, N)
    ref = parity_capped(hits, N)
    err_h = assert_hits_close(dec, ref)
    print(f"\nperfect predictions, x axis of the first train shape: {hits.n_rays} rays, {ref.t.size} hits, "
          f"max |dt| = {err_h:.3g} h (tolerance {TOL_H} h)")


def test_perfect_predictions_with_model_dtype_rays_subset():
    # The first 1000 rays in float32 raw values (the model's dtype) round-trip the same way.
    hits, enc = real_x_rays()
    sl, pl, raw = perfect_logits(enc, R=1000)
    dec = decode_head_a_pred(sl, pl, raw.astype(np.float32), N)
    sub = RayHits(offsets=hits.offsets[:1001], t=hits.t[: hits.offsets[1000]],
                  enter=hits.enter[: hits.offsets[1000]])
    assert_hits_close(dec, parity_capped(sub, N))


def test_thresholds_are_applied():
    # A sign logit of exactly 0 is outside at threshold 0.5 (sigmoid 0.5 is not > 0.5); a lower threshold flips it.
    R = 1
    sl = np.full((R, N), -20.0, dtype=np.float32)
    sl[0, 10] = 0.0
    pl = np.full((R, N), -20.0, dtype=np.float32)
    raw = np.zeros((R, N, 2), dtype=np.float32)
    assert decode_head_a_pred(sl, pl, raw, N, thr_sign=0.5).t.size == 0
    dec = decode_head_a_pred(sl, pl, raw, N, thr_sign=0.4)
    # boundary z_10 inside, the others outside: cells 9 and 10 change sign. Offsets are o1 = sigmoid(0) = 0.5, so
    # the enter is at z_9 + h/2 and the exit at z_10 + h/2 (the cell 9 hit is the enter, as the sign goes up).
    assert dec.t.size == 2 and np.array_equal(dec.enter, [True, False])
    np.testing.assert_allclose(dec.t, [BOX_LO + 9.5 * H, BOX_LO + 10.5 * H], atol=1e-12, rtol=0)


# ------------------------------------------------------------------ head_a_loss

def test_loss_finite_with_finite_gradients_on_random_outputs():
    gen = torch.Generator().manual_seed(2)
    hits, enc = real_x_rays()
    tgt = torch_targets({k: v[:32].reshape(2, 16, *v.shape[1:]) for k, v in enc.items()})
    out = random_outputs(2, 16, gen)
    loss = head_a_loss(out, tgt)
    assert set(loss) == {"total", "L_sign", "L_pair", "L_off"}
    for k, v in loss.items():
        assert torch.isfinite(v), k
    loss["total"].backward()
    for k, v in out.items():
        assert v.grad is not None and torch.isfinite(v.grad).all(), k


def test_loss_small_at_perfect_predictions():
    hits, enc = real_x_rays()
    tgt = torch_targets({k: v[:32].reshape(2, 16, *v.shape[1:]) for k, v in enc.items()})
    sl, pl, raw = perfect_logits(enc, R=32)
    out = {"sign_logits": torch.from_numpy(sl.reshape(2, 16, N)).requires_grad_(),
           "pair_logits": torch.from_numpy(pl.reshape(2, 16, N)).requires_grad_(),
           "off_raw": torch.from_numpy(raw.reshape(2, 16, N, 2)).requires_grad_()}
    loss = head_a_loss(out, tgt)
    print(f"\nperfect predictions: L_sign {loss['L_sign'].item():.3g}, L_pair {loss['L_pair'].item():.3g}, "
          f"L_off {loss['L_off'].item():.3g}")
    assert loss["L_off"].item() <= 2 * CLIP  # L1 in cell units, clip error only
    assert loss["L_sign"].item() < 1e-6  # BCE at logits +-20
    assert loss["L_pair"].item() < 1e-6  # focal at logits +-20
    loss["total"].backward()
    assert torch.isfinite(out["off_raw"].grad).all()


def _pair_only_out_tgt(logits, pair, pair_mask):
    """Head-A outputs and targets with only the pair term non-trivial (sign and offset masks empty)."""
    B, R = logits.shape[:2]
    out = {"sign_logits": torch.zeros(B, R, N, requires_grad=True),
           "pair_logits": logits.clone().requires_grad_(),
           "off_raw": torch.zeros(B, R, N, 2, requires_grad=True)}
    tgt = {"signs": torch.zeros(B, R, N + 1, dtype=torch.bool), "kept": torch.zeros(B, R, N, dtype=torch.int8),
           "pair": pair, "pair_mask": pair_mask,
           "offsets": torch.zeros(B, R, N, 2), "offset_mask": torch.zeros(B, R, N, 2, dtype=torch.bool)}
    return out, tgt


def test_pair_term_matches_focal_formula():
    # All 256 cells (B=1, R=2, N=128) are positives with logit 0: p = 0.5, BCE = log 2, p_t = 0.5,
    # focal = alpha_t (1 - p_t)^2 BCE = 0.25 * 0.25 * log 2 per cell. Sum / positives (256) = log(2) / 16.
    assert FOCAL_GAMMA_A == 2.0 and FOCAL_ALPHA_A == 0.25
    out, tgt = _pair_only_out_tgt(torch.zeros(1, 2, N), torch.ones(1, 2, N, dtype=torch.bool),
                                  torch.ones(1, 2, N, dtype=torch.bool))
    loss = head_a_loss(out, tgt)
    np.testing.assert_allclose(loss["L_pair"].item(), np.log(2.0) / 16.0, rtol=1e-6)


def test_pair_term_hand_computed_cells_alpha_and_normalisation():
    # Four pair_mask cells of one ray; cell 5 is outside the mask and has a large error (must not count).
    #   cell 0: logit  0, pair 1 : p_t = 0.5,             (1 - p_t)^2 = 0.25,        BCE = log 2,
    #           term = 0.25 * 0.25 * log 2                 = 0.0433217
    #   cell 1: logit  2, pair 1 : p_t = 0.8807971,       (1 - p_t)^2 = 0.0142095,   BCE = log(1 + e^-2) = 0.1269280,
    #           term = 0.25 * 0.0142095 * 0.1269280        = 0.0004510
    #   cell 2: logit  0, pair 0 : p_t = 0.5,             (1 - p_t)^2 = 0.25,        BCE = log 2,
    #           term = 0.75 * 0.25 * log 2                 = 0.1299551
    #   cell 3: logit -1, pair 0 : p_t = 0.7310586,       (1 - p_t)^2 = 0.0723293,   BCE = log(1 + e^-1) = 0.3132617,
    #           term = 0.75 * 0.0723293 * 0.3132617        = 0.0169976
    # Sum = 0.1907254 over 2 positives (cells 0 and 1): L_pair = 0.0953627.
    logits = torch.zeros(1, 1, N)
    logits[0, 0, 0], logits[0, 0, 1], logits[0, 0, 2], logits[0, 0, 3] = 0.0, 2.0, 0.0, -1.0
    logits[0, 0, 5] = 9.0
    pair = torch.zeros(1, 1, N, dtype=torch.bool)
    pair[0, 0, 0] = pair[0, 0, 1] = True
    pair[0, 0, 5] = False  # wrong label outside the mask: must not contribute
    pmask = torch.zeros(1, 1, N, dtype=torch.bool)
    pmask[0, 0, :4] = True
    out, tgt = _pair_only_out_tgt(logits, pair, pmask)
    loss = head_a_loss(out, tgt)
    expected = (0.25 * 0.25 * np.log(2.0) + 0.25 * 0.0142095 * 0.1269280
                + 0.75 * 0.25 * np.log(2.0) + 0.75 * 0.0723293 * 0.3132617) / 2.0
    np.testing.assert_allclose(loss["L_pair"].item(), expected, rtol=1e-4)
    np.testing.assert_allclose(loss["L_pair"].item(), 0.0953627, rtol=1e-4)
    loss["L_pair"].backward()
    assert torch.isfinite(out["pair_logits"].grad).all()


def test_pair_term_without_positives_divides_by_one_and_keeps_gradient():
    # No positive in the batch: the denominator is max(0, 1) = 1; the sum is over the pair_mask negatives only.
    # Logit 0, target 0 on 3 cells: alpha_t = 0.75, (1 - p_t)^2 = 0.25, BCE = log 2: 3 * 0.75 * 0.25 * log 2.
    logits = torch.zeros(1, 1, N)
    pmask = torch.zeros(1, 1, N, dtype=torch.bool)
    pmask[0, 0, :3] = True
    out, tgt = _pair_only_out_tgt(logits, torch.zeros(1, 1, N, dtype=torch.bool), pmask)
    loss = head_a_loss(out, tgt)
    assert torch.isfinite(loss["L_pair"]).all()
    np.testing.assert_allclose(loss["L_pair"].item(), 3 * 0.75 * 0.25 * np.log(2.0), rtol=1e-6)
    loss["L_pair"].backward()
    assert out["pair_logits"].grad is not None and torch.isfinite(out["pair_logits"].grad).all()
    assert out["pair_logits"].grad[0, 0, :3].abs().sum() > 0
    # empty pair_mask: zero, finite, still with a gradient
    out2, tgt2 = _pair_only_out_tgt(logits, torch.zeros(1, 1, N, dtype=torch.bool),
                                    torch.zeros(1, 1, N, dtype=torch.bool))
    l2 = head_a_loss(out2, tgt2)["L_pair"]
    assert l2.item() == 0.0
    l2.backward()
    assert out2["pair_logits"].grad is not None


def test_empty_masks_give_zero_terms_with_gradient():
    gen = torch.Generator().manual_seed(3)
    B, R = 2, 16
    out = random_outputs(B, R, gen)
    tgt = {"signs": torch.zeros(B, R, N + 1, dtype=torch.bool), "kept": torch.zeros(B, R, N, dtype=torch.int8),
           "pair": torch.zeros(B, R, N, dtype=torch.bool), "pair_mask": torch.zeros(B, R, N, dtype=torch.bool),
           "offsets": torch.zeros(B, R, N, 2), "offset_mask": torch.zeros(B, R, N, 2, dtype=torch.bool)}
    loss = head_a_loss(out, tgt)
    assert torch.isfinite(loss["total"])
    # No cell is informative, so the sign term is only its 0.5 "other" part: the mean BCE over the 127 boundaries.
    # The pair and offset terms are exactly zero, with a gradient.
    for k, key in (("L_pair", "pair_logits"), ("L_off", "off_raw")):
        assert loss[k].item() == 0.0
        gi = torch.autograd.grad(loss[k], out[key])[0]
        assert gi is not None and torch.all(gi == 0)
    g_sign = torch.autograd.grad(loss["L_sign"], out["sign_logits"])[0]
    assert torch.isfinite(g_sign).all() and g_sign.abs().sum() > 0


def test_all_masks_empty_including_informative_gives_zero_pair_and_offset():
    # Every mask empty and the sign term's 0.5 "informative" part empty too: the loss has no mask-weighted terms left.
    gen = torch.Generator().manual_seed(4)
    out = random_outputs(1, 4, gen)
    tgt = {"signs": torch.zeros(1, 4, N + 1, dtype=torch.bool), "kept": torch.zeros(1, 4, N, dtype=torch.int8),
           "pair": torch.zeros(1, 4, N, dtype=torch.bool), "pair_mask": torch.zeros(1, 4, N, dtype=torch.bool),
           "offsets": torch.zeros(1, 4, N, 2), "offset_mask": torch.zeros(1, 4, N, 2, dtype=torch.bool)}
    loss = head_a_loss(out, tgt)
    assert loss["L_off"].item() == 0.0 and loss["L_pair"].item() == 0.0
    loss["total"].backward()
    assert all(v.grad is not None for v in out.values())


# ------------------------------------------------------------------ informative boundaries (F2-2a)

def kept_one_ray(cells: dict[int, int]) -> np.ndarray:
    """``kept`` (1, N) int8 with the given {cell: count} entries."""
    kept = np.zeros((1, N), dtype=np.int8)
    for c, k in cells.items():
        kept[0, c] = k
    return kept


def test_single_crossing_makes_both_adjacent_boundaries_informative():
    for c in (1, 40, 126):
        inf = informative_boundaries(kept_one_ray({c: 1}))[0]
        assert inf.shape == (N - 1,)
        assert set(np.flatnonzero(inf) + 1) == {c, c + 1}  # boundary index k = 1..127 is entry k - 1


def test_thin_wall_in_one_cell_makes_both_adjacent_boundaries_informative():
    c = 50
    inf = informative_boundaries(kept_one_ray({c: 2}))[0]
    assert set(np.flatnonzero(inf) + 1) == {c, c + 1}


def test_two_crossings_in_adjacent_cells_give_three_boundaries():
    c = 60
    inf = informative_boundaries(kept_one_ray({c: 1, c + 1: 1}))[0]
    assert set(np.flatnonzero(inf) + 1) == {c, c + 1, c + 2}


def test_no_crossing_gives_no_informative_boundary_and_edges_are_handled():
    assert not informative_boundaries(kept_one_ray({})).any()
    assert set(np.flatnonzero(informative_boundaries(kept_one_ray({0: 1}))[0]) + 1) == {1}  # cell 0 -> z_1 only
    assert set(np.flatnonzero(informative_boundaries(kept_one_ray({127: 1}))[0]) + 1) == {127}  # cell 127 -> z_127


def test_informative_boundaries_accepts_torch():
    kept = torch.zeros(2, 3, N, dtype=torch.int8)
    kept[1, 2, 30] = 2
    inf = informative_boundaries(kept)
    assert inf.shape == (2, 3, N - 1) and inf.dtype == torch.bool
    assert inf[1, 2].nonzero().flatten().tolist() == [29, 30]  # boundaries z_30 and z_31 (indices 29, 30)


def test_share_of_informative_boundaries_on_real_x_rays():
    # Printed, not asserted (F2-2a): the share of z_1..z_127 that are informative on the x-rays of the first train shape.
    _hits, enc = real_x_rays()
    inf = informative_boundaries(enc["kept"])
    print(f"\ninformative boundaries among z_1..z_127 (x-rays, first train shape): {inf.mean():.4%} "
          f"({int(inf.sum())} of {inf.size})")


# ------------------------------------------------------------------ pair weight w_pair (F2-2i)

def test_w_pair_one_is_bit_identical_to_default_and_total_is_the_sum_of_parts():
    gen = torch.Generator().manual_seed(2)
    hits, enc = real_x_rays()
    tgt = torch_targets({k: v[:32].reshape(2, 16, *v.shape[1:]) for k, v in enc.items()})
    out = random_outputs(2, 16, gen)
    dflt = head_a_loss(out, tgt)
    one = head_a_loss(out, tgt, w_pair=1.0)
    for k in dflt:
        assert torch.equal(dflt[k], one[k]), k
    assert torch.equal(one["total"], one["L_sign"] + one["L_pair"] + one["L_off"])


def test_w_pair_zero_drops_pair_from_total_but_keeps_it_computed():
    gen = torch.Generator().manual_seed(2)
    hits, enc = real_x_rays()
    tgt = torch_targets({k: v[:32].reshape(2, 16, *v.shape[1:]) for k, v in enc.items()})
    out = random_outputs(2, 16, gen)
    zero = head_a_loss(out, tgt, w_pair=0.0)
    assert torch.equal(zero["total"], zero["L_sign"] + zero["L_off"])
    assert torch.isfinite(zero["L_pair"]) and zero["L_pair"].item() > 0
    assert torch.equal(zero["L_pair"], head_a_loss(out, tgt)["L_pair"])
    zero["total"].backward()
    assert torch.all(out["pair_logits"].grad == 0)


def test_w_pair_config_key_defaults_to_one_and_wpair0_file_sets_zero(tmp_path):
    import train
    base = train.load_config(train.CONFIG_DIR / "head_a_p128.yaml", {"out_dir": str(tmp_path / "a")})
    assert base["w_pair"] == 1.0
    w0 = train.load_config(train.CONFIG_DIR / "head_a_p128_wpair0.yaml")
    assert w0["w_pair"] == 0.0 and w0["lr_steps"] == [[100000, 0.00001]]
    assert w0["out_dir"].endswith("h5_runs/head_a_p128_wpair0")
    with pytest.raises(ValueError):
        train.load_config(train.CONFIG_DIR / "head_a_p128.yaml", {"out_dir": str(tmp_path / "b"), "w_pair": -1.0})


# ------------------------------------------------------------------ pair-off decoding (F2-2i)

def test_pair_off_decoding_never_makes_a_pair():
    # thr_pair above 1 disables the pair bit: every cell has at most one decoded hit, whatever the pair logits are.
    from csgbox.ceilings import cell_index
    gen = torch.Generator().manual_seed(5)
    out = random_outputs(1, 256, gen, scale=3.0, requires_grad=False)
    sl, off = out["sign_logits"][0].numpy(), out["off_raw"][0].numpy()
    for pair_scale in (-50.0, 0.0, 50.0):
        pl = np.full((256, N), pair_scale, dtype=np.float32) + np.random.default_rng(6).normal(size=(256, N)).astype(np.float32)
        dec = decode_head_a_pred(sl, pl, off, N, thr_sign=0.6, thr_pair=2.0)
        assert dec.t.size > 0
        for r in range(dec.n_rays):
            cells = cell_index(dec.t[dec.offsets[r]:dec.offsets[r + 1]], N)
            assert np.max(np.bincount(cells, minlength=N), initial=0) <= 1, f"ray {r} has a pair"
    # the pair logits do not change the pair-off decoding at all
    a = decode_head_a_pred(sl, np.full((256, N), -50.0), off, N, thr_sign=0.6, thr_pair=2.0)
    b = decode_head_a_pred(sl, np.full((256, N), 50.0), off, N, thr_sign=0.6, thr_pair=2.0)
    assert np.array_equal(a.t, b.t) and np.array_equal(a.enter, b.enter) and np.array_equal(a.offsets, b.offsets)


def test_pair_off_settings_of_the_eval_script():
    import f2h_recall_split as f2h
    sets = f2h.pair_off_settings()
    assert [s["thr_sign"] for s in sets] == [0.5, 0.6, 0.7] and all(s["thr_pair"] > 1 for s in sets)
    runs = f2h.head_runs([f2h.parse_head_dir("/x/w0:pair-off"), f2h.parse_head_dir("/x/w1"),
                          f2h.parse_head_dir("/x/w2:grid")])
    assert [n for n, _, _ in runs] == ["head_a_p128", "w0", "w1", "w2"]
    assert [len(s) for _, _, s in runs] == [5, 3, 2, 9]
    assert f2h.parse_head_dir("/x/w0:pair-off") == (Path("/x/w0"), "pair-off")
    assert f2h.parse_head_dir("/x/w1") == (Path("/x/w1"), "default")
    assert f2h.parse_head_dir("/x/w2:grid") == (Path("/x/w2"), "grid")
    grid = [(s["thr_sign"], s["thr_pair"]) for s in runs[3][2][:6]]
    assert grid == [(s, p) for s in (0.5, 0.6, 0.7) for p in (0.3, 0.5)]
    assert all(s["thr_pair"] > 1 for s in runs[3][2][6:])
