"""Losses of the h5 ray decoders (H5-2): interval hits and dense columns.

``hits_loss`` takes ``s_pred`` (..., 4K) and ``mask_logits`` (..., 2K) from ``h5/models.py`` and the
batch fields of ``h5/data.py`` (``hits_s`` in cell units, ``hits_mask``). Hit slot ``h`` belongs to
interval mask ``h // 2``, and the two slot orders of ``h5/slots.py`` agree on that grouping.

``dense_loss`` takes the (..., 128) logits and the dense target of ``h5/data.py``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torchvision.ops import sigmoid_focal_loss

from _paths import add_external_paths

add_external_paths()

from csgbox.constants import GATE_TSDF_TAU_CELLS  # noqa: E402
from csgbox.grid import cell_size  # noqa: E402

from head_a import offsets_from_raw  # noqa: E402
from ray_crf import crf_nll, viterbi_types  # noqa: E402

# Upper bound on every per-slot positive weight of the mask BCE. Rare slots (deep intervals) have
# weights of about 12 to 31 at K = 4; the cap keeps a single slot from dominating the mask loss.
POS_WEIGHT_CAP: float = 10.0

# Default per-slot pos_weight for K = 2, slots [F0, F1, B1, B0] (h5-1a: (1 - p)/p under the sampler).
POS_WEIGHT_K2: tuple[float, ...] = (0.4491, 4.0451, 4.0451, 0.4491)

M: int = 128  # dense columns have 128 cells


def _flat(x: torch.Tensor, width: int) -> torch.Tensor:
    return x.reshape(-1, width)


def hits_loss(s_pred: torch.Tensor, mask_logits: torch.Tensor, s_tgt: torch.Tensor, mask_tgt: torch.Tensor,
              pos_weight: torch.Tensor, lam: float = 1.0) -> dict[str, torch.Tensor]:
    """Hit location loss and interval mask loss.

    ``L_t``: ``|s_pred - s_tgt|`` in cell units for each hit slot, averaged over the rays where the
    slot exists (its interval mask is positive), then averaged over the hit slots that have at least
    one such ray in the batch. Masked slots contribute nothing, whatever ``s_tgt`` holds.

    ``L_mask``: binary cross-entropy with logits on the 2K mask slots, with the per-slot
    ``pos_weight`` clamped to ``POS_WEIGHT_CAP``, averaged over rays and slots.

    Returns ``{"total": L_t + lam * L_mask, "L_t": ..., "L_mask": ...}``.
    """
    width_s = s_pred.shape[-1]
    width_m = mask_logits.shape[-1]
    if width_s != 2 * width_m:
        raise ValueError("s has 4K entries and mask has 2K")
    if pos_weight.numel() != width_m:
        raise ValueError("pos_weight must have 2K entries")
    s = _flat(s_pred, width_s)
    st = _flat(s_tgt, width_s).to(s.dtype)
    lg = _flat(mask_logits, width_m)
    mt = _flat(mask_tgt, width_m)

    hit_exists = mt.repeat_interleave(2, dim=-1).to(s.dtype)  # (n, 4K): hit 2j, 2j+1 use mask j
    count = hit_exists.sum(dim=0)  # rays where each hit slot exists
    err = (s - st).abs()
    per_slot = (err * hit_exists).sum(dim=0) / count.clamp_min(1.0)
    present = count > 0
    if bool(present.any()):
        l_t = per_slot[present].mean()
    else:
        l_t = s.sum() * 0.0

    pw = pos_weight.to(device=lg.device, dtype=lg.dtype).clamp(max=POS_WEIGHT_CAP)
    l_mask = F.binary_cross_entropy_with_logits(lg, mt.to(lg.dtype), pos_weight=pw, reduction="mean")
    return {"total": l_t + lam * l_mask, "L_t": l_t, "L_mask": l_mask}


def _masked_mean(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Mean of ``x`` over the entries of ``m``; zero (no gradient) if ``m`` is empty."""
    n = m.sum()
    if bool(n == 0):
        return x.sum() * 0.0
    return (x * m).sum() / n


def dense_loss(logits: torch.Tensor, y: torch.Tensor, informative: torch.Tensor, target: str) -> dict[str, torch.Tensor]:
    """Dense column loss, ``0.5 * mean(informative cells) + 0.5 * mean(other cells)``.

    Per target:
    - ``occfrac_128``: BCE with logits against the soft occupancy fraction ``y``.
    - ``binary_128``: BCE with logits against ``y`` (0 or 1).
    - ``tsdf_128``: L1 between ``2.5 h tanh(logits)`` and ``y``, in units of ``h``.

    A mean over an empty set is skipped: its 0.5 term is zero (see decision in ``h5/docs/h5-2.md``).
    Returns ``{"total", "informative", "other", "entropy_floor", "excess"}``. ``entropy_floor`` is the
    same 0.5/0.5 mean of the binary entropy of ``y`` (occfrac only; 0 for binary and tsdf), and
    ``excess = total - entropy_floor``.
    """
    lg = _flat(logits, M)
    yy = _flat(y, M)
    inf = _flat(informative, M).to(torch.bool)
    if target == "occfrac_128" or target == "binary_128":
        cell = F.binary_cross_entropy_with_logits(lg, yy.to(lg.dtype), reduction="none")
    elif target == "tsdf_128":
        h = cell_size(M)
        pred = GATE_TSDF_TAU_CELLS * h * torch.tanh(lg)
        cell = (pred - yy.to(lg.dtype)).abs() / h
    else:
        raise ValueError(f"no dense loss for target {target!r}")
    l_inf = _masked_mean(cell, inf.to(cell.dtype))
    l_oth = _masked_mean(cell, (~inf).to(cell.dtype))
    total = 0.5 * l_inf + 0.5 * l_oth
    # Irreducible part of the loss: the binary entropy of a soft target is the BCE floor. Zero for the
    # binary and tsdf targets, whose entropy floor is not defined here (their loss is not a BCE on soft y).
    if target == "occfrac_128":
        yc = yy.to(lg.dtype).clamp(0.0, 1.0)
        ent = -(torch.xlogy(yc, yc) + torch.xlogy(1.0 - yc, 1.0 - yc))  # 0 log 0 = 0
        e_inf = _masked_mean(ent, inf.to(ent.dtype))
        e_oth = _masked_mean(ent, (~inf).to(ent.dtype))
        floor = 0.5 * e_inf + 0.5 * e_oth
    else:
        floor = total.detach() * 0.0
    return {"total": total, "informative": l_inf, "other": l_oth, "entropy_floor": floor,
            "excess": total - floor}


# Head A (F2-2, F2-2c): weights of the three terms and the focal parameters of the pair term. Weights are 1 (project
# choice). gamma = 2 and alpha = 0.25 are the values of the RetinaNet focal loss, Lin et al. (2017), arXiv:1708.02002,
# section 4 (also the defaults of torchvision.ops.sigmoid_focal_loss). alpha_t = alpha for a positive, 1 - alpha for a
# negative cell.
FOCAL_GAMMA_A: float = 2.0
FOCAL_ALPHA_A: float = 0.25
W_SIGN_A: float = 1.0
W_PAIR_A: float = 1.0
W_OFF_A: float = 1.0


def informative_boundaries(kept):
    """Mask (..., 127) of the boundaries ``z_1 .. z_127`` that are informative for head A: ``z_k`` is informative iff
    one of its adjacent cells ``k - 1`` and ``k`` keeps a crossing (``kept > 0``). Accepts torch tensors or arrays."""
    return (kept[..., :-1] > 0) | (kept[..., 1:] > 0)


def head_a_loss(out: dict, tgt: dict, w_pair: float = W_PAIR_A) -> dict[str, torch.Tensor]:
    """Loss of head A (``h5/models.HeadAHead``) against the targets of ``h5/head_a.encode_head_a`` (torch arrays).

    - ``L_sign``: BCE with logits on the boundaries ``z_1 .. z_127`` (``signs[..., 1:128]``), weighted as ``dense_loss``:
      0.5 * mean over the informative boundaries (``informative_boundaries``: a neighbouring cell keeps a crossing)
      + 0.5 * mean over the others.
    - ``L_pair``: RetinaNet focal loss (``FOCAL_ALPHA_A``, ``FOCAL_GAMMA_A``; Lin et al. 2017, section 4) on the cells
      with ``pair_mask``, target ``pair``: the sum over those cells divided by the number of positives
      (``pair & pair_mask``) in the batch, or by 1 if there is none.
    - ``L_off``: L1 between ``offsets_from_raw(off_raw)`` and ``offsets``, in cell units, on ``offset_mask``; mean over
      the masked slots.

    ``total = W_SIGN_A L_sign + w_pair L_pair + W_OFF_A L_off``. ``w_pair`` (F2-2i, config key ``w_pair``) defaults to
    ``W_PAIR_A``; with ``w_pair = 0`` the pair term is still computed and returned, but adds nothing to ``total``.
    An empty set gives a zero term with a gradient.
    Returns ``{"total", "L_sign", "L_pair", "L_off"}``.
    """
    lg_s = out["sign_logits"][..., 1:128]
    y_s = tgt["signs"][..., 1:128].to(lg_s.dtype)
    inf_s = informative_boundaries(tgt["kept"]).to(lg_s.dtype)
    bce_s = F.binary_cross_entropy_with_logits(lg_s, y_s, reduction="none")
    l_sign = 0.5 * _masked_mean(bce_s, inf_s) + 0.5 * _masked_mean(bce_s, 1.0 - inf_s)

    lg_p = out["pair_logits"]
    y_p = tgt["pair"].to(lg_p.dtype)
    pm_p = tgt["pair_mask"].to(lg_p.dtype)
    focal = sigmoid_focal_loss(lg_p, y_p, alpha=FOCAL_ALPHA_A, gamma=FOCAL_GAMMA_A, reduction="none")
    n_pos = (y_p * pm_p).sum().clamp_min(1.0)
    l_pair = (focal * pm_p).sum() / n_pos

    off = offsets_from_raw(out["off_raw"])
    l1 = (off - tgt["offsets"].to(off.dtype)).abs()
    l_off = _masked_mean(l1, tgt["offset_mask"].to(off.dtype))

    total = W_SIGN_A * l_sign + w_pair * l_pair + W_OFF_A * l_off
    return {"total": total, "L_sign": l_sign, "L_pair": l_pair, "L_off": l_off}


# F3d-1: the one-stage ray CRF target (crf_128). The encoder, the ray trunk and ContextOffsetHead are trained together on
# the head-A targets of a batch. L_nll is the CRF negative log-likelihood summed over all rays of the batch, divided by
# the number of kept crossings of the batch (offset_mask: one True slot per crossing, as head A's L_off). L_off is the
# offset term of head_a_loss (L1 of offsets_from_raw against the targets, mean over offset_mask). Weights 1.
CRF_NLL_NORM_MIN: float = 1.0  # the normaliser is max(number of kept crossings, 1)


def crf_one_stage_loss(out: dict, tgt: dict, diagnostics: bool = True) -> dict[str, torch.Tensor]:
    """Loss of ``crf_128``: ``out`` holds ``scores`` (..., 128, 6) and ``off_raw`` (..., 128, 2); ``tgt`` the head-A targets
    of the batch (``signs`` (..., 129), ``pair`` (..., 128), ``offsets`` and ``offset_mask`` (..., 128, 2)).

    Returns ``{"total", "L_nll", "L_off"}``. With ``diagnostics`` (no gradient) also ``nll_per_ray`` (mean NLL over all
    rays, as the F3c logs) and ``pair_recall``: the share of the pair positives that ``viterbi_types`` with zero betas
    marks as pair (0 without positives). Diagnostics are not loss terms.
    """
    e = out["scores"].float()
    nll = crf_nll(e, tgt["signs"], tgt["pair"])  # (..., ) per ray
    n_kept = tgt["offset_mask"].sum().to(nll.dtype).clamp_min(CRF_NLL_NORM_MIN)
    l_nll = nll.sum() / n_kept
    off = offsets_from_raw(out["off_raw"].float())
    l1 = (off - tgt["offsets"].float()).abs()
    l_off = _masked_mean(l1, tgt["offset_mask"].to(l1.dtype))
    parts = {"total": l_nll + l_off, "L_nll": l_nll, "L_off": l_off}
    if diagnostics:
        with torch.no_grad():
            _signs0, pair0 = viterbi_types(e.detach(), 0.0, 0.0)
            pos = tgt["pair"].bool()
            n_pos = pos.sum()
            hit = (pair0 & pos).sum()
            parts["nll_per_ray"] = nll.detach().mean()
            parts["pair_recall"] = (hit.float() / n_pos.float()) if int(n_pos) > 0 else nll.new_zeros(())
    return parts
