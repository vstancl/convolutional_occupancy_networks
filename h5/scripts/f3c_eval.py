#!/usr/bin/env python
"""F3c-3 evaluation: the decoding of the two CRF heads (``h5/ray_crf.py``) on the frozen head-A network. ``tune`` selects
the beta bonuses on the tuning shapes (val 200-249); ``report`` evaluates them on the evaluation shapes (val 0-199) and
applies the rule of F3c.

    cd ~/PhD/convonet && .venv/bin/python h5/scripts/f3c_eval.py tune [--device cuda|cpu] [--limit n] [--run-dir DIR]
    cd ~/PhD/convonet && .venv/bin/python h5/scripts/f3c_eval.py report [--device cuda|cpu] [--limit n] [--selected PATH]

Heads. The grammar and context heads are read from the training run (``--run-dir``, default
``~/PhD/data/csgbox/h5_runs/f3c_head_a_s0``). For each head the saved iteration with the lowest NLL of that head in
``tune.jsonl`` (the checkpoint file must exist). The frozen head A is the s0 network of the F2-2l report
(``p2l_thin.report_networks``, iteration ``p2l_thin.ITER``). The blob of each head must name that checkpoint and carry
its state hash (``f3c_train.state_hash``), otherwise the run stops.

Decoding of a head: the per-cell scores ``e`` (grammar: from the head-A logits; context: from the frozen trunk features,
``H5RayModel.decode_with_trunk``), ``ray_crf.viterbi_types(e, beta_pair, beta_switch)``, then
``head_a.decode_head_a`` with the offsets of the frozen head A. All 3 x 128^2 rays of every shape. The base row is head A
s0 with the setting of ``results/p2l/selected.json`` (kappa 0.25, pair 0.25), decoded by ``eval_rays.decode_by_axis``.

Scoring, metrics and bootstrap are those of ``p2l_thin``: its ``_job_report`` (counts per row and axis, in a fork pool),
``_record``, ``_row_summary``, ``paired_boot``, ``concentration``, ``_cross_entry`` and ``_table``.

tune (val 200-249, ``tune.md``, ``tune.json``, ``selected.json``). Grid beta_pair in {-1, -0.5, 0, 0.5, 1, 1.5, 2} x
beta_switch in {-0.5, -0.25, 0, 0.25, 0.5, 1}. Per head: among the settings with decoded/GT in ``RATIO_BAND`` and
ordinary recall at 0.002 >= base - 0.01 (the base on the same shapes), the highest F-score at h/2 of the thin features
pooled over the bins [0,2) (ties: the first in grid order). If the selection lies on an edge of the grid, the grid is
extended once in that direction (beta_pair -2 / 3, beta_switch -1 / 1.5) and the selection is repeated on the union. If
nothing qualifies, the betas are (0, 0).

report (val 0-199, ``report.md``, ``report.json``, ``per_shape.npz``). Rows: base, context, grammar, occfrac_128 s0
binarize, hits_8 s0 thr 0.8. C0 comes first: the rows base, occfrac s0 and hits_8 must reproduce
``results/p2l/per_shape.npz`` (rows ha0_sel, oc0, h8_sel) exactly, per shape, for every count array; otherwise the run
stops with status 2 and writes nothing. The rule (E1, E2) and the descriptive tables follow. ``--limit n`` runs the first
n shapes (C0 is still checked on them), prints the report and writes nothing.

F3c-5 (``--frozen occfrac_128`` on tune and report): the context head with offsets on the frozen trunk of occfrac_128
(run ``f3c_occfrac_s0``), two offset sources (learned, fraction). Its tune writes ``results/f3c_occfrac``; its report
has the rows occfrac binarize, context on occfrac, base and context on head A s0 and hits_8, checks C0 against
``results/f3c/per_shape.npz`` and applies rule D (``evaluate_occ_rule``). Head A and its defaults are unchanged.

C0 is a cuda check: the reference per_shape.npz was computed on cuda, and float differences between devices flip
threshold decisions (on cpu the occfrac s0 row of shape 10000 has 93958 decoded hits against 93944 in the reference). A
cpu run can therefore stop at C0 with status 2; the saved report must come from cuda.

F3c-6 (``--frozen hits_8`` on tune and report): the context head with offsets on the frozen trunk of hits_8 (run
``f3c_hits8_s0``), offset source learned only. Its tune writes ``results/f3c_hits8`` and has the base row hits_8 s0 thr
0.8 (ordinary-recall limit: base - 0.01, as the other heads). Its report has the rows hits_8 thr 0.8, context on hits_8,
context on occfrac (``results/f3c_occfrac/selected.json``), base and context on head A s0 and occfrac s0 binarize; C0
checks every row except context on hits_8 against ``results/f3c_occfrac/per_shape.npz``; paired bootstrap of context on
head A minus context on hits_8 at 0.002, h/2 and h, and rule H (``evaluate_h8_rule``). ``--frozen occfrac_128`` and the
head-A path are unchanged.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

H5_DIR = Path(__file__).resolve().parents[1]
SCRIPTS = H5_DIR / "scripts"
sys.path.insert(0, str(H5_DIR))  # h5/eval_rays.py before scripts/eval_rays.py
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from eval_rays import (  # noqa: E402
    EVAL_CHUNK_RAYS,
    RATIO_BAND,
    clear_prepared_cache,
    decode_by_axis,
    deterministic_kernels,
    prepare_all,
    run_decoder,
    shape_points,
)
from data import DATA_ROOT, shape_ids  # noqa: E402
from head_a import N_CELLS_A, decode_head_a, offsets_from_raw  # noqa: E402
from models import load_trained  # noqa: E402
from ray_crf import ContextHead, ContextOffsetHead, GrammarHead, viterbi_types  # noqa: E402
from csgbox.ceilings import RayHits, local_thickness  # noqa: E402
import f3c_train  # noqa: E402  (state_hash of the frozen head A)
import p2l_thin as p2l  # noqa: E402  (scoring, metric, bootstrap, tables of F2-2l)

SPLIT: str = "val"
EVAL_START, EVAL_STOP = 0, 200  # evaluation shapes: val positions 0 to 199
TUNE_START, TUNE_STOP = 200, 250  # tuning shapes: val positions 200 to 249
RUN_DIR_DEFAULT: Path = Path("~/PhD/data/csgbox/h5_runs/f3c_head_a_s0").expanduser()
REPORT_DIR: Path = H5_DIR / "results" / "f3c"
P2L_DIR: Path = H5_DIR / "results" / "p2l"
P2L_SELECTED: Path = P2L_DIR / "selected.json"
P2L_PER_SHAPE: Path = P2L_DIR / "per_shape.npz"
HEADS: tuple[str, ...] = ("grammar", "context")
HEAD_NET: str = "head_a_s0"  # the frozen head A and the base row (seed 0)
HEAD_SEEDS: tuple[int, ...] = (0, 1)
# F3c-5: the context head with offsets on the frozen trunk of occfrac_128 (seed 0); defaults of the head-A path unchanged.
FROZEN_HEAD_A: str = "head_a"
FROZEN_OCC: str = "occfrac_128"
FROZEN_H8: str = "hits_8"  # F3c-6
FROZEN_CHOICES: tuple[str, ...] = (FROZEN_HEAD_A, FROZEN_OCC, FROZEN_H8)
OCC_NET: str = "occfrac_s0"  # the frozen occfrac network (= report_networks; the binarize row)
OCC_CRF: str = "ctx_occ"  # the row/head name of ContextOffsetHead on the occfrac trunk
OFFSET_SOURCES: tuple[str, ...] = ("learned", "fraction")
RUN_DIR_OCC: Path = Path("~/PhD/data/csgbox/h5_runs/f3c_occfrac_s0").expanduser()
REPORT_OCC: Path = H5_DIR / "results" / "f3c_occfrac"
H8_NET: str = "hits_8_s0"  # F3c-6: the frozen hits_8 network (= report_networks; its thr 0.8 row)
H8_CRF: str = "ctx_h8"  # the row/head name of ContextOffsetHead on the hits_8 trunk
H8_SOURCES: tuple[str, ...] = ("learned",)  # F3c-6: the fraction source needs the occupancy logits, hits_8 has none
RUN_DIR_H8: Path = Path("~/PhD/data/csgbox/h5_runs/f3c_hits8_s0").expanduser()
REPORT_H8: Path = H5_DIR / "results" / "f3c_hits8"
F3C_PER_SHAPE: Path = REPORT_DIR / "per_shape.npz"  # the reference of the occfrac report's C0 (F3c-3 rows)
F3C_SELECTED: Path = REPORT_DIR / "selected.json"  # the head-A selection (base and context rows of the occfrac report)
HEAD_MODULES: dict = {"grammar": (GrammarHead, "grammar"), "context": (ContextHead, "context"),
                      OCC_CRF: (ContextOffsetHead, "context"),
                      H8_CRF: (ContextOffsetHead, "context")}  # head name -> (module class, key in the checkpoint)


def head_net(seed: int) -> str:
    """Name of the frozen head A of a seed, in p2l_thin.report_networks; also its base row."""
    return f"head_a_s{seed}"


def is_head_a(net: str) -> bool:
    return net.startswith("head_a_s")


def run_dir_of(seed: int) -> Path:
    return Path(f"~/PhD/data/csgbox/h5_runs/f3c_head_a_s{seed}").expanduser()


def out_dir_of(seed: int) -> Path:
    """results/f3c for seed 0 (unchanged); results/f3c_s{seed} for the other seeds."""
    return REPORT_DIR if seed == 0 else H5_DIR / "results" / f"f3c_s{seed}"
BETA_PAIR_GRID: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
BETA_SWITCH_GRID: tuple[float, ...] = (-0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
EXT_RULES: tuple[tuple[str, str, float], ...] = (  # (parameter, edge, new value): the one-time extension of the grid
    ("beta_pair", "down", -2.0), ("beta_pair", "up", 3.0), ("beta_switch", "down", -1.0), ("beta_switch", "up", 1.5))
BASE_ORD_SLACK: float = 0.01  # ordinary recall at 0.002 >= base - 0.01
DEFAULT_BETAS: tuple[float, float] = (0.0, 0.0)  # used when nothing qualifies
E1_F02_GAIN: float = 0.02
E1_F01_SLACK: float = 0.01
E1_ORD_SLACK: float = 0.02
E2_F12_MIN: float = 0.10
SIMILAR_F02: float = 0.01  # the grammar head is reported as within this of the context head
COUNT_FIELDS: tuple[str, ...] = ("gt_hits", "dec_hits", "n_ord", "ord_rec", "m_small", "m_rec", "thin", "cross")


def c0_rows(seed: int) -> dict[str, str]:
    """Report row -> per_shape.npz row for C0 (base, occfrac of the seed, hits_8)."""
    return {"base": f"ha{seed}_sel", "oc0": f"oc{seed}", "h8": "h8_sel"}
OCC_C0_ROWS: dict = {"base": "base", "ctx": "ctx", "oc0": "oc0", "h8": "h8"}  # report row -> F3c per_shape.npz row
CHECK_SHAPE: str = "10056"  # val position 56 (the shape of the thin-count check)
CHECK_POSITION: int = 56


# ---------------------------------------------------------------------------------------------------------------------
# Heads and decoding
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class HeadPass:
    """One pass of the frozen head A over a shape: its numpy outputs and the scores ``e`` (R, 128, 6) of both heads."""

    outs: dict
    e: dict


@dataclass
class OccPass:
    """The frozen occfrac network on all rays of a shape: the scores ``e`` (R, 128, 6) and raw offsets (R, 128, 2) of the
    context head with offsets, and the cell fractions ``frac`` = sigmoid(logit) (R, 128)."""

    e: torch.Tensor
    off_raw: np.ndarray
    frac: np.ndarray | None  # None for a network without occupancy logits (hits_8, F3c-6)


@dataclass
class Models:
    head_a: object | None
    grammar: object | None
    context: object | None
    nets: dict  # other networks: name -> (model, target), run with ``run_decoder``
    occ: object | None = None  # the frozen occfrac network (F3c-5 rows: context on occfrac)
    ctx_occ: object | None = None  # ContextOffsetHead on the trunk of ``occ``
    h8: object | None = None  # the frozen hits_8 network (F3c-6 rows: context on hits_8)
    ctx_h8: object | None = None  # ContextOffsetHead on the trunk of ``h8``


@torch.no_grad()
def head_pass(head_a, grammar, context, prep, device, root=DATA_ROOT) -> HeadPass:
    """Frozen head A on all rays of a shape (``decode_with_trunk``, chunked as ``run_decoder``), and the scores of both
    CRF heads on the same rays. No gradients anywhere."""
    parts = {"sign_logits": [], "pair_logits": [], "off_raw": []}
    e_g, e_c = [], []  # e_g stays empty when there is no grammar head
    with deterministic_kernels():
        inputs = torch.as_tensor(shape_points(prep.shape_id, root), device=device)[None]
        planes = head_a.encode(inputs)
        for start in range(0, prep.ray_axis.size, EVAL_CHUNK_RAYS):
            sl = slice(start, start + EVAL_CHUNK_RAYS)
            ax_t = torch.as_tensor(prep.ray_axis[sl], device=device)[None]
            uv_t = torch.as_tensor(prep.uv[sl], device=device)[None]
            out, feats = head_a.decode_with_trunk(planes, ax_t, uv_t)
            for k in parts:
                parts[k].append(out[k][0].cpu().numpy())
            if grammar is not None:
                e_g.append(grammar(out["sign_logits"][0], out["pair_logits"][0]))
            e_c.append(context(feats[0]))
    e = {"context": torch.cat(e_c)}
    if grammar is not None:
        e["grammar"] = torch.cat(e_g)
    return HeadPass({k: np.concatenate(v, axis=0) for k, v in parts.items()}, e)


@torch.no_grad()
def occ_pass(occ, ctx_occ, prep, device, root=DATA_ROOT) -> OccPass:
    """The network on all rays of a shape (``decode_with_trunk``, chunked as ``head_pass``): the trunk features give the
    scores and raw offsets of ``ctx_occ``, the logits (dense networks only) the cell fractions. No gradients."""
    e, off, frac = [], [], []
    with deterministic_kernels():
        inputs = torch.as_tensor(shape_points(prep.shape_id, root), device=device)[None]
        planes = occ.encode(inputs)
        for start in range(0, prep.ray_axis.size, EVAL_CHUNK_RAYS):
            sl = slice(start, start + EVAL_CHUNK_RAYS)
            ax_t = torch.as_tensor(prep.ray_axis[sl], device=device)[None]
            uv_t = torch.as_tensor(prep.uv[sl], device=device)[None]
            out, feats = occ.decode_with_trunk(planes, ax_t, uv_t)
            e_o, off_o = ctx_occ(feats[0])
            e.append(e_o)
            off.append(off_o.cpu().numpy())
            if "logits" in out:
                frac.append(torch.sigmoid(out["logits"][0]).cpu().numpy())
    return OccPass(torch.cat(e), np.concatenate(off), np.concatenate(frac) if frac else None)


def offsets_from_fraction(signs: np.ndarray, pair: np.ndarray, frac: np.ndarray) -> np.ndarray:
    """Offsets (R, 128, 2), cell units, from the decoded types and the cell fractions f of the occfrac network:
    enter 1 - f; exit f; hidden wall (1 - f) / 2 and (1 + f) / 2; hidden gap f / 2 and 1 - f / 2; clipped to [0, 1].
    Empty cells (and the second slot of a single crossing) are 0. Ordered as ``decode_head_a`` reads them."""
    f = np.clip(np.asarray(frac, dtype=np.float64), 0.0, 1.0)
    sl = np.asarray(signs)[:, :-1].astype(bool)
    sr = np.asarray(signs)[:, 1:].astype(bool)
    pr = np.asarray(pair, dtype=bool)
    enter = ~sl & sr
    leave = sl & ~sr
    same = sl == sr
    wall = same & pr & ~sl
    gap = same & pr & sl
    first = np.zeros(f.shape)
    second = np.zeros(f.shape)
    first[enter] = (1.0 - f)[enter]
    first[leave] = f[leave]
    first[wall] = ((1.0 - f) / 2.0)[wall]
    second[wall] = ((1.0 + f) / 2.0)[wall]
    first[gap] = (f / 2.0)[gap]
    second[gap] = (1.0 - f / 2.0)[gap]
    return np.clip(np.stack([first, second], axis=-1), 0.0, 1.0)


def _decode_axes(signs: np.ndarray, pair: np.ndarray, offsets: np.ndarray, ray_axis: np.ndarray) -> list[RayHits]:
    """Hits of each axis from boundary signs (R, 129), pair bits (R, 128) and offsets in cell units (R, 128, 2)."""
    ray_axis = np.asarray(ray_axis)
    res = []
    for a in range(3):
        rows = np.flatnonzero(ray_axis == a)
        if rows.size == 0:
            res.append(RayHits(np.zeros(1, dtype=np.int64), np.zeros(0), np.zeros(0, dtype=bool), None))
            continue
        res.append(decode_head_a(signs[rows], pair[rows], offsets[rows], N_CELLS_A))
    return res


def _head_a_by_axis(signs: np.ndarray, pair: np.ndarray, off_raw: np.ndarray, ray_axis: np.ndarray) -> list[RayHits]:
    """Head-A hits of each axis from boundary signs (R, 129), pair bits (R, 128) and raw offsets (R, 128, 2)."""
    return _decode_axes(signs, pair, offsets_from_raw(off_raw), ray_axis)


def crf_decs(e: torch.Tensor, beta_pair: float, beta_switch: float, outs: dict, ray_axis: np.ndarray) -> list[RayHits]:
    """Viterbi of a CRF head (``viterbi_types``) and the head-A decoder with the offsets of the frozen head A."""
    signs, pair = viterbi_types(e, float(beta_pair), float(beta_switch))
    return _head_a_by_axis(signs.cpu().numpy(), pair.cpu().numpy(), outs["off_raw"], ray_axis)


def occ_decs(occp: OccPass, source: str, beta_pair: float, beta_switch: float, ray_axis: np.ndarray) -> list[RayHits]:
    """Viterbi of ``ctx_occ`` and the offsets of its source: "learned" (the raw offsets of the head) or "fraction"
    (``offsets_from_fraction`` of the frozen occfrac network)."""
    signs, pair = viterbi_types(occp.e, float(beta_pair), float(beta_switch))
    signs, pair = signs.cpu().numpy(), pair.cpu().numpy()
    if source == "learned":
        offsets = offsets_from_raw(occp.off_raw)
    elif source == "fraction":
        if occp.frac is None:
            raise ValueError("offset source fraction needs the occupancy logits of a dense network (not hits_8)")
        offsets = offsets_from_fraction(signs, pair, occp.frac)
    else:
        raise ValueError(f"offset source must be one of {OFFSET_SOURCES}, got {source!r}")
    return _decode_axes(signs, pair, offsets, ray_axis)


def row_decs(row: p2l.RRow, hp: HeadPass | None, ray_axis: np.ndarray, net_outs: dict, nets: dict,
             trunk: dict | None = None) -> list[RayHits]:
    """The decoding of one row: a CRF head (row.net is its name), a context head on a frozen trunk (row.net == OCC_CRF
    or H8_CRF, its source in the setting; ``trunk`` holds its OccPass), the frozen head A (row.net == HEAD_NET), or
    another network (its outputs in ``net_outs``, decoded by ``decode_by_axis`` with its target)."""
    if row.net in HEADS:
        return crf_decs(hp.e[row.net], row.setting["beta_pair"], row.setting["beta_switch"], hp.outs, ray_axis)
    if row.net in (OCC_CRF, H8_CRF):
        return occ_decs(trunk[row.net], row.setting["source"], row.setting["beta_pair"], row.setting["beta_switch"],
                        ray_axis)
    if is_head_a(row.net):
        return decode_by_axis("head_a", hp.outs, ray_axis, row.setting)
    return decode_by_axis(nets[row.net][1], net_outs[row.net], ray_axis, row.setting)


# ---------------------------------------------------------------------------------------------------------------------
# Scoring: one shape, every row, through p2l_thin's per-row job
# ---------------------------------------------------------------------------------------------------------------------


def score_arrays(decs: list[list[RayHits]], gt_sub: list, thick: list) -> dict:
    """Counts of every row of one shape (arrays with the row first), summed over the three axes. The per-(row, axis) job
    is ``p2l_thin._job_report``, run in a fork pool as ``p2l_thin.score_shapes`` does."""
    n = len(decs)
    p2l._JOB.clear()
    p2l._JOB.update(decs=decs, gt=gt_sub, thick=thick)
    jobs = [(r, a) for r in range(n) for a in range(3)]
    with mp.get_context("fork").Pool(min(p2l.POOL_SIZE, len(jobs))) as pool:
        res = pool.map(p2l._job_report, jobs, chunksize=1)
    p2l._JOB.clear()
    out = {k: np.zeros(n, dtype=np.int64) for k in ("gt_hits", "dec_hits", "n_ord", "ord_rec", "m_small", "m_rec")}
    out["thin"] = np.zeros((n, 3, 2, len(p2l.COUNT_KEYS)), dtype=np.int64)
    out["cross"] = np.zeros((n, len(p2l.CROSS_LABELS), 2, 2), dtype=np.int64)
    for (r, _a), part in zip(jobs, res):
        for k in ("gt_hits", "dec_hits", "n_ord", "ord_rec", "m_small", "m_rec"):
            out[k][r] += part[k]
        out["thin"][r] += part["thin"]
        out["cross"][r] += part["cross"]
    return out


def score_over_shapes(ids: list[str], rows: list[p2l.RRow], models: Models, device, root=DATA_ROOT) -> dict:
    """Per-shape counts of every row: arrays (n_shapes, n_rows, ...). One head-A pass per shape serves the base row and
    both CRF heads; the other networks run once each per shape."""
    acc: dict[str, list] = {k: [] for k in COUNT_FIELDS}
    for sid in ids:
        t0 = time.perf_counter()
        prep = prepare_all(sid, root)
        hp = head_pass(models.head_a, models.grammar, models.context, prep, device, root) if models.head_a is not None else None
        trunk = {}  # F3c-5 / F3c-6: one pass of each frozen trunk that has a context head
        if models.ctx_occ is not None:
            trunk[OCC_CRF] = occ_pass(models.occ, models.ctx_occ, prep, device, root)
        if models.ctx_h8 is not None:
            trunk[H8_CRF] = occ_pass(models.h8, models.ctx_h8, prep, device, root)
        needed = {r.net for r in rows if r.net not in HEADS and r.net not in trunk and not is_head_a(r.net)}
        net_outs = {name: run_decoder(models.nets[name][0], prep, device, root=root) for name in needed}
        thick = [local_thickness(prep.gt_sub[a]) for a in range(3)]
        decs = [row_decs(r, hp, prep.ray_axis, net_outs, models.nets, trunk) for r in rows]
        per = score_arrays(decs, prep.gt_sub, thick)
        for k in COUNT_FIELDS:
            acc[k].append(per[k])
        clear_prepared_cache()
        del hp, trunk, net_outs, decs
        print(f"  shape {len(acc['gt_hits'])} ({sid}): {time.perf_counter() - t0:.1f} s", flush=True)
    return {k: np.stack(v) for k, v in acc.items()}


def _tot(counts: dict, i: int) -> dict:
    """The summed totals of row i over the shapes, in the form ``p2l_thin._record`` reads."""
    thin = counts["thin"][:, i].sum(axis=0)  # (3, 2, 5): tolerance, bin, count
    return {"gt_hits": int(counts["gt_hits"][:, i].sum()), "dec_hits": int(counts["dec_hits"][:, i].sum()),
            "n_ord": int(counts["n_ord"][:, i].sum()), "ord_rec": int(counts["ord_rec"][:, i].sum()),
            "thin": {tn: {k: thin[t, :, j].astype(np.int64) for j, k in enumerate(p2l.COUNT_KEYS)}
                     for t, tn in enumerate(p2l.TOL_NAMES)}}


def pooled_f(thin_counts: dict) -> float:
    """F-score at one tolerance of the thin features pooled over the bins [0,2) (summed counts)."""
    vec = [int(np.sum(thin_counts[k])) for k in p2l.COUNT_KEYS]
    return p2l._f_of(vec)["f_score"]


def record_of(cand: dict, tot: dict) -> dict:
    """``p2l_thin._record`` plus the pooled F-score at h/2 that the F3c selection reads."""
    rec = p2l._record(cand, tot)
    rec["head"] = cand["head"]
    rec["f_pool_h2"] = pooled_f(tot["thin"]["h/2"])
    return rec


def cand_row(cand: dict) -> p2l.RRow:
    return p2l.RRow(cand["name"], cand["name"], cand["net"], cand["setting"], cand["role"])


def make_scorer(ids: list[str], models: Models, device, root=DATA_ROOT):
    """``run(cands)``: one record per candidate (in order) over the shapes ``ids``."""

    def run(cands: list[dict]) -> list[dict]:
        rows = [cand_row(c) for c in cands]
        counts = score_over_shapes(ids, rows, models, device, root)
        return [record_of(c, _tot(counts, i)) for i, c in enumerate(cands)]

    return run


# ---------------------------------------------------------------------------------------------------------------------
# Tuning: candidates, selection, one extension
# ---------------------------------------------------------------------------------------------------------------------


def crf_cand(head: str, beta_pair: float, beta_switch: float, role: str, source: str | None = None) -> dict:
    """A candidate of a head; ``source`` (F3c-5 only) is the offset source of ``ctx_occ`` and goes into its setting."""
    setting = {"beta_pair": float(beta_pair), "beta_switch": float(beta_switch)}
    label = head
    if source is not None:
        setting["source"] = source
        label = f"{head} {source}"
    return {"name": f"{label} beta_pair={beta_pair:g}, beta_switch={beta_switch:g}", "head": head, "net": head,
            "role": role, "params": dict(setting), "setting": setting, "is_current": False}


def crf_grid(head: str, sources: tuple = (None,)) -> list[dict]:
    return [crf_cand(head, bp, bs, "grid", src) for src in sources
            for bp, bs in product(BETA_PAIR_GRID, BETA_SWITCH_GRID)]


def crf_extension(head: str, params: dict, sources: tuple = (None,)) -> list[dict]:
    """The one-time extension for a selection on an edge: the new candidates only (the extended axes crossed with all
    values of the other axis, for every offset source). Empty if the selection is not on an edge that can be extended."""
    axes = {"beta_pair": list(BETA_PAIR_GRID), "beta_switch": list(BETA_SWITCH_GRID)}
    changed = False
    for name, direction, new in EXT_RULES:
        vals = axes[name]
        if direction == "down" and np.isclose(params[name], min(vals)):
            axes[name] = [new] + vals
            changed = True
        elif direction == "up" and np.isclose(params[name], max(vals)):
            axes[name] = vals + [new]
            changed = True
    if not changed:
        return []
    existing = {c["name"] for c in crf_grid(head, sources)}
    out = []
    for src in sources:
        for bp, bs in product(axes["beta_pair"], axes["beta_switch"]):
            c = crf_cand(head, bp, bs, "ext", src)
            if c["name"] not in existing:
                out.append(c)
                existing.add(c["name"])
    return out


def select_f3c(records: list[dict], base_ord: float) -> dict | None:
    """Among the records in the ratio band with ordinary recall >= base_ord - BASE_ORD_SLACK, the highest pooled F at
    h/2; ties to the first in order. None if nothing qualifies."""
    limit = base_ord - BASE_ORD_SLACK
    ok = [r for r in records if r["in_band"] and r["ord_recall"] >= limit - 1e-12]
    if not ok:
        return None
    best = ok[0]
    for r in ok[1:]:
        if r["f_pool_h2"] > best["f_pool_h2"]:  # strict: ties keep the first in order
            best = r
    return best


CASE_CRITERION: str = "criterion"  # the selection meets the full criterion (ratio band, ordinary recall, F at h/2)
CASE_BAND: str = "band_fallback"  # F3c-5 fallback: nothing meets the criterion; the band only, the highest F at h/2
CASE_DEFAULT: str = "default"  # nothing in the ratio band: betas (0, 0) with the learned offsets (or head-A default)


def select_band_f(records: list[dict]) -> dict | None:
    """F3c-5 fallback: among the records in the ratio band, without the ordinary-recall limit, the highest pooled F at
    h/2; ties to the first in order. None if no record is in the band."""
    ok = [r for r in records if r["in_band"]]
    if not ok:
        return None
    best = ok[0]
    for r in ok[1:]:
        if r["f_pool_h2"] > best["f_pool_h2"]:  # strict: ties keep the first in order
            best = r
    return best


def select_with_case(records: list[dict], base_ord: float, fallback: bool) -> tuple[dict | None, str]:
    """The full criterion first; with ``fallback`` (occfrac only) the band-only selection if that finds nothing; else
    the default. Returns the record (or None) and the case that applied."""
    sel = select_f3c(records, base_ord)
    if sel is not None:
        return sel, CASE_CRITERION
    if fallback:
        sel = select_band_f(records)
        if sel is not None:
            return sel, CASE_BAND
    return None, CASE_DEFAULT


def first_pass(grid_recs: list[dict], base_ord: float, head: str, sources: tuple = (None,),
               fallback: bool = False) -> tuple[dict | None, list[dict], str]:
    """The selection on the grid and, if it lies on an edge, the extension candidates of this head; and the case."""
    sel, case = select_with_case(grid_recs, base_ord, fallback)
    ext = [] if sel is None else crf_extension(head, sel["params"], sources)
    return sel, ext, case


def final_pass(grid_recs: list[dict], ext_recs: list[dict], base_ord: float, sel1: dict | None,
               ext: list[dict], case1: str = CASE_DEFAULT, fallback: bool = False) -> dict:
    """The final selection: the first one if there is no extension, else the selection again on the union (the full
    criterion first, then the fallback if ``fallback``)."""
    if sel1 is None:
        return {"selected": None, "case": CASE_DEFAULT, "extended": False, "extension": [], "records": grid_recs}
    if not ext:
        return {"selected": sel1, "case": case1, "extended": False, "extension": [], "records": grid_recs}
    recs = grid_recs + ext_recs
    sel, case = select_with_case(recs, base_ord, fallback)
    return {"selected": sel, "case": case, "extended": True, "extension": [c["name"] for c in ext], "records": recs}


def select_groups(base_cand: dict, groups: dict, run, fallback: bool = False) -> dict:
    """``groups``: head name -> its offset sources (``(None,)`` for the head-A heads). Each head is selected on its own
    candidates (all sources together); the base row and the grids in one pass, the extensions (if any) in a second.
    ``fallback`` (F3c-5, occfrac only) enables the band-only selection when the criterion finds nothing."""
    grids = {h: crf_grid(h, srcs) for h, srcs in groups.items()}
    recs = run([base_cand] + [c for h in groups for c in grids[h]])
    base_rec = recs[0]
    base_ord = base_rec["ord_recall"]
    by_head = {h: [r for r in recs[1:] if r["head"] == h] for h in groups}
    first = {h: first_pass(by_head[h], base_ord, h, groups[h], fallback) for h in groups}
    ext_all = [c for h in groups for c in first[h][1]]
    ext_recs = run(ext_all) if ext_all else []
    heads = {}
    for h in groups:
        ext_h = [r for r in ext_recs if r["head"] == h]
        heads[h] = final_pass(by_head[h], ext_h, base_ord, first[h][0], first[h][1], first[h][2], fallback)
    return {"base": base_rec, "base_ord": base_ord, "heads": heads}


def select_all(base_setting: dict, run) -> dict:
    """Both heads of the head-A run: the base row (head A s0) and the grids in one pass; the extensions (if any) in a
    second pass over the shapes."""
    base = {"name": "base", "head": "base", "net": HEAD_NET, "role": "base", "params": {},
            "setting": dict(base_setting), "is_current": True}
    return select_groups(base, {h: (None,) for h in HEADS}, run)


def choose_checkpoint(records: list[dict], head: str, exists=lambda it: True) -> tuple[int, float]:
    """The saved iteration with the lowest NLL of ``head`` among the tuning records (the first on a tie)."""
    key = f"tune_nll_{head}"
    best = None
    for r in records:
        it = int(r["iteration"])
        if not exists(it):
            continue
        v = float(r[key])
        if best is None or v < best[1]:
            best = (it, v)
    if best is None:
        raise ValueError(f"no tuning record of {head} with a saved checkpoint")
    return best


def read_tune_log(run_dir: Path) -> list[dict]:
    lines = (run_dir / "tune.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(x) for x in lines if x.strip()]


# ---------------------------------------------------------------------------------------------------------------------
# Loading the frozen head A and the heads
# ---------------------------------------------------------------------------------------------------------------------


def head_a_path(seed: int = 0) -> Path:
    return p2l.report_networks()[head_net(seed)][0] / f"model_it{p2l.ITER}.pt"


def load_head_a(device, seed: int = 0):
    path = head_a_path(seed)
    model, _blob = load_trained(path, device, "head_a")
    return model, path


def load_crf(path: Path, head: str, device):
    blob = torch.load(path, map_location=device, weights_only=False)
    cls, key = HEAD_MODULES[head]
    mod = cls()
    mod.load_state_dict(blob[key])
    mod.to(device).eval()
    return mod, blob


def check_frozen(head_a, blob: dict, head_path: Path, what: str) -> None:
    """The blob was trained on this frozen head A (same checkpoint file, same state hash)."""
    if Path(blob["head_a_checkpoint"]).expanduser().resolve() != head_path.resolve():
        raise ValueError(f"{what}: trained on {blob['head_a_checkpoint']}, not on {head_path}")
    if f3c_train.state_hash(head_a) != blob["head_a_sha256"]:
        raise ValueError(f"{what}: the state hash of the frozen head A differs from the training run")


def base_setting() -> dict:
    s = json.loads(P2L_SELECTED.read_text(encoding="utf-8"))["head_a"]
    return {"kappa": float(s["kappa"]), "thr_pair": float(s["thr_pair"])}


# ---------------------------------------------------------------------------------------------------------------------
# The report: rule, descriptive tables, C0
# ---------------------------------------------------------------------------------------------------------------------


def evaluate_f3c_rule(v: dict) -> dict:
    """E1 and E2 of F3c from the numbers of the report: F02_ctx, F02_base, ci_lo (lower end of the 95 % paired bootstrap
    of F[0,2) context - base), F01_ctx, F01_base, F12_ctx, ord_ctx, ord_occ (ordinary recall at 0.002), ratio_ctx
    (decoded/GT of the context head). Every condition is listed with its value and verdict."""
    d02 = round(v["F02_ctx"] - v["F02_base"], 12)  # rounded: a difference of exactly a threshold is not lost to float error
    d01 = round(v["F01_ctx"] - v["F01_base"], 12)
    dord = round(v["ord_ctx"] - v["ord_occ"], 12)
    conds = [
        {"name": "F[0,2) context - base >= 0.02", "value": d02, "threshold": E1_F02_GAIN,
         "ok": bool(d02 >= E1_F02_GAIN)},
        {"name": "95 % paired bootstrap interval of F[0,2) context - base entirely above 0", "value": v["ci_lo"],
         "threshold": 0.0, "ok": bool(v["ci_lo"] > 0)},
        {"name": "F[0,1) context - base >= -0.01", "value": d01, "threshold": -E1_F01_SLACK,
         "ok": bool(d01 >= -E1_F01_SLACK)},
        {"name": "ordinary recall context - occfrac s0 >= -0.02", "value": dord, "threshold": -E1_ORD_SLACK,
         "ok": bool(dord >= -E1_ORD_SLACK)},
        {"name": "decoded/GT context in [0.8, 1.25]", "value": v["ratio_ctx"],
         "threshold": f"[{RATIO_BAND[0]}, {RATIO_BAND[1]}]",
         "ok": bool(RATIO_BAND[0] <= v["ratio_ctx"] <= RATIO_BAND[1])},
    ]
    e1 = all(c["ok"] for c in conds)
    e2 = {"name": "F[1,2) context >= 0.10", "value": v["F12_ctx"], "threshold": E2_F12_MIN,
          "ok": bool(v["F12_ctx"] >= E2_F12_MIN)}
    return {"conditions": conds, "E1": bool(e1), "E2": e2}


def c0_check(counts: dict, rows: list[p2l.RRow], ids: list[str], seed: int = 0, ref_path: Path = P2L_PER_SHAPE,
             mapping: dict | None = None) -> dict:
    """C0: the rows base, oc0 and h8 against ``results/p2l/per_shape.npz`` (ha0_sel, oc0, h8_sel), every count array,
    shape by shape, over the shapes run. ``ref_path`` and ``mapping`` (report row -> reference row) override them for the
    occfrac report (F3c-5, against ``results/f3c/per_shape.npz``). Returns the mismatching shapes per field."""
    ref = np.load(ref_path)
    n = len(ids)
    out = {"n_shapes": n, "ok": True, "rows": []}
    ref_shapes = [str(s) for s in ref["shapes"][:n]]
    if ref_shapes != list(ids):
        out["ok"] = False
        out["shapes_match"] = False
        return out
    out["shapes_match"] = True
    names = [str(x) for x in ref["rows"]]
    idx = {r.key: i for i, r in enumerate(rows)}
    for key, ref_name in (c0_rows(seed) if mapping is None else mapping).items():
        i, j = idx[key], names.index(ref_name)
        mism = {}
        for field in COUNT_FIELDS:
            a = counts[field][:, i]
            b = ref[field][:n, j]
            bad = [ids[s] for s in range(n) if not np.array_equal(a[s], b[s])]
            mism[field] = bad
            out["ok"] = out["ok"] and not bad
        out["rows"].append({"key": key, "ref": ref_name, "mismatch": mism})
    return out


def build_report(counts: dict, rows: list[p2l.RRow], ids: list[str], sel: dict, run_seconds: float, device: str,
                 c0: dict) -> dict:
    idx = {r.key: i for i, r in enumerate(rows)}
    n = len(ids)
    summ = {r.key: {tn: p2l._row_summary(counts["thin"], counts["gt_hits"], counts["dec_hits"], counts["n_ord"],
                                         counts["ord_rec"], idx[r.key], t_i)
                    for t_i, tn in enumerate(p2l.TOL_NAMES)} for r in rows}
    W = p2l.boot_weights(n, p2l.BOOT_B, p2l.BOOT_SEED)

    def X(key: str, bins: tuple) -> np.ndarray:
        return counts["thin"][:, idx[key], p2l.I_HALF][:, list(bins), :].sum(axis=1)

    def F(key: str, b: str) -> float:
        return summ[key]["h/2"]["prf"][b]["f_score"]

    ci = p2l.paired_boot(W, X("ctx", (0, 1)), X("base", (0, 1)), "diff")
    rule = evaluate_f3c_rule({
        "F02_ctx": F("ctx", "pool"), "F02_base": F("base", "pool"), "ci_lo": ci["ci95"][0],
        "F01_ctx": F("ctx", "bin0"), "F01_base": F("base", "bin0"), "F12_ctx": F("ctx", "bin1"),
        "ord_ctx": summ["ctx"]["h/2"]["ord_recall"], "ord_occ": summ["oc0"]["h/2"]["ord_recall"],
        "ratio_ctx": summ["ctx"]["h/2"]["decoded_gt"]})
    boot = {"F[0,2) context - base": ci}
    for net, lab in (("ctx", "context"), ("gr", "grammar")):
        for ref, rl in (("base", "base"), ("h8", "hits_8")):
            for bins, bl in (((0,), "[0,1)"), ((1,), "[1,2)"), ((0, 1), "[0,2)")):
                boot[f"F{bl} {lab} - {rl}"] = p2l.paired_boot(W, X(net, bins), X(ref, bins), "diff")
    conc = {r.key: p2l.concentration(counts["thin"], idx[r.key]) for r in rows}
    cross = {r.key: p2l._cross_entry(counts["cross"][:, idx[r.key]].sum(axis=0)) for r in rows}
    check = None
    if n > CHECK_POSITION and ids[CHECK_POSITION] == CHECK_SHAPE:
        check = {r.key: {tn: {b: {k: int(v) for k, v in zip(p2l.COUNT_KEYS, counts["thin"][CHECK_POSITION, idx[r.key], t_i, bi])}
                              for b, bi in (("bin0", 0), ("bin1", 1))}
                         for t_i, tn in enumerate(p2l.TOL_NAMES)} for r in rows}
    return {"summary": summ, "rule": rule, "bootstrap": boot, "concentration": conc, "cross": cross, "c0": c0,
            "check_shape": check, "run_seconds": run_seconds, "device": device, "n_shapes": n,
            "shapes_ok": ids[CHECK_POSITION] == CHECK_SHAPE if n > CHECK_POSITION else None}


def _verdict(ok: bool) -> str:
    return "ok" if ok else "FAIL"


def _descriptive_lines(doc: dict, rows: list[p2l.RRow]) -> list[str]:
    """The descriptive tables of a report (main table, bootstrap, concentration, in-cell and across, shape check)."""
    fm = p2l._fmt
    L: list[str] = []
    L += ["## Main table, all rays", ""]
    L += p2l._table("Thin features at h/2", rows, doc["summary"], "h/2")
    L += p2l._table("Thin features at 0.002", rows, doc["summary"], "0.002")
    L += p2l._table("Thin features at h", rows, doc["summary"], "h")
    L += ["## 5a. Paired bootstrap (F, difference), 95 % percentile interval", "",
          "| comparison | point | 2.5 % | 97.5 % | NaN resamples |", "|---|---|---|---|---|"]
    for name, b in doc["bootstrap"].items():
        L.append(f"| {name} | {fm(b['point'])} | {fm(b['ci95'][0])} | {fm(b['ci95'][1])} | {b['n_nan']} |")
    L += ["", "## 5b. Concentration (h/2, bin [0,1))", "",
          "| row | share top 1 | top 2 | top 5 | top 10 | F all | F without top 5 by GT | F without top 10 by GT | "
          "per-shape F median | per-shape F mean | shapes >= 100 GT |", "|" + "---|" * 11]
    for r in rows:
        cc = doc["concentration"][r.key]
        sh = cc["share_top"]
        L.append(f"| {r.label} | {p2l._pct(sh['1'])} | {p2l._pct(sh['2'])} | {p2l._pct(sh['5'])} | "
                 f"{p2l._pct(sh['10'])} | {fm(cc['F_all'])} | {fm(cc['F_without_top_gt']['5'])} | "
                 f"{fm(cc['F_without_top_gt']['10'])} | {fm(cc['per_shape_F_median'])} | "
                 f"{fm(cc['per_shape_F_mean'])} | {cc['n_shapes_min_gt']} |")
    L += ["", "## 5c. Recall at h/2 of thin walls and gaps, in one cell against across a cell boundary", "",
          "| row | L/h bin | GT in one cell | recall in one cell | GT across | recall across |", "|---|---|---|---|---|---|"]
    for r in rows:
        for b, lab in enumerate(p2l.CROSS_LABELS):
            cr = doc["cross"][r.key][b]
            L.append(f"| {r.label} | {lab} | {cr['in_n']} | {fm(cr['in_recall'])} | {cr['across_n']} | "
                     f"{fm(cr['across_recall'])} |")
    L += ["", f"## Shape {CHECK_SHAPE} (val position {CHECK_POSITION}): thin counts at h/2 and at 0.002 and h", ""]
    if doc["check_shape"] is None:
        L.append("Not in the shapes run.")
    else:
        L += ["| row | tolerance | bin | n_gt | n_gt_recalled | n_dec | n_dec_correct | n_dec_ignored |",
              "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            for tn in p2l.TOL_NAMES:
                for b in ("bin0", "bin1"):
                    c = doc["check_shape"][r.key][tn][b]
                    L.append(f"| {r.label} | {tn} | {'[0,1)' if b == 'bin0' else '[1,2)'} | {c['n_gt']} | "
                             f"{c['n_gt_recalled']} | {c['n_dec']} | {c['n_dec_correct']} | {c['n_dec_ignored']} |")
    return L


def to_markdown_report(doc: dict, rows: list[p2l.RRow], sel: dict) -> str:
    fm = p2l._fmt
    L = ["# F3c-3 evaluation: CRF heads on val 0-199, and the rule of F3c", "",
         f"Shapes {doc['n_shapes']} (val positions {EVAL_START}-{EVAL_STOP - 1}); all 3 x 128^2 rays per shape; frozen "
         f"head A s{doc['head_seed']} at iteration {p2l.ITER}. Device {doc['device']}. Code HEAD {p2l._git_head()}. Run time "
         f"{doc['run_seconds']:.0f} s. Bootstrap: {p2l.BOOT_B} paired resamples, seed {p2l.BOOT_SEED}.", "",
         "## Heads", "",
         f"- base: head A s{doc['head_seed']}, {json.dumps(sel['base']['setting'])}, "
         f"`{head_a_path(doc['head_seed']).as_posix()}`",
         f"- context: iteration {sel['context']['iteration']} (tune NLL {fm(sel['context']['tune_nll'])}), "
         f"beta_pair {sel['context']['beta_pair']:g}, beta_switch {sel['context']['beta_switch']:g}"
         f"{' (default, nothing qualified)' if sel['context']['kept_default'] else ''}, "
         f"`{sel['context']['checkpoint']}`",
         f"- grammar: iteration {sel['grammar']['iteration']} (tune NLL {fm(sel['grammar']['tune_nll'])}), "
         f"beta_pair {sel['grammar']['beta_pair']:g}, beta_switch {sel['grammar']['beta_switch']:g}"
         f"{' (default, nothing qualified)' if sel['grammar']['kept_default'] else ''}, "
         f"`{sel['grammar']['checkpoint']}`", "",
         "## C0: the base, occfrac s0 and hits_8 rows against results/p2l/per_shape.npz", ""]
    c0 = doc["c0"]
    L.append(f"Status: {'PASS' if c0['ok'] else 'FAIL'}. Shapes compared: {c0['n_shapes']}, shape ids equal: "
             f"{c0.get('shapes_match')}. Mismatching shapes per field (empty = exact):")
    L += ["", "| row | reference row | " + " | ".join(COUNT_FIELDS) + " |", "|" + "---|" * (2 + len(COUNT_FIELDS))]
    for rr in c0["rows"]:
        L.append(f"| {rr['key']} | {rr['ref']} | " + " | ".join(
            (str(len(rr['mismatch'][f])) if rr["mismatch"][f] else "0") for f in COUNT_FIELDS) + " |")
    rule = doc["rule"]
    L += ["", "## Rule E1 (context head, F at h/2, summed counts)", "",
          "| condition | value | threshold | verdict |", "|---|---|---|---|"]
    for c in rule["conditions"]:
        thr = c["threshold"] if isinstance(c["threshold"], str) else fm(c["threshold"])
        L.append(f"| {c['name']} | {fm(c['value'])} | {thr} | {_verdict(c['ok'])} |")
    L += ["", f"**E1 {'HOLDS' if rule['E1'] else 'FAILS'}**.", "",
          f"## Rule E2\n\nF[1,2) context = {fm(rule['E2']['value'])} (>= {E2_F12_MIN}): {_verdict(rule['E2']['ok'])}. "
          f"**E2 {'HOLDS' if rule['E2']['ok'] else 'FAILS'}**.", "",
          "## Grammar head (no verdict)", "",
          f"- F[0,2) grammar = {fm(doc['summary']['gr']['h/2']['prf']['pool']['f_score'])}; context = "
          f"{fm(doc['summary']['ctx']['h/2']['prf']['pool']['f_score'])}; within {SIMILAR_F02} of the context head: "
          f"{'yes' if abs(doc['summary']['gr']['h/2']['prf']['pool']['f_score'] - doc['summary']['ctx']['h/2']['prf']['pool']['f_score']) <= SIMILAR_F02 else 'no'}",
          f"- decoded/GT grammar {fm(doc['summary']['gr']['h/2']['decoded_gt'], 3)}, ordinary recall at 0.002 "
          f"{fm(doc['summary']['gr']['h/2']['ord_recall'])}", ""]
    L += _descriptive_lines(doc, rows)
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------------------------
# F3c-5: the context head on the occfrac trunk. Rule D, report and command
# ---------------------------------------------------------------------------------------------------------------------

OCC_D_OWN: float = 0.02  # D = F[0,2) at h/2 of context on head A minus context on occfrac: "own contribution" from this
OCC_RULE_LABEL: str = "context head A - context occfrac"


def evaluate_occ_rule(d: float, ci95) -> str:
    """The rule of F3c-5. D = F[0,2) at h/2 of context on head A minus context on occfrac; ci95 its 95 % paired-bootstrap
    interval. "own contribution" iff D >= 0.02 and the interval is entirely above 0; "not needed" iff D < 0.02 and the
    interval is not entirely above 0; otherwise "undecided". Values rounded to 12 digits (a border is not lost to float
    error)."""
    d = round(float(d), 12)
    lo = round(float(ci95[0]), 12)
    above = lo > 0.0
    if d >= OCC_D_OWN and above:
        return "own contribution"
    if d < OCC_D_OWN and not above:
        return "not needed"
    return "undecided"


def build_report_occ(counts: dict, rows: list[p2l.RRow], ids: list[str], run_seconds: float, device: str,
                     c0: dict) -> dict:
    """The numbers of the occfrac report: summaries of the rows, the bootstrap of context on head A minus context on
    occfrac (F[0,1), F[1,2), F[0,2)), rule D, the ratio band and ordinary recall of context on occfrac."""
    idx = {r.key: i for i, r in enumerate(rows)}
    n = len(ids)
    summ = {r.key: {tn: p2l._row_summary(counts["thin"], counts["gt_hits"], counts["dec_hits"], counts["n_ord"],
                                         counts["ord_rec"], idx[r.key], t_i)
                    for t_i, tn in enumerate(p2l.TOL_NAMES)} for r in rows}
    W = p2l.boot_weights(n, p2l.BOOT_B, p2l.BOOT_SEED)

    def X(key: str, bins: tuple) -> np.ndarray:
        return counts["thin"][:, idx[key], p2l.I_HALF][:, list(bins), :].sum(axis=1)

    boot = {}
    for bins, bl in (((0,), "[0,1)"), ((1,), "[1,2)"), ((0, 1), "[0,2)")):
        boot[f"F{bl} {OCC_RULE_LABEL}"] = p2l.paired_boot(W, X("ctx", bins), X("ctxo", bins), "diff")
    ci = boot[f"F[0,2) {OCC_RULE_LABEL}"]
    d = summ["ctx"]["h/2"]["prf"]["pool"]["f_score"] - summ["ctxo"]["h/2"]["prf"]["pool"]["f_score"]
    ratio = summ["ctxo"]["h/2"]["decoded_gt"]
    rule = {"D": d, "ci95": ci["ci95"], "ci_entirely_above_0": bool(ci["ci95"][0] > 0),
            "verdict": evaluate_occ_rule(d, ci["ci95"]), "ratio_ctxo": ratio,
            "ratio_in_band": bool(RATIO_BAND[0] <= ratio <= RATIO_BAND[1]),
            "ord_ctxo": summ["ctxo"]["h/2"]["ord_recall"], "ord_occ": summ["oc0"]["h/2"]["ord_recall"]}
    rule["ord_diff"] = rule["ord_ctxo"] - rule["ord_occ"]
    conc = {r.key: p2l.concentration(counts["thin"], idx[r.key]) for r in rows}
    cross = {r.key: p2l._cross_entry(counts["cross"][:, idx[r.key]].sum(axis=0)) for r in rows}
    check = None
    if n > CHECK_POSITION and ids[CHECK_POSITION] == CHECK_SHAPE:
        check = {r.key: {tn: {b: {k: int(v) for k, v in zip(p2l.COUNT_KEYS, counts["thin"][CHECK_POSITION, idx[r.key], t_i, bi])}
                              for b, bi in (("bin0", 0), ("bin1", 1))}
                         for t_i, tn in enumerate(p2l.TOL_NAMES)} for r in rows}
    return {"summary": summ, "rule": rule, "bootstrap": boot, "concentration": conc, "cross": cross, "c0": c0,
            "check_shape": check, "run_seconds": run_seconds, "device": device, "n_shapes": n,
            "shapes_ok": ids[CHECK_POSITION] == CHECK_SHAPE if n > CHECK_POSITION else None}


def to_markdown_occ_report(doc: dict, rows: list[p2l.RRow], sel_occ: dict, sel_ha: dict) -> str:
    fm = p2l._fmt
    rule = doc["rule"]
    c0 = doc["c0"]
    L = ["# F3c-5 evaluation: the context head on the occfrac trunk, and the rule of F3c-5", "",
         f"Shapes {doc['n_shapes']} (val positions {EVAL_START}-{EVAL_STOP - 1}); all 3 x 128^2 rays per shape. Frozen "
         f"occfrac s0 and head A s0, both at iteration {p2l.ITER}. Device {doc['device']}. Code HEAD {p2l._git_head()}. "
         f"Run time {doc['run_seconds']:.0f} s. Bootstrap: {p2l.BOOT_B} paired resamples, seed {p2l.BOOT_SEED}.", "",
         "## Rows", "",
         f"- base: head A s0, {json.dumps(sel_ha['base']['setting'])} (selected.json of F3c)",
         f"- context on head A: iteration {sel_ha['context']['iteration']}, beta_pair {sel_ha['context']['beta_pair']:g}, "
         f"beta_switch {sel_ha['context']['beta_switch']:g}, `{sel_ha['context']['checkpoint']}` (selected.json of F3c)",
         f"- context on occfrac: iteration {sel_occ['context']['iteration']} (tune NLL "
         f"{fm(sel_occ['context']['tune_nll'])}), offset source {sel_occ['context']['offset_source']}, beta_pair "
         f"{sel_occ['context']['beta_pair']:g}, beta_switch {sel_occ['context']['beta_switch']:g}"
         f"{' (default, nothing qualified)' if sel_occ['context']['kept_default'] else ''}, "
         f"`{sel_occ['context']['checkpoint']}`",
         "- occfrac s0 binarize: the reference of the ordinary recall", "",
         "## C0: the occfrac, base, context on head A and hits_8 rows against results/f3c/per_shape.npz", "",
         f"Status: {'PASS' if c0['ok'] else 'FAIL'}. Shapes compared: {c0['n_shapes']}, shape ids equal: "
         f"{c0.get('shapes_match')}. Mismatching shapes per field (empty = exact):", "",
         "| row | reference row | " + " | ".join(COUNT_FIELDS) + " |", "|" + "---|" * (2 + len(COUNT_FIELDS))]
    for rr in c0["rows"]:
        L.append(f"| {rr['key']} | {rr['ref']} | " + " | ".join(
            (str(len(rr['mismatch'][f])) if rr["mismatch"][f] else "0") for f in COUNT_FIELDS) + " |")
    L += ["", "## Rule F3c-5", "",
          f"D = {OCC_RULE_LABEL} at h/2 = {fm(rule['D'])} (own contribution: D >= {OCC_D_OWN} and the interval entirely "
          f"above 0; not needed: D < {OCC_D_OWN} and the interval not entirely above 0).", "",
          f"95 % paired bootstrap interval of D: [{fm(rule['ci95'][0])}, {fm(rule['ci95'][1])}]; entirely above 0: "
          f"{'yes' if rule['ci_entirely_above_0'] else 'no'}.",
          "", f"**Verdict: {rule['verdict']}**", "",
          f"Context on occfrac: decoded/GT {fm(rule['ratio_ctxo'], 3)}, in the band [{RATIO_BAND[0]}, {RATIO_BAND[1]}]: "
          f"{'yes' if rule['ratio_in_band'] else 'no'}. Ordinary recall at h/2: "
          f"{fm(rule['ord_ctxo'])} against occfrac binarize {fm(rule['ord_occ'])} (difference {fm(rule['ord_diff'])}).", ""]
    L += ["## Paired bootstrap of context head A minus context occfrac (F, difference), 95 % interval", "",
          "| comparison | point | 2.5 % | 97.5 % | NaN resamples |", "|---|---|---|---|---|"]
    for name, b in doc["bootstrap"].items():
        L.append(f"| {name} | {fm(b['point'])} | {fm(b['ci95'][0])} | {fm(b['ci95'][1])} | {b['n_nan']} |")
    L += ["", "## Descriptive tables", ""]
    L += _descriptive_lines(doc, rows)
    return "\n".join(L) + "\n"


def cmd_report_occ(args) -> int:
    """``report --frozen occfrac_128``: the rows occfrac s0 binarize, context on occfrac (selected in results/f3c_occfrac),
    base and context on head A s0 (results/f3c/selected.json), hits_8 thr 0.8, on val 0-199; C0 against
    results/f3c/per_shape.npz; rule D. Writes results/f3c_occfrac unless --limit."""
    t0 = time.perf_counter()
    all_ids = shape_ids(SPLIT, DATA_ROOT)[EVAL_START:EVAL_STOP]
    if len(all_ids) != EVAL_STOP - EVAL_START:
        print(f"val.lst has {len(all_ids)} shapes in 0-199; 200 expected", file=sys.stderr)
        return 2
    ids = all_ids if args.limit is None else all_ids[: min(args.limit, len(all_ids))]
    device = torch.device(args.device)
    selected = Path(args.selected) if args.selected else REPORT_OCC / "selected.json"
    head_selected = Path(args.head_selected) if args.head_selected else F3C_SELECTED
    sel_occ = json.loads(selected.read_text(encoding="utf-8"))
    sel_ha = json.loads(head_selected.read_text(encoding="utf-8"))
    if sel_occ["base"]["net"] != OCC_NET:
        print(f"{selected} was selected on {sel_occ['base']['net']}, not on {OCC_NET}", file=sys.stderr)
        return 2
    if sel_ha["base"]["net"] != HEAD_NET:
        print(f"{head_selected} was selected on {sel_ha['base']['net']}, not on {HEAD_NET}", file=sys.stderr)
        return 2
    head_a, head_path = load_head_a(device, 0)
    context_ha, blob_ha = load_crf(Path(sel_ha["context"]["checkpoint"]), "context", device)
    check_frozen(head_a, blob_ha, head_path, "context (head A)")
    nets = p2l.report_networks()
    occ_path = nets[OCC_NET][0] / f"model_it{p2l.ITER}.pt"
    occ, _ = load_trained(occ_path, device, FROZEN_OCC)
    ctx_occ, blob_o = load_crf(Path(sel_occ["context"]["checkpoint"]), OCC_CRF, device)
    check_frozen(occ, blob_o, occ_path, "context (occfrac)")
    h8, _ = load_trained(nets["hits_8_s0"][0] / f"model_it{p2l.ITER}.pt", device, "hits_8")
    models = Models(head_a, None, context_ha, {OCC_NET: (occ, FROZEN_OCC), "hits_8_s0": (h8, "hits_8")},
                    occ=occ, ctx_occ=ctx_occ)
    p2l_sel = json.loads(P2L_SELECTED.read_text(encoding="utf-8"))
    ha = base_setting()
    src = sel_occ["context"]["offset_source"]
    rows = [
        p2l.RRow("base", f"head_a s0 selected (kappa {ha['kappa']:g}, pair {ha['thr_pair']:g})", HEAD_NET, ha, "base"),
        p2l.RRow("ctx", f"context head A (beta_pair {sel_ha['context']['beta_pair']:g}, beta_switch "
                        f"{sel_ha['context']['beta_switch']:g})", "context",
                 {"beta_pair": sel_ha["context"]["beta_pair"], "beta_switch": sel_ha["context"]["beta_switch"]}, "crf"),
        p2l.RRow("ctxo", f"context on occfrac (offsets {src}, beta_pair {sel_occ['context']['beta_pair']:g}, beta_switch "
                         f"{sel_occ['context']['beta_switch']:g})", OCC_CRF,
                 {"source": src, "beta_pair": sel_occ["context"]["beta_pair"],
                  "beta_switch": sel_occ["context"]["beta_switch"]}, "crf"),
        p2l.RRow("oc0", "occfrac s0 binarize", OCC_NET, dict(p2l_sel["occfrac_128"]), "binarize"),
        p2l.RRow("h8", f"hits_8 s0 selected thr {p2l_sel['hits_8']['thr']:g}", "hits_8_s0",
                 dict(p2l_sel["hits_8"]), "selected"),
    ]
    print(f"report occfrac: {len(ids)} shapes, {len(rows)} rows, device {args.device}", flush=True)
    if args.device != "cuda":
        print("note: the C0 reference is a cuda run; a cpu run can differ at threshold ties", flush=True)
    counts = score_over_shapes(ids, rows, models, device)
    c0 = c0_check(counts, rows, ids, ref_path=F3C_PER_SHAPE, mapping=OCC_C0_ROWS)
    print(f"C0 {'PASS' if c0['ok'] else 'FAIL'} ({len(ids)} shapes)", flush=True)
    if not c0["ok"]:
        bad = [(rr["key"], f, rr["mismatch"][f][:5]) for rr in c0["rows"] for f in COUNT_FIELDS if rr["mismatch"][f]]
        print(f"C0 failed; nothing written: {bad}", file=sys.stderr)
        return 2
    doc = build_report_occ(counts, rows, ids, time.perf_counter() - t0, args.device, c0)
    doc["head_seed"] = 0
    text = to_markdown_occ_report(doc, rows, sel_occ, sel_ha)
    print(text)
    r = doc["rule"]
    print(f"D = {r['D']:.4f}; 95 % interval [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]; verdict: {r['verdict']}; "
          f"context on occfrac in the ratio band: {r['ratio_in_band']}; ordinary recall {r['ord_ctxo']:.4f} against "
          f"occfrac binarize {r['ord_occ']:.4f}", flush=True)
    if args.limit is not None:
        return 0
    out = REPORT_OCC
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "per_shape.npz", shapes=np.asarray(ids), rows=np.asarray([r_.key for r_ in rows]),
             tols=np.asarray(p2l.TOL_NAMES), thin_keys=np.asarray(p2l.COUNT_KEYS), bins=np.asarray(p2l.BIN_LABELS),
             thin=counts["thin"], gt_hits=counts["gt_hits"], dec_hits=counts["dec_hits"], n_ord=counts["n_ord"],
             ord_rec=counts["ord_rec"], m_small=counts["m_small"], m_rec=counts["m_rec"], cross=counts["cross"],
             cross_labels=np.asarray(p2l.CROSS_LABELS))
    doc_json = {k: v for k, v in doc.items()}
    doc_json.update({"selected_occ": sel_occ, "selected_head_a": sel_ha, "code_head": p2l._git_head(),
                     "rows": [dict(key=r_.key, label=r_.label, net=r_.net, setting=r_.setting, role=r_.role) for r_ in rows],
                     "occ_checkpoint": occ_path.as_posix(), "head_a_checkpoint": head_path.as_posix()})
    (out / "report.json").write_text(json.dumps(doc_json, indent=1, default=float), encoding="utf-8")
    (out / "report.md").write_text(text, encoding="utf-8")
    print(f"written to {out}; run {doc['run_seconds']:.0f} s")
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# F3c-6: the context head on the hits_8 trunk. Rule H, report and command
# ---------------------------------------------------------------------------------------------------------------------

H8_D_OWN: float = 0.02  # D = F[0,2) at h/2 of context on head A minus context on hits_8: "lead holds" from this
H8_ORD_SLACK: float = 0.02  # R: ordinary recall at 0.002 of context on hits_8 >= that of occfrac binarize - 0.02
H8_RULE_LABEL: str = "context head A - context hits_8"
H8_C0_ROWS: dict = {"base": "base", "ctx": "ctx", "ctxo": "ctxo", "oc0": "oc0", "h8": "h8"}  # report row -> occfrac npz
H8_ROW_LABEL: str = "context on hits_8"


def ord_holds(ord_h8: float, ord_occ: float) -> bool:
    """R of F3c-6: ordinary recall at 0.002 of context on hits_8 >= that of occfrac binarize - 0.02 (rounded to 12
    digits, so a border is not lost to float error)."""
    return bool(round(float(ord_h8) - float(ord_occ), 12) >= -H8_ORD_SLACK)


def evaluate_h8_rule(d: float, ci95, r_holds: bool) -> str:
    """The rule of F3c-6. D = F[0,2) at h/2 of context on head A minus context on hits_8; ci95 its 95 % paired-bootstrap
    interval; ``r_holds`` is R (``ord_holds``). "lead holds" iff D >= 0.02 and the interval is entirely above 0 (lower end
    > 0). "slots suffice" iff D < 0.02, the interval not entirely above 0 and R. "ordinary surfaces only" iff D < 0.02,
    the interval not entirely above 0 and not R. Otherwise "undecided". Values rounded to 12 digits."""
    d = round(float(d), 12)
    lo = round(float(ci95[0]), 12)
    above = lo > 0.0
    if d >= H8_D_OWN and above:
        return "lead holds"
    if d < H8_D_OWN and not above:
        return "slots suffice" if r_holds else "ordinary surfaces only"
    return "undecided"


def build_report_h8(counts: dict, rows: list[p2l.RRow], ids: list[str], run_seconds: float, device: str,
                    c0: dict) -> dict:
    """The numbers of the hits_8 report: summaries of the rows, the paired bootstrap of context on head A minus context on
    hits_8 at 0.002, h/2 and h over [0,1), [1,2) and [0,2), rule H (D, its interval, R, the ratio band, the verdict)."""
    idx = {r.key: i for i, r in enumerate(rows)}
    n = len(ids)
    summ = {r.key: {tn: p2l._row_summary(counts["thin"], counts["gt_hits"], counts["dec_hits"], counts["n_ord"],
                                         counts["ord_rec"], idx[r.key], t_i)
                    for t_i, tn in enumerate(p2l.TOL_NAMES)} for r in rows}
    W = p2l.boot_weights(n, p2l.BOOT_B, p2l.BOOT_SEED)

    def X(key: str, bins: tuple, t_i: int) -> np.ndarray:
        return counts["thin"][:, idx[key], t_i][:, list(bins), :].sum(axis=1)

    boot = {}
    for t_i, tn in enumerate(p2l.TOL_NAMES):
        for bins, bl in (((0,), "[0,1)"), ((1,), "[1,2)"), ((0, 1), "[0,2)")):
            boot[f"F{bl} at {tn}: {H8_RULE_LABEL}"] = p2l.paired_boot(W, X("ctx", bins, t_i), X("ctxh8", bins, t_i), "diff")
    ci = boot[f"F[0,2) at h/2: {H8_RULE_LABEL}"]
    d = summ["ctx"]["h/2"]["prf"]["pool"]["f_score"] - summ["ctxh8"]["h/2"]["prf"]["pool"]["f_score"]
    ratio = summ["ctxh8"]["h/2"]["decoded_gt"]
    ord_h8, ord_occ = summ["ctxh8"]["0.002"]["ord_recall"], summ["oc0"]["0.002"]["ord_recall"]
    r_holds = ord_holds(ord_h8, ord_occ)
    rule = {"D": d, "ci95": ci["ci95"], "ci_entirely_above_0": bool(ci["ci95"][0] > 0), "R": r_holds,
            "verdict": evaluate_h8_rule(d, ci["ci95"], r_holds), "ratio_ctxh8": ratio,
            "ratio_in_band": bool(RATIO_BAND[0] <= ratio <= RATIO_BAND[1]),
            "ord_ctxh8": ord_h8, "ord_occ": ord_occ, "ord_diff": ord_h8 - ord_occ}
    conc = {r.key: p2l.concentration(counts["thin"], idx[r.key]) for r in rows}
    cross = {r.key: p2l._cross_entry(counts["cross"][:, idx[r.key]].sum(axis=0)) for r in rows}
    check = None
    if n > CHECK_POSITION and ids[CHECK_POSITION] == CHECK_SHAPE:
        check = {r.key: {tn: {b: {k: int(v) for k, v in zip(p2l.COUNT_KEYS, counts["thin"][CHECK_POSITION, idx[r.key], t_i, bi])}
                              for b, bi in (("bin0", 0), ("bin1", 1))}
                         for t_i, tn in enumerate(p2l.TOL_NAMES)} for r in rows}
    return {"summary": summ, "rule": rule, "bootstrap": boot, "concentration": conc, "cross": cross, "c0": c0,
            "check_shape": check, "run_seconds": run_seconds, "device": device, "n_shapes": n,
            "shapes_ok": ids[CHECK_POSITION] == CHECK_SHAPE if n > CHECK_POSITION else None}


def to_markdown_h8_report(doc: dict, rows: list[p2l.RRow], sel_h8: dict, sel_occ: dict, sel_ha: dict) -> str:
    fm = p2l._fmt
    rule = doc["rule"]
    c0 = doc["c0"]
    L = ["# F3c-6 evaluation: the context head on the hits_8 trunk, and the rule of F3c-6", "",
         f"Shapes {doc['n_shapes']} (val positions {EVAL_START}-{EVAL_STOP - 1}); all 3 x 128^2 rays per shape. Frozen "
         f"hits_8 s0 and head A s0, both at iteration {p2l.ITER}. Device {doc['device']}. Code HEAD {p2l._git_head()}. "
         f"Run time {doc['run_seconds']:.0f} s. Bootstrap: {p2l.BOOT_B} paired resamples, seed {p2l.BOOT_SEED}.", "",
         "## Rows", "",
         f"- hits_8: {next(r.label for r in rows if r.key == 'h8')}; the base of tune and the reference of the ordinary recall",
         f"- base: head A s0, {json.dumps(sel_ha['base']['setting'])} (selected.json of F3c)",
         f"- context on head A: iteration {sel_ha['context']['iteration']}, beta_pair {sel_ha['context']['beta_pair']:g}, "
         f"beta_switch {sel_ha['context']['beta_switch']:g}, `{sel_ha['context']['checkpoint']}` (selected.json of F3c)",
         f"- context on occfrac: iteration {sel_occ['context']['iteration']}, offset source "
         f"{sel_occ['context']['offset_source']}, beta_pair {sel_occ['context']['beta_pair']:g}, beta_switch "
         f"{sel_occ['context']['beta_switch']:g}, `{sel_occ['context']['checkpoint']}` (selected.json of F3c-5)",
         f"- context on hits_8: iteration {sel_h8['context']['iteration']} (tune NLL {fm(sel_h8['context']['tune_nll'])}), "
         f"offset source {sel_h8['context']['offset_source']}, beta_pair {sel_h8['context']['beta_pair']:g}, beta_switch "
         f"{sel_h8['context']['beta_switch']:g}{' (default, nothing qualified)' if sel_h8['context']['kept_default'] else ''}"
         f", case {sel_h8['context']['case']}, `{sel_h8['context']['checkpoint']}`",
         "- occfrac s0 binarize: the reference of the ordinary recall", "",
         "## C0: all rows except context on hits_8, against results/f3c_occfrac/per_shape.npz", "",
         f"Status: {'PASS' if c0['ok'] else 'FAIL'}. Shapes compared: {c0['n_shapes']}, shape ids equal: "
         f"{c0.get('shapes_match')}. Mismatching shapes per field (empty = exact):", "",
         "| row | reference row | " + " | ".join(COUNT_FIELDS) + " |", "|" + "---|" * (2 + len(COUNT_FIELDS))]
    for rr in c0["rows"]:
        L.append(f"| {rr['key']} | {rr['ref']} | " + " | ".join(
            (str(len(rr['mismatch'][f])) if rr["mismatch"][f] else "0") for f in COUNT_FIELDS) + " |")
    L += ["", "## Rule F3c-6", "",
          f"D = {H8_RULE_LABEL} at h/2 = {fm(rule['D'])}. \"lead holds\": D >= {H8_D_OWN} and the interval entirely above 0. "
          f"\"slots suffice\": D < {H8_D_OWN}, the interval not entirely above 0, and R. \"ordinary surfaces only\": D < "
          f"{H8_D_OWN}, the interval not entirely above 0, and not R. Otherwise \"undecided\".", "",
          f"95 % paired bootstrap interval of D: [{fm(rule['ci95'][0])}, {fm(rule['ci95'][1])}]; entirely above 0: "
          f"{'yes' if rule['ci_entirely_above_0'] else 'no'}.", "",
          f"R: ordinary recall at 0.002 of context on hits_8 {fm(rule['ord_ctxh8'])} against occfrac binarize "
          f"{fm(rule['ord_occ'])} (difference {fm(rule['ord_diff'])}); R (difference >= -{H8_ORD_SLACK}): "
          f"{'yes' if rule['R'] else 'no'}.", "",
          f"Context on hits_8: decoded/GT {fm(rule['ratio_ctxh8'], 3)}, in the band [{RATIO_BAND[0]}, {RATIO_BAND[1]}]: "
          f"{'yes' if rule['ratio_in_band'] else 'no'}.", "",
          f"**Verdict: {rule['verdict']}**", ""]
    L += ["## Paired bootstrap of context head A minus context hits_8 (F, difference), 95 % interval", "",
          "| comparison | point | 2.5 % | 97.5 % | NaN resamples |", "|---|---|---|---|---|"]
    for name, b in doc["bootstrap"].items():
        L.append(f"| {name} | {fm(b['point'])} | {fm(b['ci95'][0])} | {fm(b['ci95'][1])} | {b['n_nan']} |")
    L += ["", "## Descriptive tables", ""]
    L += _descriptive_lines(doc, rows)
    return "\n".join(L) + "\n"


def cmd_report_h8(args) -> int:
    """``report --frozen hits_8``: the rows hits_8 s0 thr 0.8, context on hits_8 (selected in results/f3c_hits8), context
    on occfrac (results/f3c_occfrac/selected.json), base and context on head A s0 (results/f3c/selected.json) and occfrac
    s0 binarize, on val 0-199; C0 against results/f3c_occfrac/per_shape.npz (every row but context on hits_8); rule H.
    Writes results/f3c_hits8 unless --limit."""
    t0 = time.perf_counter()
    all_ids = shape_ids(SPLIT, DATA_ROOT)[EVAL_START:EVAL_STOP]
    if len(all_ids) != EVAL_STOP - EVAL_START:
        print(f"val.lst has {len(all_ids)} shapes in 0-199; 200 expected", file=sys.stderr)
        return 2
    ids = all_ids if args.limit is None else all_ids[: min(args.limit, len(all_ids))]
    device = torch.device(args.device)
    selected = Path(args.selected) if args.selected else REPORT_H8 / "selected.json"
    occ_selected = Path(args.occ_selected) if args.occ_selected else REPORT_OCC / "selected.json"
    head_selected = Path(args.head_selected) if args.head_selected else F3C_SELECTED
    sel_h8 = json.loads(selected.read_text(encoding="utf-8"))
    sel_occ = json.loads(occ_selected.read_text(encoding="utf-8"))
    sel_ha = json.loads(head_selected.read_text(encoding="utf-8"))
    for path, sel, net in ((selected, sel_h8, H8_NET), (occ_selected, sel_occ, OCC_NET), (head_selected, sel_ha, HEAD_NET)):
        if sel["base"]["net"] != net:
            print(f"{path} was selected on {sel['base']['net']}, not on {net}", file=sys.stderr)
            return 2
    head_a, head_path = load_head_a(device, 0)
    context_ha, blob_ha = load_crf(Path(sel_ha["context"]["checkpoint"]), "context", device)
    check_frozen(head_a, blob_ha, head_path, "context (head A)")
    nets = p2l.report_networks()
    occ_path = nets[OCC_NET][0] / f"model_it{p2l.ITER}.pt"
    occ, _ = load_trained(occ_path, device, FROZEN_OCC)
    ctx_occ, blob_o = load_crf(Path(sel_occ["context"]["checkpoint"]), OCC_CRF, device)
    check_frozen(occ, blob_o, occ_path, "context (occfrac)")
    h8_path = nets[H8_NET][0] / f"model_it{p2l.ITER}.pt"
    h8, _ = load_trained(h8_path, device, FROZEN_H8)
    ctx_h8, blob_h = load_crf(Path(sel_h8["context"]["checkpoint"]), H8_CRF, device)
    check_frozen(h8, blob_h, h8_path, "context (hits_8)")
    models = Models(head_a, None, context_ha, {OCC_NET: (occ, FROZEN_OCC), H8_NET: (h8, FROZEN_H8)},
                    occ=occ, ctx_occ=ctx_occ, h8=h8, ctx_h8=ctx_h8)
    p2l_sel = json.loads(P2L_SELECTED.read_text(encoding="utf-8"))
    ha = base_setting()
    src_o = sel_occ["context"]["offset_source"]
    rows = [
        p2l.RRow("base", f"head_a s0 selected (kappa {ha['kappa']:g}, pair {ha['thr_pair']:g})", HEAD_NET, ha, "base"),
        p2l.RRow("ctx", f"context head A (beta_pair {sel_ha['context']['beta_pair']:g}, beta_switch "
                        f"{sel_ha['context']['beta_switch']:g})", "context",
                 {"beta_pair": sel_ha["context"]["beta_pair"], "beta_switch": sel_ha["context"]["beta_switch"]}, "crf"),
        p2l.RRow("ctxo", f"context on occfrac (offsets {src_o}, beta_pair {sel_occ['context']['beta_pair']:g}, "
                         f"beta_switch {sel_occ['context']['beta_switch']:g})", OCC_CRF,
                 {"source": src_o, "beta_pair": sel_occ["context"]["beta_pair"],
                  "beta_switch": sel_occ["context"]["beta_switch"]}, "crf"),
        p2l.RRow("ctxh8", f"{H8_ROW_LABEL} (offsets {sel_h8['context']['offset_source']}, beta_pair "
                          f"{sel_h8['context']['beta_pair']:g}, beta_switch {sel_h8['context']['beta_switch']:g})", H8_CRF,
                 {"source": sel_h8["context"]["offset_source"], "beta_pair": sel_h8["context"]["beta_pair"],
                  "beta_switch": sel_h8["context"]["beta_switch"]}, "crf"),
        p2l.RRow("oc0", "occfrac s0 binarize", OCC_NET, dict(p2l_sel["occfrac_128"]), "binarize"),
        p2l.RRow("h8", f"hits_8 s0 selected thr {p2l_sel['hits_8']['thr']:g}", H8_NET, dict(p2l_sel["hits_8"]), "selected"),
    ]
    print(f"report hits_8: {len(ids)} shapes, {len(rows)} rows, device {args.device}", flush=True)
    if args.device != "cuda":
        print("note: the C0 reference is a cuda run; a cpu run can differ at threshold ties", flush=True)
    counts = score_over_shapes(ids, rows, models, device)
    c0 = c0_check(counts, rows, ids, ref_path=REPORT_OCC / "per_shape.npz", mapping=H8_C0_ROWS)
    print(f"C0 {'PASS' if c0['ok'] else 'FAIL'} ({len(ids)} shapes)", flush=True)
    if not c0["ok"]:
        bad = [(rr["key"], f, rr["mismatch"][f][:5]) for rr in c0["rows"] for f in COUNT_FIELDS if rr["mismatch"][f]]
        print(f"C0 failed; nothing written: {bad}", file=sys.stderr)
        return 2
    doc = build_report_h8(counts, rows, ids, time.perf_counter() - t0, args.device, c0)
    text = to_markdown_h8_report(doc, rows, sel_h8, sel_occ, sel_ha)
    print(text)
    r = doc["rule"]
    print(f"D = {r['D']:.4f}; 95 % interval [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]; R {r['R']} (ordinary recall "
          f"{r['ord_ctxh8']:.4f} against occfrac binarize {r['ord_occ']:.4f}); context on hits_8 in the ratio band: "
          f"{r['ratio_in_band']} (decoded/GT {r['ratio_ctxh8']:.3f}); verdict: {r['verdict']}", flush=True)
    if args.limit is not None:
        return 0
    out = REPORT_H8
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "per_shape.npz", shapes=np.asarray(ids), rows=np.asarray([r_.key for r_ in rows]),
             tols=np.asarray(p2l.TOL_NAMES), thin_keys=np.asarray(p2l.COUNT_KEYS), bins=np.asarray(p2l.BIN_LABELS),
             thin=counts["thin"], gt_hits=counts["gt_hits"], dec_hits=counts["dec_hits"], n_ord=counts["n_ord"],
             ord_rec=counts["ord_rec"], m_small=counts["m_small"], m_rec=counts["m_rec"], cross=counts["cross"],
             cross_labels=np.asarray(p2l.CROSS_LABELS))
    doc_json = {k: v for k, v in doc.items()}
    doc_json.update({"selected_h8": sel_h8, "selected_occ": sel_occ, "selected_head_a": sel_ha,
                     "code_head": p2l._git_head(),
                     "rows": [dict(key=r_.key, label=r_.label, net=r_.net, setting=r_.setting, role=r_.role) for r_ in rows],
                     "h8_checkpoint": h8_path.as_posix(), "occ_checkpoint": occ_path.as_posix(),
                     "head_a_checkpoint": head_path.as_posix()})
    (out / "report.json").write_text(json.dumps(doc_json, indent=1, default=float), encoding="utf-8")
    (out / "report.md").write_text(text, encoding="utf-8")
    print(f"written to {out}; run {doc['run_seconds']:.0f} s")
    return 0


def cmd_report(args) -> int:
    if getattr(args, "frozen", FROZEN_HEAD_A) == FROZEN_OCC:
        return cmd_report_occ(args)
    if getattr(args, "frozen", FROZEN_HEAD_A) == FROZEN_H8:
        return cmd_report_h8(args)
    t0 = time.perf_counter()
    seed = int(args.head_seed)
    all_ids = shape_ids(SPLIT, DATA_ROOT)[EVAL_START:EVAL_STOP]
    if len(all_ids) != EVAL_STOP - EVAL_START:
        print(f"val.lst has {len(all_ids)} shapes in 0-199; 200 expected", file=sys.stderr)
        return 2
    ids = all_ids if args.limit is None else all_ids[: min(args.limit, len(all_ids))]
    device = torch.device(args.device)
    selected = Path(args.selected) if args.selected else out_dir_of(seed) / "selected.json"
    sel = json.loads(selected.read_text(encoding="utf-8"))
    if sel["base"]["net"] != head_net(seed):
        print(f"{selected} was selected on {sel['base']['net']}, not on {head_net(seed)}", file=sys.stderr)
        return 2
    head_a, head_path = load_head_a(device, seed)
    grammar, blob_g = load_crf(Path(sel["grammar"]["checkpoint"]), "grammar", device)
    context, blob_c = load_crf(Path(sel["context"]["checkpoint"]), "context", device)
    check_frozen(head_a, blob_g, head_path, "grammar")
    check_frozen(head_a, blob_c, head_path, "context")
    nets = p2l.report_networks()
    p2l_sel = json.loads(P2L_SELECTED.read_text(encoding="utf-8"))
    occ_net = f"occfrac_s{seed}"
    occ, _ = load_trained(nets[occ_net][0] / f"model_it{p2l.ITER}.pt", device, "occfrac_128")
    h8, _ = load_trained(nets["hits_8_s0"][0] / f"model_it{p2l.ITER}.pt", device, "hits_8")
    models = Models(head_a, grammar, context, {occ_net: (occ, "occfrac_128"), "hits_8_s0": (h8, "hits_8")})
    ha = base_setting()
    rows = [
        p2l.RRow("base", f"head_a s{seed} selected (kappa {ha['kappa']:g}, pair {ha['thr_pair']:g})",
                 head_net(seed), ha, "base"),
        p2l.RRow("ctx", f"context head (beta_pair {sel['context']['beta_pair']:g}, beta_switch "
                        f"{sel['context']['beta_switch']:g})", "context",
                 {"beta_pair": sel["context"]["beta_pair"], "beta_switch": sel["context"]["beta_switch"]}, "crf"),
        p2l.RRow("gr", f"grammar head (beta_pair {sel['grammar']['beta_pair']:g}, beta_switch "
                       f"{sel['grammar']['beta_switch']:g})", "grammar",
                 {"beta_pair": sel["grammar"]["beta_pair"], "beta_switch": sel["grammar"]["beta_switch"]}, "crf"),
        p2l.RRow("oc0", f"occfrac s{seed} binarize", occ_net, dict(p2l_sel["occfrac_128"]), "binarize"),
        p2l.RRow("h8", f"hits_8 s0 selected thr {p2l_sel['hits_8']['thr']:g}", "hits_8_s0",
                 dict(p2l_sel["hits_8"]), "selected"),
    ]
    print(f"report: seed {seed}, {len(ids)} shapes, {len(rows)} rows, device {args.device}", flush=True)
    if args.device != "cuda":
        print("note: the C0 reference is a cuda run; a cpu run can differ at threshold ties", flush=True)
    counts = score_over_shapes(ids, rows, models, device)
    c0 = c0_check(counts, rows, ids, seed)
    print(f"C0 {'PASS' if c0['ok'] else 'FAIL'} ({len(ids)} shapes)", flush=True)
    if not c0["ok"]:
        bad = [(rr["key"], f, rr["mismatch"][f][:5]) for rr in c0["rows"] for f in COUNT_FIELDS if rr["mismatch"][f]]
        print(f"C0 failed; nothing written: {bad}", file=sys.stderr)
        return 2
    doc = build_report(counts, rows, ids, sel, time.perf_counter() - t0, args.device, c0)
    doc["head_seed"] = seed
    text = to_markdown_report(doc, rows, sel)
    print(text)
    if args.limit is not None:
        return 0
    out = out_dir_of(seed)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "per_shape.npz", shapes=np.asarray(ids), rows=np.asarray([r.key for r in rows]),
             tols=np.asarray(p2l.TOL_NAMES), thin_keys=np.asarray(p2l.COUNT_KEYS), bins=np.asarray(p2l.BIN_LABELS),
             thin=counts["thin"], gt_hits=counts["gt_hits"], dec_hits=counts["dec_hits"], n_ord=counts["n_ord"],
             ord_rec=counts["ord_rec"], m_small=counts["m_small"], m_rec=counts["m_rec"], cross=counts["cross"],
             cross_labels=np.asarray(p2l.CROSS_LABELS))
    doc_json = {k: v for k, v in doc.items()}
    doc_json.update({"selected": sel, "code_head": p2l._git_head(),
                     "rows": [dict(key=r.key, label=r.label, net=r.net, setting=r.setting, role=r.role) for r in rows],
                     "head_a_checkpoint": head_path.as_posix()})
    (out / "report.json").write_text(json.dumps(doc_json, indent=1, default=float), encoding="utf-8")
    (out / "report.md").write_text(text, encoding="utf-8")
    print(f"written to {out}; run {doc['run_seconds']:.0f} s")
    return 0


def transfer_selection(run_dir: Path, betas_doc: dict, betas_source: str, seed: int, base: dict,
                       exists=None) -> dict:
    """The selection of a run that is not tuned: per head the lowest-NLL checkpoint of this run's tune.jsonl (a file
    must exist), and the betas, names and flags of the seed-0 selection ``betas_doc`` (its selected.json)."""
    log = read_tune_log(run_dir)
    if exists is None:
        exists = lambda it: (run_dir / f"model_it{it}.pt").exists()  # noqa: E731
    out = {"base": {"net": head_net(seed), "setting": dict(base)}, "run_dir": run_dir.as_posix(),
           "betas_from": betas_source}
    for h in HEADS:
        it, nll = choose_checkpoint(log, h, exists=exists)
        b = betas_doc[h]
        out[h] = {"checkpoint": (run_dir / f"model_it{it}.pt").as_posix(), "iteration": it, "tune_nll": nll,
                  "beta_pair": float(b["beta_pair"]), "beta_switch": float(b["beta_switch"]), "name": b["name"],
                  "kept_default": bool(b["kept_default"]), "extended": bool(b["extended"])}
    return out


def cmd_transfer(args) -> int:
    seed = int(args.head_seed)
    if seed == 0:
        print("transfer is for the other seeds (--head-seed 1); seed 0 is tuned", file=sys.stderr)
        return 2
    run_dir = Path(args.run_dir).expanduser() if args.run_dir else run_dir_of(seed)
    betas_path = Path(args.betas)
    betas_doc = json.loads(betas_path.read_text(encoding="utf-8"))
    sel = transfer_selection(run_dir, betas_doc, betas_path.as_posix(), seed, base_setting())
    device = torch.device(args.device)
    head_a, head_path = load_head_a(device, seed)
    for h in HEADS:
        _mod, blob = load_crf(Path(sel[h]["checkpoint"]), h, device)
        check_frozen(head_a, blob, head_path, h)
        if int(blob["iteration"]) != sel[h]["iteration"]:
            raise ValueError(f"{h}: the file holds iteration {blob['iteration']}, the log chose {sel[h]['iteration']}")
    out = out_dir_of(seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "selected.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    for h in HEADS:
        print(f"{h}: iteration {sel[h]['iteration']} (tune NLL {sel[h]['tune_nll']:.4f}), betas "
              f"({sel[h]['beta_pair']:g}, {sel[h]['beta_switch']:g}) from {betas_path}")
    print(f"written to {out / 'selected.json'}")
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# The tune subcommand
# ---------------------------------------------------------------------------------------------------------------------


def to_markdown_tune(doc: dict) -> str:
    fm = p2l._fmt
    groups = doc["groups"]
    occ = doc["frozen"] != FROZEN_HEAD_A  # a context head on a frozen trunk (F3c-5 occfrac, F3c-6 hits_8)
    L = ["# F3c-3 tuning: decoding betas of the CRF heads on the tuning shapes (val 200-249)"
         + {FROZEN_OCC: " (F3c-5: context on occfrac)", FROZEN_H8: " (F3c-6: context on hits_8)"}.get(doc["frozen"], ""), "",
         f"Shapes {doc['n_shapes']} (val positions {TUNE_START}-{TUNE_STOP - 1}), all 3 x 128^2 rays each. Device "
         f"{doc['device']}. Code HEAD {doc['code_head']}. Run time {doc['run_seconds']:.0f} s. Run dir "
         f"`{doc['run_dir']}`.", "",
         f"Ratio band [{RATIO_BAND[0]}, {RATIO_BAND[1]}]; ordinary recall at 0.002 >= base - {BASE_ORD_SLACK} "
         f"(base {fm(doc['base']['ord_recall'])}, limit {fm(doc['base_ord'] - BASE_ORD_SLACK)}); selection by F at h/2 "
         f"pooled over [0,2). Base: {doc['base_label']} " + json.dumps(doc["base"]["setting"]) + ".", "",
         "## Checkpoints (lowest tuning NLL)", "", "| head | iteration | tuning NLL | file |", "|---|---|---|---|"]
    for h in groups:
        c = doc["checkpoints"][h]
        L.append(f"| {h} | {c['iteration']} | {fm(c['nll'])} | `{c['path']}` |")
    if occ:
        L += ["", "## NLL curve on the tuning shapes (mean per ray; offset L1 mean over the masked slots)", "",
              "| iteration | context NLL | offset L1 |", "|---|---|---|"]
        for r in doc["nll_curve"]:
            L.append(f"| {r['iteration']} | {fm(r['tune_nll_context'])} | {fm(r['tune_offset_l1'])} |")
    else:
        L += ["", "## NLL curve on the tuning shapes (mean per ray)", "",
              "| iteration | grammar | context |", "|---|---|---|"]
        for r in doc["nll_curve"]:
            L.append(f"| {r['iteration']} | {fm(r['tune_nll_grammar'])} | {fm(r['tune_nll_context'])} |")
    for h in groups:
        hd = doc["heads"][h]
        L += ["", f"## Selection: {h}", ""]
        s_ = hd["selected"]
        if occ:
            case_text = {
                CASE_CRITERION: "Case criterion: a setting meets the full criterion.",
                CASE_BAND: "Case band_fallback: no setting meets the ordinary-recall limit; the fallback takes the highest "
                           "pooled F at h/2 among the settings in the ratio band (no ordinary-recall limit).",
                CASE_DEFAULT: "Case default: no setting is in the ratio band; the betas are (0, 0) with the learned "
                              "offsets."}[hd["case"]]
            L.append(case_text)
        if s_ is None:
            if not occ:
                L.append("Nothing qualifies: the betas are (0, 0) (default).")
        else:
            L.append(f"Selected {s_['name']}: decoded/GT {fm(s_['decoded_gt'], 3)}, ordinary recall "
                     f"{fm(s_['ord_recall'])}, pooled F at h/2 {fm(s_['f_pool_h2'])}. "
                     f"Extended grid: {'yes, ' + ', '.join(hd['extension']) if hd['extended'] else 'no'}.")
        L += ["", "| candidate | decoded/GT | in band | ord recall 0.002 | F [0,2) h/2 | F [0,1) h/2 | F [1,2) h/2 | "
              "status |", "|---|---|---|---|---|---|---|---|"]
        sel_name = s_["name"] if s_ else None
        for r in hd["records"]:
            p_ = r["thin_prf"]["h/2"]
            status = "selected" if r["name"] == sel_name else ("extension" if r["name"] in hd["extension"] else "")
            L.append(f"| {r['name']} | {fm(r['decoded_gt'], 3)} | {'yes' if r['in_band'] else 'no'} | "
                     f"{fm(r['ord_recall'])} | {fm(r['f_pool_h2'])} | {fm(p_['f_score'][0])} | {fm(p_['f_score'][1])} | "
                     f"{status} |")
    return "\n".join(L) + "\n"


def cmd_tune(args) -> int:
    t0 = time.perf_counter()
    frozen = getattr(args, "frozen", FROZEN_HEAD_A)
    occ = frozen == FROZEN_OCC
    h8 = frozen == FROZEN_H8
    trunk = occ or h8  # F3c-5 / F3c-6: the context head with offsets on a frozen trunk
    if not trunk and int(args.head_seed) != 0:
        print("tune selects the betas on seed 0 only; for seed 1 use transfer", file=sys.stderr)
        return 2
    ids = shape_ids(SPLIT, DATA_ROOT)[TUNE_START:TUNE_STOP]
    if len(ids) != TUNE_STOP - TUNE_START:
        print(f"val.lst has {len(ids)} shapes after position {TUNE_START}; 50 expected", file=sys.stderr)
        return 2
    if args.limit is not None:
        ids = ids[: args.limit]
    device = torch.device(args.device)
    run_dir = Path(args.run_dir).expanduser() if args.run_dir else (
        RUN_DIR_OCC if occ else RUN_DIR_H8 if h8 else RUN_DIR_DEFAULT)
    out_dir = REPORT_OCC if occ else REPORT_H8 if h8 else REPORT_DIR
    log = read_tune_log(run_dir)
    if occ:
        groups = {OCC_CRF: OFFSET_SOURCES}
    elif h8:
        groups = {H8_CRF: H8_SOURCES}
    else:
        groups = {h: (None,) for h in HEADS}
    chosen = {}
    for h in groups:
        it, nll = choose_checkpoint(log, HEAD_MODULES[h][1], exists=lambda i, h=h: (run_dir / f"model_it{i}.pt").exists())
        chosen[h] = {"iteration": it, "nll": nll, "path": (run_dir / f"model_it{it}.pt").as_posix()}
    base = base_setting()
    if trunk:
        head, net, target = (OCC_CRF, OCC_NET, FROZEN_OCC) if occ else (H8_CRF, H8_NET, FROZEN_H8)
        nets = p2l.report_networks()
        trunk_path = nets[net][0] / f"model_it{p2l.ITER}.pt"
        trunk_model, _ = load_trained(trunk_path, device, target)
        ctx_trunk, blob = load_crf(Path(chosen[head]["path"]), head, device)
        check_frozen(trunk_model, blob, trunk_path, head)
        if int(blob["iteration"]) != chosen[head]["iteration"]:
            raise ValueError(f"{head}: the file holds iteration {blob['iteration']}, the log chose "
                             f"{chosen[head]['iteration']}")
        p2l_sel = json.loads(P2L_SELECTED.read_text(encoding="utf-8"))
        base_setting_t = dict(p2l_sel["occfrac_128"]) if occ else dict(p2l_sel["hits_8"])
        base_cand = {"name": "base", "head": "base", "net": net, "role": "base", "params": {},
                     "setting": base_setting_t, "is_current": True}
        trunk_kw = {"occ": trunk_model, "ctx_occ": ctx_trunk} if occ else {"h8": trunk_model, "ctx_h8": ctx_trunk}
        models = Models(None, None, None, {net: (trunk_model, target)}, **trunk_kw)
        base_label = ("occfrac s0 binarize " if occ else "hits_8 s0 thr ") + json.dumps(base_setting_t)
    else:
        head_a, head_path = load_head_a(device)
        grammar, blob_g = load_crf(Path(chosen["grammar"]["path"]), "grammar", device)
        context, blob_c = load_crf(Path(chosen["context"]["path"]), "context", device)
        check_frozen(head_a, blob_g, head_path, "grammar")
        check_frozen(head_a, blob_c, head_path, "context")
        for h, blob in (("grammar", blob_g), ("context", blob_c)):
            if int(blob["iteration"]) != chosen[h]["iteration"]:
                raise ValueError(f"{h}: the file holds iteration {blob['iteration']}, the log chose {chosen[h]['iteration']}")
        base_cand = {"name": "base", "head": "base", "net": HEAD_NET, "role": "base", "params": {},
                     "setting": dict(base), "is_current": True}
        models = Models(head_a, grammar, context, {})
        base_label = "head A s0 " + json.dumps(base)
    print(f"tune{' (occfrac trunk)' if occ else ' (hits_8 trunk)' if h8 else ''}: {len(ids)} shapes, device {args.device}; "
          "checkpoints " + ", ".join(f"{h} {chosen[h]['iteration']}" for h in groups), flush=True)
    sel = select_groups(base_cand, groups, make_scorer(ids, models, device), fallback=trunk)
    doc = {"split": SPLIT, "shapes": ids, "n_shapes": len(ids), "device": args.device, "code_head": p2l._git_head(),
           "run_dir": run_dir.as_posix(), "checkpoints": chosen, "nll_curve": log, "base": sel["base"],
           "base_ord": sel["base_ord"], "heads": sel["heads"], "frozen": frozen, "groups": list(groups),
           "base_label": base_label}
    for h in groups:
        hd = sel["heads"][h]
        if hd["selected"] is None:
            print(f"{h}: nothing qualifies; betas (0, 0)", flush=True)
        else:
            print(f"{h}: selected {hd['selected']['name']} (case {hd['case']}, extended {hd['extended']})", flush=True)
    doc["run_seconds"] = time.perf_counter() - t0
    if args.limit is not None:
        print(to_markdown_tune(doc))
        return 0
    if trunk:
        chosen_json = {"base": {"net": net, "setting": base_setting_t}, "run_dir": run_dir.as_posix(),
                       "frozen": frozen}
        s_ = sel["heads"][head]["selected"]
        kept = s_ is None
        source, beta_pair, beta_switch = (("learned",) + DEFAULT_BETAS) if kept else (
            s_["params"]["source"], s_["params"]["beta_pair"], s_["params"]["beta_switch"])
        chosen_json["context"] = {"checkpoint": chosen[head]["path"], "iteration": chosen[head]["iteration"],
                                  "tune_nll": chosen[head]["nll"], "offset_source": source,
                                  "beta_pair": beta_pair, "beta_switch": beta_switch,
                                  "name": "default (0, 0), offsets learned" if kept else s_["name"],
                                  "kept_default": kept, "extended": sel["heads"][head]["extended"],
                                  "case": sel["heads"][head]["case"]}
    else:
        chosen_json = {"base": {"net": HEAD_NET, "setting": base}, "run_dir": run_dir.as_posix()}
        for h in HEADS:
            s_ = sel["heads"][h]["selected"]
            kept = s_ is None
            beta_pair, beta_switch = DEFAULT_BETAS if kept else (s_["params"]["beta_pair"], s_["params"]["beta_switch"])
            chosen_json[h] = {"checkpoint": chosen[h]["path"], "iteration": chosen[h]["iteration"],
                              "tune_nll": chosen[h]["nll"], "beta_pair": beta_pair, "beta_switch": beta_switch,
                              "name": "default (0, 0)" if kept else s_["name"], "kept_default": kept,
                              "extended": sel["heads"][h]["extended"]}
    doc["selected"] = chosen_json
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tune.json").write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    (out_dir / "selected.json").write_text(json.dumps(chosen_json, indent=1), encoding="utf-8")
    (out_dir / "tune.md").write_text(to_markdown_tune(doc), encoding="utf-8")
    print(f"written to {out_dir}; run {doc['run_seconds']:.0f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune", help="select the betas of both heads on val 200-249")
    t.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    t.add_argument("--limit", type=int, default=None, help="the first n tuning shapes; prints, writes nothing")
    t.add_argument("--run-dir", default=None,
                   help="the training run (tune.jsonl, model_it*.pt); default f3c_head_a_s0, f3c_occfrac_s0 with "
                        "--frozen occfrac_128, f3c_hits8_s0 with --frozen hits_8")
    t.add_argument("--head-seed", type=int, choices=HEAD_SEEDS, default=0)
    t.add_argument("--frozen", default=FROZEN_HEAD_A, choices=FROZEN_CHOICES,
                   help="the frozen network: head A (F3c, default), occfrac_128 (F3c-5) or hits_8 (F3c-6): the context "
                        "head with offsets on its trunk")
    t.set_defaults(func=cmd_tune)
    x = sub.add_parser("transfer", help="seed 1: the checkpoints of this run, the betas of the seed-0 selection")
    x.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    x.add_argument("--run-dir", default=None, help="the training run of this seed (default f3c_head_a_s{seed})")
    x.add_argument("--betas", default=str(REPORT_DIR / "selected.json"), help="the seed-0 selected.json of tune")
    x.add_argument("--head-seed", type=int, choices=HEAD_SEEDS, default=1)
    x.set_defaults(func=cmd_transfer)
    r = sub.add_parser("report", help="evaluate the selected betas on val 0-199 and apply the rule")
    r.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    r.add_argument("--limit", type=int, default=None,
                   help="the first n evaluation shapes; C0 is still checked on them; prints, writes nothing")
    r.add_argument("--selected", default=None,
                   help="the selected.json of tune (seed 0) or of transfer (seed 1); default out_dir of the seed")
    r.add_argument("--head-seed", type=int, choices=HEAD_SEEDS, default=0)
    r.add_argument("--frozen", default=FROZEN_HEAD_A, choices=FROZEN_CHOICES,
                   help="the frozen network: head A (F3c, default), occfrac_128 (F3c-5) or hits_8 (F3c-6 report, val 0-199)")
    r.add_argument("--head-selected", default=None,
                   help="with --frozen occfrac_128 or hits_8: the head-A selected.json of F3c "
                        "(default results/f3c/selected.json)")
    r.add_argument("--occ-selected", default=None,
                   help="with --frozen hits_8: the occfrac selected.json of F3c-5 (default results/f3c_occfrac/selected.json)")
    r.set_defaults(func=cmd_report)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
