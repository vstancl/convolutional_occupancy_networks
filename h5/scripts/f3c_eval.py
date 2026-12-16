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

C0 is a cuda check: the reference per_shape.npz was computed on cuda, and float differences between devices flip
threshold decisions (on cpu the occfrac s0 row of shape 10000 has 93958 decoded hits against 93944 in the reference). A
cpu run can therefore stop at C0 with status 2; the saved report must come from cuda.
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
from ray_crf import ContextHead, GrammarHead, viterbi_types  # noqa: E402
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
class Models:
    head_a: object
    grammar: object
    context: object
    nets: dict  # other networks: name -> (model, target), run with ``run_decoder``


@torch.no_grad()
def head_pass(head_a, grammar, context, prep, device, root=DATA_ROOT) -> HeadPass:
    """Frozen head A on all rays of a shape (``decode_with_trunk``, chunked as ``run_decoder``), and the scores of both
    CRF heads on the same rays. No gradients anywhere."""
    parts = {"sign_logits": [], "pair_logits": [], "off_raw": []}
    e_g, e_c = [], []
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
            e_g.append(grammar(out["sign_logits"][0], out["pair_logits"][0]))
            e_c.append(context(feats[0]))
    return HeadPass({k: np.concatenate(v, axis=0) for k, v in parts.items()},
                    {"grammar": torch.cat(e_g), "context": torch.cat(e_c)})


def _head_a_by_axis(signs: np.ndarray, pair: np.ndarray, off_raw: np.ndarray, ray_axis: np.ndarray) -> list[RayHits]:
    """Head-A hits of each axis from boundary signs (R, 129), pair bits (R, 128) and raw offsets (R, 128, 2)."""
    ray_axis = np.asarray(ray_axis)
    res = []
    for a in range(3):
        rows = np.flatnonzero(ray_axis == a)
        if rows.size == 0:
            res.append(RayHits(np.zeros(1, dtype=np.int64), np.zeros(0), np.zeros(0, dtype=bool), None))
            continue
        res.append(decode_head_a(signs[rows], pair[rows], offsets_from_raw(off_raw[rows]), N_CELLS_A))
    return res


def crf_decs(e: torch.Tensor, beta_pair: float, beta_switch: float, outs: dict, ray_axis: np.ndarray) -> list[RayHits]:
    """Viterbi of a CRF head (``viterbi_types``) and the head-A decoder with the offsets of the frozen head A."""
    signs, pair = viterbi_types(e, float(beta_pair), float(beta_switch))
    return _head_a_by_axis(signs.cpu().numpy(), pair.cpu().numpy(), outs["off_raw"], ray_axis)


def row_decs(row: p2l.RRow, hp: HeadPass, ray_axis: np.ndarray, net_outs: dict, nets: dict) -> list[RayHits]:
    """The decoding of one row: a CRF head (row.net is its name), the frozen head A (row.net == HEAD_NET), or another
    network (its outputs in ``net_outs``, decoded by ``decode_by_axis`` with its target)."""
    if row.net in HEADS:
        return crf_decs(hp.e[row.net], row.setting["beta_pair"], row.setting["beta_switch"], hp.outs, ray_axis)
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
        hp = head_pass(models.head_a, models.grammar, models.context, prep, device, root)
        needed = {r.net for r in rows if r.net not in HEADS and not is_head_a(r.net)}
        net_outs = {name: run_decoder(models.nets[name][0], prep, device, root=root) for name in needed}
        thick = [local_thickness(prep.gt_sub[a]) for a in range(3)]
        decs = [row_decs(r, hp, prep.ray_axis, net_outs, models.nets) for r in rows]
        per = score_arrays(decs, prep.gt_sub, thick)
        for k in COUNT_FIELDS:
            acc[k].append(per[k])
        clear_prepared_cache()
        del hp, net_outs, decs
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


def crf_cand(head: str, beta_pair: float, beta_switch: float, role: str) -> dict:
    setting = {"beta_pair": float(beta_pair), "beta_switch": float(beta_switch)}
    return {"name": f"{head} beta_pair={beta_pair:g}, beta_switch={beta_switch:g}", "head": head, "net": head,
            "role": role, "params": dict(setting), "setting": setting, "is_current": False}


def crf_grid(head: str) -> list[dict]:
    return [crf_cand(head, bp, bs, "grid") for bp, bs in product(BETA_PAIR_GRID, BETA_SWITCH_GRID)]


def crf_extension(head: str, params: dict) -> list[dict]:
    """The one-time extension for a selection on an edge: the new candidates only (the extended axes crossed with all
    values of the other axis). Empty if the selection is not on an edge that can be extended."""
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
    existing = {c["name"] for c in crf_grid(head)}
    out = []
    for bp, bs in product(axes["beta_pair"], axes["beta_switch"]):
        c = crf_cand(head, bp, bs, "ext")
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


def first_pass(grid_recs: list[dict], base_ord: float, head: str) -> tuple[dict | None, list[dict]]:
    """The selection on the grid and, if it lies on an edge, the extension candidates of this head."""
    sel = select_f3c(grid_recs, base_ord)
    ext = [] if sel is None else crf_extension(head, sel["params"])
    return sel, ext


def final_pass(grid_recs: list[dict], ext_recs: list[dict], base_ord: float, sel1: dict | None,
               ext: list[dict]) -> dict:
    """The final selection: the first one if there is no extension, else the selection again on the union."""
    if sel1 is None:
        return {"selected": None, "extended": False, "extension": [], "records": grid_recs}
    if not ext:
        return {"selected": sel1, "extended": False, "extension": [], "records": grid_recs}
    recs = grid_recs + ext_recs
    return {"selected": select_f3c(recs, base_ord), "extended": True, "extension": [c["name"] for c in ext],
            "records": recs}


def select_all(base_setting: dict, run) -> dict:
    """Both heads: the base row and the grids in one pass; the extensions (if any) in a second pass over the shapes."""
    base = {"name": "base", "head": "base", "net": HEAD_NET, "role": "base", "params": {},
            "setting": dict(base_setting), "is_current": True}
    grids = {h: crf_grid(h) for h in HEADS}
    recs = run([base] + [c for h in HEADS for c in grids[h]])
    base_rec = recs[0]
    base_ord = base_rec["ord_recall"]
    by_head = {h: [r for r in recs[1:] if r["head"] == h] for h in HEADS}
    first = {h: first_pass(by_head[h], base_ord, h) for h in HEADS}
    ext_all = [c for h in HEADS for c in first[h][1]]
    ext_recs = run(ext_all) if ext_all else []
    heads = {}
    for h in HEADS:
        ext_h = [r for r in ext_recs if r["head"] == h]
        heads[h] = final_pass(by_head[h], ext_h, base_ord, first[h][0], first[h][1])
    return {"base": base_rec, "base_ord": base_ord, "heads": heads}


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
    mod = GrammarHead() if head == "grammar" else ContextHead()
    mod.load_state_dict(blob[head])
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


def c0_check(counts: dict, rows: list[p2l.RRow], ids: list[str], seed: int = 0) -> dict:
    """C0: the rows base, oc0 and h8 against ``results/p2l/per_shape.npz`` (ha0_sel, oc0, h8_sel), every count array,
    shape by shape, over the shapes run. Returns the mismatching shapes per field."""
    ref = np.load(P2L_PER_SHAPE)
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
    for key, ref_name in c0_rows(seed).items():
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
    return "\n".join(L) + "\n"


def cmd_report(args) -> int:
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
    L = ["# F3c-3 tuning: decoding betas of the CRF heads on the tuning shapes (val 200-249)", "",
         f"Shapes {doc['n_shapes']} (val positions {TUNE_START}-{TUNE_STOP - 1}), all 3 x 128^2 rays each. Device "
         f"{doc['device']}. Code HEAD {doc['code_head']}. Run time {doc['run_seconds']:.0f} s. Run dir "
         f"`{doc['run_dir']}`.", "",
         f"Ratio band [{RATIO_BAND[0]}, {RATIO_BAND[1]}]; ordinary recall at 0.002 >= base - {BASE_ORD_SLACK} "
         f"(base {fm(doc['base']['ord_recall'])}, limit {fm(doc['base_ord'] - BASE_ORD_SLACK)}); selection by F at h/2 "
         "pooled over [0,2). Base: head A s0 " + json.dumps(doc["base"]["setting"]) + ".", "",
         "## Checkpoints (lowest tuning NLL)", "", "| head | iteration | tuning NLL | file |", "|---|---|---|---|"]
    for h in HEADS:
        c = doc["checkpoints"][h]
        L.append(f"| {h} | {c['iteration']} | {fm(c['nll'])} | `{c['path']}` |")
    L += ["", "## NLL curve on the tuning shapes (mean per ray)", "",
          "| iteration | grammar | context |", "|---|---|---|"]
    for r in doc["nll_curve"]:
        L.append(f"| {r['iteration']} | {fm(r['tune_nll_grammar'])} | {fm(r['tune_nll_context'])} |")
    for h in HEADS:
        hd = doc["heads"][h]
        L += ["", f"## Selection: {h}", ""]
        s = hd["selected"]
        if s is None:
            L.append("Nothing qualifies: the betas are (0, 0) (default).")
        else:
            L.append(f"Selected {s['name']}: decoded/GT {fm(s['decoded_gt'], 3)}, ordinary recall "
                     f"{fm(s['ord_recall'])}, pooled F at h/2 {fm(s['f_pool_h2'])}. "
                     f"Extended grid: {'yes, ' + ', '.join(hd['extension']) if hd['extended'] else 'no'}.")
        L += ["", "| candidate | decoded/GT | in band | ord recall 0.002 | F [0,2) h/2 | F [0,1) h/2 | F [1,2) h/2 | "
              "status |", "|---|---|---|---|---|---|---|---|"]
        sel_name = s["name"] if s else None
        for r in hd["records"]:
            p = r["thin_prf"]["h/2"]
            status = "selected" if r["name"] == sel_name else ("extension" if r["name"] in hd["extension"] else "")
            L.append(f"| {r['name']} | {fm(r['decoded_gt'], 3)} | {'yes' if r['in_band'] else 'no'} | "
                     f"{fm(r['ord_recall'])} | {fm(r['f_pool_h2'])} | {fm(p['f_score'][0])} | {fm(p['f_score'][1])} | "
                     f"{status} |")
    return "\n".join(L) + "\n"


def cmd_tune(args) -> int:
    t0 = time.perf_counter()
    if int(args.head_seed) != 0:
        print("tune selects the betas on seed 0 only; for seed 1 use transfer", file=sys.stderr)
        return 2
    ids = shape_ids(SPLIT, DATA_ROOT)[TUNE_START:TUNE_STOP]
    if len(ids) != TUNE_STOP - TUNE_START:
        print(f"val.lst has {len(ids)} shapes after position {TUNE_START}; 50 expected", file=sys.stderr)
        return 2
    if args.limit is not None:
        ids = ids[: args.limit]
    device = torch.device(args.device)
    run_dir = Path(args.run_dir).expanduser()
    log = read_tune_log(run_dir)
    chosen = {}
    for h in HEADS:
        it, nll = choose_checkpoint(log, h, exists=lambda i: (run_dir / f"model_it{i}.pt").exists())
        chosen[h] = {"iteration": it, "nll": nll, "path": (run_dir / f"model_it{it}.pt").as_posix()}
    head_a, head_path = load_head_a(device)
    grammar, blob_g = load_crf(Path(chosen["grammar"]["path"]), "grammar", device)
    context, blob_c = load_crf(Path(chosen["context"]["path"]), "context", device)
    check_frozen(head_a, blob_g, head_path, "grammar")
    check_frozen(head_a, blob_c, head_path, "context")
    for h, blob in (("grammar", blob_g), ("context", blob_c)):
        if int(blob["iteration"]) != chosen[h]["iteration"]:
            raise ValueError(f"{h}: the file holds iteration {blob['iteration']}, the log chose {chosen[h]['iteration']}")
    base = base_setting()
    models = Models(head_a, grammar, context, {})
    print(f"tune: {len(ids)} shapes, device {args.device}; checkpoints "
          f"grammar {chosen['grammar']['iteration']}, context {chosen['context']['iteration']}", flush=True)
    sel = select_all(base, make_scorer(ids, models, device))
    doc = {"split": SPLIT, "shapes": ids, "n_shapes": len(ids), "device": args.device, "code_head": p2l._git_head(),
           "run_dir": run_dir.as_posix(), "checkpoints": chosen, "nll_curve": log, "base": sel["base"],
           "base_ord": sel["base_ord"], "heads": sel["heads"]}
    for h in HEADS:
        hd = sel["heads"][h]
        if hd["selected"] is None:
            print(f"{h}: nothing qualifies; betas (0, 0)", flush=True)
        else:
            print(f"{h}: selected {hd['selected']['name']} (extended {hd['extended']})", flush=True)
    doc["run_seconds"] = time.perf_counter() - t0
    if args.limit is not None:
        print(to_markdown_tune(doc))
        return 0
    chosen_json = {"base": {"net": HEAD_NET, "setting": base}, "run_dir": run_dir.as_posix()}
    for h in HEADS:
        s = sel["heads"][h]["selected"]
        kept = s is None
        beta_pair, beta_switch = DEFAULT_BETAS if kept else (s["params"]["beta_pair"], s["params"]["beta_switch"])
        chosen_json[h] = {"checkpoint": chosen[h]["path"], "iteration": chosen[h]["iteration"],
                          "tune_nll": chosen[h]["nll"], "beta_pair": beta_pair, "beta_switch": beta_switch,
                          "name": "default (0, 0)" if kept else s["name"], "kept_default": kept,
                          "extended": sel["heads"][h]["extended"]}
    doc["selected"] = chosen_json
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "tune.json").write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    (REPORT_DIR / "selected.json").write_text(json.dumps(chosen_json, indent=1), encoding="utf-8")
    (REPORT_DIR / "tune.md").write_text(to_markdown_tune(doc), encoding="utf-8")
    print(f"written to {REPORT_DIR}; run {doc['run_seconds']:.0f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune", help="select the betas of both heads on val 200-249")
    t.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    t.add_argument("--limit", type=int, default=None, help="the first n tuning shapes; prints, writes nothing")
    t.add_argument("--run-dir", default=str(RUN_DIR_DEFAULT), help="the training run (tune.jsonl, model_it*.pt)")
    t.add_argument("--head-seed", type=int, choices=HEAD_SEEDS, default=0)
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
    r.set_defaults(func=cmd_report)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
