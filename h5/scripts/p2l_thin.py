#!/usr/bin/env python
"""F2-2l tuning: the decoding setting of each network, selected on the tuning shapes (val 200-249). No evaluation.

    cd ~/PhD/convonet && .venv/bin/python h5/scripts/p2l_thin.py tune [--device cuda|cpu] [--limit n]

Shapes: positions 200 to 249 of ``val.lst`` only (50 shapes). Shapes 0 to 199 are the evaluation shapes and are not
read in this step. Rays: all 3 x 128^2 rays of every shape (``eval_rays.prepare_all``). One network pass per shape and
network; every candidate setting is decoded and scored from that pass, in a fork pool (numpy only in the workers).

Networks (read only, iteration 120000, seed 0):
- head_a: ``~/PhD/data/csgbox/h5_runs/head_a_p128_wpair003``. Current {"thr_sign": 0.5, "thr_pair": 0.3}; grid
  kappa in {0, .25, .5, .75, 1} x thr_pair in {.1, .15, .2, .25, .3} (Viterbi, ``ray_decode``).
- occfrac_128: ``~/PhD/runs/k1_128/K1_128_occfrac_128_p128``. Current {"occ_mode": "binarize"}; grid
  {"occ_mode": "binarize", "kappa": k} for k in {0, .25, .5, .75, 1}.
- hits_8: ``~/PhD/runs/k1_128/K1_128_hits_8_p128``. Grid thr in {.1, .2, ..., .7}; the current thr = 0.5 is in it.

Per candidate, summed over the shapes and the three axes: decoded/GT and whether it is in ``RATIO_BAND``; the ordinary
recall at 0.002 (``f2h_recall_split``: mir matching, tolerance min(0.002, MIR_THICKNESS_FACTOR x local thickness)); the
thin-feature counts, recall, precision and F-score in the bins [0,1) and [1,2) at the absolute tolerances 0.002, h/2
and h (``thin_prf.thin_prf_counts``, no thickness cap).

Selection (the same rule for the three networks, ``select_setting``): among the candidates in the ratio band whose
ordinary recall is at least (current ordinary recall - ORD_SLACK), the one with the highest F-score at h/2 in the bin
[0,1); ties go to the first in candidate order (the current setting first for head_a and occfrac, then the grid in
its order). If the selected candidate lies on an edge of its grid, the grid is extended once in that direction
(``extension_candidates``: kappa up to 1.5; thr_pair down to 0.07 and up to 0.4; hits_8 thr down to 0.05 and up to 0.8,
each crossed with all values of the other parameter) and the selection is repeated on the union; there is no further
extension. kappa = 0 is not an edge. If no candidate qualifies, the network keeps its current setting.

Built-in checks, before any selection (a failure stops the run with status 2 and writes nothing): head_a with
kappa = 0 and thr_pair = 0.3 has exactly the counts of the current head_a setting; occfrac_128 with kappa = 0 has exactly
the counts of binarize.

Output (not with ``--limit``): ``h5/results/p2l/tune.md``, ``tune.json`` and ``selected.json`` (network -> setting).
``--limit n`` runs the first n tuning shapes, prints the summary to stdout and writes nothing.

Report (``report`` subcommand, F2-2l report, ``docs/f2-2l-report.md``): the selected settings on val positions 0 to 199,
all 3 x 128^2 rays per shape, iteration 120000. Networks: head A s0 and s1 (current, selected, selected kappa with the
pair bit off), occfrac_128 s0 and s1 (binarize), hits_8 s0 (thr 0.5 and the selected 0.8). Built-in check C0 first, on
the 4096 fixed rays of the same shapes against ``results/f5/report.json`` (a failure stops the run with status 2 and
writes nothing). Then the main pass on all rays. The rule (``evaluate_rule``) and the paired bootstrap, the
concentration and the in-cell / across tables are descriptive or rule-only, as the task specifies. Outputs:
``results/p2l/report.md``, ``report.json``, ``per_shape.npz``. ``report --limit n`` prints and writes nothing; C0 is
computed on those shapes but not compared.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Callable

H5_DIR = Path(__file__).resolve().parents[1]
SCRIPTS = H5_DIR / "scripts"
sys.path.insert(0, str(H5_DIR))  # h5/eval_rays.py before scripts/eval_rays.py
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from eval_rays import (  # noqa: E402
    H,
    N_SMALL_BINS,
    RATIO_BAND,
    clear_prepared_cache,
    decode_by_axis,
    prepare_all,
    prepare_fixed,
    run_decoder,
    setting_name,
)
from data import DATA_ROOT, shape_ids  # noqa: E402
from models import load_trained  # noqa: E402
from thin_prf import BIN_LABELS, COUNT_KEYS, add_counts, gt_thin_recall, match_partners, prf, thin_prf_counts  # noqa: E402
from csgbox.ceilings import RayHits, _ordinary_mask, cell_index, local_thickness, thin_bins, thin_pairs  # noqa: E402
from csgbox.constants import GATE_HIT_DELTA, GEN_CHECK_N, MIR_THICKNESS_FACTOR  # noqa: E402
from csgbox.thin import CLASSES  # noqa: E402

SPLIT: str = "val"
TUNE_START, TUNE_STOP = 200, 250  # tuning shapes: val positions 200 to 249
N_TUNE_SHAPES: int = TUNE_STOP - TUNE_START
ITER: int = 120000
HEAD_PATH = Path("~/PhD/data/csgbox/h5_runs/head_a_p128_wpair003/model_it120000.pt").expanduser()
OCC_PATH = Path("~/PhD/runs/k1_128/K1_128_occfrac_128_p128/model_it120000.pt").expanduser()
HITS8_PATH = Path("~/PhD/runs/k1_128/K1_128_hits_8_p128/model_it120000.pt").expanduser()
KAPPAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
HEAD_PAIRS: tuple[float, ...] = (0.1, 0.15, 0.2, 0.25, 0.3)
HITS_THRS: tuple[float, ...] = tuple(round(0.1 * i, 1) for i in range(1, 8))
ORD_TOL: float = GATE_HIT_DELTA  # the ordinary recall at 0.002
ORD_SLACK: float = 0.02  # the ordinary recall must be at least current - ORD_SLACK
TOLS: dict[str, float] = {"0.002": GATE_HIT_DELTA, "h/2": H / 2.0, "h": H}
REPORT_DIR = H5_DIR / "results" / "p2l"
POOL_SIZE: int = max(1, min(22, (os.cpu_count() or 2) - 2))

_JOB: dict = {}  # the shape being scored; set before each fork pool, read by the workers


@dataclass
class Net:
    name: str
    path: Path
    target: str
    current: dict  # the current setting (as decode_by_axis reads it)
    current_params: dict  # its place in the grid, for the edge test
    axes: dict  # parameter -> grid values; the grid is their product in this key order
    make: Callable[[dict], dict]  # parameters -> setting
    rules: tuple = ()  # (parameter, "up" or "down", new value): extension of the edge at the max or min of the axis
    check_params: dict | None = None  # grid point that must have the counts of the current setting
    checks: list = field(default_factory=list)


def networks() -> list[Net]:
    def head(p):
        return {"kappa": p["kappa"], "thr_pair": p["thr_pair"]}

    def occ(p):
        return {"occ_mode": "binarize", "kappa": p["kappa"]}

    def hits(p):
        return {"thr": p["thr"]}

    return [
        Net("head_a", HEAD_PATH, "head_a", {"thr_sign": 0.5, "thr_pair": 0.3}, {"kappa": 0.0, "thr_pair": 0.3},
            {"kappa": KAPPAS, "thr_pair": HEAD_PAIRS}, head,
            (("kappa", "up", 1.5), ("thr_pair", "down", 0.07), ("thr_pair", "up", 0.4)),
            check_params={"kappa": 0.0, "thr_pair": 0.3}),
        Net("occfrac_128", OCC_PATH, "occfrac_128", {"occ_mode": "binarize"}, {"kappa": 0.0},
            {"kappa": KAPPAS}, occ, (("kappa", "up", 1.5),), check_params={"kappa": 0.0}),
        Net("hits_8", HITS8_PATH, "hits_8", {"thr": 0.5}, {"thr": 0.5},
            {"thr": HITS_THRS}, hits, (("thr", "down", 0.05), ("thr", "up", 0.8)), check_params=None),
    ]


def grid_candidates(net: Net) -> list[dict]:
    """The grid of a network in grid order (the first axis is the outer loop)."""
    keys = list(net.axes)
    out = []
    for vals in product(*net.axes.values()):
        p = dict(zip(keys, vals))
        s = net.make(p)
        out.append({"name": setting_name(s), "params": p, "setting": s, "is_current": False})
    return out


def candidates(net: Net) -> list[dict]:
    """The current setting first, then the grid; the current one is not repeated if it is a grid point."""
    grid = grid_candidates(net)
    cur = {"name": setting_name(net.current), "params": dict(net.current_params), "setting": dict(net.current),
           "is_current": True}
    if any(c["name"] == cur["name"] for c in grid):
        return [dict(c, is_current=(c["name"] == cur["name"])) for c in grid]
    return [cur] + grid


def extension_candidates(net: Net, params: dict) -> list[dict]:
    """The one-time extension of the grid for a selected candidate on an edge: new candidates only (grid order)."""
    axes = {k: list(v) for k, v in net.axes.items()}
    changed = False
    for param, direction, new in net.rules:
        if param not in axes or param not in params:
            continue
        vals = axes[param]
        if direction == "up" and np.isclose(params[param], max(vals)):
            axes[param] = vals + [new]
            changed = True
        elif direction == "down" and np.isclose(params[param], min(vals)):
            axes[param] = [new] + vals
            changed = True
    if not changed:
        return []
    existing = {c["name"] for c in grid_candidates(net)}
    out = []
    keys = list(axes)
    for vals in product(*axes.values()):
        p = dict(zip(keys, vals))
        s = net.make(p)
        name = setting_name(s)
        if name not in existing:
            out.append({"name": name, "params": p, "setting": s, "is_current": False})
            existing.add(name)
    return out


def select_setting(records: list[dict], current_name: str) -> dict | None:
    """The selection rule (see the module docstring). ``records`` in candidate order; None if nothing qualifies."""
    cur = next(r for r in records if r["name"] == current_name)
    limit = cur["ord_recall"] - ORD_SLACK
    ok = [r for r in records if r["in_band"] and r["ord_recall"] >= limit - 1e-12]
    if not ok:
        return None
    best = ok[0]
    for r in ok[1:]:
        if r["f_h2_0"] > best["f_h2_0"]:  # strict: ties keep the first in order
            best = r
    return best


def tune_network(net: Net, run_fn: Callable[[list[dict]], list[dict]], current_name: str | None = None) -> dict:
    """Candidates, one selection, at most one extension of the grid and the selection again on the union.

    ``run_fn(cands)`` returns one record per candidate, in order (``name``, ``params``, ``setting``, ``in_band``,
    ``ord_recall``, ``f_h2_0`` and the rest of ``_record``).
    """
    current_name = current_name or setting_name(net.current)
    recs = run_fn(candidates(net))
    sel = select_setting(recs, current_name)
    extended, ext = False, []
    if sel is not None:
        ext = extension_candidates(net, sel["params"])
        if ext:
            extended = True
            recs = recs + run_fn(ext)
            sel = select_setting(recs, current_name)
    kept = sel is None
    final = next(r for r in recs if r["name"] == current_name) if kept else sel
    return {"records": recs, "selected": final["name"], "setting": final["setting"], "extended": extended,
            "kept_current": kept, "extension_settings": [c["name"] for c in ext], "current": current_name}


def _score_candidate(i: int) -> dict:
    """Counts of candidate i on the shape in ``_JOB``, summed over the three axes. Runs in a forked worker."""
    job = _JOB
    dec = decode_by_axis(job["target"], job["outputs"], job["ray_axis"], job["settings"][i])
    res = {"gt_hits": 0, "dec_hits": 0, "n_ord": 0, "ord_rec": 0, "thin": {}}
    for a in range(3):
        gt, d = job["gt_sub"][a], dec[a]
        res["gt_hits"] += int(gt.t.size)
        res["dec_hits"] += int(d.t.size)
        ordinary = _ordinary_mask(gt, a)
        gm, _dm, _partner = match_partners(gt, d, np.minimum(ORD_TOL, MIR_THICKNESS_FACTOR * job["thick"][a]))
        res["n_ord"] += int(ordinary.sum())
        res["ord_rec"] += int((gm & ordinary).sum())
        for name, tol in TOLS.items():
            part = thin_prf_counts(gt, d, a, tol)
            res["thin"][name] = add_counts(res["thin"].get(name), part)
    return res


def _merge(acc: dict | None, part: dict) -> dict:
    if acc is None:
        return {"gt_hits": part["gt_hits"], "dec_hits": part["dec_hits"], "n_ord": part["n_ord"],
                "ord_rec": part["ord_rec"], "thin": {k: add_counts(None, v) for k, v in part["thin"].items()}}
    for key in ("gt_hits", "dec_hits", "n_ord", "ord_rec"):
        acc[key] += part[key]
    for name, counts in part["thin"].items():
        acc["thin"][name] = add_counts(acc["thin"][name], counts)
    return acc


def _record(cand: dict, tot: dict) -> dict:
    """The record of one candidate: counts, ratio, band, ordinary recall and thin PRF per tolerance."""
    ratio = tot["dec_hits"] / tot["gt_hits"]
    thin_raw = {name: {k: [int(x) for x in v[k]] for k in COUNT_KEYS} for name, v in tot["thin"].items()}
    thin_prf = {}
    for name in TOLS:
        p = prf(tot["thin"][name])
        thin_prf[name] = {k: [float(x) for x in v] for k, v in p.items()}
    return {
        "name": cand["name"], "params": cand["params"], "setting": cand["setting"], "is_current": cand["is_current"],
        "gt_hits": tot["gt_hits"], "dec_hits": tot["dec_hits"], "decoded_gt": ratio,
        "in_band": bool(RATIO_BAND[0] <= ratio <= RATIO_BAND[1]),
        "n_ordinary": tot["n_ord"], "ord_recall": tot["ord_rec"] / tot["n_ord"],
        "counts": {"gt_hits": tot["gt_hits"], "dec_hits": tot["dec_hits"], "n_ord": tot["n_ord"],
                   "ord_rec": tot["ord_rec"], "thin": thin_raw},
        "thin_prf": thin_prf,
        "f_h2_0": thin_prf["h/2"]["f_score"][0],
    }


def score_pass(model, net: Net, cands: list[dict], ids: list[str], device) -> list[dict]:
    """One network pass per shape; all candidates scored from it. Returns one record per candidate."""
    totals: list[dict | None] = [None] * len(cands)
    settings = [c["setting"] for c in cands]
    for sid in ids:
        prep = prepare_all(sid, DATA_ROOT)
        outs = run_decoder(model, prep, device, root=DATA_ROOT)
        thick = [local_thickness(prep.gt_sub[a]) for a in range(3)]
        _JOB.clear()
        _JOB.update(target=net.target, outputs=outs, ray_axis=prep.ray_axis, gt_sub=prep.gt_sub, thick=thick,
                    settings=settings)
        with mp.get_context("fork").Pool(min(POOL_SIZE, len(cands))) as pool:
            res = pool.map(_score_candidate, range(len(cands)), chunksize=1)
        for i, part in enumerate(res):
            totals[i] = _merge(totals[i], part)
        _JOB.clear()
        clear_prepared_cache()
        del outs, prep
    return [_record(c, t) for c, t in zip(cands, totals)]


def _find(records: list[dict], params: dict) -> dict | None:
    """The grid candidate (not the current one) with the given parameters."""
    for r in records:
        if r["is_current"]:
            continue
        if all(np.isclose(r["params"][k], v) for k, v in params.items()):
            return r
    return None


def run_checks(net: Net, records: list[dict]) -> list[dict]:
    """The built-in checks of a network: the grid point of ``check_params`` has the counts of the current setting."""
    if net.check_params is None:
        return []
    cur = next(r for r in records if r["is_current"])
    grid = _find(records, net.check_params)
    if grid is None:
        return [{"check": net.name, "ok": False, "reason": "grid point not found"}]
    return [{"check": f"{net.name}: {grid['name']} vs current {cur['name']}", "ok": grid["counts"] == cur["counts"],
             "grid": grid["name"], "current": cur["name"]}]


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=H5_DIR, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _f(x: float, d: int = 4) -> str:
    return "n/a" if x is None or x != x else f"{x:.{d}f}"


def _thin_table(recs: list[dict], tol: str) -> list[str]:
    cols = ["setting"]
    for b in ("[0,1)", "[1,2)"):
        cols += [f"GT {b}", f"rec {b}", f"dec {b}", f"cor {b}", f"R {b}", f"P {b}", f"F {b}"]
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in recs:
        cells = [r["name"]]
        for b in range(2):
            c = r["counts"]["thin"][tol]
            p = r["thin_prf"][tol]
            cells += [str(c["n_gt"][b]), str(c["n_gt_recalled"][b]), str(c["n_dec"][b]), str(c["n_dec_correct"][b]),
                      _f(p["recall"][b]), _f(p["precision"][b]), _f(p["f_score"][b])]
        L.append("| " + " | ".join(cells) + " |")
    return L


def to_markdown(doc: dict) -> str:
    L = ["# F2-2l tuning: decoding settings on the tuning shapes (val 200-249)", "",
         f"Shapes: {doc['n_shapes']} (val positions {TUNE_START}-{TUNE_STOP - 1}), {doc['rays_per_shape']} rays each "
         f"(all 3 x 128^2). Device {doc['device']}. Iteration {ITER}, seed 0. Code HEAD {doc['code_head']}. "
         f"Run time {doc['run_seconds']:.0f} s. Pool workers {doc['pool_size']}.", "",
         f"Ratio band [{RATIO_BAND[0]}, {RATIO_BAND[1]}]; ordinary recall limit: current - {ORD_SLACK}. "
         "Tolerances: 0.002, h/2, h (absolute; h = cell_size(128)). Thin bins: L/h in [0,1) and [1,2).", "",
         "## Checkpoints", ""]
    for name, net in doc["networks"].items():
        L.append(f"- {name}: `{net['checkpoint']}`")
    L += ["", "## Built-in checks", ""]
    for c in doc["checks"]:
        L.append(f"- {c['check']}: {'equal' if c['ok'] else 'NOT EQUAL'}")
    L += ["", "## Selection", "",
          "| network | role | setting | decoded/GT | in band | ord recall 0.002 | R [0,1) h/2 | P [0,1) h/2 | "
          "F [0,1) h/2 | R [1,2) h/2 | P [1,2) h/2 | F [1,2) h/2 | grid extended |",
          "|" + "---|" * 13]
    for name, net in doc["networks"].items():
        cur = next(r for r in net["candidates"] if r["name"] == net["current"])
        sel = next(r for r in net["candidates"] if r["name"] == net["selected"])
        for role, r in (("current", cur), ("selected", sel)):
            p = r["thin_prf"]["h/2"]
            ext = ("yes" if net["extended"] else "no") if role == "selected" else ""
            if role == "selected" and net["kept_current"]:
                ext = "kept current (nothing qualifies)"
            L.append(f"| {name} | {role} | {r['name']} | {_f(r['decoded_gt'], 3)} | {'yes' if r['in_band'] else 'no'} | "
                     f"{_f(r['ord_recall'])} | {_f(p['recall'][0])} | {_f(p['precision'][0])} | {_f(p['f_score'][0])} | "
                     f"{_f(p['recall'][1])} | {_f(p['precision'][1])} | {_f(p['f_score'][1])} | {ext} |")
    for name, net in doc["networks"].items():
        L += ["", f"## {name}", "", f"Extension settings added: {', '.join(net['extension_settings']) or 'none'}.", "",
              "### Ratio and ordinary recall", "",
              "| setting | GT hits | decoded hits | decoded/GT | in band | ordinary hits | ord recall 0.002 |",
              "|---|---|---|---|---|---|---|"]
        for r in net["candidates"]:
            L.append(f"| {r['name']} | {r['gt_hits']} | {r['dec_hits']} | {_f(r['decoded_gt'], 3)} | "
                     f"{'yes' if r['in_band'] else 'no'} | {r['n_ordinary']} | {_f(r['ord_recall'])} |")
        for tol in TOLS:
            L += ["", f"### Thin features, tolerance {tol}", ""] + _thin_table(net["candidates"], tol)
    return "\n".join(L) + "\n"


def cmd_tune(args) -> int:
    t0 = time.perf_counter()
    ids = shape_ids(SPLIT, DATA_ROOT)[TUNE_START:TUNE_STOP]
    if len(ids) != N_TUNE_SHAPES:
        print(f"val.lst has {len(ids)} shapes after position {TUNE_START}; {N_TUNE_SHAPES} expected", file=sys.stderr)
        return 2
    if args.limit is not None:
        ids = ids[: args.limit]
    device = torch.device(args.device)
    doc = {"split": SPLIT, "shapes": ids, "n_shapes": len(ids), "rays_per_shape": 3 * 128 * 128, "device": args.device,
           "code_head": _git_head(), "pool_size": POOL_SIZE, "checkpoints": {}, "networks": {}, "checks": []}
    selected = {}
    for net in networks():
        doc["checkpoints"][net.name] = net.path.as_posix()
        model, _blob = load_trained(net.path, device, net.target)
        t_net = time.perf_counter()
        out = tune_network(net, lambda cands: score_pass(model, net, cands, ids, device))
        del model
        checks = run_checks(net, out["records"][: len(candidates(net))])
        doc["checks"] += checks
        if not all(c["ok"] for c in checks):
            print(f"built-in check failed for {net.name}: {checks}; no report written", file=sys.stderr)
            return 2
        cur_name = out["current"]
        doc["networks"][net.name] = {
            "checkpoint": net.path.as_posix(), "target": net.target, "current": cur_name,
            "candidates": out["records"], "selected": out["selected"], "setting": out["setting"],
            "extended": out["extended"], "kept_current": out["kept_current"],
            "extension_settings": out["extension_settings"],
            "network_seconds": time.perf_counter() - t_net,
        }
        selected[net.name] = out["setting"]
        print(f"{net.name}: selected {out['selected']} (extended {out['extended']}, kept current {out['kept_current']})"
              f", {len(out['records'])} candidates, {time.perf_counter() - t_net:.0f} s", flush=True)
    doc["run_seconds"] = time.perf_counter() - t0
    text = to_markdown(doc)
    if args.limit is not None:
        print(text)
        return 0
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "tune.json").write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    (REPORT_DIR / "tune.md").write_text(text, encoding="utf-8")
    (REPORT_DIR / "selected.json").write_text(json.dumps(selected, indent=1), encoding="utf-8")
    print(f"written to {REPORT_DIR}; run {doc['run_seconds']:.0f} s")
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# F2-2l report: the selected settings on the evaluation shapes (val 0-199), the rule and the descriptive tables.
# ---------------------------------------------------------------------------------------------------------------------

EVAL_START, EVAL_STOP = 0, 200  # evaluation shapes: val positions 0 to 199
C0_RAYS: int = 4096  # the fixed rays of the built-in check (the F5 / F2-2f setting)
TOL_VALUES: tuple[float, ...] = (GATE_HIT_DELTA, H / 2.0, H)  # the tolerances of the thin tables
TOL_NAMES: tuple[str, ...] = ("0.002", "h/2", "h")
I_HALF: int = 1  # index of h/2 in TOL_NAMES
PAIR_OFF_THR: float = 2.0  # thr_pair above 1: the pair bit is never set
BOOT_B: int = 10000
BOOT_SEED: int = 0
CONC_TOP: tuple[int, ...] = (1, 2, 5, 10)
CONC_DROP: tuple[int, ...] = (5, 10)
CONC_MIN_GT: int = 100  # shapes with at least this many GT features in [0,1) for the per-shape median and mean
CROSS_EDGES: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0)  # L/h bins of the in-cell / across table
CROSS_LABELS: tuple[str, ...] = ("[0,0.5)", "[0.5,1)", "[1,2)")
D1_F_FACTOR: float = 1.3
D1_ORD_SLACK: float = 0.02
T3_F_FACTOR: float = 2.0
WALL_IDX, GAP_IDX = CLASSES.index("wall"), CLASSES.index("gap")
N_CELLS: int = GEN_CHECK_N  # the cell index of 5c: N = 128


@dataclass(frozen=True)
class RRow:
    key: str  # short key used in the arrays and the json
    label: str
    net: str  # a key of REPORT_NAMES
    setting: dict
    role: str  # current, selected, pair_off or binarize


def report_networks() -> dict[str, tuple[Path, str]]:
    """Network name -> (checkpoint, target). Read only, iteration ``ITER``."""
    return {
        "head_a_s0": (Path("~/PhD/data/csgbox/h5_runs/head_a_p128_wpair003").expanduser(), "head_a"),
        "head_a_s1": (Path("~/PhD/data/csgbox/h5_runs/head_a_p128_wpair003_s1").expanduser(), "head_a"),
        "occfrac_s0": (Path("~/PhD/runs/k1_128/K1_128_occfrac_128_p128").expanduser(), "occfrac_128"),
        "occfrac_s1": (Path("~/PhD/data/csgbox/h5_runs/occfrac_128_p128_s1").expanduser(), "occfrac_128"),
        "hits_8_s0": (Path("~/PhD/runs/k1_128/K1_128_hits_8_p128").expanduser(), "hits_8"),
    }


def report_rows(sel: dict) -> list[RRow]:
    """The ten rows of the report. ``sel`` is ``selected.json``; the selected head A setting is shared by both seeds."""
    ha = {"kappa": sel["head_a"]["kappa"], "thr_pair": sel["head_a"]["thr_pair"]}
    off = {"kappa": ha["kappa"], "thr_pair": PAIR_OFF_THR}
    occ = dict(sel["occfrac_128"])
    rows = []
    for s in (0, 1):
        rows += [RRow(f"ha{s}_cur", f"head_a s{s} current (sign 0.5, pair 0.3)", f"head_a_s{s}",
                      {"thr_sign": 0.5, "thr_pair": 0.3}, "current"),
                 RRow(f"ha{s}_sel", f"head_a s{s} selected (kappa {ha['kappa']:g}, pair {ha['thr_pair']:g})",
                      f"head_a_s{s}", ha, "selected"),
                 RRow(f"ha{s}_off", f"head_a s{s} selected kappa, pair off", f"head_a_s{s}", off, "pair_off")]
    for s in (0, 1):
        rows.append(RRow(f"oc{s}", f"occfrac s{s} binarize", f"occfrac_s{s}", occ, "binarize"))
    rows += [RRow("h8_cur", "hits_8 s0 thr 0.5", "hits_8_s0", {"thr": 0.5}, "current"),
             RRow("h8_sel", f"hits_8 s0 selected thr {sel['hits_8']['thr']:g}", "hits_8_s0", dict(sel["hits_8"]),
                  "selected")]
    return rows


def _job_report(j: tuple[int, int]) -> dict:
    """Counts of one (row, axis) of the shape in ``_JOB``. Runs in a forked worker (numpy only)."""
    r, a = j
    job = _JOB
    d = job["decs"][r][a]
    gt = job["gt"][a]
    thick = job["thick"][a]
    ordinary = _ordinary_mask(gt, a)
    gm, _dm, _partner = match_partners(gt, d, np.minimum(GATE_HIT_DELTA, MIR_THICKNESS_FACTOR * thick))
    k, length, cls = thin_pairs(gt, a)
    small = np.isin(cls.astype(int), [WALL_IDX, GAP_IDX]) & (thin_bins(length, H) < N_SMALL_BINS)
    thin = np.zeros((len(TOL_VALUES), 2, len(COUNT_KEYS)), dtype=np.int64)
    for t_i, tol in enumerate(TOL_VALUES):
        c = thin_prf_counts(gt, d, a, tol)
        thin[t_i] = np.stack([c[key] for key in COUNT_KEYS], axis=-1)
    kg, lg, rec = gt_thin_recall(gt, d, a, H / 2.0)
    same = cell_index(gt.t[kg], N_CELLS) == cell_index(gt.t[kg + 1], N_CELLS)
    lh = lg / H
    cross = np.zeros((len(CROSS_LABELS), 2, 2), dtype=np.int64)  # [L/h bin][0 in one cell, 1 across][n_gt, n_rec]
    for b in range(len(CROSS_LABELS)):
        inb = (lh >= CROSS_EDGES[b]) & (lh < CROSS_EDGES[b + 1])
        for col, sel_cell in ((0, same), (1, ~same)):
            m = inb & sel_cell
            cross[b, col, 0] = int(m.sum())
            cross[b, col, 1] = int((m & rec).sum())
    return {"gt_hits": int(gt.t.size), "dec_hits": int(d.t.size), "n_ord": int(ordinary.sum()),
            "ord_rec": int((gm & ordinary).sum()), "m_small": int(small.sum()),
            "m_rec": int((gm[k] & gm[k + 1] & small).sum()), "thin": thin, "cross": cross}


def score_shapes(preps, rows: list[RRow], models: dict, device) -> dict:
    """Counts of every row on every shape. ``preps`` yields one ``Prepared`` per shape; one network pass per network
    and shape, the decoded rays of all rows, and the (row, axis) counts in a fork pool."""
    n_rows = len(rows)
    acc = {"gt_hits": [], "dec_hits": [], "n_ord": [], "ord_rec": [], "m_small": [], "m_rec": [], "thin": [], "cross": []}
    for prep in preps:
        t0 = time.perf_counter()
        thick = [local_thickness(prep.gt_sub[a]) for a in range(3)]
        decs: list[list[RayHits]] = [None] * n_rows
        for name, (model, target) in models.items():
            outs = run_decoder(model, prep, device, root=DATA_ROOT)
            for r, row in enumerate(rows):
                if row.net == name:
                    decs[r] = decode_by_axis(target, outs, prep.ray_axis, row.setting)
            del outs
        _JOB.clear()
        _JOB.update(decs=decs, gt=prep.gt_sub, thick=thick)
        jobs = [(r, a) for r in range(n_rows) for a in range(3)]
        with mp.get_context("fork").Pool(min(POOL_SIZE, len(jobs))) as pool:
            res = pool.map(_job_report, jobs, chunksize=1)
        _JOB.clear()
        per_row = {}
        for (r, _a), part in zip(jobs, res):
            cur = per_row.setdefault(r, {k: 0 for k in ("gt_hits", "dec_hits", "n_ord", "ord_rec", "m_small", "m_rec")}
                                     | {"thin": 0, "cross": 0})
            for k in ("gt_hits", "dec_hits", "n_ord", "ord_rec", "m_small", "m_rec"):
                cur[k] += part[k]
            cur["thin"] = cur["thin"] + part["thin"] if isinstance(cur["thin"], np.ndarray) else part["thin"].copy()
            cur["cross"] = cur["cross"] + part["cross"] if isinstance(cur["cross"], np.ndarray) else part["cross"].copy()
        for k in ("gt_hits", "dec_hits", "n_ord", "ord_rec", "m_small", "m_rec"):
            acc[k].append([per_row[r][k] for r in range(n_rows)])
        acc["thin"].append(np.stack([per_row[r]["thin"] for r in range(n_rows)]))
        acc["cross"].append(np.stack([per_row[r]["cross"] for r in range(n_rows)]))
        clear_prepared_cache()
        print(f"  shape {len(acc['gt_hits'])}: {time.perf_counter() - t0:.1f} s", flush=True)
    out = {k: np.asarray(v, dtype=np.int64) for k, v in acc.items()}
    if not acc["gt_hits"]:
        raise ValueError("no shapes")
    return out


def _seq_counts(thin: np.ndarray, r: int, tol: int, bins: tuple[int, ...]) -> np.ndarray:
    """Summed counts (COUNT_KEYS order) of row r at one tolerance over the bins given and all shapes in ``thin``."""
    return thin[:, r, tol][:, list(bins), :].sum(axis=(0, 1))


def _f_of(vec) -> dict:
    """Recall, precision and F-score of one summed count vector (COUNT_KEYS order), as floats."""
    c = {k: np.array([v], dtype=np.float64) for k, v in zip(COUNT_KEYS, vec)}
    p = prf(c)
    return {"recall": float(p["recall"][0]), "precision": float(p["precision"][0]), "f_score": float(p["f_score"][0])}


def boot_weights(n: int, B: int, seed: int) -> np.ndarray:
    """(B, n) resample counts: row b counts how often each shape is drawn in resample b (with replacement)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    W = np.zeros((B, n), dtype=np.float64)
    np.add.at(W, (np.arange(B)[:, None], idx), 1.0)
    return W


def boot_f(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    """F-score (bin pooled as given in X, (n, 5) per shape) of every resample: the sums W @ X and the prf of them."""
    S = W @ X.astype(np.float64)
    c = {k: S[:, i] for i, k in enumerate(COUNT_KEYS)}
    return prf(c)["f_score"]


def paired_boot(W: np.ndarray, Xa: np.ndarray, Xb: np.ndarray, kind: str) -> dict:
    """Paired bootstrap of F_a - F_b (kind "diff") or F_a / F_b (kind "ratio") over the same resamples."""
    fa, fb = boot_f(W, Xa), boot_f(W, Xb)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = fa - fb if kind == "diff" else np.where(fb > 0, fa / np.where(fb > 0, fb, 1.0), np.nan)
    point_a, point_b = _f_of(Xa.sum(axis=0))["f_score"], _f_of(Xb.sum(axis=0))["f_score"]
    point = point_a - point_b if kind == "diff" else (point_a / point_b if point_b > 0 else float("nan"))
    ok = ~np.isnan(stat)
    lo, hi = np.percentile(stat[ok], [2.5, 97.5]) if ok.any() else (float("nan"), float("nan"))
    return {"point": float(point), "ci95": [float(lo), float(hi)], "n_nan": int((~ok).sum()), "kind": kind}


def concentration(thin: np.ndarray, r: int) -> dict:
    """5b for row r: share of the recalled GT features in [0,1) (h/2) held by the top shapes; F without the shapes with
    the most GT features in [0,1); the median and mean of the per-shape F over shapes with >= CONC_MIN_GT features."""
    n_gt = thin[:, r, I_HALF, 0, 0]
    rec = thin[:, r, I_HALF, 0, 1]
    total = int(rec.sum())
    order = np.argsort(-rec, kind="stable")
    shares = {str(k): (float(rec[order[:k]].sum() / total) if total else float("nan")) for k in CONC_TOP}
    by_gt = np.argsort(-n_gt, kind="stable")
    F_without = {}
    for d in CONC_DROP:
        keep = np.ones(n_gt.size, dtype=bool)
        keep[by_gt[:d]] = False
        F_without[str(d)] = _f_of(thin[keep, r, I_HALF, 0, :].sum(axis=0))["f_score"]
    per_shape = prf({k: thin[:, r, I_HALF, 0, i].astype(np.float64) for i, k in enumerate(COUNT_KEYS)})["f_score"]
    sel = n_gt >= CONC_MIN_GT
    vals = per_shape[sel]
    return {"recalled_total": total, "share_top": shares, "F_without_top_gt": F_without,
            "F_all": _f_of(thin[:, r, I_HALF, 0, :].sum(axis=0))["f_score"],
            "n_shapes_min_gt": int(sel.sum()),
            "per_shape_F_median": float(np.median(vals)) if vals.size else float("nan"),
            "per_shape_F_mean": float(np.mean(vals)) if vals.size else float("nan"),
            "top_shapes_by_recalled": [int(i) for i in order[:10]],
            "top_shapes_by_gt": [int(i) for i in by_gt[:10]]}


def evaluate_rule(per_seed: dict[int, dict]) -> dict:
    """The rule (D1, T3). ``per_seed[s]`` holds the numbers of seed s: ``f_cur``, ``f_sel`` (F at h/2 in [0,1) of head A
    with the current and the selected decoding), ``ord_sel``, ``ord_occ`` (ordinary recall at 0.002), ``ratio_sel``
    (decoded/GT of head A selected) and ``f_occ`` (F of occfrac_128, same seed). Returns every number and verdict."""
    seeds = sorted(per_seed)
    out: dict = {"seeds": {}, "D1": True, "T3": True}
    d1_all = True
    for s in seeds:
        v = per_seed[s]
        c1 = v["f_sel"] >= D1_F_FACTOR * v["f_cur"]
        c2 = v["ord_sel"] >= v["ord_occ"] - D1_ORD_SLACK
        c3 = RATIO_BAND[0] <= v["ratio_sel"] <= RATIO_BAND[1]
        d1_all = d1_all and c1 and c2 and c3
        out["seeds"][str(s)] = {**v, "D1_F_ratio": v["f_sel"] / v["f_cur"] if v["f_cur"] > 0 else float("nan"),
                                "D1_F_ok": bool(c1), "D1_ord_diff": v["ord_sel"] - v["ord_occ"],
                                "D1_ord_ok": bool(c2), "D1_ratio_ok": bool(c3)}
    out["D1"] = bool(d1_all)
    t3_all = True
    for s in seeds:
        v = per_seed[s]
        f_head = v["f_sel"] if out["D1"] else v["f_cur"]
        ok = f_head >= T3_F_FACTOR * v["f_occ"]
        t3_all = t3_all and ok
        out["seeds"][str(s)].update({
            "T3_decoding": "selected" if out["D1"] else "current", "T3_f_head": f_head,
            "T3_ratio_selected": v["f_sel"] / v["f_occ"] if v["f_occ"] > 0 else float("nan"),
            "T3_ratio_current": v["f_cur"] / v["f_occ"] if v["f_occ"] > 0 else float("nan"),
            "T3_ok": bool(ok)})
    out["T3"] = bool(t3_all)
    return out


def _fmt(x, d: int = 4) -> str:
    return "n/a" if x is None or x != x else f"{float(x):.{d}f}"


def _pct(x) -> str:
    return "n/a" if x is None or x != x else f"{100 * float(x):.1f} %"


def _row_summary(thin, gt_hits, dec_hits, n_ord, ord_rec, r: int, tol: int) -> dict:
    """Everything of one row at one tolerance: the counts per bin (and pooled), their prf, and the ratio/ordinary."""
    out = {"decoded_gt": float(dec_hits[:, r].sum() / gt_hits[:, r].sum()),
           "ord_recall": float(ord_rec[:, r].sum() / n_ord[:, r].sum())}
    out["in_band"] = bool(RATIO_BAND[0] <= out["decoded_gt"] <= RATIO_BAND[1])
    bins = {"bin0": (0,), "bin1": (1,), "pool": (0, 1)}
    out["counts"] = {b: {k: int(v) for k, v in zip(COUNT_KEYS, _seq_counts(thin, r, tol, bi))} for b, bi in bins.items()}
    out["prf"] = {b: _f_of(_seq_counts(thin, r, tol, bi)) for b, bi in bins.items()}
    return out


def _table(title: str, rows: list[RRow], summ: dict, tol_name: str) -> list[str]:
    L = [f"## {title}", "",
         "| row | decoded/GT | in band | ord recall 0.002 | R [0,1) | P [0,1) | F [0,1) | R [1,2) | P [1,2) | F [1,2) "
         "| R [0,2) | P [0,2) | F [0,2) |", "|" + "---|" * 13]
    for row in rows:
        s = summ[row.key][tol_name]
        p = s["prf"]
        L.append(f"| {row.label} | {_fmt(s['decoded_gt'], 3)} | {'yes' if s['in_band'] else 'no'} | "
                 f"{_fmt(s['ord_recall'])} | {_fmt(p['bin0']['recall'])} | {_fmt(p['bin0']['precision'])} | "
                 f"{_fmt(p['bin0']['f_score'])} | {_fmt(p['bin1']['recall'])} | {_fmt(p['bin1']['precision'])} | "
                 f"{_fmt(p['bin1']['f_score'])} | {_fmt(p['pool']['recall'])} | {_fmt(p['pool']['precision'])} | "
                 f"{_fmt(p['pool']['f_score'])} |")
    return L + [""]


def to_markdown_report(doc: dict) -> str:
    rows = [RRow(**r) for r in doc["rows"]]
    L = ["# F2-2l report: selected decoding settings on val 0-199", "",
         f"Shapes {doc['n_shapes']} (val positions {EVAL_START}-{EVAL_STOP - 1}); all 3 x 128^2 rays per shape; iteration "
         f"{ITER}; seed-matched rows. Device {doc['device']}. Code HEAD {doc['code_head']}. Run time "
         f"{doc['run_seconds']:.0f} s. Bootstrap: {BOOT_B} paired resamples, seed {BOOT_SEED}.", "",
         "Settings (from `h5/results/p2l/selected.json`, head A shared by both seeds): "
         f"{json.dumps(doc['selected'])}. Ratio band [{RATIO_BAND[0]}, {RATIO_BAND[1]}].", "",
         "## Checkpoints", ""]
    for name, info in doc["checkpoints"].items():
        L.append(f"- {name} ({info['target']}): `{info['path']}`")
    c0 = doc["c0"]
    L += ["", "## Built-in check C0 (first 200 val shapes, 4096 fixed rays)", ""]
    if c0["compared"]:
        L.append(f"Status: {'PASS' if c0['ok'] else 'FAIL'}. Compared with `h5/results/f5/report.json`.")
    else:
        L.append("Not compared (`--limit`): the values below are for the shapes run, not for the F5 reference.")
    L += ["", "| row | gt_hits | dec_hits | n_ordinary | M mir 0.002 | ord recall 0.002 | reproduces F5 |",
          "|---|---|---|---|---|---|---|"]
    for row in c0["rows"]:
        ref_cell = ("exact" if row["ok"] else "NO") if row.get("f5") else "-"
        L.append(f"| {row['label']} | {row['gt_hits']} | {row['dec_hits']} | {row['n_ordinary']} | "
                 f"{_fmt(row['M_mir_0.002'])} | {_fmt(row['ord_recall_0.002'])} | {ref_cell} |")
    L += ["", "C0 comparison, F5 value (gt_hits, dec_hits, n_ordinary exact; M mir and ord recall to 4 decimals):", ""]
    for row in c0["rows"]:
        if row.get("f5"):
            f5 = row["f5"]
            L.append(f"- {row['label']}: F5 dec_hits {f5['dec_hits']}, M mir {_fmt(f5['M_mir_0.002'])}, ord recall "
                     f"{_fmt(f5['ord_recall_mir_0.002'])}; differences: {', '.join(row['diffs']) or 'none'}")
    L += ["", "## Main table, all rays, tolerance h/2 (summed over shapes and axes)", ""]
    L += _table("Thin features at h/2", rows, doc["summary"], "h/2")
    L += _table("Thin features at 0.002", rows, doc["summary"], "0.002")
    L += _table("Thin features at h", rows, doc["summary"], "h")
    L += ["## Rule (F at h/2 in [0,1), summed counts)", ""]
    rule = doc["rule"]
    for s, v in rule["seeds"].items():
        L += [f"### Seed s{s}", "",
              f"- F head A current {_fmt(v['f_cur'])}; F head A selected {_fmt(v['f_sel'])}; ratio "
              f"{_fmt(v['D1_F_ratio'])} (need >= {D1_F_FACTOR}): {'ok' if v['D1_F_ok'] else 'FAIL'}",
              f"- ordinary recall 0.002: head A selected {_fmt(v['ord_sel'])}, occfrac {_fmt(v['ord_occ'])}, difference "
              f"{_fmt(v['D1_ord_diff'])} (need >= -{D1_ORD_SLACK}): {'ok' if v['D1_ord_ok'] else 'FAIL'}",
              f"- decoded/GT head A selected {_fmt(v['ratio_sel'], 3)} (band [{RATIO_BAND[0]}, {RATIO_BAND[1]}]): "
              f"{'ok' if v['D1_ratio_ok'] else 'FAIL'}",
              f"- T3: F occfrac {_fmt(v['f_occ'])}; head A with the {v['T3_decoding']} decoding (D1 "
              f"{'holds' if rule['D1'] else 'fails'}) F {_fmt(v['T3_f_head'])}; need >= {T3_F_FACTOR} x occfrac: "
              f"{'ok' if v['T3_ok'] else 'FAIL'}; ratio selected {_fmt(v['T3_ratio_selected'])}, current "
              f"{_fmt(v['T3_ratio_current'])}", ""]
    L += [f"**D1 {'HOLDS' if rule['D1'] else 'FAILS'}**; **T3 {'HOLDS' if rule['T3'] else 'FAILS'}** "
          f"(T3 uses the {'selected' if rule['D1'] else 'current'} head A decoding).", ""]
    L += ["## 5a. Paired bootstrap (h/2 unless stated), 95 % percentile interval", "",
          "| comparison | point | 2.5 % | 97.5 % | NaN resamples |", "|---|---|---|---|---|"]
    for name, b in doc["bootstrap"].items():
        L.append(f"| {name} | {_fmt(b['point'])} | {_fmt(b['ci95'][0])} | {_fmt(b['ci95'][1])} | {b['n_nan']} |")
    L += ["", "## 5b. Concentration (h/2, bin [0,1))", "",
          "| row | share top 1 | top 2 | top 5 | top 10 | F all | F without top 5 by GT | F without top 10 by GT | "
          "per-shape F median | per-shape F mean | shapes >= 100 GT |", "|" + "---|" * 11]
    for row in rows:
        cc = doc["concentration"][row.key]
        sh = cc["share_top"]
        L.append(f"| {row.label} | {_pct(sh['1'])} | {_pct(sh['2'])} | {_pct(sh['5'])} | {_pct(sh['10'])} | "
                 f"{_fmt(cc['F_all'])} | {_fmt(cc['F_without_top_gt']['5'])} | {_fmt(cc['F_without_top_gt']['10'])} | "
                 f"{_fmt(cc['per_shape_F_median'])} | {_fmt(cc['per_shape_F_mean'])} | {cc['n_shapes_min_gt']} |")
    L += ["", "## 5c. Recall at h/2 of thin walls and gaps, in one cell against across a cell boundary", "",
          "| row | L/h bin | GT in one cell | recall in one cell | GT across | recall across |", "|---|---|---|---|---|---|"]
    for row in rows:
        for b, lab in enumerate(CROSS_LABELS):
            cr = doc["cross"][row.key][b]
            L.append(f"| {row.label} | {lab} | {cr['in_n']} | {_fmt(cr['in_recall'])} | {cr['across_n']} | "
                     f"{_fmt(cr['across_recall'])} |")
    return "\n".join(L) + "\n"


def _cross_entry(cr: np.ndarray) -> list[dict]:
    """(bins, 2 (one cell, across), 2 (n_gt, n_rec)) summed counts to a list of dicts per L/h bin."""
    out = []
    for b in range(cr.shape[0]):
        ni, ri = int(cr[b, 0, 0]), int(cr[b, 0, 1])
        na, ra = int(cr[b, 1, 0]), int(cr[b, 1, 1])
        out.append({"in_n": ni, "in_rec": ri, "in_recall": ri / ni if ni else float("nan"),
                    "across_n": na, "across_rec": ra, "across_recall": ra / na if na else float("nan")})
    return out


def compute_report(counts: dict, rows: list[RRow], n: int) -> dict:
    """Everything of the report from the per-shape counts of one pass over all rays (see ``score_shapes``)."""
    idx = {r.key: i for i, r in enumerate(rows)}
    summ = {r.key: {} for r in rows}
    for r in rows:
        for t_i, tn in enumerate(TOL_NAMES):
            summ[r.key][tn] = _row_summary(counts["thin"], counts["gt_hits"], counts["dec_hits"], counts["n_ord"],
                                           counts["ord_rec"], idx[r.key], t_i)
    per_seed = {}
    for s in (0, 1):
        ha_sel, oc = idx[f"ha{s}_sel"], idx[f"oc{s}"]
        per_seed[s] = {"f_cur": summ[f"ha{s}_cur"]["h/2"]["prf"]["bin0"]["f_score"],
                       "f_sel": summ[f"ha{s}_sel"]["h/2"]["prf"]["bin0"]["f_score"],
                       "ord_sel": float(counts["ord_rec"][:, ha_sel].sum() / counts["n_ord"][:, ha_sel].sum()),
                       "ord_occ": float(counts["ord_rec"][:, oc].sum() / counts["n_ord"][:, oc].sum()),
                       "ratio_sel": summ[f"ha{s}_sel"]["h/2"]["decoded_gt"],
                       "f_occ": summ[f"oc{s}"]["h/2"]["prf"]["bin0"]["f_score"]}
    rule = evaluate_rule(per_seed)
    W = boot_weights(n, BOOT_B, BOOT_SEED)
    X = lambda key, bins: counts["thin"][:, idx[key], I_HALF][:, list(bins), :].sum(axis=1)  # (n, 5)
    boot = {}
    for s in (0, 1):
        boot[f"F[0,1) head A s{s} selected - hits_8 selected"] = paired_boot(W, X(f"ha{s}_sel", (0,)), X("h8_sel", (0,)), "diff")
        boot[f"F[1,2) head A s{s} selected - hits_8 selected"] = paired_boot(W, X(f"ha{s}_sel", (1,)), X("h8_sel", (1,)), "diff")
        boot[f"F[0,2) head A s{s} selected - hits_8 selected"] = paired_boot(W, X(f"ha{s}_sel", (0, 1)), X("h8_sel", (0, 1)), "diff")
        boot[f"F[0,1) head A s{s} selected / current"] = paired_boot(W, X(f"ha{s}_sel", (0,)), X(f"ha{s}_cur", (0,)), "ratio")
        boot[f"F[0,1) head A s{s} selected / occfrac s{s}"] = paired_boot(W, X(f"ha{s}_sel", (0,)), X(f"oc{s}", (0,)), "ratio")
        boot[f"F[0,1) head A s{s} selected - pair off"] = paired_boot(W, X(f"ha{s}_sel", (0,)), X(f"ha{s}_off", (0,)), "diff")
    conc = {r.key: concentration(counts["thin"], idx[r.key]) for r in rows}
    cross = {r.key: _cross_entry(counts["cross"][:, idx[r.key]].sum(axis=0)) for r in rows}
    sums = {r.key: {"gt_hits": int(counts["gt_hits"][:, idx[r.key]].sum()),
                    "dec_hits": int(counts["dec_hits"][:, idx[r.key]].sum()),
                    "n_ordinary": int(counts["n_ord"][:, idx[r.key]].sum()),
                    "ord_rec": int(counts["ord_rec"][:, idx[r.key]].sum()),
                    "m_small": int(counts["m_small"][:, idx[r.key]].sum()),
                    "m_rec": int(counts["m_rec"][:, idx[r.key]].sum()),
                    "thin": {tn: {b: {k: int(v) for k, v in zip(COUNT_KEYS, _seq_counts(counts["thin"], idx[r.key], t_i, bi))}
                                  for b, bi in (("bin0", (0,)), ("bin1", (1,)), ("pool", (0, 1)))}
                             for t_i, tn in enumerate(TOL_NAMES)}} for r in rows}
    return {"summary": summ, "rule": rule, "bootstrap": boot, "concentration": conc, "cross": cross, "sums": sums,
            "per_seed_inputs": {str(k): v for k, v in per_seed.items()}, "M_mir": {
                r.key: float(counts["m_rec"][:, idx[r.key]].sum() / counts["m_small"][:, idx[r.key]].sum())
                for r in rows}}


def c0_check(c0_counts: dict, rows: list[RRow], f5_rows: list[dict], compared: bool) -> dict:
    """C0: the s0 rows head A (sign 0.5, pair 0.3), occfrac binarize and hits_8 thr 0.5 against the F5 report."""
    ref = {("head_a_p128_wpair003", "sign=0.5, pair=0.3"): "ha0_cur",
           ("occfrac_128_p128", "binarize"): "oc0",
           ("hits_8_p128", "thr=0.5"): "h8_cur"}
    idx = {r.key: i for i, r in enumerate(rows)}
    out_rows = []
    ok_all = True
    for r in rows:
        i = idx[r.key]
        gt = int(c0_counts["gt_hits"][:, i].sum())
        dec = int(c0_counts["dec_hits"][:, i].sum())
        nord = int(c0_counts["n_ord"][:, i].sum())
        M = float(c0_counts["m_rec"][:, i].sum() / c0_counts["m_small"][:, i].sum())
        ordr = float(c0_counts["ord_rec"][:, i].sum() / nord)
        rec = {"key": r.key, "label": r.label, "gt_hits": gt, "dec_hits": dec, "n_ordinary": nord,
               "M_mir_0.002": M, "ord_recall_0.002": ordr, "decoded_gt": dec / gt}
        match = [k for k, v in ref.items() if v == r.key]
        if match and compared:
            f5 = next(x for x in f5_rows if x["model"] == match[0][0] and x["setting"] == match[0][1])
            diffs = []
            if gt != f5["gt_hits"]:
                diffs.append("gt_hits")
            if dec != f5["dec_hits"]:
                diffs.append("dec_hits")
            if nord != f5["n_ordinary"]:
                diffs.append("n_ordinary")
            if round(M, 4) != round(f5["M_mir_0.002"], 4):
                diffs.append("M_mir_0.002")
            if round(ordr, 4) != round(f5["ord_recall_mir_0.002"], 4):
                diffs.append("ord_recall_0.002")
            rec.update({"f5": f5, "diffs": diffs, "ok": not diffs})
            ok_all = ok_all and not diffs
        else:
            rec.update({"ok": None, "diffs": []})
        out_rows.append(rec)
    return {"ok": ok_all, "compared": compared, "rows": out_rows}


def cmd_report(args) -> int:
    t0 = time.perf_counter()
    all_ids = shape_ids(SPLIT, DATA_ROOT)[EVAL_START:EVAL_STOP]
    if len(all_ids) != EVAL_STOP - EVAL_START:
        print(f"val.lst has {len(all_ids)} shapes in 0-199; 200 expected", file=sys.stderr)
        return 2
    n_shapes = len(all_ids) if args.limit is None else min(args.limit, len(all_ids))
    ids = all_ids[:n_shapes]
    device = torch.device(args.device)
    sel = json.loads((REPORT_DIR / "selected.json").read_text(encoding="utf-8"))
    rows = report_rows(sel)
    nets = report_networks()
    models = {}
    for name, (path, target) in nets.items():
        model, _blob = load_trained(path / f"model_it{ITER}.pt", device, target)
        models[name] = (model, target)
    # built-in check C0: the 4096 fixed rays of the first 200 val shapes
    c0_preps = (prepare_fixed(SPLIT, i, C0_RAYS, DATA_ROOT) for i in range(n_shapes))
    print(f"C0: {n_shapes} shapes, {C0_RAYS} fixed rays", flush=True)
    c0_counts = score_shapes(c0_preps, rows, models, device)
    compared = args.limit is None
    c0 = c0_check(c0_counts, rows, json.loads((H5_DIR / "results" / "f5" / "report.json").read_text(encoding="utf-8"))["rows"],
                  compared)
    print(f"C0 {'PASS' if c0['ok'] else 'FAIL'} (compared {compared})", flush=True)
    if compared is False:
        print("C0 not compared (--limit)", flush=True)
    if compared and not c0["ok"]:
        print("C0 failed: " + "; ".join(f"{r['label']}: {r['diffs']}" for r in c0["rows"] if r["diffs"]),
              file=sys.stderr)
        return 2
    # the main pass: all rays of every shape
    print(f"main: {n_shapes} shapes, all rays", flush=True)
    counts = score_shapes((prepare_all(sid, DATA_ROOT) for sid in ids), rows, models, device)
    doc_main = compute_report(counts, rows, n_shapes)
    concentration_rows = doc_main["concentration"]
    doc = {"split": SPLIT, "shapes": ids, "n_shapes": n_shapes, "rays_per_shape": 3 * 128 * 128, "device": args.device,
           "iteration": ITER, "code_head": _git_head(), "selected": sel, "pool_size": POOL_SIZE,
           "checkpoints": {name: {"path": (path / f"model_it{ITER}.pt").as_posix(), "target": target}
                           for name, (path, target) in nets.items()},
           "rows": [dict(key=r.key, label=r.label, net=r.net, setting=r.setting, role=r.role) for r in rows],
           "c0": c0, "summary": doc_main["summary"], "rule": doc_main["rule"],
           "bootstrap": doc_main["bootstrap"], "concentration": concentration_rows, "cross": doc_main["cross"],
           "sums": doc_main["sums"], "M_mir_all_rays": doc_main["M_mir"], "per_seed_inputs": doc_main["per_seed_inputs"],
           "bootstrap_settings": {"resamples": BOOT_B, "seed": BOOT_SEED, "percentiles": [2.5, 97.5]},
           "c0_rays_per_shape": C0_RAYS,
           "c0_descriptive": [{k: v for k, v in r.items() if k not in ("f5",)} for r in c0["rows"]]}
    doc["run_seconds"] = time.perf_counter() - t0
    text = to_markdown_report(doc)
    if args.limit is not None:
        print(text)
        return 0
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(REPORT_DIR / "per_shape.npz", shapes=np.asarray(ids), rows=np.asarray([r.key for r in rows]),
             tols=np.asarray(TOL_NAMES), thin_keys=np.asarray(COUNT_KEYS), bins=np.asarray(BIN_LABELS),
             thin=counts["thin"], gt_hits=counts["gt_hits"], dec_hits=counts["dec_hits"], n_ord=counts["n_ord"],
             ord_rec=counts["ord_rec"], m_small=counts["m_small"], m_rec=counts["m_rec"], cross=counts["cross"],
             cross_labels=np.asarray(CROSS_LABELS))
    (REPORT_DIR / "report.json").write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    (REPORT_DIR / "report.md").write_text(text, encoding="utf-8")
    print(f"written to {REPORT_DIR}; run {doc['run_seconds']:.0f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune", help="select the decoding settings on val 200-249")
    t.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    t.add_argument("--limit", type=int, default=None, help="the first n tuning shapes; prints, writes nothing")
    t.set_defaults(func=cmd_tune)
    r = sub.add_parser("report", help="evaluate the selected settings on val 0-199 and apply the rule")
    r.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    r.add_argument("--limit", type=int, default=None,
                   help="the first n evaluation shapes; no C0 comparison; prints, writes nothing")
    r.set_defaults(func=cmd_report)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
