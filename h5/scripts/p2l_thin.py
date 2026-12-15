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

from eval_rays import H, RATIO_BAND, clear_prepared_cache, decode_by_axis, prepare_all, run_decoder, setting_name  # noqa: E402
from data import DATA_ROOT, shape_ids  # noqa: E402
from models import load_trained  # noqa: E402
from thin_prf import COUNT_KEYS, add_counts, match_partners, prf, thin_prf_counts  # noqa: E402
from csgbox.ceilings import _ordinary_mask, local_thickness  # noqa: E402
from csgbox.constants import GATE_HIT_DELTA, MIR_THICKNESS_FACTOR  # noqa: E402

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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune", help="select the decoding settings on val 200-249")
    t.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    t.add_argument("--limit", type=int, default=None, help="the first n tuning shapes; prints, writes nothing")
    t.set_defaults(func=cmd_tune)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
