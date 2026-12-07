#!/usr/bin/env python
"""F1-MIR report: the dumps of ~/PhD/runs/f1_dumps scored with the mir_eval-style matching (csgbox decision 60).

    cd ~/PhD/convonet && .venv/bin/python h5/scripts/f1_mir_report.py                # all dumps, the real report
    cd ~/PhD/convonet && .venv/bin/python h5/scripts/f1_mir_report.py --limit 2 \\
        --out SCRATCH                                                               # a short run, scratch output

For every dump directory (``manifest.json`` of ``h5/scripts/dump_decoded.py``) and every val shape of the dump, against
``gt_hits(tree, axis, GEN_CHECK_N)`` (the same ground truth as the K1 evaluation):

- the old matching (csgbox ``match``, delta 0.002, ``evaluate_axis_diag``) and its M, ordinary recall, F1, precision and
  decoded/GT, via ``eval_rays.aggregate`` (the same numbers as the K1 reports);
- ``csgbox.ceilings.evaluate_axis_mir`` at delta 0.002 with the capped tolerance (``capped``) and at every
  ``MIR_SWEEP_CELLS`` value c (tolerance c h, ``sweep``): the counts of the mir matching;
- the old and the capped M split into isolated / crowded / crowded_ge3 thin features (``thin_feature_crowding``,
  decision 65); the split numerators are cross-checked against the aggregated numerators.

Rows are per dump: resolution (64^2 for run root k1_1, 128^2 for k1_128), decoder and setting. Output:
``OUT/report.md`` and ``OUT/report.json`` (default h5/results/f1_mir).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

H5_DIR = Path(__file__).resolve().parents[1]
SCRIPTS = H5_DIR / "scripts"
# h5/ must come before scripts/ (h5/eval_rays.py wins over scripts/eval_rays.py), as in k1_128_report.py
sys.path.insert(0, str(H5_DIR))
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))

import numpy as np  # noqa: E402

from eval_rays import (  # noqa: E402
    H,
    N_SMALL_BINS,
    aggregate,
    evaluate_axis_diag,
)
from data import DATA_ROOT, shape_ids  # noqa: E402
from csgbox.ceilings import (  # noqa: E402
    evaluate_axis_mir,
    gt_hits,
    local_thickness,
    match,
    match_optimal,
    thin_bins,
    thin_feature_crowding,
    thin_pairs,
)
from csgbox.constants import GEN_CHECK_N, GATE_HIT_DELTA, MIR_SWEEP_CELLS, MIR_THICKNESS_FACTOR  # noqa: E402
from csgbox.thin import CLASSES  # noqa: E402
from csgbox.tree import from_json  # noqa: E402
from q0_report import DK  # noqa: E402
import dump_decoded as D  # noqa: E402

DELTA: float = GATE_HIT_DELTA
N_CELLS: int = GEN_CHECK_N  # the cells of the crowding test: the rays of the dumps
WALL, GAP = CLASSES.index("wall"), CLASSES.index("gap")
RUN_ROOT_RES: dict[str, int] = {"k1_1": 64, "k1_128": 128}  # run root of the dump -> encoder plane resolution
DUMPS_ROOT = Path("~/PhD/runs/f1_dumps").expanduser()
REPORT_DIR = H5_DIR / "results" / "f1_mir"
GROUPS: tuple[str, ...] = ("all", "isolated", "crowded", "crowded_ge3")
VARIANTS: tuple[str, ...] = ("old", "mir")
SWEEP_KEYS: tuple[str, ...] = tuple(str(c) for c in MIR_SWEEP_CELLS)


# ---------------------------------------------------------------- per (shape, axis)

def small_sum(table) -> int:
    """Sum over the walls and gaps (classes WALL, GAP) and the L/h < 1 bins of a (class, bin) table."""
    a = np.asarray(table, dtype=np.int64)
    return int(a[[WALL, GAP], :N_SMALL_BINS].sum())


def group_masks(sel: np.ndarray, iso: np.ndarray, ge3: np.ndarray) -> dict[str, np.ndarray]:
    """Walls and gaps with L/h < 1, split by isolation. ``crowded`` is every non-isolated feature; ``crowded_ge3``
    (a subset of ``crowded``) those with a crowded own cell (decision 65)."""
    return {"all": sel, "isolated": sel & iso, "crowded": sel & ~iso, "crowded_ge3": sel & ge3}


def axis_result(gt, dec, axis: int) -> dict:
    """Old result (``evaluate_axis_diag``), mir counts (``evaluate_axis_mir``) and the feature split of one axis."""
    old = evaluate_axis_diag(gt, dec, axis, (DELTA,), H)
    mir = evaluate_axis_mir(gt, dec, axis, H, DELTA, MIR_SWEEP_CELLS)
    k, length, cls, iso, ge3 = thin_feature_crowding(gt, axis, N_CELLS)
    bins = thin_bins(length, H)
    sel = (cls <= 1) & (bins < N_SMALL_BINS)
    masks = group_masks(sel, iso, ge3)
    rec_old = match(gt, dec, DELTA).gt_matched
    rec_mir = match_optimal(gt, dec, np.minimum(DELTA, MIR_THICKNESS_FACTOR * local_thickness(gt))).gt_matched
    split = {}
    for name, rec in (("old", rec_old), ("mir", rec_mir)):
        f = rec[k] & rec[k + 1]
        split[name] = {g: [int(m.sum()), int((f & m).sum())] for g, m in masks.items()}
    # cross-checks: the split numerators are the aggregated numerators of the two matchings
    if split["old"]["all"][1] != small_sum(old["0.002"]["thin_recalled"]):
        raise AssertionError(f"axis {axis}: split of the old matching does not add up")
    if split["mir"]["all"][1] != small_sum(mir["capped"]["thin_recalled"]):
        raise AssertionError(f"axis {axis}: split of the mir matching does not add up")
    if split["mir"]["all"][0] != small_sum(mir["thin_total"]):
        raise AssertionError(f"axis {axis}: the population of the mir counts does not match the thin features")
    return {"old": old, "mir": mir, "split": split}


# ---------------------------------------------------------------- accumulation

def new_acc() -> dict:
    return {"old": [], "gt_hits": 0, "dec_hits": 0, "rays": 0, "thin_total": None,
            "mir": {v: None for v in ("capped", *SWEEP_KEYS)},
            "split": {v: {g: [0, 0] for g in GROUPS} for v in VARIANTS}}


def add_axis(acc: dict, res: dict) -> None:
    acc["old"].append(res["old"])
    acc["gt_hits"] += res["mir"]["gt_hits"]
    acc["dec_hits"] += res["mir"]["dec_hits"]
    acc["rays"] += res["mir"]["rays"]
    tt = np.asarray(res["mir"]["thin_total"], dtype=np.int64)
    acc["thin_total"] = tt if acc["thin_total"] is None else acc["thin_total"] + tt
    for name in ("capped", *SWEEP_KEYS):
        part = res["mir"]["capped"] if name == "capped" else res["mir"]["sweep"][name]
        cur = acc["mir"][name]
        if cur is None:
            cur = {"matched": 0, "dec_matched": 0, "thin_recalled": np.zeros((len(CLASSES), 6), dtype=np.int64),
                   "n_ordinary": 0, "matched_ordinary": 0}
        cur["matched"] += part["matched"]
        cur["dec_matched"] += part["dec_matched"]
        cur["thin_recalled"] = cur["thin_recalled"] + np.asarray(part["thin_recalled"], dtype=np.int64)
        cur["n_ordinary"] += part["n_ordinary"]
        cur["matched_ordinary"] += part["matched_ordinary"]
        acc["mir"][name] = cur
    for v in VARIANTS:
        for g in GROUPS:
            acc["split"][v][g][0] += res["split"][v][g][0]
            acc["split"][v][g][1] += res["split"][v][g][1]


def _ratio(a: float, b: float) -> float:
    return a / b if b else float("nan")


def metrics(acc: dict) -> dict:
    """Old and mir metrics of one dump (the numbers of the report)."""
    agg, _md = aggregate(acc["old"], (DELTA,))  # the K1 aggregation of eval_rays (M, F1, precision, ordinary recall)
    d = agg["deltas"][str(DELTA)]
    old = {"M": d["walls_gaps_pooled_L_lt_1"], "F1": d["f1"], "precision": d["precision"],
           "recall": d["recall"], "ord_recall": agg["diag"]["ord_recall"][DK], "ord_median": agg["diag"]["ord_median"],
           "dec_gt_ratio": agg["dec_gt_ratio"], "gt_hits": agg["gt_hits"], "dec_hits": agg["dec_hits"]}
    return {"old": old, "mir": mir_block(acc), "split": split_block(acc), "population": small_sum(acc["thin_total"]),
            "n_shapes": len(acc["old"]) // 3}


def mir_block(acc: dict) -> dict:
    """M, recall, ordinary recall and precision of the mir variants (capped and every sweep value) of an accumulator."""
    pop = small_sum(acc["thin_total"])
    out: dict = {}
    for name in ("capped", *SWEEP_KEYS):
        part = acc["mir"][name]
        out[name] = {"M": _ratio(small_sum(part["thin_recalled"]), pop),
                     "ord_recall": _ratio(part["matched_ordinary"], part["n_ordinary"]),
                     "recall": _ratio(part["matched"], acc["gt_hits"]),
                     "precision": _ratio(part["dec_matched"], acc["dec_hits"]), "population": pop}
    return out


def split_block(acc: dict) -> dict:
    """Per variant (old, mir) and group: features, recalled features and M of the group."""
    return {v: {g: {"n": n, "recalled": r, "M": _ratio(r, n)} for g, (n, r) in acc["split"][v].items()}
            for v in VARIANTS}


# ---------------------------------------------------------------- driver

def load_dumps(dumps_root: Path, only: list[str] | None) -> list[tuple[str, Path, dict]]:
    out = []
    for man_path in sorted(dumps_root.glob("*/manifest.json")):
        man = json.loads(man_path.read_text(encoding="utf-8"))
        name = man_path.parent.name
        if only is not None and name not in only:
            continue
        if not man.get("complete", False):
            raise SystemExit(f"{man_path.parent} is not complete")
        if man["run_root"] not in RUN_ROOT_RES:
            raise SystemExit(f"no resolution for run root {man['run_root']}")
        out.append((name, man_path.parent, man))
    return out


def run(dumps: list[tuple[str, Path, dict]], ids: list[str], root: Path) -> dict:
    accs = {name: new_acc() for name, _p, _m in dumps}
    t0 = time.perf_counter()
    for i, sid in enumerate(ids):
        tree = from_json((root / "csg" / sid / "tree.json").read_text(encoding="utf-8"))
        gt = [gt_hits(tree, a, GEN_CHECK_N) for a in range(3)]
        for name, path, man in dumps:
            hits, _frac, _meta = D.load_shape(path / f"{sid}.npz")
            for a in range(3):
                add_axis(accs[name], axis_result(gt[a], hits[a], a))
        print(f"shape {i + 1}/{len(ids)} {sid}: {time.perf_counter() - t0:.0f} s", flush=True)
    wall = time.perf_counter() - t0
    rows = []
    for name, path, man in dumps:
        rows.append({"dump": name, "dump_dir": str(path), "run_root": man["run_root"], "run_name": man["run_name"],
                     "resolution": RUN_ROOT_RES[man["run_root"]], "iteration": man["iteration"],
                     "setting_name": man["setting_name"], "n_shapes": len(ids),
                     **metrics(accs[name])})
    return {"rows": rows, "wall_seconds": wall, "shape_ids": ids}


def k1_reference(row: dict, reports: dict) -> float | None:
    """The M of the K1 report (the same lookup as the dump check, on the same row)."""
    root_key, series = {("k1_1", "hits_8"): ("k1", "hits_8"), ("k1_1", "occfrac_128"): ("k1", "occfrac_128"),
                        ("k1_1", "points_strong"): ("k1", "points_strong"),
                        ("k1_128", "K1_128_hits_8_p128"): ("k1_128", "hits_8_128"),
                        ("k1_128", "K1_128_occfrac_128_p128"): ("k1_128", "occfrac_128_128")}[(row["run_root"], row["run_name"])]
    rep = D._report_values(root_key, series, row["run_name"], row["setting_name"], row["iteration"], reports)
    return None if rep is None else rep["M"]


# ---------------------------------------------------------------- markdown

def _f(x, d: int = 4) -> str:
    if x is None:
        return "n/a"
    return "n/a" if x != x else f"{x:.{d}f}"


def table_main(rows: list[dict], res: int) -> list[str]:
    L = [f"## {res}^2 planes", "",
         "| run | setting | M old | M in K1 report | match | M mir (capped) | ord recall old | ord recall mir | "
         "precision old | precision mir | recall old | recall mir | decoded/GT |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["resolution"] != res:
            continue
        o, m = r["old"], r["mir"]["capped"]
        k1 = r["k1_report_M"]
        match_txt = "n/a" if k1 is None else ("yes" if o["M"] == k1 else "**NO**")
        L.append(f"| {r['run_name']} | {r['setting_name']} | {_f(o['M'], 5)} | {_f(k1, 5)} | {match_txt} | "
                 f"{_f(m['M'], 5)} | {_f(o['ord_recall'])} | {_f(m['ord_recall'])} | {_f(o['precision'])} | "
                 f"{_f(m['precision'])} | {_f(o['recall'])} | {_f(m['recall'])} | {_f(o['dec_gt_ratio'], 4)} |")
    return L + [""]


def table_sweep(rows: list[dict], res: int) -> list[str]:
    cols = " | ".join(f"c={c:.4g}" for c in MIR_SWEEP_CELLS)
    L = [f"### Sweep, {res}^2 planes: M (walls+gaps L/h<1) and ordinary recall against the tolerance c h", "",
         f"| run | setting | quantity | {cols} |", "|---|---|---|" + "---|" * len(MIR_SWEEP_CELLS)]
    for r in rows:
        if r["resolution"] != res:
            continue
        L.append(f"| {r['run_name']} | {r['setting_name']} | M | "
                 + " | ".join(_f(r["mir"][k]["M"]) for k in SWEEP_KEYS) + " |")
        L.append(f"| {r['run_name']} | {r['setting_name']} | ord recall | "
                 + " | ".join(_f(r["mir"][k]["ord_recall"]) for k in SWEEP_KEYS) + " |")
    return L + [""]


def table_split(rows: list[dict]) -> list[str]:
    L = ["## Isolated / crowded thin features (walls+gaps, L/h < 1)", "",
         "`crowded` is every feature that is not isolated; `crowded_ge3` is the subset with a crowded own cell "
         "(decision 65). M old: greedy matching at 0.002; M mir: capped tolerance. Counts summed over the shapes and axes.", "",
         "| run | res | group | features | M old | M mir (capped) |", "|---|---|---|---|---|---|"]
    for r in rows:
        for g in GROUPS:
            o, m = r["split"]["old"][g], r["split"]["mir"][g]
            L.append(f"| {r['run_name']} | {r['resolution']}^2 | {g} | {o['n']} | {_f(o['M'])} | {_f(m['M'])} |")
    return L + [""]


def to_markdown(doc: dict) -> str:
    rows = doc["rows"]
    L = ["# F1-MIR report: old matching and the mir_eval-style matching on the K1 dumps", "",
         f"Shapes: first {len(doc['shape_ids'])} of val, all rays (128^2 per axis, GT at N = {GEN_CHECK_N}). Runtime "
         f"{doc['wall_seconds']:.0f} s. Delta {DELTA}; mir: capped tolerance min(delta, {MIR_THICKNESS_FACTOR} x local "
         f"thickness), sweep c h with c in {', '.join(f'{c:.4g}' for c in MIR_SWEEP_CELLS)}.", "",
         "M = recall of walls and gaps with L/h < 1, both ends matched, pooled. The old M is the K1 quantity; "
         "`match` column: the old M equals the K1 report value.", ""]
    L += table_main(rows, 64) + table_main(rows, 128)
    L += ["## Sweep curves", ""] + table_sweep(rows, 64) + table_sweep(rows, 128)
    L += table_split(rows)
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dumps", type=Path, default=DUMPS_ROOT)
    p.add_argument("--only", action="append", default=None, help="dump directory name (repeatable); default all")
    p.add_argument("--limit", type=int, default=None, help="the first n shapes only (short runs)")
    p.add_argument("--out", type=Path, default=REPORT_DIR)
    p.add_argument("--reports-k1", type=Path, default=H5_DIR / "results" / "k1" / "report.json")
    p.add_argument("--reports-k1-128", type=Path, default=H5_DIR / "results" / "k1_128" / "report.json")
    args = p.parse_args(argv)
    dumps = load_dumps(args.dumps.expanduser(), args.only)
    if not dumps:
        raise SystemExit("no dumps found")
    ids = dumps[0][2]["shape_ids"]
    for _name, _p, man in dumps:
        if man["shape_ids"] != ids:
            raise SystemExit("the dumps do not hold the same shapes")
    if args.limit is not None:
        ids = ids[: args.limit]
    res = run(dumps, ids, DATA_ROOT)
    reports = {"k1": json.loads(args.reports_k1.read_text(encoding="utf-8")),
               "k1_128": json.loads(args.reports_k1_128.read_text(encoding="utf-8"))}
    for r in res["rows"]:
        r["k1_report_M"] = k1_reference(r, reports)
    doc = {"rule": {"delta": DELTA, "sweep_cells": list(MIR_SWEEP_CELLS), "thickness_factor": MIR_THICKNESS_FACTOR,
                    "crowding_cells": N_CELLS},
           "shape_ids": ids, "wall_seconds": res["wall_seconds"], "rows": res["rows"]}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    (args.out / "report.md").write_text(to_markdown(doc), encoding="utf-8")
    print(f"{len(res['rows'])} dumps, {len(ids)} shapes, {res['wall_seconds']:.0f} s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
