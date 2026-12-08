#!/usr/bin/env python
"""F2b scoring core: the model decoder ``csgbox.ceilings.decode_occfrac_model`` scored on the fractions of a shape.

    cd ~/PhD/convonet && .venv/bin/python h5/scripts/f2b_tune.py c1            # check C1, writes h5/results/f2b/c1.md

``score_shape(gt, frac, settings)``: ``gt`` is the list of the 3 ``RayHits`` of a shape (``gt_hits(tree, a, GEN_CHECK_N)``),
``frac`` the fractions (3, GEN_CHECK_N^2, GEN_CHECK_N) of any float dtype (cast to float64 before decoding), ``settings``
a list of ``(sigma_e, kappa)``. For every setting and axis the fractions are decoded with ``decode_occfrac_model`` and
scored; the result is one dict of ADDITIVE integer counts per setting, summed over the three axes (fields ``FIELDS``):

- ``gt_hits``, ``dec_hits``, ``matched``: GT hits, decoded hits and GT hits matched at ``GATE_HIT_DELTA`` (csgbox
  ``evaluate_axis``, the old matching);
- ``wg_total``, ``wg_recalled_old``: walls and gaps with L/h < 1, both ends matched (``small_sum`` of the
  ``evaluate_axis`` tables, as in ``f1_mir_report``);
- ``wg_recalled_mir``: the same with ``evaluate_axis_mir`` (capped tolerance, no sweep);
- ``ord_n``, ``ord_matched``: ordinary GT hits (not an endpoint of a thin interval, ``eval_rays.thin_endpoints``) and
  those matched at ``GATE_HIT_DELTA``.

``merge(parts)`` sums a list of ``score_shape`` results in list order. ``metrics(counts)`` derives M, M_mir, precision,
recall, F1 (at ``GATE_HIT_DELTA``), ordinary recall, decoded/GT ratio and ``in_band`` (``eval_rays.RATIO_BAND``, edges inside).

Subcommand ``c1`` (check C1 of the F2b rule): the first ``F1_TUNE_SHAPES`` shapes of ``csg/val.lst`` with the exact
fractions ``occ_fraction(gt[a], 128)``, setting ``sigma_e = 1e-4``, ``kappa = 0.5`` (sigma 0 of the F1 tuning). The
counts and M, F1, ordinary recall, decoded/GT ratio, precision and recall are compared with the entry of
``f1_model_params.json`` (csgbox decision 64). Any missing entry or definition difference stops the check (exit 2).
A mismatch is a FAIL (exit 1). Output: ``h5/results/f2b/c1.md``.

Subcommand ``tune`` (F2b step: sigma_e and kappa of ``decode_occfrac_model`` for each K1 occfrac_128 network, on the
tuning shapes val 200-249 only): the fractions of the two dumps ``~/PhD/runs/f2b_tune_dumps/*`` (manifest checked, never
anything under ``~/PhD/runs/f1_dumps``), scored on the 63-point grid ``SIGMA_E_GRID`` x ``KAPPA_GRID``. The selection
per dump is ``S_F1`` (``train._select`` on the grid, F1 at delta 0.002 in ``RATIO_BAND``) and ``S_M`` (the highest old M
among the in-band points). If ``S_F1`` lies on the edge of the grid the outward points are scored once and both
selections are made again on the union. Output: ``h5/results/f2b/tune.md`` and ``tune.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

H5_DIR = Path(__file__).resolve().parents[1]
SCRIPTS = H5_DIR / "scripts"
# h5/ must come before scripts/ (h5/eval_rays.py wins over scripts/eval_rays.py), as in f1_mir_report.py
sys.path.insert(0, str(H5_DIR))
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))

import numpy as np  # noqa: E402

from eval_rays import H, N_SMALL_BINS, RATIO_BAND, thin_endpoints  # noqa: E402
from data import DATA_ROOT, shape_ids  # noqa: E402
import csgbox  # noqa: E402
from csgbox.ceilings import RayHits, decode_occfrac_model, evaluate_axis, evaluate_axis_mir, gt_hits, match, occ_fraction  # noqa: E402
from csgbox.constants import F1_TUNE_SHAPES, F1_TUNE_SPLIT, GATE_HIT_DELTA, GEN_CHECK_N, MIR_SWEEP_CELLS  # noqa: E402
from csgbox.thin import CLASSES  # noqa: E402
from csgbox.tree import from_json  # noqa: E402
from dump_decoded import load_shape  # noqa: E402
import f1_mir_report as R  # noqa: E402
import train  # noqa: E402  (train._select: the selection rule of the validations, imported not copied)

DELTA: float = GATE_HIT_DELTA
M_FRAC: int = GEN_CHECK_N  # cells per ray of the fractions
WALL, GAP = CLASSES.index("wall"), CLASSES.index("gap")
FIELDS: tuple[str, ...] = ("gt_hits", "dec_hits", "matched", "wg_total", "wg_recalled_old", "wg_recalled_mir",
                           "ord_n", "ord_matched")
C1_SIGMA: float = 0.0  # the check compares the noise-free entry of the F1 tuning
C1_SIGMA_E: float = 1e-4
C1_KAPPA: float = 0.5
C1_TOL: float = 1e-12
JSON_NAME = "f1_model_params.json"
REPORT_DIR = H5_DIR / "results" / "f2b"


class StopCheck(SystemExit):
    """The check cannot be run as specified (missing entry, different definition): exit code 2."""


# ---------------------------------------------------------------- scoring

def small_sum(table) -> int:
    """Sum over the walls and gaps and the L/h < 1 bins of a (class, bin) table (as ``f1_mir_report.small_sum``)."""
    a = np.asarray(table, dtype=np.int64)
    return int(a[[WALL, GAP], :N_SMALL_BINS].sum())


def _zero() -> dict:
    return {f: 0 for f in FIELDS}


def score_shape(gt: list[RayHits], frac: np.ndarray, settings: list[tuple[float, float]]) -> list[dict]:
    """Integer counts of one shape per setting, summed over the 3 axes (see the module docstring)."""
    if len(gt) != 3:
        raise ValueError("gt must hold the 3 axes")
    f64 = np.asarray(frac, dtype=np.float64)
    if f64.shape != (3, M_FRAC * M_FRAC, M_FRAC):
        raise ValueError(f"frac must have shape (3, {M_FRAC * M_FRAC}, {M_FRAC}), got {f64.shape}")
    out = [_zero() for _ in settings]
    for axis in range(3):
        g = gt[axis]
        _shorter, thin = thin_endpoints(g, H)
        ordinary = ~thin
        for si, (sigma_e, kappa) in enumerate(settings):
            dec = decode_occfrac_model(f64[axis], sigma_e, kappa)
            ev = evaluate_axis(g, dec, axis, (DELTA,), H)
            mir = evaluate_axis_mir(g, dec, axis, H, DELTA, ())
            matched_ord = match(g, dec, DELTA).gt_matched & ordinary
            row = out[si]
            row["gt_hits"] += int(g.t.size)
            row["dec_hits"] += int(dec.t.size)
            row["matched"] += int(ev[str(DELTA)]["matched"])
            row["wg_total"] += small_sum(ev["thin_total"])
            row["wg_recalled_old"] += small_sum(ev[str(DELTA)]["thin_recalled"])
            row["wg_recalled_mir"] += small_sum(mir["capped"]["thin_recalled"])
            row["ord_n"] += int(ordinary.sum())
            row["ord_matched"] += int(matched_ord.sum())
    return out


def merge(parts: list[list[dict]]) -> list[dict]:
    """Sum of ``score_shape`` results, in list order (integers, so the sum is exact in any order)."""
    if not parts:
        raise ValueError("nothing to merge")
    n = len(parts[0])
    out = [_zero() for _ in range(n)]
    for p in parts:
        if len(p) != n:
            raise ValueError("the parts have different numbers of settings")
        for si in range(n):
            for f in FIELDS:
                out[si][f] += int(p[si][f])
    return out


def _ratio(a: float, b: float) -> float:
    return a / b if b else float("nan")


def metrics(c: dict) -> dict:
    """M, M_mir, precision, recall and F1 at GATE_HIT_DELTA, ordinary recall, decoded/GT ratio and the band test."""
    prec = _ratio(c["matched"], c["dec_hits"])
    rec = _ratio(c["matched"], c["gt_hits"])
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else float("nan")
    ratio = _ratio(c["dec_hits"], c["gt_hits"])
    return {"M": _ratio(c["wg_recalled_old"], c["wg_total"]),
            "M_mir": _ratio(c["wg_recalled_mir"], c["wg_total"]),
            "precision": prec, "recall": rec, "F1": f1,
            "ord_recall": _ratio(c["ord_matched"], c["ord_n"]),
            "ratio": ratio, "in_band": bool(RATIO_BAND[0] <= ratio <= RATIO_BAND[1])}


# ---------------------------------------------------------------- pool worker and check C1

def _score_dir(job: tuple[str, list[tuple[float, float]]]) -> list[dict]:
    """Worker: the exact fractions of one shape directory, scored with the settings (top level for the pool)."""
    shape_dir, settings = job
    tree = from_json((Path(shape_dir) / "tree.json").read_text(encoding="utf-8"))
    gt = [gt_hits(tree, a, GEN_CHECK_N) for a in range(3)]
    frac = np.stack([occ_fraction(g, M_FRAC) for g in gt])
    return score_shape(gt, frac, settings)


def c1_entry(doc: dict, ids: list[str]) -> dict:
    """The F1 tuning entry of sigma 0, sigma_e 1e-4, kappa 0.5; StopCheck if it or the setup of the tuning differs."""
    if doc.get("shape_ids") != ids:
        raise StopCheck("STOP: the F1 tuning used other shapes than the first 50 of val.lst")
    if doc.get("n") != GEN_CHECK_N or doc.get("match_delta") != DELTA:
        raise StopCheck("STOP: the F1 tuning used another N or match delta")
    for r in doc["grid"]:
        if r["sigma"] == C1_SIGMA and r["sigma_e"] == C1_SIGMA_E and r["kappa"] == C1_KAPPA:
            return r
    raise StopCheck("STOP: no F1 tuning entry for sigma 0, sigma_e 1e-4, kappa 0.5")


COUNT_PAIRS: tuple[tuple[str, str], ...] = (("gt_hits", "gt_hits"), ("dec_hits", "dec_hits"), ("matched", "matched"),
                                            ("wall_gap_thin", "wg_total"), ("wall_gap_recalled", "wg_recalled_old"),
                                            ("ordinary", "ord_n"), ("ordinary_matched", "ord_matched"))
FLOAT_PAIRS: tuple[tuple[str, str], ...] = (("M", "M"), ("F1", "F1"), ("ordinary_recall", "ord_recall"),
                                            ("ratio", "ratio"), ("precision", "precision"), ("recall", "recall"))


def compare(entry: dict, counts: dict, mine: dict) -> list[dict]:
    """One row per compared quantity: stored value, computed value, difference and PASS/FAIL."""
    rows = []
    for stored_key, key in COUNT_PAIRS:
        s, v = int(entry[stored_key]), int(counts[key])
        rows.append({"name": stored_key, "stored": s, "computed": v, "diff": v - s, "pass": s == v, "kind": "count"})
    for stored_key, key in FLOAT_PAIRS:
        s, v = float(entry[stored_key]), float(mine[key])
        diff = abs(v - s)
        ok = bool(diff <= C1_TOL)  # NaN fails
        rows.append({"name": stored_key, "stored": s, "computed": v, "diff": diff, "pass": ok, "kind": "float"})
    return rows


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def _repo_state(repo: Path) -> str:
    head = _git(repo, "rev-parse", "HEAD")
    clean = _git(repo, "status", "--porcelain") == ""
    return f"`{head}`" + ("" if clean else " (working tree NOT clean at run time)")


def c1_markdown(rows: list[dict], info: dict) -> str:
    verdict = "PASS" if all(r["pass"] for r in rows) else "FAIL"
    L = ["# F2b check C1: scoring core against the F1 tuning (sigma 0, sigma_e 1e-4, kappa 0.5)", "",
         f"**Verdict: {verdict}**", "",
         f"- Shapes: first {info['n_shapes']} of `csg/{F1_TUNE_SPLIT}.lst` ({info['first_id']} to {info['last_id']}), "
         f"all 3 axes, N = {GEN_CHECK_N}, match delta = {DELTA}.",
         "- Fractions: exact `occ_fraction(gt[a], 128)`, no noise. Decoder: `csgbox.ceilings.decode_occfrac_model`, "
         f"sigma_e = {C1_SIGMA_E:g}, kappa = {C1_KAPPA:g}.",
         f"- Stored: `f1_model_params.json` (grid entry sigma 0, sigma_e {C1_SIGMA_E:g}, kappa {C1_KAPPA:g}). Counts must be "
         f"equal; M, F1, ordinary recall, ratio, precision and recall must agree within {C1_TOL:g}.",
         f"- h5 commit: {info['h5_commit']}",
         f"- csgbox commit: {info['csgbox_commit']}",
         f"- Runtime: {info['runtime_s']:.1f} s on {info['workers']} workers.",
         "- M_mir is computed by the script but not compared: the F1 tuning does not store it.", "",
         "| quantity | stored | computed | difference | pass |", "|---|---|---|---|---|"]
    for r in rows:
        if r["kind"] == "count":
            L.append(f"| {r['name']} | {r['stored']} | {r['computed']} | {r['diff']} | {'PASS' if r['pass'] else 'FAIL'} |")
        else:
            L.append(f"| {r['name']} | {r['stored']!r} | {r['computed']!r} | {r['diff']!r} | {'PASS' if r['pass'] else 'FAIL'} |")
    return "\n".join(L) + "\n"


def run_c1(args) -> int:
    ids = shape_ids(F1_TUNE_SPLIT, args.data)[:F1_TUNE_SHAPES]
    if len(ids) != F1_TUNE_SHAPES:
        raise StopCheck(f"split {F1_TUNE_SPLIT} has {len(ids)} shapes, {F1_TUNE_SHAPES} needed")
    doc = json.loads((args.data / JSON_NAME).read_text(encoding="utf-8"))
    entry = c1_entry(doc, ids)
    settings = [(C1_SIGMA_E, C1_KAPPA)]
    h5_repo = H5_DIR.parent
    csgbox_repo = Path(csgbox.__file__).resolve().parents[1]
    h5_state, csgbox_state = _repo_state(h5_repo), _repo_state(csgbox_repo)
    jobs = [(str(args.data / "csg" / i), settings) for i in ids]
    t0 = time.perf_counter()
    with mp.Pool(args.workers) as pool:
        parts = list(pool.imap(_score_dir, jobs))  # ordered: the merge follows the shape list
    counts = merge(parts)[0]
    runtime = time.perf_counter() - t0
    mine = metrics(counts)
    rows = compare(entry, counts, mine)
    info = {"n_shapes": len(ids), "first_id": ids[0], "last_id": ids[-1], "h5_commit": h5_state,
            "csgbox_commit": csgbox_state, "runtime_s": runtime, "workers": args.workers}
    text = c1_markdown(rows, info)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0 if all(r["pass"] for r in rows) else 1


# ---------------------------------------------------------------- tuning (subcommand tune)

SIGMA_E_GRID: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3)  # decoder sigma_e (outer loop)
KAPPA_GRID: tuple[float, ...] = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)  # decoder kappa (inner loop)
GRID: tuple[tuple[float, float], ...] = tuple((s, k) for s in SIGMA_E_GRID for k in KAPPA_GRID)  # 63 points, sigma_e outer
EDGE_SIGMA_E: tuple[float, float] = (0.005, 0.45)  # outward step beyond the (low, high) sigma_e of the grid
EDGE_KAPPA: tuple[float, float] = (0.0625, 16.0)  # outward step beyond the (low, high) kappa of the grid
TUNE_DUMPS: tuple[str, ...] = ("k1_1_occfrac_128_binarize", "k1_128_occfrac_128_p128")
TUNE_ROOT: Path = Path.home() / "PhD" / "runs" / "f2b_tune_dumps"
F1_DUMPS: Path = Path.home() / "PhD" / "runs" / "f1_dumps"  # the tuning never reads these
TUNE_START: int = 200  # val positions 200 .. 249
TUNE_SHAPES: int = 50
TUNE_TARGET: str = "occfrac_128"
TUNE_WORKERS: int = 24
HIST_BINS: int = 1000  # fixed histogram of |predicted - exact| on [0, 1]
QUANTILES: tuple[float, ...] = (0.5, 0.9, 0.99)
GROUPS: tuple[str, ...] = ("GT-empty", "GT-full", "partial")


def _is_under(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


def check_dump(dump_dir: Path, data: Path) -> dict:
    """Manifest of a complete tuning dump: val 200-249, occfrac_128, every shape file present. StopCheck otherwise."""
    d = Path(dump_dir).expanduser().resolve()
    if _is_under(d, F1_DUMPS.resolve()):
        raise StopCheck(f"STOP: {d} is under the F1 dumps, which the F2b tuning must not read")
    want = shape_ids("val", data)[TUNE_START:TUNE_START + TUNE_SHAPES]
    if len(want) != TUNE_SHAPES:
        raise StopCheck(f"STOP: the val split has too few shapes for positions {TUNE_START}-{TUNE_START + TUNE_SHAPES - 1}")
    path = d / "manifest.json"
    if not path.exists():
        raise StopCheck(f"STOP: no manifest.json in {d}")
    man = json.loads(path.read_text(encoding="utf-8"))
    checks = {"complete": man.get("complete") is True, "dry_run": man.get("dry_run") is False,
              "split": man.get("split") == "val", "start": man.get("start") == TUNE_START,
              "n_shapes": man.get("n_shapes") == TUNE_SHAPES, "shape_ids": man.get("shape_ids") == want,
              "target": man.get("target") == TUNE_TARGET}
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise StopCheck(f"STOP: {d}: manifest check(s) failed: {', '.join(bad)}")
    missing = [s for s in want if not (d / f"{s}.npz").exists()]
    if missing:
        raise StopCheck(f"STOP: {d}: {len(missing)} shape file(s) missing, e.g. {missing[0]}.npz")
    return man


def point_record(sigma_e: float, kappa: float, counts: dict) -> dict:
    """One grid point: its settings, the additive counts and the metrics."""
    return {"sigma_e": float(sigma_e), "kappa": float(kappa), **{f: counts[f] for f in FIELDS}, **metrics(counts)}


def _key(x: float) -> float:
    """NaN ranks below every number in a maximum."""
    return -math.inf if x != x else x


def select_s_f1(records: list[dict]) -> dict:
    """S_F1: ``train._select`` on the records in order. Returns its ``index``, ``ratio`` and ``in_band``."""
    summaries = [{"dec_hits": r["dec_hits"], "gt_hits": r["gt_hits"],
                  "deltas": {train.SELECTION_DELTA: {"f1": r["F1"]}}} for r in records]
    ch = train._select(summaries)
    return {"index": ch["index"], "ratio": ch["ratio"], "in_band": ch["in_band"]}


def select_s_m(records: list[dict]) -> int | None:
    """S_M: the highest old M among the in-band points; ties by F1, then the first in order. None if none is in band."""
    best: tuple[tuple[float, float], int] | None = None
    for i, r in enumerate(records):
        if not r["in_band"]:
            continue
        key = (_key(r["M"]), _key(r["F1"]))
        if best is None or key > best[0]:  # strict: an equal key keeps the earlier point
            best = (key, i)
    return None if best is None else best[1]


def edge_sides(sigma_e: float, kappa: float, sigmas=SIGMA_E_GRID, kappas=KAPPA_GRID) -> list[str]:
    """The sides of the grid (``sigmas``, ``kappas`` as the value sets) that the point lies on."""
    sides = []
    if sigma_e == min(sigmas):
        sides.append("sigma_e low")
    if sigma_e == max(sigmas):
        sides.append("sigma_e high")
    if kappa == min(kappas):
        sides.append("kappa low")
    if kappa == max(kappas):
        sides.append("kappa high")
    return sides


def extension_points(sides: list[str]) -> list[tuple[float, float]]:
    """The outward steps of the touched sides: 7 per sigma_e side, 9 per kappa side, and 1 corner point if both."""
    pts: list[tuple[float, float]] = []
    if "sigma_e low" in sides:
        pts += [(EDGE_SIGMA_E[0], k) for k in KAPPA_GRID]
    if "sigma_e high" in sides:
        pts += [(EDGE_SIGMA_E[1], k) for k in KAPPA_GRID]
    if "kappa low" in sides:
        pts += [(s, EDGE_KAPPA[0]) for s in SIGMA_E_GRID]
    if "kappa high" in sides:
        pts += [(s, EDGE_KAPPA[1]) for s in SIGMA_E_GRID]
    s_out = EDGE_SIGMA_E[0] if "sigma_e low" in sides else EDGE_SIGMA_E[1] if "sigma_e high" in sides else None
    k_out = EDGE_KAPPA[0] if "kappa low" in sides else EDGE_KAPPA[1] if "kappa high" in sides else None
    if s_out is not None and k_out is not None:
        pts.append((s_out, k_out))
    return pts


def select_all(base: list[dict], score_extra: Callable[[list[tuple[float, float]]], list[dict]]) -> dict:
    """S_F1 and S_M on the base grid; if S_F1 is on the edge, the outward points are scored by ``score_extra`` (called
    at most once) and both selections are made again on the union (base first, then the added points)."""
    first = select_s_f1(base)
    p = base[first["index"]]
    sides = edge_sides(p["sigma_e"], p["kappa"])
    edge = {"base_S_F1": {"index": first["index"], "sigma_e": p["sigma_e"], "kappa": p["kappa"]},
            "on_edge": bool(sides), "sides": sides, "extended": False, "n_added": 0, "added": [],
            "edge_after_extension": None}
    records = list(base)
    if sides:
        pts = extension_points(sides)
        added = list(score_extra(pts))
        if len(added) != len(pts):
            raise ValueError("score_extra must return one record per point")
        records += added
        edge.update(extended=True, n_added=len(pts), added=[[s, k] for s, k in pts])
    s_f1 = select_s_f1(records)
    s_m = select_s_m(records)
    if edge["extended"]:
        q = records[s_f1["index"]]
        edge["edge_after_extension"] = bool(edge_sides(q["sigma_e"], q["kappa"],
                                                       {r["sigma_e"] for r in records}, {r["kappa"] for r in records}))

    def _chosen(i: int, sel: dict) -> dict:
        return {**records[i], "index": i, "source": "base" if i < len(base) else "extension",
                "ratio": sel["ratio"], "in_band": sel["in_band"]}

    return {"records": records, "edge": edge,
            "S_F1": _chosen(s_f1["index"], s_f1),
            "S_M": None if s_m is None else {**records[s_m], "index": s_m,
                                             "source": "base" if s_m < len(base) else "extension"}}


def hist_quantile(hist, q: float) -> float:
    """Upper edge of the bin where the cumulative count reaches q of the total (NaN for an empty histogram)."""
    h = np.asarray(hist, dtype=np.int64)
    total = int(h.sum())
    if total == 0:
        return float("nan")
    k = int(np.searchsorted(np.cumsum(h), q * total, side="left"))
    return (k + 1) / len(h)


def _hist_index(err: np.ndarray) -> np.ndarray:
    """Bin of an absolute error in [0, 1] of the HIST_BINS equal bins (1.0 falls in the last bin)."""
    if np.any(err < 0) or np.any(err > 1):
        raise ValueError("absolute error outside [0, 1]")
    return np.minimum((err * HIST_BINS).astype(np.int64), HIST_BINS - 1)


def _diag(gt: list[RayHits], frac: np.ndarray) -> dict:
    """Per group (GT-empty, GT-full, partial) of one shape: cell count, sum of predicted, sum of squared error and the
    histogram of |predicted - exact|. ``exact`` is ``occ_fraction(gt[a], 128)``, the exact fractions."""
    n = np.zeros(3, dtype=np.int64)
    sp, sq = np.zeros(3), np.zeros(3)
    hist = np.zeros((3, HIST_BINS), dtype=np.int64)
    for a in range(3):
        exact = occ_fraction(gt[a], M_FRAC)
        pred = np.asarray(frac[a], dtype=np.float64)
        if exact.shape != pred.shape:
            raise ValueError(f"axis {a}: exact {exact.shape} and predicted {pred.shape} differ")
        err = np.abs(pred - exact)
        bins = _hist_index(err)
        cls = np.where(exact == 0.0, 0, np.where(exact == 1.0, 1, 2))
        for g in range(3):
            m = cls == g
            n[g] += int(m.sum())
            sp[g] += float(pred[m].sum())
            sq[g] += float((err[m] ** 2).sum())
            hist[g] += np.bincount(bins[m], minlength=HIST_BINS)
    return {"n": n.tolist(), "sum_pred": sp.tolist(), "sumsq_err": sq.tolist(), "hist": hist.tolist()}


def _merge_diag(parts: list[dict]) -> dict:
    n = np.zeros(3, dtype=np.int64)
    sp, sq = np.zeros(3), np.zeros(3)
    hist = np.zeros((3, HIST_BINS), dtype=np.int64)
    for p in parts:  # in list order
        n += np.asarray(p["n"], dtype=np.int64)
        sp += np.asarray(p["sum_pred"])
        sq += np.asarray(p["sumsq_err"])
        hist += np.asarray(p["hist"], dtype=np.int64)
    return {"n": n.tolist(), "sum_pred": sp.tolist(), "sumsq_err": sq.tolist(), "hist": hist.tolist()}


def diag_summary(diag: dict) -> list[dict]:
    """One row per group: cells, mean predicted, RMS of (predicted - exact), and the |error| quantiles from the histogram."""
    rows = []
    for g, name in enumerate(GROUPS):
        n = diag["n"][g]
        rows.append({"group": name, "cells": n,
                     "mean_pred": diag["sum_pred"][g] / n if n else float("nan"),
                     "rms": math.sqrt(diag["sumsq_err"][g] / n) if n else float("nan"),
                     **{f"q{int(round(q * 100))}": hist_quantile(diag["hist"][g], q) for q in QUANTILES},
                     "hist": diag["hist"][g]})
    return rows


def _tune_job(job):
    """Worker: the exact fractions of one shape from the dump and the GT of the shape, scored with the settings."""
    sid, npz, settings, with_diag, data = job
    _hits, frac, meta = load_shape(npz)
    if frac is None or meta.get("shape_id") != sid:
        raise ValueError(f"{npz}: no fractions, or another shape")
    tree = from_json((data / "csg" / sid / "tree.json").read_text(encoding="utf-8"))
    gt = [gt_hits(tree, a, GEN_CHECK_N) for a in range(3)]
    return {"counts": score_shape(gt, frac, settings), "diag": _diag(gt, frac) if with_diag else None}


def _score_dumps(pool, names: list[str], sids: dict, dirs: dict, settings, with_diag: bool, data: Path) -> dict:
    """Pool over the (dump, shape) jobs; per dump the merged counts (per setting) and the merged diagnostic."""
    jobs, owner = [], []
    for n in names:
        for sid in sids[n]:
            jobs.append((sid, dirs[n] / f"{sid}.npz", list(settings), with_diag, data))
            owner.append(n)
    results = list(pool.imap(_tune_job, jobs))  # ordered: the merge follows the job list
    out = {}
    for n in names:
        parts = [r for r, o in zip(results, owner) if o == n]
        out[n] = (merge([r["counts"] for r in parts]), _merge_diag([r["diag"] for r in parts]) if with_diag else None)
    return out


def _clean(x):
    """JSON-ready: NaN becomes None, tuples become lists."""
    if isinstance(x, float) and x != x:
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def _f(x) -> str:
    if x is None:
        return "–"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        return "nan" if x != x else f"{x:.6g}"
    return str(x)


GRID_COLS = ("sigma_e", "kappa", "in band", "M", "M_mir", "F1", "precision", "recall", "ordinary recall", "ratio")


def _grid_row(r: dict) -> str:
    vals = [r["sigma_e"], r["kappa"], r["in_band"], r["M"], r["M_mir"], r["F1"], r["precision"], r["recall"],
            r["ord_recall"], r["ratio"]]
    return "| " + " | ".join(_f(v) for v in vals) + " |"


def _grid_table(rows: list[dict]) -> list[str]:
    return ["| " + " | ".join(GRID_COLS) + " |", "|" + "---|" * len(GRID_COLS)] + [_grid_row(r) for r in rows]


SEL_FIELDS = ("index", "source", "sigma_e", "kappa", "in_band", "ratio", "M", "M_mir", "F1", "precision", "recall",
              "ord_recall", "gt_hits", "dec_hits", "matched", "wg_total", "wg_recalled_old", "wg_recalled_mir",
              "ord_n", "ord_matched")


def _sel_table(s1: dict, sm: dict | None) -> list[str]:
    L = ["| field | S_F1 | S_M |", "|---|---|---|"]
    for f in SEL_FIELDS:
        L.append(f"| {f} | {_f(s1.get(f))} | {'none: no point in band' if sm is None else _f(sm.get(f))} |")
    return L


def tune_markdown(dumps: dict, info: dict) -> str:
    L = ["# F2b tuning: sigma_e and kappa of `decode_occfrac_model` on the tuning shapes (val 200-249)", "",
         "Scores only the tuning dumps `~/PhD/runs/f2b_tune_dumps/*` and the GT of the tuning shapes (no f1_dumps, no "
         "val shapes 0-199). Selection rule: pre-registered (F2b), see `h5/scripts/f2b_tune.py`.", "",
         f"- h5 commit: {info['h5_commit']}",
         f"- csgbox commit: {info['csgbox_commit']}",
         f"- Shapes: val positions {TUNE_START}-{TUNE_START + TUNE_SHAPES - 1}, ids {info['shape_ids'][0]} to "
         f"{info['shape_ids'][-1]} ({TUNE_SHAPES} per dump)"
         + (f"; **dry run: first {info['limit']} shapes of each dump**" if info["limit"] else "") + ".",
         f"- Grid: sigma_e {list(SIGMA_E_GRID)} x kappa {list(KAPPA_GRID)} = {len(GRID)} points (sigma_e outer). "
         f"Decoding of the stored float32 fractions of the dumps; N = {M_FRAC}, match delta = {DELTA}, all 3 axes.",
         f"- Runtime: {info['runtime_s']:.1f} s on {info['workers']} workers.",
         f"- Check C1 (scoring core against the F1 tuning): [c1.md](c1.md)", ""]
    for name, d in dumps.items():
        m = info["dumps"][name]
        L += [f"## {name}", "",
              f"- Dump: `{m['dump_dir']}`",
              f"- Run: `{m['run_dir']}`, checkpoint `{m['checkpoint']}` (iteration {m['iteration']}), training setting "
              f"`{m['training_setting']}`, dumped setting `{m['setting_name']}`.",
              f"- Shapes scored: {len(m['scored_shape_ids'])}.", "",
              "### Grid", ""] + _grid_table(d["grid"]) + [""]
        sel = d["selection"]
        L += ["### Selected", "", f"S_F1 (decides) and S_M (descriptive), selection over "
              f"{'the union of grid and extension' if sel['edge']['extended'] else 'the grid'}:", ""]
        L += _sel_table(sel["S_F1"], sel["S_M"]) + [""]
        e = sel["edge"]
        L += ["### Edge rule", "",
              f"- S_F1 on the edge of the grid: {'yes, sides ' + ', '.join(e['sides']) if e['on_edge'] else 'no'}.",
              f"- Extended: {'yes' if e['extended'] else 'no'}.",
              f"- Sides: {', '.join(e['sides']) if e['sides'] else 'none'}.",
              f"- Points added: {e['n_added']}.",
              f"- Edge after extension: {_f(e['edge_after_extension']) if e['extended'] else 'not extended'}.", ""]
        if e["extended"]:
            ext = d["records"][len(d["grid"]):]
            L += ["### Extension points (scored once)", ""] + _grid_table(ext) + [""]
        L += ["### Diagnostic (descriptive, no influence on the selection)", "",
              "Cells split by the exact fraction `occ_fraction(gt[a], 128)`; |predicted - exact| quantiles from a "
              f"histogram of {HIST_BINS} equal bins on [0, 1] (upper bin edge).", "",
              "| group | cells | mean predicted | RMS (predicted - exact) | 50 % | 90 % | 99 % |",
              "|---|---|---|---|---|---|---|"]
        for g in d["diagnostic"]:
            L.append(f"| {g['group']} | {g['cells']} | {_f(g['mean_pred'])} | {_f(g['rms'])} | {_f(g['q50'])} | "
                     f"{_f(g['q90'])} | {_f(g['q99'])} |")
        L.append("")
    return "\n".join(L) + "\n"


def tune_json(dumps: dict, info: dict) -> dict:
    selected = {n: {"S_F1": d["selection"]["S_F1"], "S_M": d["selection"]["S_M"]} for n, d in dumps.items()}
    per = {n: {"info": info["dumps"][n], "grid": d["grid"], "extension": d["records"][len(d["grid"]):],
               "edge": d["selection"]["edge"], "diagnostic": d["diagnostic"]} for n, d in dumps.items()}
    return _clean({"header": info, "dumps": per, "selected": selected})


def run_tune(args) -> int:
    paths = [Path(p) for p in args.dump] if args.dump else [TUNE_ROOT / n for n in TUNE_DUMPS]
    dirs = {}
    for p in paths:
        d = p.expanduser().resolve()
        if d.name in dirs:
            raise StopCheck(f"STOP: two dumps named {d.name}")
        dirs[d.name] = d
    if args.limit is not None and args.limit < 1:
        raise StopCheck("STOP: --limit must be >= 1")
    names = list(dirs)
    mans = {n: check_dump(dirs[n], args.data) for n in names}  # every manifest checked before any shape is read
    sids = {n: (mans[n]["shape_ids"][:args.limit] if args.limit else list(mans[n]["shape_ids"])) for n in names}
    h5_repo = H5_DIR.parent
    csgbox_repo = Path(csgbox.__file__).resolve().parents[1]
    h5_state, csgbox_state = _repo_state(h5_repo), _repo_state(csgbox_repo)
    t0 = time.perf_counter()
    dumps: dict = {}
    with mp.Pool(args.workers) as pool:
        first = _score_dumps(pool, names, sids, dirs, GRID, True, args.data)
        for n in names:
            counts, diag = first[n]
            base = [point_record(s, k, c) for (s, k), c in zip(GRID, counts)]

            def score_extra(pts, n=n):
                cs, _ = _score_dumps(pool, [n], sids, dirs, pts, False, args.data)[n]
                return [point_record(s, k, c) for (s, k), c in zip(pts, cs)]

            sel = select_all(base, score_extra)
            dumps[n] = {"grid": base, "records": sel["records"], "selection": {k: sel[k] for k in ("S_F1", "S_M", "edge")},
                        "diagnostic": diag_summary(diag)}
    runtime = time.perf_counter() - t0
    shape_ids_all = mans[names[0]]["shape_ids"]
    info = {"h5_commit": h5_state, "csgbox_commit": csgbox_state, "shape_ids": [shape_ids_all[0], shape_ids_all[-1]],
            "limit": args.limit, "runtime_s": runtime, "workers": args.workers,
            "dumps": {n: {"dump_dir": str(dirs[n]), "run_dir": mans[n]["run_dir"], "checkpoint": mans[n]["checkpoint"],
                          "iteration": mans[n]["iteration"], "training_setting": mans[n]["training_setting"],
                          "setting_name": mans[n]["setting_name"], "scored_shape_ids": sids[n]} for n in names}}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "tune.md").write_text(tune_markdown(dumps, info), encoding="utf-8")
    (args.out_dir / "tune.json").write_text(json.dumps(tune_json(dumps, info), indent=1), encoding="utf-8")
    print((args.out_dir / "tune.md").read_text(encoding="utf-8"))
    return 0


# ---------------------------------------------------------------- report (subcommand report)

# (resolution, hits dump, occfrac_128 dump) of the F1 dumps: the rows of the report
REPORT_CASES: tuple[tuple[int, str, str], ...] = ((64, "k1_1_hits_8", "k1_1_occfrac_128_binarize"),
                                                  (128, "k1_128_hits_8_p128", "k1_128_occfrac_128_p128"))
EVAL_SHAPES: int = 200  # val 0-199: the evaluation shapes of the F1 dumps
F1_DUMPS_ROOT: Path = R.DUMPS_ROOT
F1_REPORT_JSON: Path = H5_DIR / "results" / "f1_mir" / "report.json"
TUNE_JSON: Path = REPORT_DIR / "tune.json"
INVALID_NOTE: str = "out of band in tuning: invalid (F2b rule), descriptive only"
VERDICT_V1: str = ("V1: model-decoder row invalid (no tuning point in the ratio band); the K1-128 verdict of 3 Dec 2026 "
                   "stands (binarize).")
VERDICT_V2: str = "V2 (R3n): not evaluated (model-decoder row invalid)."
VERDICT_C0: str = "no verdict: C0 failed"
C0_QUANTITIES: tuple[str, ...] = ("M old", "M mir", "F1", "precision", "ord recall old", "ratio")


def merge_into(out: dict, s: dict) -> None:
    """Add the accumulator of one shape to ``out`` (the same sums as ``f1_mir_report.add_axis``, shape by shape)."""
    out["old"].extend(s["old"])
    out["gt_hits"] += s["gt_hits"]
    out["dec_hits"] += s["dec_hits"]
    out["rays"] += s["rays"]
    if s["thin_total"] is not None:
        tt = np.asarray(s["thin_total"], dtype=np.int64)
        out["thin_total"] = tt.copy() if out["thin_total"] is None else out["thin_total"] + tt
    for name, part in s["mir"].items():
        if part is None:
            continue
        cur = out["mir"][name]
        if cur is None:
            out["mir"][name] = {"matched": part["matched"], "dec_matched": part["dec_matched"],
                                "thin_recalled": np.array(part["thin_recalled"], dtype=np.int64, copy=True),
                                "n_ordinary": part["n_ordinary"], "matched_ordinary": part["matched_ordinary"]}
        else:
            cur["matched"] += part["matched"]
            cur["dec_matched"] += part["dec_matched"]
            cur["thin_recalled"] = cur["thin_recalled"] + np.asarray(part["thin_recalled"], dtype=np.int64)
            cur["n_ordinary"] += part["n_ordinary"]
            cur["matched_ordinary"] += part["matched_ordinary"]
    for v in VARIANTS_R:
        for g in GROUPS_R:
            out["split"][v][g][0] += s["split"][v][g][0]
            out["split"][v][g][1] += s["split"][v][g][1]


VARIANTS_R: tuple[str, ...] = R.VARIANTS
GROUPS_R: tuple[str, ...] = R.GROUPS


def check_eval_dump(man: dict, name: str, target: str, data: Path) -> None:
    """An F1 dump used for the report: complete, val, the shapes 0-199 in order, the expected target."""
    if not man.get("complete") or man.get("split") != "val" or man.get("n_shapes") != EVAL_SHAPES:
        raise StopCheck(f"STOP: {name} is not a complete val dump of {EVAL_SHAPES} shapes")
    if man.get("start", 0) != 0 or man["shape_ids"] != shape_ids("val", data)[:EVAL_SHAPES]:
        raise StopCheck(f"STOP: {name} does not hold val shapes 0-{EVAL_SHAPES - 1}")
    if man.get("target") != target:
        raise StopCheck(f"STOP: {name} has target {man.get('target')!r}, expected {target!r}")


def check_mapping(tune_man: dict, eval_man: dict) -> None:
    """The tuning dump and the F1 dump of one network: same run directory, checkpoint and iteration."""
    for key in ("run_dir", "checkpoint", "iteration"):
        if tune_man.get(key) != eval_man.get(key):
            raise StopCheck(f"STOP: tuning dump and F1 dump differ in {key}: {tune_man.get(key)!r} vs {eval_man.get(key)!r}")


def c0_values(m: dict) -> dict:
    """The six C0 quantities of a row (``f1_mir_report.metrics``) in the layout of ``f1_mir/report.json``."""
    return {"M old": m["old"]["M"], "M mir": m["mir"]["capped"]["M"], "F1": m["old"]["F1"],
            "precision": m["old"]["precision"], "ord recall old": m["old"]["ord_recall"],
            "ratio": m["old"]["dec_gt_ratio"]}


def c0_compare(ours: dict, theirs: dict) -> dict:
    """C0 of one row: every quantity of ``ours`` (metrics) equal to ``theirs`` (a row of f1_mir/report.json).
    NaN equals NaN; anything else must be exactly equal."""
    a, b = c0_values(ours), c0_values({"old": theirs["old"], "mir": theirs["mir"]})
    q = {}
    for k in C0_QUANTITIES:
        x, y = a[k], b[k]
        q[k] = {"ours": x, "f1_report": y, "pass": (x != x and y != y) or x == y}
    return {"quantities": q, "pass": all(v["pass"] for v in q.values())}


def verdict_section(c0_ok: bool, s_f1_in_band: dict) -> list[str]:
    """The fixed verdict lines. Defined only when both S_F1 points are out of band; anything else is an error."""
    if any(s_f1_in_band.values()):
        raise StopCheck("STOP: a tuning S_F1 point is in the ratio band; the verdict text of this step is not defined")
    if not c0_ok:
        return [VERDICT_C0]
    return [VERDICT_V1, VERDICT_V2]


def _report_job(job):
    """Worker: one shape, every row of the report (stored hits, or the S_F1 decoding of the stored fractions)."""
    sid, specs, data = job
    tree = from_json((data / "csg" / sid / "tree.json").read_text(encoding="utf-8"))
    gt = [gt_hits(tree, a, GEN_CHECK_N) for a in range(3)]
    loaded: dict[str, tuple] = {}
    out = {}
    for sp in specs:
        npz = Path(sp["dir"]) / f"{sid}.npz"
        if npz not in loaded:
            hits, frac, _meta = load_shape(npz)
            loaded[npz] = (hits, frac)
        hits, frac = loaded[npz]
        acc = R.new_acc()
        for a in range(3):
            if sp["source"] == "hits":
                dec = hits[a]
            else:
                dec = decode_occfrac_model(np.asarray(frac[a], dtype=np.float64), sp["sigma_e"], sp["kappa"])
            R.add_axis(acc, R.axis_result(gt[a], dec, a))
        out[sp["name"]] = acc
    return out


def _fmt(x, d: int = 4) -> str:
    if x is None:
        return "n/a"
    return "n/a" if x != x else f"{x:.{d}f}"


def report_markdown(rows: list[dict], c0: dict, c0_ok: bool, verdict: list[str], info: dict, c1_ok: bool) -> str:
    L = ["# F2b evaluation report: F1 dumps (val 0-199), checks C1 and C0, model row descriptive", "",
         "Descriptive report. No parameter is changed; the model-decoder rows are out of band in the tuning and are "
         "not used for any verdict beyond the fixed lines below.", "",
         f"- h5 commit: {info['h5_commit']}",
         f"- csgbox commit: {info['csgbox_commit']}",
         f"- Tuning used: `{info['tune_json']}`; S_F1 settings: " + ", ".join(
             f"{k} sigma_e {v['sigma_e']:g}, kappa {v['kappa']:g}, in band {v['in_band']}"
             for k, v in info["s_f1"].items()) + ".",
         f"- Runtime: {info['runtime_s']:.1f} s on {info['workers']} workers.",
         f"- Check C1: {'PASS' if c1_ok else 'FAIL'} (`c1.md`).",
         f"- Check C0: {'PASS' if c0_ok else 'FAIL'} (hits_8 and binarize rows against `h5/results/f1_mir/report.json`).",
         "", "## Verdict", ""] + [f"- {v}" for v in verdict] + [""]
    for res in (64, 128):
        sub = [r for r in rows if r["resolution"] == res]
        L += [f"## {res}^2 planes", "",
              "| row | status | M old | M mir (capped) | ord recall old | ord recall mir | F1 | precision | decoded/GT | in band |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in sub:
            m = r["metrics"]
            L.append(f"| {r['name']} | {r['status']} | {_fmt(m['old']['M'], 5)} | {_fmt(m['mir']['capped']['M'], 5)} | "
                     f"{_fmt(m['old']['ord_recall'])} | {_fmt(m['mir']['capped']['ord_recall'])} | {_fmt(m['old']['F1'])} | "
                     f"{_fmt(m['old']['precision'])} | {_fmt(m['old']['dec_gt_ratio'])} | {r['in_band']} |")
        L += ["", "Isolated / crowded thin features (walls and gaps, L/h < 1): features n, M old, M mir.", "",
              "| row | group | features | M old | M mir |", "|---|---|---|---|---|"]
        for r in sub:
            for g in GROUPS_R:
                o, mi = r["metrics"]["split"]["old"][g], r["metrics"]["split"]["mir"][g]
                L.append(f"| {r['name']} | {g} | {o['n']} | {_fmt(o['M'], 5)} | {_fmt(mi['M'], 5)} |")
        L += ["", "Sweep: M and ordinary recall against the tolerance c h (mir).", "",
              "| row | quantity | " + " | ".join(f"c={c:.4g}" for c in MIR_SWEEP_CELLS) + " |",
              "|---|---|" + "---|" * len(MIR_SWEEP_CELLS)]
        for r in sub:
            L.append(f"| {r['name']} | M | " + " | ".join(_fmt(r["metrics"]["mir"][k]["M"], 5) for k in R.SWEEP_KEYS) + " |")
            L.append(f"| {r['name']} | ord recall | " + " | ".join(_fmt(r["metrics"]["mir"][k]["ord_recall"]) for k in R.SWEEP_KEYS) + " |")
        L.append("")
    L += ["## C0 detail", "", "| row | quantity | ours | f1_mir report | pass |", "|---|---|---|---|---|"]
    for name, res_ in c0.items():
        for q, v in res_["quantities"].items():
            L.append(f"| {name} | {q} | {v['ours']!r} | {v['f1_report']!r} | {'PASS' if v['pass'] else 'FAIL'} |")
    return "\n".join(L) + "\n"


def run_report(args) -> int:
    t0 = time.perf_counter()
    c1_rc = run_c1(argparse.Namespace(data=args.data, workers=args.workers, out=REPORT_DIR / "c1.md"))
    if c1_rc != 0:
        print("STOP: check C1 failed; no report is written", file=sys.stderr)
        return 1
    tune = json.loads(args.tune_json.read_text(encoding="utf-8"))
    f1 = json.loads(args.f1_report.read_text(encoding="utf-8"))
    f1_rows = {r["dump"]: r for r in f1["rows"]}
    specs, cases, s_f1 = [], [], {}
    for res, hits_name, occ_name in REPORT_CASES:
        hits_man = json.loads((F1_DUMPS_ROOT / hits_name / "manifest.json").read_text(encoding="utf-8"))
        occ_man = json.loads((F1_DUMPS_ROOT / occ_name / "manifest.json").read_text(encoding="utf-8"))
        check_eval_dump(hits_man, hits_name, "hits_8", args.data)
        check_eval_dump(occ_man, occ_name, "occfrac_128", args.data)
        tune_man = json.loads((TUNE_ROOT / occ_name / "manifest.json").read_text(encoding="utf-8"))
        check_mapping(tune_man, occ_man)
        sel = tune["selected"][occ_name]["S_F1"]
        s_f1[occ_name] = {"sigma_e": sel["sigma_e"], "kappa": sel["kappa"], "in_band": sel["in_band"]}
        names = {"hits": f"{res}^2 hits_8", "bin": f"{res}^2 occfrac_128 binarize",
                 "model": f"{res}^2 occfrac_128 S_F1 model"}
        specs += [
            {"name": names["hits"], "dir": str(F1_DUMPS_ROOT / hits_name), "source": "hits", "dump": hits_name,
             "sigma_e": None, "kappa": None, "resolution": res},
            {"name": names["bin"], "dir": str(F1_DUMPS_ROOT / occ_name), "source": "hits", "dump": occ_name,
             "sigma_e": None, "kappa": None, "resolution": res},
            {"name": names["model"], "dir": str(F1_DUMPS_ROOT / occ_name), "source": "model", "dump": occ_name,
             "sigma_e": sel["sigma_e"], "kappa": sel["kappa"], "resolution": res}]
        cases.append((res, hits_man, occ_man, sel))
    ids = shape_ids("val", args.data)[:EVAL_SHAPES]
    jobs = [(sid, specs, args.data) for sid in ids]
    with mp.Pool(args.workers) as pool:
        results = list(pool.imap(_report_job, jobs))  # ordered: the merge follows the shape list
    accs = {}
    for sp in specs:
        acc = R.new_acc()
        for res_ in results:
            merge_into(acc, res_[sp["name"]])
        accs[sp["name"]] = acc
    rows, c0 = [], {}
    for sp in specs:
        m = R.metrics(accs[sp["name"]])
        ratio = m["old"]["dec_gt_ratio"]
        in_band = bool(RATIO_BAND[0] <= ratio <= RATIO_BAND[1])
        if sp["source"] == "model":
            status = INVALID_NOTE if not s_f1[sp["dump"]]["in_band"] else "valid (S_F1 in band)"
        else:
            status = "valid (stored hits)"
            c0[sp["name"]] = c0_compare(m, f1_rows[sp["dump"]])
        rows.append({"name": sp["name"], "resolution": sp["resolution"], "dump": sp["dump"], "source": sp["source"],
                     "sigma_e": sp["sigma_e"], "kappa": sp["kappa"], "status": status, "in_band": in_band,
                     "metrics": m})
    c0_ok = all(v["pass"] for v in c0.values())
    verdict = verdict_section(c0_ok, {k: v["in_band"] for k, v in s_f1.items()})
    runtime = time.perf_counter() - t0
    info = {"h5_commit": _repo_state(H5_DIR.parent),
            "csgbox_commit": _repo_state(Path(csgbox.__file__).resolve().parents[1]),
            "tune_json": str(args.tune_json), "s_f1": s_f1, "runtime_s": runtime, "workers": args.workers,
            "shape_ids": [ids[0], ids[-1]], "f1_report": str(args.f1_report)}
    doc = _clean({"header": info, "c1": "PASS", "c0": {"pass": c0_ok, "rows": c0},
                  "verdict": verdict, "rows": rows})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.json").write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    (args.out_dir / "report.md").write_text(report_markdown(rows, c0, c0_ok, verdict, info, True), encoding="utf-8")
    print((args.out_dir / "report.md").read_text(encoding="utf-8"))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c1 = sub.add_parser("c1", help="check C1 against the F1 tuning entry")
    c1.add_argument("--data", type=Path, default=DATA_ROOT)
    c1.add_argument("--workers", type=int, default=24)
    c1.add_argument("--out", type=Path, default=REPORT_DIR / "c1.md")
    t = sub.add_parser("tune", help="sigma_e and kappa of each occfrac_128 dump, on the tuning shapes")
    t.add_argument("--dump", type=Path, action="append", default=None,
                   help="a dump directory (repeatable); default: the two of ~/PhD/runs/f2b_tune_dumps")
    t.add_argument("--data", type=Path, default=DATA_ROOT)
    t.add_argument("--workers", type=int, default=TUNE_WORKERS)
    t.add_argument("--limit", type=int, default=None, help="the first N shapes of each dump (dry run)")
    t.add_argument("--out-dir", type=Path, default=REPORT_DIR)
    r = sub.add_parser("report", help="descriptive F1 report: C1, C0, the model row (tuning S_F1 setting)")
    r.add_argument("--data", type=Path, default=DATA_ROOT)
    r.add_argument("--workers", type=int, default=TUNE_WORKERS)
    r.add_argument("--tune-json", type=Path, default=TUNE_JSON)
    r.add_argument("--f1-report", type=Path, default=F1_REPORT_JSON)
    r.add_argument("--out-dir", type=Path, default=REPORT_DIR)
    args = p.parse_args(argv)
    try:
        return {"c1": run_c1, "tune": run_tune, "report": run_report}[args.cmd](args)
    except StopCheck as e:
        print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
