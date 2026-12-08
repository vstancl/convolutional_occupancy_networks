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
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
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
from csgbox.constants import F1_TUNE_SHAPES, F1_TUNE_SPLIT, GATE_HIT_DELTA, GEN_CHECK_N  # noqa: E402
from csgbox.thin import CLASSES  # noqa: E402
from csgbox.tree import from_json  # noqa: E402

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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c1 = sub.add_parser("c1", help="check C1 against the F1 tuning entry")
    c1.add_argument("--data", type=Path, default=DATA_ROOT)
    c1.add_argument("--workers", type=int, default=24)
    c1.add_argument("--out", type=Path, default=REPORT_DIR / "c1.md")
    args = p.parse_args(argv)
    try:
        return run_c1(args)
    except StopCheck as e:
        print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
