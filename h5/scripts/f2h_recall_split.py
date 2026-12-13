#!/usr/bin/env python
"""F2-2h: where the missing ordinary-surface recall sits, sign or offset (evaluation only, no training).

    cd ~/PhD/convonet && .venv/bin/python h5/scripts/f2h_recall_split.py [--device cpu|cuda] [--limit n]
        [--iters 10000,20000,30000] [--with-hits8] [--head-dir DIR[:mode]] [--out DIR]

Shapes and rays as F2-2f (``f2f_reeval``): the first 200 of ``val.lst``, 4096 fixed rays each.

- head A, ``model_it{10000,20000,30000}.pt`` of ``~/PhD/data/csgbox/h5_runs/head_a_p128`` (read only), decoded at
  sign=0.6 with pair=0.3 and pair=0.5, and with the pair bit off at sign 0.5, 0.6, 0.7 (F2-2i). Extra run directories
  (``--head-dir DIR``, or ``DIR:pair-off`` for the pair-off rows only, e.g. the w_pair = 0 run, or ``DIR:grid`` for
  sign 0.5, 0.6, 0.7 x pair 0.3, 0.5 plus the three pair-off rows, F2-2j) are read only too.
- occfrac_128_p128, ``model_it{10000,20000,30000}.pt`` of ``~/PhD/runs/k1_128/K1_128_occfrac_128_p128`` (read only),
  binarize.

Per checkpoint and setting, over all shapes and axes:

- decoded/GT, and the recall of all GT hits and of the ordinary GT hits (not an endpoint of a thin feature), with the
  mir_eval-style matching (``match_optimal``, per-hit tolerance ``min(d, MIR_THICKNESS_FACTOR x local thickness)``) at
  d = 0.002, h/2 and h (h = cell_size(128));
- M_mir at 0.002 (walls and gaps with L/h < 1, recalled over the population, as ``f1_mir_report``);
- for the ordinary GT hits matched at d = h, the median and 90th percentile of |t_gt - t_dec| / h, where t_dec is the
  decoded hit the GT hit is matched with.

The GT hit's partner is not returned by csgbox's ``match_optimal`` (it returns the flags and the list of |dt|). So the
matching loop is repeated here as ``match_partners`` with the partner added; the script checks on every call that its
matched flags equal ``match_optimal``'s. The rest is csgbox (``_ordinary_mask``, ``thin_pairs``, ``thin_bins``,
``local_thickness``, ``_group_rank``).

Check before the table: the 30k rows of head A (ordinary recall mir and M mir at 0.002) and of occfrac must equal those of
``h5/results/f2f/report.json`` to 4 decimals. If not, nothing is written and the script exits with status 2.

Options (F5): ``--iters`` takes the checkpoint iterations (comma separated, default 10000,20000,30000). The check
against F2-2f runs only when 30000 is among them; otherwise it is skipped and the report header says so.
``--with-hits8`` adds ``hits_8_p128`` (``~/PhD/runs/k1_128/K1_128_hits_8_p128``, read only), decoded over its own grid
``eval_rays.decoding_grid("hits_8")`` (thr 0.3 to 0.7). Every row carries an ``in_band`` flag (decoded/GT in
``RATIO_BAND``, [0.8, 1.25]); rows outside the band stay in the table.

Output: ``h5/results/f2h/report.md`` and ``report.json`` (or ``--out``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

H5_DIR = Path(__file__).resolve().parents[1]
SCRIPTS = H5_DIR / "scripts"
sys.path.insert(0, str(H5_DIR))  # h5/eval_rays.py before scripts/eval_rays.py
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from eval_rays import H, N_SMALL_BINS, RATIO_BAND, decode_by_axis, decoding_grid, prepare_fixed, run_decoder  # noqa: E402
from data import DATA_ROOT, shape_ids  # noqa: E402
from csgbox.ceilings import (  # noqa: E402
    _group_rank,
    _ordinary_mask,
    local_thickness,
    match_optimal,
    thin_bins,
    thin_pairs,
)
from csgbox.constants import MIR_THICKNESS_FACTOR  # noqa: E402
from csgbox.thin import CLASSES  # noqa: E402
from models import load_trained  # noqa: E402
from f2f_reeval import DELTA, N_RAYS, N_SHAPES, SPLIT  # noqa: E402

HEAD_DIR = Path("~/PhD/data/csgbox/h5_runs/head_a_p128").expanduser()
OCC_DIR = Path("~/PhD/runs/k1_128/K1_128_occfrac_128_p128").expanduser()
HITS8_DIR = Path("~/PhD/runs/k1_128/K1_128_hits_8_p128").expanduser()
HITS8_NAME: str = "hits_8_p128"
ITERS: tuple[int, ...] = (10000, 20000, 30000)
REPRODUCTION_ITER: int = 30000  # the F2-2f check runs only when this iteration is evaluated
HEAD_SETTINGS: tuple[dict, ...] = ({"thr_sign": 0.6, "thr_pair": 0.3}, {"thr_sign": 0.6, "thr_pair": 0.5})
# F2-2i: the pair bit disabled (thr_pair above 1: sigmoid(.) > thr is never true), one row per sign threshold.
PAIR_OFF_SIGNS: tuple[float, ...] = (0.5, 0.6, 0.7)
PAIR_OFF_THR: float = 2.0
PAIR_OFF_SUFFIX: str = ":pair-off"
# F2-2j: a grid of (sign, pair) thresholds for an extra run, plus the pair-off rows.
GRID_SUFFIX: str = ":grid"
GRID_SIGNS: tuple[float, ...] = (0.5, 0.6, 0.7)
GRID_PAIRS: tuple[float, ...] = (0.3, 0.5)
OCC_SETTING: dict = {"occ_mode": "binarize"}
WALL, GAP = CLASSES.index("wall"), CLASSES.index("gap")
DELTAS: dict[str, float] = {"0.002": DELTA, "h/2": H / 2.0, "h": H}
REPORT_DIR = H5_DIR / "results" / "f2h"
REPORT_F2F = H5_DIR / "results" / "f2f" / "report.json"


def match_partners(gt, dec, tol: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``csgbox.ceilings.match_optimal`` with the partner of every GT hit: returns ``(gt_matched, dec_matched,
    partner)`` where ``partner[i]`` is the decoded index matched with GT hit i, -1 if none. Same loop as csgbox."""
    R = gt.n_rays
    gt_m = np.zeros(gt.t.size, dtype=bool)
    dec_m = np.zeros(dec.t.size, dtype=bool)
    partner = np.full(gt.t.size, -1, dtype=np.int64)
    gray = gt.ray_of()
    dray = dec.ray_of()
    rows = np.arange(R)
    for enter in (True, False):
        gsel = np.flatnonzero(gt.enter == enter)
        dsel = np.flatnonzero(dec.enter == enter)
        if gsel.size == 0 or dsel.size == 0:
            continue
        grank, gw = _group_rank(gray[gsel], R)
        drank, dw = _group_rank(dray[dsel], R)
        tg = np.zeros((R, gw))
        tolm = np.zeros((R, gw))
        gidx = np.full((R, gw), -1, dtype=np.int64)
        tg[gray[gsel], grank] = gt.t[gsel]
        tolm[gray[gsel], grank] = tol[gsel]
        gidx[gray[gsel], grank] = gsel
        td = np.zeros((R, dw))
        didx = np.full((R, dw), -1, dtype=np.int64)
        td[dray[dsel], drank] = dec.t[dsel]
        didx[dray[dsel], drank] = dsel
        free = gidx >= 0
        for s in range(dw):
            live = didx[:, s] >= 0
            p = td[:, s]
            cand = free & live[:, None] & (np.abs(p[:, None] - tg) <= tolm)
            j = np.argmin(np.where(cand, tg + tolm, np.inf), axis=1)
            ok = cand[rows, j]
            r = rows[ok]
            jj = j[ok]
            free[r, jj] = False
            gt_m[gidx[r, jj]] = True
            dec_m[didx[r, s]] = True
            partner[gidx[r, jj]] = didx[r, s]
    return gt_m, dec_m, partner


def new_acc() -> dict:
    acc = {"gt_hits": 0, "dec_hits": 0, "n_ord": 0, "n_small": 0, "small_rec": 0, "dt_h": []}
    for name in DELTAS:
        acc[f"all_{name}"] = 0
        acc[f"ord_{name}"] = 0
    return acc


def add_axis(acc: dict, gt, dec, axis: int, thick: np.ndarray) -> None:
    """Counts of one (shape, axis) at every delta; the ordinary GT hits matched at h give their |dt| / h."""
    k, length, cls = thin_pairs(gt, axis)
    small = np.isin(cls.astype(int), [WALL, GAP]) & (thin_bins(length, H) < N_SMALL_BINS)
    ordinary = _ordinary_mask(gt, axis)
    acc["gt_hits"] += int(gt.t.size)
    acc["dec_hits"] += int(dec.t.size)
    acc["n_ord"] += int(ordinary.sum())
    acc["n_small"] += int(small.sum())
    for name, d in DELTAS.items():
        tol = np.minimum(d, MIR_THICKNESS_FACTOR * thick)
        gm, _dm, partner = match_partners(gt, dec, tol)
        ref = match_optimal(gt, dec, tol)  # csgbox's matching: the flags must agree
        if not (np.array_equal(gm, ref.gt_matched) and np.array_equal(_dm, ref.dec_matched)):
            raise AssertionError(f"match_partners differs from match_optimal at delta {name}")
        acc[f"all_{name}"] += int(gm.sum())
        acc[f"ord_{name}"] += int((gm & ordinary).sum())
        if name == "0.002":
            recalled = gm[k] & gm[k + 1]
            acc["small_rec"] += int((recalled & small).sum())
        if name == "h":
            sel = gm & ordinary
            acc["dt_h"].append(np.abs(gt.t[sel] - dec.t[partner[sel]]) / H)


def summarize(acc: dict) -> dict:
    dt = np.concatenate(acc["dt_h"]) if acc["dt_h"] else np.zeros(0)
    out = {"decoded_gt": acc["dec_hits"] / acc["gt_hits"], "gt_hits": acc["gt_hits"], "dec_hits": acc["dec_hits"],
           "n_ordinary": acc["n_ord"], "M_mir_0.002": acc["small_rec"] / acc["n_small"],
           "dt_ord_h_median": float(np.median(dt)) if dt.size else float("nan"),
           "dt_ord_h_p90": float(np.percentile(dt, 90)) if dt.size else float("nan"), "n_ord_matched_h": int(dt.size)}
    out["in_band"] = bool(RATIO_BAND[0] <= out["decoded_gt"] <= RATIO_BAND[1])
    for name in DELTAS:
        out[f"ord_recall_mir_{name}"] = acc[f"ord_{name}"] / acc["n_ord"]
        out[f"all_recall_mir_{name}"] = acc[f"all_{name}"] / acc["gt_hits"]
    return out


def run_checkpoint(path: Path, target: str, settings: list[dict], items, device) -> tuple[list[dict], float]:
    """Accumulators of every setting over the shapes for one checkpoint; returns them and the network seconds."""
    model, _blob = load_trained(path, device, target)
    accs = [new_acc() for _ in settings]
    thick = [[local_thickness(prep.gt_sub[a]) for a in range(3)] for prep in items]
    net_s = 0.0
    for prep, th in zip(items, thick):
        t0 = time.perf_counter()
        outs = run_decoder(model, prep, device, root=DATA_ROOT)
        net_s += time.perf_counter() - t0
        for acc, st in zip(accs, settings):
            dec = decode_by_axis(target, outs, prep.ray_axis, st)
            for a in range(3):
                add_axis(acc, prep.gt_sub[a], dec[a], a, th[a])
    del model
    return accs, net_s


def f2f_reference() -> dict:
    """The 30k rows of the F2-2f report, by (model, setting name)."""
    rep = json.loads(REPORT_F2F.read_text(encoding="utf-8"))
    return {(r["model"], r["setting"]): r for r in rep["rows"]}


# Tolerances of the reproduction check on a CPU run (relative to the F2-2f GPU values). A GPU run must reproduce
# the F2-2f values exactly (4 decimals), which is recorded as ``exact_4dp`` for every row on both devices.
CPU_TOL: dict[str, float] = {"decoded_hits": 1e-3, "ord_recall_mir_0.002": 1e-2, "M_mir_0.002": 1e-2}


def reproduction(rows: list[dict], device: str) -> dict:
    """The 30k rows of head A (sign 0.6, pair 0.3 and 0.5) and of occfrac against the F2-2f report.

    ``ok`` uses the tolerances of ``CPU_TOL`` on a CPU run and exact 4-decimal equality on a GPU run. ``exact_4dp``
    is always reported as well.
    """
    ref = f2f_reference()
    pairs = {("head_a_p128", "sign=0.6, pair=0.3"): "head_a 30k pair=0.3",
             ("head_a_p128", "sign=0.6, pair=0.5"): "head_a 30k pair=0.5",
             ("occfrac_128_p128", "binarize"): "occfrac 30k"}
    checks = {}
    for key, label in pairs.items():
        row = next(r for r in rows if r["model"] == key[0] and r["iteration"] == 30000 and r["setting"] == key[1])
        want = ref[key]
        got = {"decoded_hits": row["dec_hits"], "ord_recall_mir_0.002": row["ord_recall_mir_0.002"],
               "M_mir_0.002": row["M_mir_0.002"]}
        exp = {"decoded_hits": want["dec_hits"], "ord_recall_mir_0.002": want["ord_recall_mir"],
               "M_mir_0.002": want["M_mir"]}
        rel = {k: abs(got[k] - exp[k]) / abs(exp[k]) for k in got}
        exact = {k: round(got[k], 4) == round(exp[k], 4) for k in got if k != "decoded_hits"}
        if device == "cpu":
            ok = all(rel[k] <= CPU_TOL[k] for k in got)
        else:
            ok = all(exact.values())
        checks[label] = {"ok": ok, "device": device, "script": got, "f2f_report": exp, "rel_diff": rel,
                         "exact_4dp": exact}
    return {"ok": all(c["ok"] for c in checks.values()), "device": device, "tolerance_cpu": CPU_TOL,
            "checks": checks}


def fmt(x, d: int = 4) -> str:
    return "n/a" if x is None or x != x else f"{x:.{d}f}"


def to_markdown(doc: dict) -> str:
    cols = ["model", "iteration", "setting", "decoded/GT", "in band", "ord recall 0.002", "ord recall h/2", "ord recall h",
            "all recall 0.002", "all recall h/2", "all recall h", "M mir 0.002", "ord |dt|/h median (matched at h)",
            "ord |dt|/h p90 (matched at h)", "ordinary GT hits"]
    L = ["# F2-2h: ordinary-surface recall of head A and occfrac_128 at 10k, 20k, 30k (mir matching)", "",
         f"Shapes: first {doc['n_shapes']} of {SPLIT}, {N_RAYS} fixed rays each; device {doc['device']}; network time "
         f"{doc['network_seconds']:.0f} s; wall time {doc['wall_seconds']:.0f} s. Tolerance per hit: "
         f"min(d, {MIR_THICKNESS_FACTOR} x local thickness), d = 0.002, h/2, h (h = {H:.6g}). "
         "ord |dt|/h: ordinary GT hits matched at h, distance to their matched decoded hit in units of h.", "",
         f"Iterations: {', '.join(str(i) for i in doc['iterations'])}."]
    if doc.get("reproduction", {}).get("skipped"):
        L.append(f"Reproduction check against F2-2f: skipped ({doc['reproduction']['skipped']}).")
    L += ["", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in doc["rows"]:
        L.append(f"| {r['model']} | {r['iteration']} | {r['setting']} | {fmt(r['decoded_gt'], 3)} | "
                 f"{'yes' if r['in_band'] else 'no'} | "
                 f"{fmt(r['ord_recall_mir_0.002'])} | {fmt(r['ord_recall_mir_h/2'])} | {fmt(r['ord_recall_mir_h'])} | "
                 f"{fmt(r['all_recall_mir_0.002'])} | {fmt(r['all_recall_mir_h/2'])} | {fmt(r['all_recall_mir_h'])} | "
                 f"{fmt(r['M_mir_0.002'])} | {fmt(r['dt_ord_h_median'], 3)} | {fmt(r['dt_ord_h_p90'], 3)} | "
                 f"{r['n_ordinary']} |")
    return "\n".join(L) + "\n"


def parse_iters(text: str) -> tuple[int, ...]:
    """``--iters``: comma-separated checkpoint iterations, in the given order."""
    its = tuple(int(x) for x in text.split(",") if x.strip())
    if not its:
        raise argparse.ArgumentTypeError("no iterations given")
    return its


def pair_off_settings() -> list[dict]:
    """The pair-off decoding settings: pair bit disabled, one per sign threshold of ``PAIR_OFF_SIGNS``."""
    return [{"thr_sign": s, "thr_pair": PAIR_OFF_THR, "pair_off": True} for s in PAIR_OFF_SIGNS]


def grid_settings() -> list[dict]:
    """The (sign, pair) grid of F2-2j: every sign of ``GRID_SIGNS`` with every pair of ``GRID_PAIRS``."""
    return [{"thr_sign": s, "thr_pair": p} for s in GRID_SIGNS for p in GRID_PAIRS]


def parse_head_dir(text: str) -> tuple[Path, str]:
    """``DIR``, ``DIR:pair-off`` or ``DIR:grid`` of ``--head-dir``: the expanded directory and the mode
    ``"default"``, ``"pair-off"`` or ``"grid"``."""
    for suffix, mode in ((PAIR_OFF_SUFFIX, "pair-off"), (GRID_SUFFIX, "grid")):
        if text.endswith(suffix):
            return Path(text[: -len(suffix)]).expanduser(), mode
    return Path(text).expanduser(), "default"


def head_runs(extra: list[tuple[Path, str]]) -> list[tuple[str, Path, list[dict]]]:
    """(model name, run directory, settings) of every head-A run to evaluate."""
    runs = [("head_a_p128", HEAD_DIR, list(HEAD_SETTINGS) + pair_off_settings())]
    for d, mode in extra:
        if mode == "pair-off":
            sts = pair_off_settings()
        elif mode == "grid":
            sts = grid_settings() + pair_off_settings()
        else:
            sts = list(HEAD_SETTINGS)
        runs.append((d.name, d, sts))
    return runs


def setting_name(target: str, st: dict) -> str:
    if target == "occfrac_128":
        return "binarize"
    if target == "hits_8":
        return f"thr={st['thr']:g}"
    if st.get("pair_off"):
        return f"sign={st['thr_sign']:g}, pair=off"
    return f"sign={st['thr_sign']:g}, pair={st['thr_pair']:g}"


def model_runs(extra: list[tuple[Path, str]], with_hits8: bool) -> list[tuple[str, Path, str, list[dict]]]:
    """(model name, run directory, target, settings) of every checkpoint family, in table order."""
    runs = [(name, d, "head_a", sts) for name, d, sts in head_runs(extra)]
    runs.append(("occfrac_128_p128", OCC_DIR, "occfrac_128", [OCC_SETTING]))
    if with_hits8:
        runs.append((HITS8_NAME, HITS8_DIR, "hits_8", decoding_grid("hits_8")))
    return runs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--limit", type=int, default=None, help="the first n shapes only (short runs, nothing written)")
    p.add_argument("--out", type=Path, default=REPORT_DIR)
    p.add_argument("--iters", type=parse_iters, default=ITERS, metavar="N,N,...",
                   help="checkpoint iterations, comma separated (default 10000,20000,30000)")
    p.add_argument("--with-hits8", action="store_true",
                   help="add hits_8_p128 (K1-128, read only), decoded over decoding_grid('hits_8')")
    p.add_argument("--head-dir", action="append", default=[], metavar="DIR[:pair-off]",
                   help="an extra head-A run directory (read only), named by its basename; repeatable. Without the "
                        "suffix it gets the rows of head_a_p128 (sign 0.6 with pair 0.3 and 0.5). With ':pair-off' "
                        "it gets only the pair-off rows (sign 0.5, 0.6, 0.7, pair bit disabled), e.g. the w_pair = 0 "
                        "run. With ':grid' it gets sign 0.5, 0.6, 0.7 x pair 0.3, 0.5 plus the pair-off rows. "
                        "head_a_p128 always gets its two default rows plus the three pair-off rows. The 30k "
                        "reproduction check uses head_a_p128 only.")
    args = p.parse_args(argv)
    args.head_dir = [parse_head_dir(x) for x in args.head_dir]  # (DIR, mode)
    iters = args.iters
    device = torch.device(args.device)
    ids = shape_ids(SPLIT, DATA_ROOT)[:N_SHAPES]
    n = len(ids) if args.limit is None else min(args.limit, len(ids))
    items = [prepare_fixed(SPLIT, i, N_RAYS, DATA_ROOT) for i in range(n)]
    t_all = time.perf_counter()
    rows: list[dict] = []
    net_total = 0.0
    for it in iters:
        for model_name, base, target, settings in model_runs(args.head_dir, args.with_hits8):
            path = base / f"model_it{it}.pt"
            accs, net_s = run_checkpoint(path, target, settings, items, device)
            net_total += net_s
            for st, acc in zip(settings, accs):
                rows.append({"model": model_name, "iteration": it, "setting": setting_name(target, st),
                             "checkpoint": path.as_posix(),
                             **summarize(acc)})
            print(f"{model_name} {it}: done, network {net_s:.0f} s", flush=True)
    wall = time.perf_counter() - t_all
    doc = {"split": SPLIT, "n_shapes": n, "rays_per_shape": N_RAYS, "device": args.device, "h": H,
           "deltas": DELTAS, "iterations": list(iters), "with_hits8": args.with_hits8,
           "network_seconds": net_total, "wall_seconds": wall, "rows": rows}
    if args.limit is not None:
        print(to_markdown(doc))
        return 0
    if REPRODUCTION_ITER in iters:
        check = reproduction(rows, args.device)
        doc["reproduction"] = check
        print("reproduction check:", json.dumps({k: v["ok"] for k, v in check["checks"].items()}), flush=True)
    else:
        doc["reproduction"] = {"ok": None, "skipped": f"{REPRODUCTION_ITER} not among the iterations"}
        print("reproduction check: skipped (no", REPRODUCTION_ITER, "iteration)", flush=True)
    if doc["reproduction"]["ok"] is False:
        print("the 30k rows do not reproduce h5/results/f2f/report.json; no report written", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    (args.out / "report.md").write_text(to_markdown(doc), encoding="utf-8")
    print(f"{len(rows)} rows, {n} shapes, network {net_total:.0f} s, wall {wall:.0f} s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
