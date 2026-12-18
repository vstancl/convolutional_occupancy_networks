#!/usr/bin/env python
"""F3d-2 evaluation: the one-stage ray CRF (crf_128 at iteration 30000) against the two-stage context head (on the frozen
head A s0 at iteration 30000, run f3c_head_a_s0_30k). The scoring, selection, metric, tables and bootstrap are those of
``f3c_eval.py`` and ``p2l_thin.py``; this file assembles the rows and applies the F3d rule.

    .venv/bin/python h5/scripts/f3d_eval.py tune [--device cuda|cpu] [--limit n]
    .venv/bin/python h5/scripts/f3d_eval.py report [--device cuda|cpu] [--limit n]

tune: val positions 200-249 (50 shapes). For each network the beta grid, criterion, one-time extension and band-only
fallback of F3c-5 / F3c-5b (``f3c_eval.select_groups``, fallback on). The ordinary-recall limit is shared: the base row
(head A s0 at 30000, kappa 0.25, pair 0.25) minus ``f3c_eval.BASE_ORD_SLACK`` (0.01). The one-stage network is the
checkpoint at iteration 30000 (no choice); the two-stage context head takes the saved checkpoint with the lowest tuning
NLL (``f3c_eval.choose_checkpoint``). Writes ``results/f3d/tune.md``, ``tune.json``, ``selected.json``.

report: val positions 0-199 (200 shapes), all 3 x 128^2 rays of each shape. Rows: one-stage 30k; two-stage 30k; head A s0
30k (kappa 0.25, pair 0.25); occfrac s0 30k binarize; two-stage 120k (the context head of F3c, ``results/f3c/
selected.json``). C0 comes first: the row two-stage 120k must reproduce the row ``ctx`` of ``results/f3c/per_shape.npz``
exactly, shape by shape; otherwise nothing is written and the status is 2. Writes ``results/f3d/report.md``,
``report.json``, ``per_shape.npz``.

The rule (``evaluate_f3d_rule``), on the summed counts of val 0-199, with T = F[0,2) at h/2 and B = ordinary recall at
0.002, each being (one-stage 30k) minus (two-stage 30k):
    "one stage holds" iff T >= -0.01 and B >= -0.01;
    "two stages stay" iff T <= -0.03 or B <= -0.03;
    otherwise "between".

The paired bootstrap (``p2l_thin.boot_weights``: 10000 resamples, seed 0) gives the intervals of T and of B, and of the
differences of F in [0,1), [1,2) and [0,2) at 0.002, h/2 and h.

``--limit n`` runs the first n shapes, prints the result and writes nothing (report still checks C0 on those shapes).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

H5_DIR = Path(__file__).resolve().parents[1]
SCRIPTS = H5_DIR / "scripts"
sys.path.insert(0, str(H5_DIR))  # h5/eval_rays.py before any other eval_rays
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from csgbox.ceilings import local_thickness  # noqa: E402
from data import DATA_ROOT, shape_ids  # noqa: E402
from eval_rays import RATIO_BAND, clear_prepared_cache, decode_by_axis, prepare_all, run_decoder  # noqa: E402
from models import load_trained  # noqa: E402
import f3c_eval as f3c  # noqa: E402  (selection, scoring, C0 and tables of F3c)
import p2l_thin as p2l  # noqa: E402  (tolerances, bootstrap weights, summaries, RRow)

SPLIT: str = "val"
EVAL_START, EVAL_STOP = 0, 200  # report shapes: val positions 0 to 199
TUNE_START, TUNE_STOP = 200, 250  # tuning shapes: val positions 200 to 249
N_TUNE_SHAPES: int = TUNE_STOP - TUNE_START
ITER30: int = 30000
CRF_TARGET: str = "crf_128"
HEAD30_PATH: Path = Path("~/PhD/data/csgbox/h5_runs/head_a_p128_wpair003/model_it30000.pt").expanduser()
ONE30_PATH: Path = Path("~/PhD/data/csgbox/h5_runs/crf_128_p128/model_it30000.pt").expanduser()
TWO30_RUN: Path = Path("~/PhD/data/csgbox/h5_runs/f3c_head_a_s0_30k").expanduser()
OCC30_PATH: Path = Path("~/PhD/runs/k1_128/K1_128_occfrac_128_p128/model_it30000.pt").expanduser()
REPORT_F3D: Path = H5_DIR / "results" / "f3d"
F3C_PER_SHAPE: Path = f3c.F3C_PER_SHAPE  # the reference of C0: results/f3c/per_shape.npz
F3C_SELECTED: Path = f3c.F3C_SELECTED  # results/f3c/selected.json: the context head of 120k

# Row and candidate network names (a candidate's net is its head name, as ``f3c_eval.crf_cand`` gives it)
ONE: str = "one30"  # the one-stage crf_128 at 30000
TWO: str = "two30"  # the two-stage context head on head A s0 at 30000
TWO120: str = "two120"  # the context head of F3c (on head A s0 at 120000)
HEAD30: str = "head30"  # head A s0 at 30000: the base row
OC30: str = "oc30"  # occfrac s0 at 30000, binarize
BASE_SETTING: dict = {"kappa": 0.25, "thr_pair": 0.25}
OCC_SETTING: dict = {"occ_mode": "binarize"}
C0_MAPPING: dict = {TWO120: "ctx"}  # report row -> row of results/f3c/per_shape.npz
T_HOLDS: float = -0.01  # one stage holds iff T >= -0.01 and B >= -0.01
T_STAYS: float = -0.03  # two stages stay iff T <= -0.03 or B <= -0.03
DEFAULT_BETAS: tuple[float, float] = f3c.DEFAULT_BETAS  # used when nothing qualifies


@dataclass
class F3dModels:
    """The networks: head A s0 at 30000 and its context head, the one-stage network; for the report also the F3c context
    head on head A at 120000 and the occfrac network (None in tune)."""

    head30: object
    ctx30: object
    one: object
    head120: object | None = None
    ctx120: object | None = None
    occ: object | None = None


def _needs(rows: list[p2l.RRow], net: str) -> bool:
    return any(r.net == net for r in rows)


def row_decs(row: p2l.RRow, hp30, hp120, one: dict | None, occ: dict | None, ray_axis: np.ndarray) -> list:
    """The decoding of one row under its setting, one ``RayHits`` per axis."""
    st = row.setting
    if row.net == ONE:
        return decode_by_axis(CRF_TARGET, one, ray_axis, st)
    if row.net == TWO:
        return f3c.crf_decs(hp30.e["context"], st["beta_pair"], st["beta_switch"], hp30.outs, ray_axis)
    if row.net == TWO120:
        return f3c.crf_decs(hp120.e["context"], st["beta_pair"], st["beta_switch"], hp120.outs, ray_axis)
    if row.net == HEAD30:
        return decode_by_axis("head_a", hp30.outs, ray_axis, st)
    if row.net == OC30:
        return decode_by_axis("occfrac_128", occ, ray_axis, st)
    raise ValueError(f"unknown row network {row.net!r}")


def score_f3d(ids: list[str], rows: list[p2l.RRow], models: F3dModels, device, root=DATA_ROOT) -> dict:
    """Per-shape counts of every row: arrays (n_shapes, n_rows, ...), as ``f3c_eval.score_over_shapes``. Each network
    runs once per shape; the rows of one network share that pass."""
    acc: dict[str, list] = {k: [] for k in f3c.COUNT_FIELDS}
    for sid in ids:
        t0 = time.perf_counter()
        prep = prepare_all(sid, root)
        hp30 = f3c.head_pass(models.head30, None, models.ctx30, prep, device, root)
        hp120 = f3c.head_pass(models.head120, None, models.ctx120, prep, device, root) if _needs(rows, TWO120) else None
        one = run_decoder(models.one, prep, device, root=root) if _needs(rows, ONE) else None
        occ = run_decoder(models.occ, prep, device, root=root) if _needs(rows, OC30) else None
        thick = [local_thickness(prep.gt_sub[a]) for a in range(3)]
        decs = [row_decs(r, hp30, hp120, one, occ, prep.ray_axis) for r in rows]
        per = f3c.score_arrays(decs, prep.gt_sub, thick)
        for k in f3c.COUNT_FIELDS:
            acc[k].append(per[k])
        clear_prepared_cache()
        del hp30, hp120, one, occ, decs
        print(f"  shape {len(acc['gt_hits'])} ({sid}): {time.perf_counter() - t0:.1f} s", flush=True)
    return {k: np.stack(v) for k, v in acc.items()}


def make_scorer(ids: list[str], models: F3dModels, device):
    """``run(cands)``: one record per candidate, in order (the scorer that ``f3c_eval.select_groups`` takes)."""

    def run(cands: list[dict]) -> list[dict]:
        rows = [f3c.cand_row(c) for c in cands]
        counts = score_f3d(ids, rows, models, device)
        return [f3c.record_of(c, f3c._tot(counts, i)) for i, c in enumerate(cands)]

    return run


# ---------------------------------------------------------------------------------------------------------------------
# Rule and bootstrap
# ---------------------------------------------------------------------------------------------------------------------


def evaluate_f3d_rule(T: float, B: float) -> str:
    """The F3d-2 rule on T (F[0,2) at h/2, one stage minus two stages) and B (ordinary recall at 0.002). Rounded to 12
    digits, so a difference of exactly a border is not lost to float error."""
    t = round(float(T), 12)
    b = round(float(B), 12)
    if t >= T_HOLDS and b >= T_HOLDS:
        return "one stage holds"
    if t <= T_STAYS or b <= T_STAYS:
        return "two stages stay"
    return "between"


def f3d_ord_limit(base_ord: float) -> float:
    """The ordinary-recall limit of both networks: the base row's ordinary recall at 0.002 minus BASE_ORD_SLACK."""
    return base_ord - f3c.BASE_ORD_SLACK


def ord_boot_diff(W: np.ndarray, num_a: np.ndarray, den_a: np.ndarray, num_b: np.ndarray, den_b: np.ndarray) -> dict:
    """Paired bootstrap of (num_a / den_a) - (num_b / den_b) over the resamples W (B, n). Resamples with an empty
    denominator are NaN and counted."""
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = (W @ num_a) / (W @ den_a) - (W @ num_b) / (W @ den_b)
    point = float(num_a.sum() / den_a.sum() - num_b.sum() / den_b.sum())
    ok = ~np.isnan(stat)
    lo, hi = np.percentile(stat[ok], [2.5, 97.5]) if ok.any() else (float("nan"), float("nan"))
    return {"point": point, "ci95": [float(lo), float(hi)], "n_nan": int((~ok).sum()), "kind": "diff"}


# ---------------------------------------------------------------------------------------------------------------------
# Tune
# ---------------------------------------------------------------------------------------------------------------------


def _chosen(hd: dict) -> dict:
    """The betas of a head after selection, with the case that applied (the default (0, 0) if nothing qualifies)."""
    s = hd["selected"]
    kept = s is None
    bp, bs = DEFAULT_BETAS if kept else (s["params"]["beta_pair"], s["params"]["beta_switch"])
    return {"beta_pair": float(bp), "beta_switch": float(bs), "name": "default (0, 0)" if kept else s["name"],
            "kept_default": kept, "case": hd["case"], "extended": hd["extended"], "extension": hd["extension"]}


def to_markdown_f3d_tune(doc: dict) -> str:
    fm = p2l._fmt
    L = ["# F3d-2 tuning: decoding betas of the one-stage and the two-stage network (val 200-249)", "",
         f"Shapes {doc['n_shapes']} (val positions {TUNE_START}-{TUNE_STOP - 1}), all 3 x 128^2 rays each. Device "
         f"{doc['device']}. Code HEAD {doc['code_head']}. Run time {doc['run_seconds']:.0f} s.", "",
         f"Ordinary-recall limit, shared by both networks: the base row (head A s0 30k, kappa {BASE_SETTING['kappa']:g}, "
         f"pair {BASE_SETTING['thr_pair']:g}) has ordinary recall at 0.002 {fm(doc['base_ord'])}; limit "
         f"{fm(doc['ord_limit'])} (base minus {f3c.BASE_ORD_SLACK:g}). Ratio band [{RATIO_BAND[0]}, {RATIO_BAND[1]}]; "
         "selection by F at h/2 pooled over [0,2).", "",
         "## Networks", "", "| network | iteration | tuning NLL | file |", "|---|---|---|---|",
         f"| one-stage crf_128 | {doc['one']['iteration']} | (no choice) | `{doc['one']['checkpoint']}` |",
         f"| two-stage context on head A 30k | {doc['two']['iteration']} | {fm(doc['two']['tune_nll'])} | "
         f"`{doc['two']['checkpoint']}` |", ""]
    for net, title in ((ONE, "one-stage crf_128"), (TWO, "two-stage context on head A 30k")):
        hd = doc["heads"][net]
        s_ = hd["selected"]
        L += [f"## Selection: {title}", "",
              f"Case: {hd['case']}. One-time extension: "
              f"{'yes, ' + ', '.join(hd['extension']) if hd['extended'] else 'no'}."]
        if s_ is None:
            L += ["", "Nothing qualifies: the betas are (0, 0)."]
        else:
            L += ["", f"Selected {s_['name']}: decoded/GT {fm(s_['decoded_gt'], 3)}, ordinary recall "
                  f"{fm(s_['ord_recall'])}, pooled F at h/2 {fm(s_['f_pool_h2'])}."]
        L += ["", "| candidate | decoded/GT | in band | ord recall 0.002 | F [0,2) h/2 | F [0,1) h/2 | F [1,2) h/2 | "
              "status |", "|---|---|---|---|---|---|---|---|"]
        for r in hd["records"]:
            p_ = r["thin_prf"]["h/2"]["f_score"]
            status = "selected" if s_ is not None and r["name"] == s_["name"] else (
                "extension" if r["name"] in hd["extension"] else "")
            L.append(f"| {r['name']} | {fm(r['decoded_gt'], 3)} | {'yes' if r['in_band'] else 'no'} | "
                     f"{fm(r['ord_recall'])} | {fm(r['f_pool_h2'])} | {fm(p_[0])} | {fm(p_[1])} | {status} |")
        L.append("")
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
    run_dir = Path(args.two_run).expanduser()
    head30_path = Path(args.head30).expanduser()
    one_path = Path(args.one_ckpt).expanduser()
    it, nll = f3c.choose_checkpoint(f3c.read_tune_log(run_dir), "context",
                                    exists=lambda i: (run_dir / f"model_it{i}.pt").exists())
    two_path = run_dir / f"model_it{it}.pt"
    one, one_blob = load_trained(one_path, device, CRF_TARGET)
    if int(one_blob["iteration"]) != ITER30 and not args.allow_other_iteration:
        raise ValueError(f"the one-stage checkpoint is at iteration {one_blob['iteration']}, not {ITER30}")
    head30, _ = load_trained(head30_path, device, "head_a")
    ctx30, two_blob = f3c.load_crf(two_path, "context", device)
    f3c.check_frozen(head30, two_blob, head30_path, "two-stage context (30k)")
    models = F3dModels(head30=head30, ctx30=ctx30, one=one)
    base = {"name": "base", "head": "base", "net": HEAD30, "role": "base", "params": {},
            "setting": dict(BASE_SETTING), "is_current": True}
    print(f"f3d tune: {len(ids)} shapes, device {args.device}; two-stage checkpoint {it} (tuning NLL {nll:.4f}); "
          f"one-stage iteration {one_blob['iteration']}", flush=True)
    sel = f3c.select_groups(base, {ONE: (None,), TWO: (None,)}, make_scorer(ids, models, device), fallback=True)
    doc = {"n_shapes": len(ids), "device": args.device, "code_head": p2l._git_head(), "base": sel["base"],
           "base_ord": sel["base_ord"], "ord_limit": f3d_ord_limit(sel["base_ord"]), "heads": sel["heads"],
           "one": {"checkpoint": one_path.as_posix(), "iteration": int(one_blob["iteration"])},
           "two": {"checkpoint": two_path.as_posix(), "iteration": it, "tune_nll": nll,
                   "run_dir": run_dir.as_posix()},
           "run_seconds": time.perf_counter() - t0}
    chosen = {"base": {"net": HEAD30, "setting": dict(BASE_SETTING)}, "ord_limit": doc["ord_limit"],
              "head30": head30_path.as_posix(), "oc30": Path(args.occ30).expanduser().as_posix(),
              "one": {"checkpoint": doc["one"]["checkpoint"], "iteration": doc["one"]["iteration"],
                      **_chosen(sel["heads"][ONE])},
              "two": {"checkpoint": doc["two"]["checkpoint"], "iteration": it, "tune_nll": nll,
                      "run_dir": doc["two"]["run_dir"], **_chosen(sel["heads"][TWO])}}
    doc["selected"] = chosen
    for net in (ONE, TWO):
        s_ = sel["heads"][net]["selected"]
        print(f"{net}: " + ("nothing qualifies; betas (0, 0)" if s_ is None else
                            f"selected {s_['name']} (case {sel['heads'][net]['case']})"), flush=True)
    if args.limit is not None:
        print(to_markdown_f3d_tune(doc))
        return 0
    REPORT_F3D.mkdir(parents=True, exist_ok=True)
    (REPORT_F3D / "tune.json").write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    (REPORT_F3D / "selected.json").write_text(json.dumps(chosen, indent=1), encoding="utf-8")
    (REPORT_F3D / "tune.md").write_text(to_markdown_f3d_tune(doc), encoding="utf-8")
    print(f"written to {REPORT_F3D}; run {doc['run_seconds']:.0f} s")
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------------------


def build_report_f3d(counts: dict, rows: list[p2l.RRow], ids: list[str], run_seconds: float, device: str,
                     c0: dict) -> dict:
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
            boot[f"F{bl} at {tn}: one-stage 30k - two-stage 30k"] = p2l.paired_boot(
                W, X(ONE, bins, t_i), X(TWO, bins, t_i), "diff")
    boot["ordinary recall at 0.002: one-stage 30k - two-stage 30k"] = ord_boot_diff(
        W, counts["ord_rec"][:, idx[ONE]], counts["n_ord"][:, idx[ONE]],
        counts["ord_rec"][:, idx[TWO]], counts["n_ord"][:, idx[TWO]])
    T = summ[ONE]["h/2"]["prf"]["pool"]["f_score"] - summ[TWO]["h/2"]["prf"]["pool"]["f_score"]
    B = summ[ONE]["0.002"]["ord_recall"] - summ[TWO]["0.002"]["ord_recall"]
    ratio_one = summ[ONE]["h/2"]["decoded_gt"]
    ratio_two = summ[TWO]["h/2"]["decoded_gt"]
    rule = {"T": T, "T_ci95": boot["F[0,2) at h/2: one-stage 30k - two-stage 30k"]["ci95"], "B": B,
            "B_ci95": boot["ordinary recall at 0.002: one-stage 30k - two-stage 30k"]["ci95"],
            "verdict": evaluate_f3d_rule(T, B),
            "ratio_one": ratio_one, "ratio_two": ratio_two,
            "ratio_one_in_band": bool(RATIO_BAND[0] <= ratio_one <= RATIO_BAND[1]),
            "ratio_two_in_band": bool(RATIO_BAND[0] <= ratio_two <= RATIO_BAND[1]),
            "ord_one": summ[ONE]["0.002"]["ord_recall"], "ord_two": summ[TWO]["0.002"]["ord_recall"]}
    conc = {r.key: p2l.concentration(counts["thin"], idx[r.key]) for r in rows}
    cross = {r.key: p2l._cross_entry(counts["cross"][:, idx[r.key]].sum(axis=0)) for r in rows}
    check = None
    cp = f3c.CHECK_POSITION
    if n > cp and ids[cp] == f3c.CHECK_SHAPE:
        check = {r.key: {tn: {b: {k: int(v) for k, v in zip(p2l.COUNT_KEYS, counts["thin"][cp, idx[r.key], t_i, bi])}
                              for b, bi in (("bin0", 0), ("bin1", 1))}
                         for t_i, tn in enumerate(p2l.TOL_NAMES)} for r in rows}
    return {"summary": summ, "rule": rule, "bootstrap": boot, "concentration": conc, "cross": cross, "c0": c0,
            "check_shape": check, "run_seconds": run_seconds, "device": device, "n_shapes": n}


def to_markdown_f3d_report(doc: dict, rows: list[p2l.RRow], sel: dict) -> str:
    fm = p2l._fmt
    rule, c0 = doc["rule"], doc["c0"]
    L = ["# F3d-2 evaluation: one-stage ray CRF against the two-stage context head, at 30000 iterations", "",
         f"Shapes {doc['n_shapes']} (val positions {EVAL_START}-{EVAL_STOP - 1}); all 3 x 128^2 rays per shape. Device "
         f"{doc['device']}. Code HEAD {p2l._git_head()}. Run time {doc['run_seconds']:.0f} s. Bootstrap: "
         f"{p2l.BOOT_B} paired resamples, seed {p2l.BOOT_SEED}.", "",
         "## Networks and rows", "",
         f"- one30: one-stage crf_128, iteration {sel['one']['iteration']}, `{sel['one']['checkpoint']}`, betas "
         f"{sel['one']['name']}",
         f"- two30: two-stage context on head A 30k, iteration {sel['two']['iteration']} (tuning NLL "
         f"{fm(sel['two']['tune_nll'])}), `{sel['two']['checkpoint']}`, betas {sel['two']['name']}",
         f"- head30: head A s0 at 30000, kappa {BASE_SETTING['kappa']:g}, pair {BASE_SETTING['thr_pair']:g}, "
         f"`{sel['head30']}`",
         f"- oc30: occfrac s0 at 30000, binarize, `{sel['oc30']}`",
         "- two120: context head of F3c on head A s0 at 120000 (`results/f3c/selected.json`)", "",
         "## C0: the row two120 against results/f3c/per_shape.npz (row ctx)", "",
         f"Status: {'PASS' if c0['ok'] else 'FAIL'}. Shapes compared: {c0['n_shapes']}. Shape ids equal: "
         f"{c0.get('shapes_match')}. Mismatching shapes per field (0 = exact):", "",
         "| row | reference row | " + " | ".join(f3c.COUNT_FIELDS) + " |", "|" + "---|" * (2 + len(f3c.COUNT_FIELDS))]
    for rr in c0["rows"]:
        L.append(f"| {rr['key']} | {rr['ref']} | " + " | ".join(
            str(len(rr["mismatch"][f])) for f in f3c.COUNT_FIELDS) + " |")
    L += ["", "## Rule F3d-2", "",
          f"T = F[0,2) at h/2, one-stage minus two-stage: {fm(rule['T'])}, 95 % interval "
          f"[{fm(rule['T_ci95'][0])}, {fm(rule['T_ci95'][1])}].",
          f"B = ordinary recall at 0.002, one-stage minus two-stage: {fm(rule['B'])}, 95 % interval "
          f"[{fm(rule['B_ci95'][0])}, {fm(rule['B_ci95'][1])}]. Ordinary recall at 0.002: one-stage "
          f"{fm(rule['ord_one'])}, two-stage {fm(rule['ord_two'])}.", "",
          f"Ratio bands (decoded/GT at h/2): one-stage {fm(rule['ratio_one'], 3)} "
          f"({'in' if rule['ratio_one_in_band'] else 'outside'} [{RATIO_BAND[0]}, {RATIO_BAND[1]}]); two-stage "
          f"{fm(rule['ratio_two'], 3)} ({'in' if rule['ratio_two_in_band'] else 'outside'}).", "",
          f"\"one stage holds\": T >= {T_HOLDS} and B >= {T_HOLDS}. \"two stages stay\": T <= {T_STAYS} or "
          f"B <= {T_STAYS}. Otherwise \"between\".", "",
          f"**Verdict: {rule['verdict']}**", ""]
    L += ["## Paired bootstrap of one-stage 30k minus two-stage 30k, 95 % percentile interval", "",
          "| comparison | point | 2.5 % | 97.5 % | NaN resamples |", "|---|---|---|---|---|"]
    for name, b in doc["bootstrap"].items():
        L.append(f"| {name} | {fm(b['point'])} | {fm(b['ci95'][0])} | {fm(b['ci95'][1])} | {b['n_nan']} |")
    L += ["", "## Descriptive tables", ""]
    L += f3c._descriptive_lines(doc, rows)
    return "\n".join(L) + "\n"


def cmd_report(args) -> int:
    t0 = time.perf_counter()
    all_ids = shape_ids(SPLIT, DATA_ROOT)[EVAL_START:EVAL_STOP]
    if len(all_ids) != EVAL_STOP - EVAL_START:
        print(f"val.lst has {len(all_ids)} shapes in 0-199; 200 expected", file=sys.stderr)
        return 2
    ids = all_ids if args.limit is None else all_ids[: args.limit]
    device = torch.device(args.device)
    sel = json.loads(Path(args.selected).read_text(encoding="utf-8"))
    f3c_sel = json.loads(F3C_SELECTED.read_text(encoding="utf-8"))["context"]
    head30, _ = load_trained(Path(sel["head30"]), device, "head_a")
    ctx30, blob30 = f3c.load_crf(Path(sel["two"]["checkpoint"]), "context", device)
    f3c.check_frozen(head30, blob30, Path(sel["head30"]), "two-stage context (30k)")
    one, _ = load_trained(Path(sel["one"]["checkpoint"]), device, CRF_TARGET)
    head120_path = p2l.HEAD_PATH  # head A s0 at 120000, the frozen trunk of F3c
    head120, _ = load_trained(head120_path, device, "head_a")
    ctx120, blob120 = f3c.load_crf(Path(f3c_sel["checkpoint"]), "context", device)
    f3c.check_frozen(head120, blob120, head120_path, "two-stage context (120k, F3c)")
    occ, _ = load_trained(Path(sel["oc30"]), device, "occfrac_128")
    models = F3dModels(head30=head30, ctx30=ctx30, one=one, head120=head120, ctx120=ctx120, occ=occ)
    rows = [
        p2l.RRow(ONE, f"one-stage crf_128 30k (beta_pair {sel['one']['beta_pair']:g}, beta_switch "
                      f"{sel['one']['beta_switch']:g})", ONE,
                 {"beta_pair": sel["one"]["beta_pair"], "beta_switch": sel["one"]["beta_switch"]}, "selected"),
        p2l.RRow(TWO, f"two-stage 30k context on head A (beta_pair {sel['two']['beta_pair']:g}, beta_switch "
                      f"{sel['two']['beta_switch']:g})", TWO,
                 {"beta_pair": sel["two"]["beta_pair"], "beta_switch": sel["two"]["beta_switch"]}, "selected"),
        p2l.RRow(HEAD30, "head_a s0 30k (kappa 0.25, pair 0.25)", HEAD30, dict(BASE_SETTING), "base"),
        p2l.RRow(OC30, "occfrac s0 30k binarize", OC30, dict(OCC_SETTING), "binarize"),
        p2l.RRow(TWO120, "two-stage 120k (context on head A 120k, F3c)", TWO120,
                 {"beta_pair": f3c_sel["beta_pair"], "beta_switch": f3c_sel["beta_switch"]}, "selected"),
    ]
    print(f"report f3d: {len(ids)} shapes, {len(rows)} rows, device {args.device}", flush=True)
    counts = score_f3d(ids, rows, models, device)
    c0 = f3c.c0_check(counts, rows, ids, ref_path=F3C_PER_SHAPE, mapping=C0_MAPPING)
    print(f"C0 {'PASS' if c0['ok'] else 'FAIL'} ({len(ids)} shapes)", flush=True)
    if not c0["ok"]:
        bad = [(rr["key"], f, rr["mismatch"][f][:5]) for rr in c0["rows"] for f in f3c.COUNT_FIELDS if rr["mismatch"][f]]
        print(f"C0 failed; nothing written. Mismatches (first 5 shapes): {bad}", file=sys.stderr)
        return 2
    doc = build_report_f3d(counts, rows, ids, time.perf_counter() - t0, args.device, c0)
    text = to_markdown_f3d_report(doc, rows, sel)
    print(text)
    r = doc["rule"]
    print(f"T = {r['T']:.4f} (interval [{r['T_ci95'][0]:.4f}, {r['T_ci95'][1]:.4f}]); B = {r['B']:.4f} (interval "
          f"[{r['B_ci95'][0]:.4f}, {r['B_ci95'][1]:.4f}]); ratio one-stage {r['ratio_one']:.3f}, two-stage "
          f"{r['ratio_two']:.3f}; verdict: {r['verdict']}", flush=True)
    if args.limit is not None:
        return 0
    REPORT_F3D.mkdir(parents=True, exist_ok=True)
    np.savez(REPORT_F3D / "per_shape.npz", shapes=np.asarray(ids), rows=np.asarray([x.key for x in rows]),
             tols=np.asarray(p2l.TOL_NAMES), thin_keys=np.asarray(p2l.COUNT_KEYS), bins=np.asarray(p2l.BIN_LABELS),
             **{k: counts[k] for k in f3c.COUNT_FIELDS})
    doc_json = dict(doc, selected=sel, code_head=p2l._git_head(),
                    rows=[dict(key=x.key, label=x.label, net=x.net, setting=x.setting, role=x.role) for x in rows])
    (REPORT_F3D / "report.json").write_text(json.dumps(doc_json, indent=1, default=float), encoding="utf-8")
    (REPORT_F3D / "report.md").write_text(text, encoding="utf-8")
    print(f"written to {REPORT_F3D}; run {doc['run_seconds']:.0f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune", help="select the betas of both networks on val 200-249")
    t.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    t.add_argument("--limit", type=int, default=None, help="the first n tuning shapes; prints, writes nothing")
    t.add_argument("--one-ckpt", default=str(ONE30_PATH), help="the one-stage checkpoint (iteration 30000)")
    t.add_argument("--two-run", default=str(TWO30_RUN), help="the two-stage run (tune.jsonl, model_it*.pt)")
    t.add_argument("--head30", default=str(HEAD30_PATH), help="the frozen head A s0 at 30000")
    t.add_argument("--occ30", default=str(OCC30_PATH), help="the occfrac s0 network at 30000 (recorded for report)")
    t.add_argument("--allow-other-iteration", action="store_true",
                   help="tests only: a one-stage checkpoint of another iteration")
    t.set_defaults(func=cmd_tune)
    r = sub.add_parser("report", help="evaluate the selected betas on val 0-199 and apply the rule")
    r.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    r.add_argument("--limit", type=int, default=None,
                   help="the first n evaluation shapes; C0 is still checked; prints, writes nothing")
    r.add_argument("--selected", default=str(REPORT_F3D / "selected.json"), help="the selected.json of tune")
    r.set_defaults(func=cmd_report)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
