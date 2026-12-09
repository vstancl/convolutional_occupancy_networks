#!/usr/bin/env python
"""F2-2f: head A at 30k with four sign thresholds against occfrac_128_p128 (evaluation only, no training).

    cd ~/PhD/convonet && .venv/bin/python h5/scripts/f2f_reeval.py

Shapes: the first 200 of ``val.lst``, with the fixed 4096 rays per shape (as the validation of ``train.py``).

- head A, ``model_it30000.pt`` of ``~/PhD/data/csgbox/h5_runs/head_a_p128`` (read only): one network pass per shape,
  decoded with every setting thr_sign in {0.5, 0.6, 0.7, 0.8} x thr_pair in {0.3, 0.4, 0.5, 0.6, 0.7} (20 settings).
- occfrac_128_p128, ``model_it30000.pt`` of ``~/PhD/runs/k1_128/K1_128_occfrac_128_p128`` (read only), with its selected
  setting ``binarize``: one row.

Per setting: decoded/GT, in band (``RATIO_BAND``), precision, recall and F1 at delta 0.002 with the old matching
(csgbox ``match``, via ``eval_rays.aggregate``), M (``walls_gaps_pooled_L_lt_1``), the ordinary-surface recall, and the
same quantities with the mir_eval-style matching (``csgbox.ceilings.evaluate_axis_mir``, capped tolerance): precision,
recall, F1, M_mir and the ordinary-surface recall. The M and the mir counts are those of ``f1_mir_report.py``.

Check before the table: the occfrac row must equal its ``model_it30000.json`` (F1, decoded/GT, M at delta 0.002) to 4
decimals. If not, nothing is written and the script exits with status 2.

Output (default h5/results/f2f): ``report.md`` and ``report.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

H5_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H5_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from eval_rays import (  # noqa: E402
    EVAL_DELTAS,
    H,
    N_SMALL_BINS,
    RATIO_BAND,
    aggregate,
    decode_by_axis,
    dec_gt_ratio,
    evaluate_axis_diag,
    prepare_fixed,
    run_decoder,
)
from data import DATA_ROOT, shape_ids  # noqa: E402
from csgbox.ceilings import evaluate_axis_mir  # noqa: E402
from csgbox.constants import GATE_HIT_DELTA  # noqa: E402
from csgbox.thin import CLASSES  # noqa: E402
from models import load_trained  # noqa: E402

SPLIT: str = "val"
N_SHAPES: int = 200
N_RAYS: int = 4096
DELTA: float = GATE_HIT_DELTA
DK: str = str(EVAL_DELTAS[0])  # key of delta 0.002 in the summaries
HEAD_A_CKPT = Path("~/PhD/data/csgbox/h5_runs/head_a_p128/model_it30000.pt").expanduser()
OCC_CKPT = Path("~/PhD/runs/k1_128/K1_128_occfrac_128_p128/model_it30000.pt").expanduser()
OCC_JSON = Path("~/PhD/runs/k1_128/K1_128_occfrac_128_p128/model_it30000.json").expanduser()
HEAD_A_SIGN: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8)
HEAD_A_PAIR: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7)
WALL, GAP = CLASSES.index("wall"), CLASSES.index("gap")
REPORT_DIR = H5_DIR / "results" / "f2f"


def small_sum(table) -> int:
    """Sum over walls and gaps and the L/h < 1 bins of a (class, bin) table (as ``f1_mir_report.small_sum``)."""
    a = np.asarray(table, dtype=np.int64)
    return int(a[[WALL, GAP], :N_SMALL_BINS].sum())


def new_mir_acc() -> dict:
    n_cls, n_bins = len(CLASSES), 6
    return {"gt_hits": 0, "dec_hits": 0, "thin_total": np.zeros((n_cls, n_bins), dtype=np.int64),
            "matched": 0, "dec_matched": 0, "thin_recalled": np.zeros((n_cls, n_bins), dtype=np.int64),
            "n_ordinary": 0, "matched_ordinary": 0}


def add_mir(acc: dict, res: dict) -> None:
    """Add the ``capped`` counts of one ``evaluate_axis_mir`` result (per axis and shape)."""
    part = res["capped"]
    acc["gt_hits"] += res["gt_hits"]
    acc["dec_hits"] += res["dec_hits"]
    acc["thin_total"] += np.asarray(res["thin_total"], dtype=np.int64)
    acc["matched"] += part["matched"]
    acc["dec_matched"] += part["dec_matched"]
    acc["thin_recalled"] += np.asarray(part["thin_recalled"], dtype=np.int64)
    acc["n_ordinary"] += part["n_ordinary"]
    acc["matched_ordinary"] += part["matched_ordinary"]


def _ratio(a: float, b: float) -> float:
    return a / b if b else float("nan")


def mir_metrics(acc: dict) -> dict:
    prec = _ratio(acc["dec_matched"], acc["dec_hits"])
    rec = _ratio(acc["matched"], acc["gt_hits"])
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else float("nan")
    return {"precision": prec, "recall": rec, "f1": f1,
            "M": _ratio(small_sum(acc["thin_recalled"]), small_sum(acc["thin_total"])),
            "ord_recall": _ratio(acc["matched_ordinary"], acc["n_ordinary"])}


def evaluate_settings(model, items, settings: list[dict], device) -> tuple[list[dict], float]:
    """Summaries (old matching, ``aggregate``) and mir metrics of every setting; returns them and the GPU seconds
    of the network passes (encoder and decoder, synchronised)."""
    old = [[] for _ in settings]
    mir = [new_mir_acc() for _ in settings]
    gpu_s = 0.0
    for prep in items:
        t0 = time.perf_counter()
        outs = run_decoder(model, prep, device, root=DATA_ROOT)  # returns numpy: the GPU work is done
        gpu_s += time.perf_counter() - t0
        for k, st in enumerate(settings):
            dec = decode_by_axis(model.target, outs, prep.ray_axis, st)
            for a in range(3):
                gt = prep.gt_sub[a]
                old[k].append(evaluate_axis_diag(gt, dec[a], a, EVAL_DELTAS, H))
                add_mir(mir[k], evaluate_axis_mir(gt, dec[a], a, H, DELTA, ()))
    summaries = []
    for st, res, m in zip(settings, old, mir):
        summary, _md = aggregate(res)
        summary["setting"] = dict(st)
        summaries.append({"summary": summary, "mir": mir_metrics(m)})
    return summaries, gpu_s


def row_of(model_name: str, setting_name: str, st: dict, item: dict) -> dict:
    s, m = item["summary"], item["mir"]
    d = s["deltas"][DK]
    ratio = dec_gt_ratio(s)
    return {"model": model_name, "setting": setting_name, "thr_sign": st.get("thr_sign"), "thr_pair": st.get("thr_pair"),
            "occ_mode": st.get("occ_mode"),
            "decoded_gt": ratio, "in_band": bool(RATIO_BAND[0] <= ratio <= RATIO_BAND[1]),
            "precision": d["precision"], "recall": d["recall"], "f1": d["f1"], "M": d["walls_gaps_pooled_L_lt_1"],
            "ord_recall": s["diag"]["ord_recall"][DK],
            "precision_mir": m["precision"], "recall_mir": m["recall"], "f1_mir": m["f1"], "M_mir": m["M"],
            "ord_recall_mir": m["ord_recall"], "gt_hits": s["gt_hits"], "dec_hits": s["dec_hits"]}


def occ_reproduction(row: dict) -> dict:
    """The occfrac row against its ``model_it30000.json`` (F1, decoded/GT, M at delta 0.002, to 4 decimals)."""
    ref = json.loads(OCC_JSON.read_text(encoding="utf-8"))
    rs = ref["summary"]
    want = {"f1": rs["deltas"][DK]["f1"], "decoded_gt": ref["ratio"], "M": rs["deltas"][DK]["walls_gaps_pooled_L_lt_1"]}
    got = {"f1": row["f1"], "decoded_gt": row["decoded_gt"], "M": row["M"]}
    ok = {k: round(got[k], 4) == round(want[k], 4) for k in want}
    return {"ok": all(ok.values()), "json": OCC_JSON.as_posix(),
            "values": {k: {"script": got[k], "json": want[k], "equal_4dp": ok[k]} for k in want}}


def to_markdown(doc: dict) -> str:
    cols = ("setting", "decoded/GT", "in band", "precision", "recall", "F1", "M", "ord recall",
            "precision mir", "recall mir", "F1 mir", "M mir", "ord recall mir")
    L = ["# F2-2f: head A at 30k with four sign thresholds, against occfrac_128_p128", "",
         f"Shapes: first {doc['n_shapes']} of {SPLIT}, {N_RAYS} fixed rays each. Delta {DK}. Old matching: csgbox "
         f"`match` (columns without mir); mir: `evaluate_axis_mir`, capped tolerance. In band: decoded/GT in "
         f"[{RATIO_BAND[0]}, {RATIO_BAND[1]}]. GPU time of the network passes: {doc['gpu_seconds']:.0f} s; wall "
         f"time {doc['wall_seconds']:.0f} s.", "",
         "| model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]

    def f(x, d=4):
        return "n/a" if x is None or x != x else f"{x:.{d}f}"

    for r in doc["rows"]:
        L.append(f"| {r['model']} | {r['setting']} | {f(r['decoded_gt'], 3)} | {'yes' if r['in_band'] else 'no'} | "
                 f"{f(r['precision'])} | {f(r['recall'])} | {f(r['f1'])} | {f(r['M'])} | {f(r['ord_recall'])} | "
                 f"{f(r['precision_mir'])} | {f(r['recall_mir'])} | {f(r['f1_mir'])} | {f(r['M_mir'])} | "
                 f"{f(r['ord_recall_mir'])} |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=REPORT_DIR)
    p.add_argument("--limit", type=int, default=None, help="the first n shapes only (short runs, not the report)")
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is needed for the network passes")
    device = torch.device("cuda")
    n = N_SHAPES if args.limit is None else args.limit
    ids = shape_ids(SPLIT, DATA_ROOT)[:N_SHAPES]
    items = [prepare_fixed(SPLIT, i, N_RAYS, DATA_ROOT) for i in range(min(n, len(ids)))]

    t_all = time.perf_counter()
    head_a, _ = load_trained(HEAD_A_CKPT, device, "head_a")
    head_settings = [{"thr_sign": s, "thr_pair": q} for s in HEAD_A_SIGN for q in HEAD_A_PAIR]
    head_items, gpu_a = evaluate_settings(head_a, items, head_settings, device)
    del head_a
    occ, _ = load_trained(OCC_CKPT, device, "occfrac_128")
    occ_items, gpu_o = evaluate_settings(occ, items, [{"occ_mode": "binarize"}], device)
    wall = time.perf_counter() - t_all

    from eval_rays import setting_name  # noqa: E402
    rows = [row_of("head_a_p128", f"sign={st['thr_sign']:g}, pair={st['thr_pair']:g}", st, it)
            for st, it in zip(head_settings, head_items)]
    rows += [row_of("occfrac_128_p128", "binarize", {"occ_mode": "binarize"}, occ_items[0])]
    check = occ_reproduction(rows[-1])
    print("reproduction check:", json.dumps(check["values"]), flush=True)
    doc = {"n_shapes": len(items), "rays_per_shape": N_RAYS, "split": SPLIT, "delta": DK,
           "ratio_band": list(RATIO_BAND), "checkpoints": {"head_a_p128": HEAD_A_CKPT.as_posix(),
                                                         "occfrac_128_p128": OCC_CKPT.as_posix()},
           "gpu_seconds": gpu_a + gpu_o, "wall_seconds": wall, "reproduction": check, "rows": rows}
    if args.limit is not None:
        print(to_markdown(doc))
        return 0
    if not check["ok"]:
        print("occfrac row does not reproduce model_it30000.json; no report written", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    (args.out / "report.md").write_text(to_markdown(doc), encoding="utf-8")
    print(f"{len(rows)} rows, {len(items)} shapes, GPU {doc['gpu_seconds']:.0f} s, wall {wall:.0f} s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
