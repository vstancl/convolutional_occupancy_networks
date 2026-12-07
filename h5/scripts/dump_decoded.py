#!/usr/bin/env python
"""F1 dumps: the decoded hits of every ray of the first 200 val shapes (and, for occfrac_128, the raw fractions).
``--start S`` takes the shapes S .. S+n_shapes-1 of the split instead (F2b: val positions 200-249, ``--start 200 --n-shapes 50``).

    cd ~/PhD/convonet && .venv/bin/python h5/scripts/dump_decoded.py dump \\
        --run-dir ~/PhD/runs/k1_1/hits_8 --checkpoint model_it120000.pt --out ~/PhD/runs/f1_dumps/k1_1_hits_8
    cd ~/PhD/convonet && .venv/bin/python h5/scripts/dump_decoded.py dump --dry-run \\
        --run-dir ~/PhD/runs/k1_1/hits_8 --checkpoint model_it120000.pt --out SCRATCH   # 2 shapes, CPU
    cd ~/PhD/convonet && .venv/bin/python h5/scripts/dump_decoded.py check \\
        --dump ~/PhD/runs/f1_dumps/k1_1_hits_8 ... --out ~/PhD/runs/f1_dumps/reproduction.md

``dump``: one network pass per shape (``eval_rays.run_decoder`` with deterministic kernels; ``point_hits`` for the point
decoders), all 3 x 128^2 rays, then the decoded hits of the decoding setting, written as ``OUT/{shape_id}.npz``:
per axis x, y, z the CSR hits ``{a}_offsets`` (int64), ``{a}_t`` (float64), ``{a}_enter`` (bool); for occfrac_128 also
``frac`` (float32, (3, 128^2, 128)), the sigmoid of the logits. ``OUT/manifest.json`` records the run, the checkpoint,
the setting and the wall time. An existing shape file is kept (resume); a manifest with another run or setting stops it.

``--setting`` (default ``training``): the setting in the checkpoint's sidecar ``model_it{N}.json`` (the band selection of
training, the plain K1 row). Any other setting is a JSON object, e.g. ``'{"occ_mode": "binarize"}'`` (the K1 grid row).

``check``: recomputes the summary of each dump with ``evaluate_axis_diag`` + ``aggregate`` (the GT from the csg data, the
shapes in the order of ``eval_rays.grid_summaries``) and compares M at 0.002, ordinary recall, F1, precision, decoded/GT
ratio and the median with the report JSON and with the evaluation JSON. Any difference is a mismatch; ``check`` exits 1.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

H5_DIR = Path(__file__).resolve().parents[1]
SCRIPTS = H5_DIR / "scripts"
# h5/ must come before scripts/ (h5/eval_rays.py wins over scripts/eval_rays.py), as in k1_128_report.py
sys.path.insert(0, str(H5_DIR))
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from eval_rays import (  # noqa: E402
    EVAL_CHUNK_RAYS,
    EVAL_DELTAS,
    H,
    N_ALL,
    Prepared,
    _sigmoid,
    aggregate,
    decode_by_axis,
    evaluate_axis_diag,
    point_hits,
    prepare_all,
    run_decoder,
    setting_name,
)
from data import DATA_ROOT, N_AXIS, ray_fields, shape_ids  # noqa: E402
from models import load_trained  # noqa: E402
from csgbox.ceilings import RayHits, decode_occfrac  # noqa: E402
from occ_binarize import decode_occfrac_binarize  # noqa: E402
from q0_report import DK  # noqa: E402  (the delta key "0.002")

AXES: tuple[str, ...] = ("x", "y", "z")
OCC_TARGET = "occfrac_128"
CELLS = 128  # cells per ray of occfrac_128 (the M of the decoded box)
N_SHAPES = 200
SPLIT = "val"
DRY_SHAPES = 2
MANIFEST = "manifest.json"
REPORT_DIR = H5_DIR / "results"


# ---------------------------------------------------------------- decoding

def _decode_fraction(f: np.ndarray, setting: dict) -> RayHits:
    """The occfrac_128 decoder rule of ``eval_rays._decode_axis`` applied to probabilities ``f`` (no sigmoid)."""
    if setting.get("occ_mode") == "binarize":
        return decode_occfrac_binarize(f)
    occ_snap = setting.get("occ_snap")
    if occ_snap is not None:
        f = np.where(f < occ_snap, 0.0, np.where(f > 1.0 - occ_snap, 1.0, f))
    return decode_occfrac(f)


def all_rays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(ray_axis, ray_index, uv)`` of every ray in the order of the K1 evaluation (axis-major, then ray index)."""
    ray_axis, ray_index, uv = ray_fields(np.arange(N_ALL, dtype=np.int64))
    assert np.array_equal(ray_axis, np.repeat(np.arange(3), N_AXIS))
    assert np.array_equal(ray_index, np.tile(np.arange(N_AXIS), 3))
    return ray_axis, ray_index, uv


def decode_shape(model, target: str, shape_id: str, setting: dict, device, root: Path = DATA_ROOT):
    """Decoded hits per axis (list of 3 ``RayHits``) and, for occfrac_128, the fractions (3, 128^2, 128) float32."""
    ray_axis, ray_index, uv = all_rays()
    prep = Prepared(shape_id, ray_axis, ray_index, uv, gt_sub=[])  # the dump needs no ground truth
    if getattr(model, "kind", None) == "points":
        return point_hits(model, prep, [float(setting["iso"])], device, root)[0], None
    outs = run_decoder(model, prep, device, EVAL_CHUNK_RAYS, root)
    hits = decode_by_axis(target, outs, ray_axis, setting)
    frac = None
    if target == OCC_TARGET:
        frac = _sigmoid(outs["logits"]).reshape(3, N_AXIS, CELLS).astype(np.float32)
    return hits, frac


# ---------------------------------------------------------------- npz files

def save_shape(path: Path, shape_id: str, hits: list[RayHits], frac: np.ndarray | None, meta: dict) -> None:
    """One compressed npz per shape; the casts are checked to be lossless. Written under a temporary name, then renamed."""
    arrays: dict[str, np.ndarray] = {}
    for a, h in zip(AXES, hits):
        off = np.asarray(h.offsets, dtype=np.int64)
        t = np.asarray(h.t, dtype=np.float64)
        enter = np.asarray(h.enter, dtype=bool)
        if not (np.array_equal(off, h.offsets) and np.array_equal(t, h.t) and np.array_equal(enter, h.enter)):
            raise ValueError(f"{shape_id} axis {a}: the cast to the stored dtypes is not lossless")
        arrays[f"{a}_offsets"], arrays[f"{a}_t"], arrays[f"{a}_enter"] = off, t, enter
    if frac is not None:
        arrays["frac"] = frac
    arrays["meta"] = np.array(json.dumps({"shape_id": shape_id, **meta}, sort_keys=True))
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def load_shape(path: Path) -> tuple[list[RayHits], np.ndarray | None, dict]:
    with np.load(path, allow_pickle=False) as z:
        hits = [RayHits(z[f"{a}_offsets"], z[f"{a}_t"], z[f"{a}_enter"], None) for a in AXES]
        frac = z["frac"] if "frac" in z.files else None
        meta = json.loads(str(z["meta"]))
    return hits, frac, meta


# ---------------------------------------------------------------- dump

def read_run(run_dir: Path, checkpoint: str) -> tuple[str, Path, dict]:
    """(target, checkpoint path, sidecar JSON of the checkpoint) of a run directory."""
    target = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["target"]
    ck = run_dir / checkpoint
    if not ck.exists():
        raise SystemExit(f"checkpoint missing: {ck}")
    side = json.loads(ck.with_suffix(".json").read_text(encoding="utf-8"))
    return target, ck, side


def resolve_setting(text: str, side: dict) -> dict:
    if text == "training":
        return dict(side["setting"])
    st = json.loads(text)
    if not isinstance(st, dict):
        raise SystemExit("--setting must be 'training' or a JSON object")
    return st


def shape_selection(split_ids: list[str], start: int, n: int) -> list[str]:
    """The shapes ``[start, start + n)`` of a split's list; a split too short for that is an error."""
    if start < 0 or n < 1:
        raise SystemExit(f"--start must be >= 0 and --n-shapes >= 1 (got {start}, {n})")
    if start + n > len(split_ids):
        raise SystemExit(f"{start} + {n} shapes exceed the split's {len(split_ids)} shapes")
    return split_ids[start:start + n]


def _manifest_key(man: dict) -> tuple:
    # a manifest written before --start existed holds the shapes from 0
    return (man["run_dir"], man["checkpoint"], man["setting_name"], man["split"], man.get("start", 0), man["n_shapes"])


def dump(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.expanduser()
    out = args.out.expanduser()
    device = torch.device("cpu" if args.dry_run else args.device)
    target, ck, side = read_run(run_dir, args.checkpoint)
    setting = resolve_setting(args.setting, side)
    n = DRY_SHAPES if args.dry_run else args.n_shapes
    ids = shape_selection(shape_ids(args.split, DATA_ROOT), args.start, n)
    man = {"run_root": run_dir.parent.name, "run_name": run_dir.name, "run_dir": str(run_dir),
           "checkpoint": args.checkpoint, "target": target, "iteration": side.get("iteration"),
           "training_setting": side["setting"], "setting": setting, "setting_name": setting_name(setting),
           "split": args.split, "start": args.start, "n_shapes": n, "shape_ids": ids, "dry_run": bool(args.dry_run)}
    out.mkdir(parents=True, exist_ok=True)
    path = out / MANIFEST
    prev_wall = 0.0
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if _manifest_key(old) != _manifest_key(man):
            raise SystemExit(f"{out} holds a dump of another run or setting ({old['run_dir']}, {old['setting_name']})")
        prev_wall = float(old.get("wall_seconds", 0.0))
    print(f"dump {run_dir.name} {args.checkpoint} target {target} setting {man['setting_name']} "
          f"({n} shapes, {device}) -> {out}", flush=True)

    t0 = time.perf_counter()
    model, blob = load_trained(ck, device, target)
    if blob.get("target") != target:
        raise SystemExit(f"checkpoint is for {blob.get('target')!r}, not {target!r}")
    load_s = time.perf_counter() - t0
    done_files: dict[str, dict] = {}
    for i, sid in enumerate(ids):
        npz = out / f"{sid}.npz"
        if npz.exists():
            done_files[sid] = {"npz": npz.name, "bytes": npz.stat().st_size}
            continue
        t1 = time.perf_counter()
        hits, frac = decode_shape(model, target, sid, setting, device, DATA_ROOT)
        meta = {"run_name": run_dir.name, "checkpoint": args.checkpoint, "target": target,
                "setting_name": man["setting_name"], "setting": setting}
        save_shape(npz, sid, hits, frac, meta)
        done_files[sid] = {"npz": npz.name, "bytes": npz.stat().st_size}
        print(f"  {i + 1}/{n} {sid}: {sum(int(h.t.size) for h in hits)} hits, {npz.stat().st_size / 1e6:.1f} MB, "
              f"{time.perf_counter() - t1:.1f} s", flush=True)
    wall = time.perf_counter() - t0
    man.update({"files": done_files, "bytes_total": sum(v["bytes"] for v in done_files.values()),
                "complete": len(done_files) == n, "load_seconds": load_s,
                "wall_seconds": prev_wall + wall,  # this session, plus earlier resumed sessions
                "device": str(device), "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": torch.__version__, "finished": datetime.now().isoformat(timespec="seconds")})
    path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"done: {len(done_files)}/{n} shapes, {man['bytes_total'] / 1e9:.2f} GB, {wall:.1f} s this session "
          f"(model load {load_s:.1f} s), total wall {man['wall_seconds']:.1f} s", flush=True)
    return 0


# ---------------------------------------------------------------- reproduction check

# dump (root name, run name) -> the report JSON and the series it is compared with
REPORTS = {
    ("k1_1", "hits_8"): ("k1", "hits_8"),
    ("k1_1", "occfrac_128"): ("k1", "occfrac_128"),  # the plain row or the grid row, chosen by the setting name
    ("k1_1", "points_strong"): ("k1", "points_strong"),
    ("k1_128", "K1_128_hits_8_p128"): ("k1_128", "hits_8_128"),
    ("k1_128", "K1_128_occfrac_128_p128"): ("k1_128", "occfrac_128_128"),
}
KEYS = ("M", "F1", "precision", "dec_gt_ratio", "ord_recall", "ord_median")


def _same(a, b) -> bool:
    if a is None or b is None:
        return False
    return (math.isnan(a) and math.isnan(b)) or a == b


def _summary_values(s: dict) -> dict:
    d = s["deltas"][DK]
    return {"M": d["walls_gaps_pooled_L_lt_1"], "F1": d["f1"], "precision": d["precision"],
            "dec_gt_ratio": s["dec_gt_ratio"], "ord_recall": s["diag"]["ord_recall"][DK],
            "ord_median": s["diag"]["ord_median"]}


def _report_values(root_key: str, series: str, run_label: str, setting: str, it: int, reports: dict) -> dict | None:
    if root_key == "k1":
        doc = reports["k1"]
        for lab in (run_label, run_label + " (grid)"):
            for r in doc["runs"].get(lab, []):
                if r["iteration"] == it and r["setting"] == setting:
                    return {"M": r["M"], "F1": r["F1"], "precision": r["precision"], "dec_gt_ratio": r["dec_gt_ratio"],
                            "ord_recall": r["ord_recall"][DK], "ord_median": r["ord_median"]}
        return None
    row = reports["k1_128"]["series"].get(series, {}).get("rows", {}).get(str(it))
    if row is None or row["setting"] != setting:
        return None
    return {"M": row["M"], "F1": row["F1"], "precision": row["precision"], "dec_gt_ratio": row["hit_ratio"],
            "ord_recall": row["ord_recall"], "ord_median": row["ord_median"]}


def _eval_values(man: dict, root: Path) -> dict | None:
    """Summary of the evaluation JSON (plain or grid) of the dump's checkpoint with the dump's setting name."""
    it = man["iteration"]
    for name in (f"{man['run_name']}_it{it}.json", f"{man['run_name']}_it{it}_grid.json"):
        p = root / "eval" / name
        if not p.exists():
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        candidates = doc["summaries"] if "summaries" in doc else [doc["summary"]]
        for s in candidates:
            if s["setting_name"] == man["setting_name"]:
                return _summary_values(s) | {"file": str(p), "rays": s["rays"], "gt_hits": s["gt_hits"],
                                             "dec_hits": s["dec_hits"]}
    return None


def recompute(dump_dir: Path, man: dict) -> tuple[dict, int]:
    """Summary of a dump from its npz files (the GT from the csg data) and the number of rays summed."""
    res = []
    n_rays = 0
    for sid in man["shape_ids"]:
        hits, _frac, meta = load_shape(dump_dir / f"{sid}.npz")
        if meta["setting_name"] != man["setting_name"]:
            raise SystemExit(f"{sid}: setting {meta['setting_name']} in the npz, {man['setting_name']} in the manifest")
        prep = prepare_all(sid, DATA_ROOT)
        for a in range(3):
            res.append(evaluate_axis_diag(prep.gt_sub[a], hits[a], a, tuple(EVAL_DELTAS), H))
            n_rays += int(hits[a].n_rays)
    summary, _md = aggregate(res, EVAL_DELTAS)
    return summary, n_rays


def frac_check(dump_dir: Path, man: dict) -> dict | None:
    """Re-decoding the stored float32 fractions against the stored hits (information, not a gate)."""
    if man["target"] != OCC_TARGET:
        return None
    setting = man["setting"]
    shapes_differ = rays_differ = 0
    for sid in man["shape_ids"]:
        hits, frac, _ = load_shape(dump_dir / f"{sid}.npz")
        bad = 0
        for a in range(3):
            re = _decode_fraction(frac[a].astype(np.float64), setting)
            bad += int(np.count_nonzero(np.diff(re.offsets) != np.diff(hits[a].offsets)))
        rays_differ += bad
        shapes_differ += int(bad > 0)
    return {"shapes_with_differing_rays": shapes_differ, "rays_with_differing_hit_count": rays_differ}


def check(args: argparse.Namespace) -> int:
    reports = {"k1": json.loads(args.report_k1.read_text(encoding="utf-8")),
               "k1_128": json.loads(args.report_k1_128.read_text(encoding="utf-8"))}
    lines = ["# F1 dumps: reproduction check", "",
             "The summary of each dump is recomputed from its npz files (`evaluate_axis_diag` + `aggregate`, the shapes in "
             "the order of `eval_rays.grid_summaries`, all rays) and compared with the report JSON "
             f"({args.report_k1.name} of h5/results/k1, {args.report_k1_128.name} of h5/results/k1_128, checkpoint at "
             "iteration 120000) and with the evaluation JSON. Differences are exact (no tolerance).", ""]
    mismatches = 0
    for dump_dir in args.dump:
        dump_dir = dump_dir.expanduser()
        man = json.loads((dump_dir / MANIFEST).read_text(encoding="utf-8"))
        key = (man["run_root"], man["run_name"])
        if key not in REPORTS:
            raise SystemExit(f"no report row for {key}")
        root_key, series = REPORTS[key]
        t0 = time.perf_counter()
        summary, n_rays = recompute(dump_dir, man)
        rec = _summary_values(summary)
        rec_counts = {"gt_hits": summary["gt_hits"], "dec_hits": summary["dec_hits"], "rays": summary["rays"]}
        rep = _report_values(root_key, series, key[1], man["setting_name"], man["iteration"], reports)
        ev = _eval_values(man, Path(man["run_dir"]).parent)  # the eval/ directory of the run root
        fc = frac_check(dump_dir, man)
        dt = time.perf_counter() - t0
        lines += [f"## {key[0]} / {key[1]}, setting {man['setting_name']}, iteration {man['iteration']}", "",
                  f"Dump: `{dump_dir}` ({len(man['shape_ids'])} shapes, {n_rays} rays; recomputed in {dt:.0f} s). "
                  f"Report row: {'found' if rep else '**not found**'}; evaluation JSON: "
                  f"{ev['file'] if ev else '**not found**'}.", "",
                  "| quantity | recomputed from dump | report JSON | evaluation JSON | status |", "|---|---|---|---|---|"]
        dump_ok = True
        for k in KEYS:
            r_val = rep[k] if rep else None
            e_val = ev[k] if ev else None
            ok = _same(rec[k], r_val) and _same(rec[k], e_val)
            mismatches += 0 if ok else 1
            dump_ok &= ok
            lines.append(f"| {k} | {rec[k]!r} | {r_val!r} | {e_val!r} | {'equal' if ok else '**MISMATCH**'} |")
        for k, v in rec_counts.items():
            e_val = ev[k] if ev else None
            ok = e_val is not None and v == e_val
            mismatches += 0 if ok else 1
            dump_ok &= ok
            lines.append(f"| {k} (count) | {v} | | {e_val!r} | {'equal' if ok else '**MISMATCH**'} |")
        if rep is None or ev is None:
            mismatches += 1
            dump_ok = False
        lines += ["", f"Result for {key[0]} / {key[1]}: **{'all equal' if dump_ok else 'MISMATCH'}**.", ""]
        if fc is not None:
            lines += [f"Information only: re-decoding the stored float32 fractions gives {fc['rays_with_differing_hit_count']} "
                      f"rays with a different hit count in {fc['shapes_with_differing_rays']} shapes; the stored hits "
                      "(float64 decoding) are the ones checked above.", ""]
    verdict = "all dumps reproduce the reports exactly" if mismatches == 0 else f"**{mismatches} difference(s): STOP**"
    lines[2:2] = [f"Verdict: {verdict}.", ""]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"reproduction: {verdict} -> {args.out}")
    return 0 if mismatches == 0 else 1


# ---------------------------------------------------------------- command line

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("dump", help="decoded hits of a run's checkpoint on the first val shapes, all rays")
    d.add_argument("--run-dir", type=Path, required=True)
    d.add_argument("--checkpoint", default="model_it120000.pt")
    d.add_argument("--setting", default="training", help="'training' (the sidecar setting) or a JSON object")
    d.add_argument("--split", default=SPLIT)
    d.add_argument("--start", type=int, default=0, help="index in the split's list of the first shape")
    d.add_argument("--n-shapes", type=int, default=N_SHAPES)
    d.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    d.add_argument("--dry-run", action="store_true", help=f"{DRY_SHAPES} shapes on the CPU")
    d.add_argument("--out", type=Path, required=True)
    d.set_defaults(func=dump)

    c = sub.add_parser("check", help="recompute the summaries of dumps and compare them with the reports")
    c.add_argument("--dump", type=Path, action="append", required=True)
    c.add_argument("--report-k1", type=Path, default=REPORT_DIR / "k1" / "report.json")
    c.add_argument("--report-k1-128", type=Path, default=REPORT_DIR / "k1_128" / "report.json")
    c.add_argument("--out", type=Path, required=True)
    c.set_defaults(func=check)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
