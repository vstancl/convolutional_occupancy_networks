#!/usr/bin/env python
"""H5-K1-128 report and figure: do the ray decoders gain thin walls and gaps from 128^2 planes?

    cd ~/PhD/convonet && .venv/bin/python h5/scripts/k1_128_report.py            # the real roots
    cd ~/PhD/convonet && .venv/bin/python h5/scripts/k1_128_report.py --allow-missing --its 10,20,30 --final 30 \\
        --root-k1-128 SCRATCH_ROOT                                              # the dry-run check

Read only: the evaluations ``ROOT/eval/{run}_it{N}.json`` (setting of training) and ``ROOT/eval/{run}_it{N}_grid.json``
(the band selection over the decoding grid, the K1-1b selection). Series, 64^2 from the K1-1 root and 128^2 from the
K1-128 root (hits_8, occfrac_128), and points_strong 64^2 (K1-1) / 128^2 (K2-5); points_mix_a 128^2 (K2-4) is
descriptive only. occfrac_128 always uses its grid row (binarize), as in the K1-1 report.

Why a new script and not a mode of k1_1_report.py: that script is the K1-1 report plus one mode per later step, each with
its own rule. This one has its own rule and its own figure; it reuses the loaders of k1_1_report.py (``_load``,
``_plain_row``, ``_grid_row``, ``weighted_thin``, ``in_band``) so the rows are computed the same way.

Rule (fixed): M = share of walls+gaps with L/h < 1 whose both ends are matched within delta = 0.002 (the walls+gaps
pooled over L/h < 1). R = M(hits_8) / M(occfrac_128), at the same plane resolution. Precondition: both 128^2 runs have a
decoded/GT ratio in the band, else INVALID. HOLDS: R128 >= R64 / 2 AND M(hits_8, 128^2) > M(hits_8, 64^2). VANISHES:
R128 < 2. If both HOLDS and VANISHES are true (possible when R64 < 4) the verdict is UNDECIDED and says so. Otherwise
UNDECIDED. The verdict uses the last checkpoint (120000); the earlier ones are descriptive.

Outputs: ``OUT/report.md``, ``OUT/report.json`` (default h5/results/k1_128) and ``FIG/compare_64_128.{png,pdf}``
(default h5/results/figures/k1_128).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
H5_DIR = SCRIPTS.parent
REPO = H5_DIR.parent
# h5/ must come before scripts/ (h5/eval_rays.py wins over scripts/eval_rays.py), as in tests/test_plane_res.py
sys.path.insert(0, str(H5_DIR))
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

import fig_style  # noqa: E402
import k1_1_report as K1  # noqa: E402
from q0_report import DK  # noqa: E402

DEFAULT_ROOTS: dict[str, str] = {
    "k1": "~/PhD/runs/k1_1",         # K1-1, 64^2: hits_8, occfrac_128, points_strong (read only)
    "k1_128": "~/PhD/runs/k1_128",   # K1-128, 128^2: hits_8, occfrac_128 (new)
    "k2_5": "~/PhD/runs/k2_5",       # K2-5, 128^2: points_strong (read only)
    "k2_4": "~/PhD/runs/k2_4",       # K2-4, 128^2: points_mix_a (read only, descriptive)
}
# (decoder, plane resolution, root key, run name, grid row?, descriptive only?)
SERIES: tuple[tuple[str, int, str, str, bool, bool], ...] = (
    ("hits_8", 64, "k1", "hits_8", False, False),
    ("hits_8", 128, "k1_128", "K1_128_hits_8_p128", False, False),
    ("occfrac_128", 64, "k1", "occfrac_128", True, False),
    ("occfrac_128", 128, "k1_128", "K1_128_occfrac_128_p128", True, False),
    ("points_strong", 64, "k1", "points_strong", False, False),
    ("points_strong", 128, "k2_5", "K2_5_points_strong_p128", False, False),
    ("points_mix_a", 128, "k2_4", "K2_4_points_mix_a_p128", False, True),
)
REQUIRED: tuple[tuple[str, int], ...] = (("hits_8", 64), ("occfrac_128", 64), ("hits_8", 128), ("occfrac_128", 128))
# order: hits_8 64^2, occfrac_128 64^2, hits_8 128^2, occfrac_128 128^2 (verdict() unpacks in this order)
DESCRIPTION: dict[str, str] = {"hits_8": "dexels\n(hits_8)", "occfrac_128": "voxels\n(occfrac_128)",
                               "points_strong": "points\n(points_strong)"}
DEFAULT_ITS = "40000,80000,120000"
FINAL = 120000
RULE_VANISH = 2.0

# Ceilings (M = walls+gaps L/h < 1 at delta 0.002, F1 at 0.002), gate B: 200 gate shapes, no network. The occfrac
# value is read from its file; the other two are the values of the gate-B rows of the K1 table (2-decimal rounding).
OCC_CEILING_JSON = H5_DIR / "results" / "k1_1" / "occfrac_ceiling.json"
CEILING_SOURCES: dict[str, str] = {
    "hits_8": "h5/results/figures/k1/g4_table.md, row 'ceiling hits_8 (= hits_8_plane)' (gate B; M and F1 as printed)",
    "occfrac_128": "h5/results/k1_1/occfrac_ceiling.json, reps.occfrac_128_bin['0.002'] (binarize; "
                   "walls_gaps_pooled_L_lt_1 and f1)",
    "points_strong": "h5/results/figures/k1/g4_table.md, row 'ceiling points_512' (gate B; M and F1 as printed)",
}


def ceilings() -> dict[str, dict]:
    occ = json.loads(OCC_CEILING_JSON.read_text(encoding="utf-8"))["reps"]["occfrac_128_bin"]["0.002"]
    return {
        "hits_8": {"M": 0.864, "F1": 0.987, "source": CEILING_SOURCES["hits_8"]},
        "occfrac_128": {"M": occ["walls_gaps_pooled_L_lt_1"], "F1": occ["f1"], "source": CEILING_SOURCES["occfrac_128"]},
        "points_strong": {"M": 0.99, "F1": 0.999, "source": CEILING_SOURCES["points_strong"]},
    }


def metrics(row: dict | None) -> dict | None:
    if row is None:
        return None
    return {"setting": row["setting"], "ord_recall": row["ord_recall"][DK], "ord_median": row["ord_median"],
            "M": row["M"], "weighted_thin": K1.weighted_thin(row), "precision": row["precision"],
            "hit_ratio": row["dec_gt_ratio"], "in_band": row["in_band"], "F1": row["F1"]}


def load_row(root: Path, run: str, it: int, grid: bool) -> dict | None:
    doc = K1._load(root / "eval" / (f"{run}_it{it}_grid.json" if grid else f"{run}_it{it}.json"))
    if doc is None:
        return None
    return K1._grid_row(doc, it) if grid else K1._plain_row(doc)


def load_all(roots: dict[str, Path], its: list[int]) -> tuple[dict, list[str]]:
    """``data[(decoder, resolution)][it]`` -> metrics or None (missing), and the list of missing evaluations."""
    data: dict[tuple[str, int], dict] = {}
    missing: list[str] = []
    for dec, res, key, run, grid, desc in SERIES:
        per = {}
        for it in its:
            m = metrics(load_row(roots[key], run, it, grid))
            if m is None:
                missing.append(f"{run} it {it}{' (grid)' if grid else ''} in {roots[key]}")
            per[it] = m
        data[(dec, res)] = {"run": run, "root": str(roots[key]), "grid": grid, "descriptive": desc, "rows": per}
    return data, missing


def verdict(data: dict, final: int) -> dict:
    """The K1-128 rule at ``final``; R at every checkpoint where its four rows exist (descriptive)."""
    def row(dec: str, res: int, it: int) -> dict | None:
        return data[(dec, res)]["rows"].get(it)

    per_it = {}
    for it in sorted(data[("hits_8", 64)]["rows"]):
        h64, o64, h128, o128 = (row(d, r, it) for d, r in REQUIRED)
        if None in (h64, o64, h128, o128):
            continue
        per_it[it] = {"R64": h64["M"] / o64["M"], "R128": h128["M"] / o128["M"],
                      "M_hits_64": h64["M"], "M_hits_128": h128["M"]}
    out: dict = {"final": final, "R_by_checkpoint": per_it}
    rows = {(d, r): row(d, r, final) for d, r in REQUIRED}
    missing = [f"{d} {r}^2" for (d, r), v in rows.items() if v is None]
    if missing:
        out.update({"status": "NOT EVALUABLE", "reason": f"missing at {final}: {', '.join(missing)}"})
        return out
    h64, o64, h128, o128 = (rows[k] for k in REQUIRED)
    R64, R128 = h64["M"] / o64["M"], h128["M"] / o128["M"]
    band = {"hits_8_128": h128["in_band"], "occfrac_128_128": o128["in_band"]}
    cond_R = R128 >= R64 / 2
    cond_M = h128["M"] > h64["M"]
    holds, vanishes = cond_R and cond_M, R128 < RULE_VANISH
    if not all(band.values()):
        status = "INVALID"
        reason = "a 128^2 run is out of band: " + ", ".join(k for k, v in band.items() if not v)
    elif holds and vanishes:
        status, reason = "UNDECIDED", "HOLDS and VANISHES both true (possible when R64 < 4): conflict, not decided"
    elif holds:
        status, reason = "HOLDS", "R128 >= R64/2 and M(hits_8, 128^2) > M(hits_8, 64^2)"
    elif vanishes:
        status, reason = "VANISHES", f"R128 = {R128:.2f} < {RULE_VANISH:g}"
    else:
        status, reason = "UNDECIDED", "neither rule holds"
    out.update({"status": status, "reason": reason, "R64": R64, "R128": R128, "in_band_128": band,
                "conditions": {"R128_ge_R64_over_2": {"value": R128, "threshold": R64 / 2, "holds": cond_R},
                               "M_hits_128_gt_M_hits_64": {"value": h128["M"], "threshold": h64["M"], "holds": cond_M},
                               "R128_lt_2_VANISHES": {"value": R128, "threshold": RULE_VANISH, "holds": vanishes}},
                "M": {"hits_8_64": h64["M"], "hits_8_128": h128["M"], "occfrac_64": o64["M"], "occfrac_128": o128["M"]}})
    return out


def fmt(x: float | None, digits: int = 4) -> str:
    return "missing" if x is None else f"{x:.{digits}f}"


def table_md(data: dict, its: list[int]) -> list[str]:
    lines = ["| decoder | planes | run | ckpt | ordinary recall 0.002 (up) | ordinary median (down) | M L/h<1 (up) | "
             "weighted thin recall L/h<1 (up) | precision (up) | hit ratio (in band) | F1 0.002 (up) | setting |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (dec, res), s in data.items():
        tag = " (descriptive)" if s["descriptive"] else ""
        for it in its:
            m = s["rows"][it]
            if m is None:
                lines.append(f"| {dec}{tag} | {res}^2 | {s['run']} | {it} | missing | | | | | | | |")
                continue
            band = "yes" if m["in_band"] else "no"
            lines.append(f"| {dec}{tag} | {res}^2 | {s['run']} | {it} | {fmt(m['ord_recall'], 4)} | "
                         f"{fmt(m['ord_median'], 5)} | {fmt(m['M'], 4)} | {fmt(m['weighted_thin'], 4)} | "
                         f"{fmt(m['precision'], 4)} | {fmt(m['hit_ratio'], 3)} ({band}) | {fmt(m['F1'], 4)} | "
                         f"{m['setting']} |")
    return lines


def report_md(doc: dict, data: dict, its: list[int]) -> str:
    v = doc["verdict"]
    L = ["# H5-K1-128: ray decoders at 64^2 and 128^2 planes", "",
         "Evaluation: val (first 200 shapes, all rays). Rows: the setting of training, except occfrac_128, which is the "
         "grid selection (binarize, K1-1b). Ceilings are gate B (no network), not the evaluation shapes.", "",
         "## Verdict", "",
         f"**{v['status']}** at {v['final']}: {v['reason']}", ""]
    if "R64" in v:
        L += [f"- R64 = M(hits_8, 64^2) / M(occfrac_128, 64^2) = {v['M']['hits_8_64']:.5f} / "
              f"{v['M']['occfrac_64']:.5f} = **{v['R64']:.2f}**",
              f"- R128 = M(hits_8, 128^2) / M(occfrac_128, 128^2) = {v['M']['hits_8_128']:.5f} / "
              f"{v['M']['occfrac_128']:.5f} = **{v['R128']:.2f}**",
              f"- hit ratio in band (both 128^2 runs): {v['in_band_128']}", "", "| condition | value | threshold | holds |",
              "|---|---|---|---|"]
        for name, c in v["conditions"].items():
            L.append(f"| {name} | {c['value']:.5f} | {c['threshold']:.5f} | {c['holds']} |")
        L.append("")
    L += ["Rule (fixed): M = walls+gaps with L/h < 1, both ends matched at delta 0.002. R = M(hits_8)/M(occfrac_128) at "
          "the same resolution. INVALID if a 128^2 run is out of band. HOLDS: R128 >= R64/2 AND M(hits_8, 128^2) > "
          "M(hits_8, 64^2). VANISHES: R128 < 2. Otherwise UNDECIDED. Checkpoint 120000 decides; 40000 and 80000 are "
          "descriptive.", "", "## R per checkpoint (descriptive)", "",
          "| ckpt | R64 | R128 | M hits_8 64^2 | M hits_8 128^2 |", "|---|---|---|---|---|"]
    for it, r in v["R_by_checkpoint"].items():
        L.append(f"| {it} | {r['R64']:.2f} | {r['R128']:.2f} | {r['M_hits_64']:.4f} | {r['M_hits_128']:.4f} |")
    if not v["R_by_checkpoint"]:
        L.append("| (no checkpoint with all four rows) | | | | |")
    L += ["", "## Results per decoder and resolution", ""] + table_md(data, its) + [""]
    L += ["## Representation ceilings (gate B, no network)", "", "| representation | M (up) | F1 0.002 (up) | source |",
          "|---|---|---|---|"]
    for dec, c in doc["ceilings"].items():
        L.append(f"| {dec} | {c['M']:.4f} | {c['F1']:.4f} | {c['source']} |")
    L += ["", "No ordinary-recall ceiling is on file for any representation, so the ordinary-recall panel has none.", ""]
    if doc["missing"]:
        L += ["## Missing evaluations", ""] + [f"- {m}" for m in doc["missing"]] + [""]
    return "\n".join(L)


LABELS: dict[str, dict[str, str]] = {
    "en": {"ord_title": "Ordinary surfaces: hits found", "m_title": "Thin walls & gaps: both ends found",
           "ord_y": "ordinary recall at 0.002", "m_y": "M: walls+gaps with L/h < 1 at 0.002",
           "p64": "64^2 planes", "p128": "128^2 planes", "ceiling": "ceiling {}", "missing": "missing",
           "caption": "hit within 1/4 voxel; 200 val shapes; 1 run per setting",
           "groups": {"hits_8": "dexels\n(hits_8)", "occfrac_128": "voxels\n(occfrac_128)",
                      "points_strong": "points\n(points_strong)"}},
    "cs": {"ord_title": "Běžné povrchy: nalezené zásahy", "m_title": "Tenké stěny a mezery: nalezeny oba konce",
           "ord_y": "běžný recall při 0,002", "m_y": "M: stěny+mezery s L/h < 1 při 0,002",
           "p64": "roviny 64²", "p128": "roviny 128²", "ceiling": "strop {}", "missing": "chybí",
           "caption": "zásah do ¼ voxelu; 200 val tvarů; 1 běh na nastavení",
           "groups": {"hits_8": "dexely\n(hits_8)", "occfrac_128": "voxely\n(occfrac_128)",
                      "points_strong": "body\n(points_strong)"}},
}


def _num(x: float, digits: int, lang: str) -> str:
    text = f"{x:.{digits}f}"
    return text.replace(".", ",") if lang == "cs" else text


def figure(data: dict, ceil: dict, final: int, out_dir: Path, lang: str = "en") -> list[Path]:
    """Two panels: ordinary recall (own scale 0 to 1.12) and M (own scale 0 to 0.05); ceilings of M as text labels inside
    the M frame above each group. ``lang`` "en" writes ``compare_64_128``, "cs" writes ``compare_64_128_cs``."""
    L = LABELS[lang]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2))
    # each panel has its own y-scale: M is small (0 to 0.05); its ceilings (up to 0.99) are text labels above the frame
    panels = (("ord_recall", L["ord_title"], L["ord_y"], 1.12),
              ("M", L["m_title"], L["m_y"], 0.05))
    decs = list(DESCRIPTION)
    for ax, (key, title, ylabel, top) in zip(axes, panels):
        for gi, dec in enumerate(decs):
            for bi, res in enumerate((64, 128)):
                x = gi + (bi - 0.5) * 0.38
                m = data[(dec, res)]["rows"].get(final)
                colour = fig_style.COLOURS[dec]
                if m is None:
                    ax.text(x, 0.01, L["missing"], rotation=90, ha="center", va="bottom", fontsize=8, color="#666666")
                    continue
                ax.bar(x, m[key], 0.36, color=colour, alpha=0.45 if res == 64 else 1.0)
                ax.text(x, m[key] + 0.011 * top, _num(m[key], 3, lang), ha="center", va="bottom", fontsize=9)
            if key == "M":  # no ordinary-recall ceiling is on file, so that panel has no ceiling labels
                ax.text(gi, top * 0.985, L["ceiling"].format(_num(ceil[dec]["M"], 3, lang)), ha="center", va="top",
                        fontsize=8.5, color="#333333", style="italic")
        ax.set_xticks(range(len(decs)), [L["groups"][d] for d in decs])
        ax.set_ylim(0, top)
        if lang == "cs":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(facecolor="#555555", alpha=0.45, label=L["p64"]),
               Patch(facecolor="#555555", alpha=1.0, label=L["p128"])]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, -0.02, L["caption"], ha="center", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    stem = "compare_64_128" if lang == "en" else "compare_64_128_cs"
    return fig_style.save(fig, out_dir, stem, formats=("png", "pdf"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key, default in DEFAULT_ROOTS.items():
        p.add_argument(f"--root-{key.replace('_', '-')}", type=Path, default=Path(default).expanduser(),
                       help=f"default {default}")
    p.add_argument("--its", type=lambda s: [int(x) for x in s.split(",") if x.strip()],
                   default=[int(x) for x in DEFAULT_ITS.split(",")])
    p.add_argument("--final", type=int, default=FINAL, help="the verdict checkpoint (default 120000)")
    p.add_argument("--allow-missing", action="store_true", help="write the report with missing rows")
    p.add_argument("--out", type=Path, default=H5_DIR / "results" / "k1_128")
    p.add_argument("--fig", type=Path, default=H5_DIR / "results" / "figures" / "k1_128")
    args = p.parse_args(argv)
    roots = {"k1": args.root_k1, "k1_128": args.root_k1_128, "k2_5": args.root_k2_5, "k2_4": args.root_k2_4}
    its = sorted(set(args.its) | {args.final})
    data, missing = load_all(roots, its)
    if not args.allow_missing and missing:
        print("missing evaluations (use --allow-missing to write the report anyway):", file=sys.stderr)
        for m in missing:
            print(f"  {m}", file=sys.stderr)
        return 1
    doc = {"rule": {"M": "walls+gaps L/h<1, both ends matched at delta 0.002", "R": "M(hits_8)/M(occfrac_128)",
                    "precondition": "128^2 hit ratios in the band", "HOLDS": "R128 >= R64/2 and M(hits_8,128)>M(hits_8,64)",
                    "VANISHES": f"R128 < {RULE_VANISH:g}", "verdict_checkpoint": args.final},
           "roots": {k: str(v) for k, v in roots.items()}, "its": its,
           "series": {f"{d}_{r}": {k: v for k, v in s.items() if k != "rows"} | {"rows": {str(i): m for i, m in s["rows"].items()}}
                      for (d, r), s in data.items()},
           "missing": missing, "ceilings": ceilings(), "verdict": verdict(data, args.final)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    (args.out / "report.md").write_text(report_md(doc, data, its), encoding="utf-8")
    paths = figure(data, doc["ceilings"], args.final, args.fig, "en") + figure(data, doc["ceilings"], args.final, args.fig, "cs")
    print(f"verdict {doc['verdict']['status']} ({doc['verdict']['reason']}); missing {len(missing)} -> {args.out}")
    for path in paths:
        print(f"figure -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
