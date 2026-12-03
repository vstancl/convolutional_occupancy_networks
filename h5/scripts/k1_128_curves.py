#!/usr/bin/env python
"""H5-K1-128 learning curves (Czech labels): validation F1 and M at delta 0.002 against iteration, six runs.

    cd ~/PhD/convonet && .venv/bin/python h5/scripts/k1_128_curves.py

Reads only ``val.jsonl`` of each run (written by train.py at every validation). Per validation the value is that of the
setting the band selection of training chose: F1 is ``selected_f1``; M is ``walls_gaps_pooled_L_lt_1`` at delta 0.002 of
the same setting (the setting is the one whose F1 equals ``selected_f1``, the settings are in the order of ``f1``).

The occfrac_128 rows of the 64^2 run (K1-1) were selected among the settings of the K1-1 grid, which had no
``binarize``: every validation chose ``occ_snap=0.45``, which is out of band. The 128^2 run (K1-128) was trained with
the current grid, and its validations chose ``binarize``, the decoding of the final K1-1b evaluation. So the two
occfrac curves are not the same decoding; the figure says so in the legend.

Output: ``h5/results/figures/k1_128/curves_cs.{png,pdf}``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
H5_DIR = SCRIPTS.parent
sys.path.insert(0, str(H5_DIR))
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

import fig_style  # noqa: E402

DRAW_IT = 100000  # the learning-rate drop
M_KEY = "0.002"
ROOTS = {"k1": "~/PhD/runs/k1_1", "k1_128": "~/PhD/runs/k1_128", "k2_5": "~/PhD/runs/k2_5"}
# (decoder, planes, root key, run directory, Czech group name)
RUNS: tuple[tuple[str, int, str, str, str], ...] = (
    ("hits_8", 64, "k1", "hits_8", "dexely"),
    ("hits_8", 128, "k1_128", "K1_128_hits_8_p128", "dexely"),
    ("occfrac_128", 64, "k1", "occfrac_128", "voxely"),
    ("occfrac_128", 128, "k1_128", "K1_128_occfrac_128_p128", "voxely"),
    ("points_strong", 64, "k1", "points_strong", "body"),
    ("points_strong", 128, "k2_5", "K2_5_points_strong_p128", "body"),
)


def load_curve(path: Path) -> dict[str, list[float]]:
    """Iterations, F1 and M of the selected setting at every validation of ``path/val.jsonl``."""
    out: dict[str, list[float]] = {"it": [], "F1": [], "M": [], "setting": []}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        idx = [i for i, f in enumerate(rec["f1"]) if f == rec["selected_f1"]]
        if len(idx) != 1:
            raise ValueError(f"{path}: selected_f1 of iteration {rec['iteration']} is not one of the settings' F1")
        setting = rec["settings"][idx[0]]
        out["it"].append(rec["iteration"])
        out["F1"].append(rec["selected_f1"])
        out["M"].append(setting["deltas"][M_KEY]["walls_gaps_pooled_L_lt_1"])
        out["setting"].append(rec["selected"])
    return out


def _cs(x: float, digits: int) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def figure(curves: dict, out_dir: Path) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharex=True)
    panels = (("F1", "F1 při 0,002"), ("M", "M: stěny+mezery s L/h < 1 při 0,002"))
    for ax, (key, ylabel) in zip(axes, panels):
        for (dec, res, group, _, label), c in curves.items():
            colour = fig_style.COLOURS[dec]
            ax.plot(c["it"], c[key], color=colour, linestyle="--" if res == 64 else "-",
                    alpha=0.55 if res == 64 else 1.0, marker="o", markersize=3, label=label)
        lo, hi = ax.get_ylim()
        r = hi - lo
        # learning-rate drop: a horizontal label in the empty corner of the panel (F1 bottom, M top)
        if key == "M":
            ax.text(DRAW_IT + 1500, hi - 0.03 * r, "snížení rychlosti učení", color="#555555", fontsize=8.5,
                    va="top", ha="left")
        else:
            ax.text(DRAW_IT + 1500, lo + 0.03 * r, "snížení rychlosti učení", color="#555555", fontsize=8.5,
                    va="bottom", ha="left")
        ax.axvline(DRAW_IT, color="#888888", linewidth=1.0, linestyle=":")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("iterace")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", " ")))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("Validace: F1 při 0,002", fontsize=11)
    axes[1].set_title("Validace: M při 0,002", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.075))
    fig.text(0.5, 0.01, "vybrané nastavení z každé validace; 64² čárkovaně a světle, 128² plně; "
                        "voxely 64²: occ_snap 0,45 (mimo pásmo), ne binarize", ha="center", fontsize=8.5,
             color="#444444")
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    return fig_style.save(fig, out_dir, "curves_cs", formats=("png", "pdf"))


def main() -> int:
    curves = {}
    for dec, res, key, run, group in RUNS:
        path = Path(ROOTS[key]).expanduser() / run / "val.jsonl"
        c = load_curve(path)
        label = f"{group} {res}²"
        if dec == "occfrac_128" and res == 64:
            label += " (occ_snap 0,45, mimo pásmo)"
        curves[(dec, res, group, run, label)] = c
        last = c["it"].index(max(c["it"]))
        print(f"{run}: {len(c['it'])} validations, last it {c['it'][last]}, F1 {c['F1'][last]:.4f}, "
              f"M {c['M'][last]:.5f}, setting {c['setting'][last]}")
    out = H5_DIR / "results" / "figures" / "k1_128"
    for path in figure(curves, out):
        print(f"figure -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
