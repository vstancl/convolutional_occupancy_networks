#!/usr/bin/env python
"""H5-K1-128 figure: six csgbox shapes with thin walls, plates and slots, as a 3 x 2 panel (shape id under each).

    cd ~/PhD/convonet && .venv/bin/python h5/scripts/k1_128_shapes.py [--gallery DIR]

Reads the screenshots ``DIR/shapes/<id>.png`` of the gallery (``scripts/gallery.py`` of csgbox, seed 0, test split, 12
shapes; default DIR ~/PhD/data/csgbox/gallery/test_seed0_n12). Writes ``h5/results/figures/k1_128/shapes_cs.{png,pdf}``.
The six ids were chosen by eye from the montage: shapes whose thin walls, plates and slots are clearly visible.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

H5_DIR = Path(__file__).resolve().parents[1]
IDS: tuple[str, ...] = ("11150", "11350", "11613", "12267", "12298", "12691")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gallery", type=Path, default=Path("~/PhD/data/csgbox/gallery/test_seed0_n12").expanduser())
    p.add_argument("--out", type=Path, default=H5_DIR / "results" / "figures" / "k1_128")
    args = p.parse_args(argv)
    src = args.gallery / "shapes"
    missing = [i for i in IDS if not (src / f"{i}.png").is_file()]
    if missing:
        print(f"missing screenshots in {src}: {missing}", file=sys.stderr)
        return 1
    fig, axes = plt.subplots(3, 2, figsize=(8, 10.5))
    for ax, sid in zip(axes.flat, IDS):
        ax.imshow(mpimg.imread(src / f"{sid}.png"))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel(sid, fontsize=11, labelpad=4)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.02, wspace=0.03, hspace=0.12)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "shapes_cs.png", dpi=200, facecolor="white")
    fig.savefig(args.out / "shapes_cs.pdf", facecolor="white")
    print(f"figure -> {args.out / 'shapes_cs.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
