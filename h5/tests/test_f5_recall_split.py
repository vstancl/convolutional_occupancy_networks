"""F5 options of ``h5/scripts/f2h_recall_split.py`` (``--iters``, ``--with-hits8``, the in-band flag). CPU, about 15 s.

    cd ~/PhD/convonet && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest h5/tests/test_f5_recall_split.py -q

Checks:

1. the default call (``--device cpu --limit 2``) gives the same table rows as before the F5 change, for the existing
   models. ``h5/tests/data/f2h_limit2_default.md`` is the stdout of the script before the change. The only difference
   allowed is the new ``in band`` column, which is dropped before the comparison.
2. ``--iters`` parsing and the default iterations.
3. the model list: the default has head A and occfrac only; ``--with-hits8`` adds ``hits_8_p128`` with the five
   ``decoding_grid("hits_8")`` settings, named ``thr=...``.
4. the in-band flag: decoded/GT in [0.8, 1.25] is in band, outside it is not, and the row stays in the table.

The reproduction check against F2-2f is not run here (it needs the 200 shapes); its skip at iterations without 30000
is visible in the report header of the F5 run.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

H5_DIR = Path(__file__).resolve().parents[1]
SCRIPT = H5_DIR / "scripts" / "f2h_recall_split.py"
GOLDEN = H5_DIR / "tests" / "data" / "f2h_limit2_default.md"
IN_BAND_COL = 4  # 0-based index of "in band" among the table cells (model is cell 0)


def _load_script():
    """The script as a module, with the same sys.path set-up it does for its own imports."""
    if str(H5_DIR) not in sys.path:
        sys.path.insert(0, str(H5_DIR))
    spec = importlib.util.spec_from_file_location("f2h_recall_split", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("f2h_recall_split", mod)
    spec.loader.exec_module(mod)
    return mod


f2h = _load_script()


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _table_rows(text: str) -> list[list[str]]:
    return [_cells(ln) for ln in text.splitlines() if ln.startswith("|")]


def test_default_limit2_rows_unchanged(capsys):
    assert f2h.main(["--device", "cpu", "--limit", "2"]) == 0
    got = _table_rows(capsys.readouterr().out)
    want = _table_rows(GOLDEN.read_text(encoding="utf-8"))
    assert len(got) == len(want) > 0
    for g, w in zip(got, want):
        assert len(g) == len(w) + 1, "the in-band column is the only addition"
        if g[0] == "model":  # header row
            assert g[IN_BAND_COL] == "in band"
        elif g[0].startswith("---"):  # separator row
            assert all(c.startswith("---") for c in g)
        else:
            assert g[IN_BAND_COL] in ("yes", "no")
        assert g[:IN_BAND_COL] + g[IN_BAND_COL + 1:] == w


def test_parse_iters():
    assert f2h.parse_iters("120000") == (120000,)
    assert f2h.parse_iters("10000, 20000,30000") == (10000, 20000, 30000)
    with pytest.raises(Exception):
        f2h.parse_iters(" ,")
    assert f2h.ITERS == (10000, 20000, 30000)


def test_model_runs_default_and_hits8():
    names = [r[0] for r in f2h.model_runs([], False)]
    assert names == ["head_a_p128", "occfrac_128_p128"]
    runs = f2h.model_runs([], True)
    name, path, target, settings = runs[-1]
    assert (name, target) == ("hits_8_p128", "hits_8")
    assert path == f2h.HITS8_DIR
    assert [f2h.setting_name("hits_8", st) for st in settings] == [f"thr={t:g}" for t in (0.3, 0.4, 0.5, 0.6, 0.7)]


def test_head_and_occfrac_setting_names_unchanged():
    assert f2h.setting_name("head_a", {"thr_sign": 0.6, "thr_pair": 0.3}) == "sign=0.6, pair=0.3"
    assert f2h.setting_name("head_a", {"thr_sign": 0.5, "thr_pair": 2.0, "pair_off": True}) == "sign=0.5, pair=off"
    assert f2h.setting_name("occfrac_128", {"occ_mode": "binarize"}) == "binarize"


@pytest.mark.parametrize("decoded, in_band", [(0.79, False), (0.8, True), (1.0, True), (1.25, True), (1.26, False)])
def test_in_band_flag(decoded, in_band):
    acc = f2h.new_acc()
    acc["gt_hits"] = 10000
    acc["dec_hits"] = round(decoded * 10000)
    acc["n_ord"] = 1
    acc["n_small"] = 1
    out = f2h.summarize(acc)
    assert out["in_band"] is in_band
    assert out["decoded_gt"] == pytest.approx(decoded, abs=1e-4)
