"""F3c-2: the training shapes of the F3c heads (h5/scripts/f3c_train.py). CPU, no training.

    cd ~/PhD/convonet && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest h5/tests/test_f3c_train_shapes.py -q

Checks: the shape list of the config is exactly val positions 250-999; ranges that overlap val positions 0-249 or a test
split are refused; ``run`` refuses before it writes anything. Reads only the split lists of ~/PhD/data/csgbox/v1.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

H5_DIR = Path(__file__).resolve().parents[1]
# h5/ first: h5/scripts/eval_rays.py would otherwise shadow h5/eval_rays.py
if str(H5_DIR) in sys.path:
    sys.path.remove(str(H5_DIR))
sys.path.insert(0, str(H5_DIR))

from _paths import add_external_paths  # noqa: E402

add_external_paths()

import data  # noqa: E402

_spec = importlib.util.spec_from_file_location("f3c_train", H5_DIR / "scripts" / "f3c_train.py")
f3c = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("f3c_train", f3c)
_spec.loader.exec_module(f3c)

CONFIG = H5_DIR / "configs" / "f3c_head_a_s0.yaml"


def test_config_trains_on_val_positions_250_to_999():
    cfg = f3c.load_config(CONFIG)
    ids = f3c.train_shape_ids(cfg)
    assert ids == data.shape_ids("val")[250:1000]
    assert len(ids) == 750 and len(set(ids)) == 750
    assert (cfg["train_split"], cfg["train_first"], cfg["train_count"]) == ("val", 250, 750)
    assert cfg["save_every"] == 2000
    # everything else as in F3c-1
    assert (cfg["max_it"], cfg["lr"], cfg["lr_steps"], cfg["batch_size"], cfg["n_rays"], cfg["seed"]) == (
        20000, 0.001, [[15000, 0.0001]], 32, 512, 0)
    assert (cfg["eval_every"], cfg["tune_first"], cfg["tune_count"]) == (2000, 200, 50)


def test_whole_train_split_is_accepted():
    cfg = f3c.load_config(CONFIG, {"train_split": "train", "train_first": 0, "train_count": None})
    assert len(f3c.train_shape_ids(cfg)) == 10000


@pytest.mark.parametrize("first,count", [(0, 10), (240, 20), (249, 1), (200, 300)])
def test_overlap_with_val_0_249_is_refused(first, count):
    cfg = f3c.load_config(CONFIG, {"train_split": "val", "train_first": first, "train_count": count})
    with pytest.raises(ValueError, match="refusing"):
        f3c.train_shape_ids(cfg)


def test_position_250_is_the_first_allowed_val_position():
    cfg = f3c.load_config(CONFIG, {"train_split": "val", "train_first": 250, "train_count": 1})
    assert f3c.train_shape_ids(cfg) == data.shape_ids("val")[250:251]


@pytest.mark.parametrize("split", ["test", "test_aligned"])
def test_test_splits_are_refused(split):
    cfg = f3c.load_config(CONFIG, {"train_split": split, "train_first": 0, "train_count": None})
    with pytest.raises(ValueError, match="refusing"):
        f3c.train_shape_ids(cfg)


def test_run_refuses_before_writing(tmp_path):
    out = tmp_path / "run"
    cfg = f3c.load_config(CONFIG, {"train_split": "val", "train_first": 0, "train_count": 10, "out_dir": str(out)})
    with pytest.raises(ValueError, match="refusing"):
        f3c.run(cfg)
    assert not out.exists()
