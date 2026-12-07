"""F1 dumps (h5/scripts/dump_decoded.py): the npz round trip and the fraction decoding, on synthetic outputs.

    .venv/bin/python -m pytest h5/tests/test_dump_decoded.py -q
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest

H5_DIR = Path(__file__).resolve().parents[1]
if str(H5_DIR) not in sys.path:
    sys.path.insert(0, str(H5_DIR))  # h5/eval_rays.py must win over scripts/eval_rays.py
if str(H5_DIR / "scripts") not in sys.path:
    sys.path.append(str(H5_DIR / "scripts"))

import dump_decoded as D  # noqa: E402
from csgbox.ceilings import RayHits  # noqa: E402
from eval_rays import _sigmoid, decode_by_axis  # noqa: E402

RAYS_PER_AXIS = 50  # small stand-in for N_AXIS = 128^2


def _synthetic(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Logits of 3 x 50 rays (x-, y-, z-rays in blocks) and their ray axes."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 4.0, size=(3 * RAYS_PER_AXIS, D.CELLS))
    logits[:, :10] = -1e6  # clipped logits, as the network produces: fractions 0 (the snapping case)
    ray_axis = np.repeat(np.arange(3), RAYS_PER_AXIS)
    return logits, ray_axis


SETTINGS = [{"occ_snap": None}, {"occ_snap": 0.45}, {"occ_mode": "binarize"}]


@pytest.mark.parametrize("setting", SETTINGS)
def test_fraction_decoding_matches_the_decoder(setting):
    """The re-decoding of the probabilities is the decoder rule of eval_rays (the occfrac branch of _decode_axis)."""
    logits, ray_axis = _synthetic()
    expected = decode_by_axis("occfrac_128", {"logits": logits}, ray_axis, setting)
    f = _sigmoid(logits)
    for a in range(3):
        got = D._decode_fraction(f[ray_axis == a], setting)
        assert np.array_equal(got.offsets, expected[a].offsets)
        assert np.array_equal(got.t, expected[a].t)
        assert np.array_equal(got.enter, expected[a].enter)


@pytest.mark.parametrize("setting", SETTINGS)
def test_npz_round_trip_is_exact(tmp_path, setting):
    logits, ray_axis = _synthetic(seed=1)
    hits = decode_by_axis("occfrac_128", {"logits": logits}, ray_axis, setting)
    frac = _sigmoid(logits).reshape(3, RAYS_PER_AXIS, D.CELLS).astype(np.float32)
    path = tmp_path / "shape.npz"
    D.save_shape(path, "123", hits, frac, {"setting_name": "s", "setting": setting})
    assert path.exists() and not (tmp_path / "shape.partial.npz").exists()

    loaded, frac2, meta = D.load_shape(path)
    assert meta["shape_id"] == "123" and meta["setting"] == setting
    assert np.array_equal(frac2, frac) and frac2.dtype == np.float32
    for a in range(3):
        assert loaded[a].offsets.dtype == np.int64
        assert loaded[a].t.dtype == np.float64
        assert loaded[a].enter.dtype == np.bool_
        assert np.array_equal(loaded[a].offsets, hits[a].offsets)
        assert np.array_equal(loaded[a].t, hits[a].t)
        assert np.array_equal(loaded[a].enter, hits[a].enter)
        assert loaded[a].n_rays == RAYS_PER_AXIS


def test_hits_without_fractions_round_trip(tmp_path):
    """The point and hits decoders store no fractions."""
    hits = [RayHits(np.array([0, 2, 2, 3], dtype=np.int64), np.array([0.1, 0.4, 0.7]),
                    np.array([True, False, True])) for _ in range(3)]
    path = tmp_path / "h.npz"
    D.save_shape(path, "7", hits, None, {"setting_name": "thr=0.6", "setting": {"thr": 0.6}})
    loaded, frac, _meta = D.load_shape(path)
    assert frac is None
    assert all(np.array_equal(loaded[a].t, hits[a].t) for a in range(3))


def test_save_refuses_a_lossy_cast(tmp_path):
    """An enter flag that is not 0/1 would not survive the cast to bool: the save stops."""
    bad = RayHits(np.array([0, 1], dtype=np.int64), np.array([0.5]), np.array([2]))
    with pytest.raises(ValueError, match="not lossless"):
        D.save_shape(tmp_path / "bad.npz", "1", [bad, bad, bad], None, {"setting_name": "s", "setting": {}})
    assert not (tmp_path / "bad.npz").exists()


def test_shape_selection_takes_the_window_from_start():
    ids = [f"s{i}" for i in range(250)]
    assert D.shape_selection(ids, 0, 3) == ["s0", "s1", "s2"]
    assert D.shape_selection(ids, 200, 50) == ids[200:250]
    assert D.shape_selection(ids, 200, 50)[0] == "s200" and D.shape_selection(ids, 200, 50)[-1] == "s249"


def test_shape_selection_refuses_a_window_past_the_split():
    ids = [f"s{i}" for i in range(250)]
    with pytest.raises(SystemExit, match="exceed"):
        D.shape_selection(ids, 210, 50)
    with pytest.raises(SystemExit, match="exceed"):
        D.shape_selection(ids, 250, 1)
    with pytest.raises(SystemExit, match=">= 0"):
        D.shape_selection(ids, -1, 5)


def test_manifest_key_with_another_start_is_another_dump():
    man = {"run_dir": "r", "checkpoint": "c.pt", "setting_name": "s", "split": "val", "start": 200, "n_shapes": 50}
    other = dict(man, start=0)
    assert D._manifest_key(man) != D._manifest_key(other)
    assert D._manifest_key(man) == D._manifest_key(dict(man))


def test_old_manifest_without_start_reads_as_zero():
    old = {"run_dir": "r", "checkpoint": "c.pt", "setting_name": "s", "split": "val", "n_shapes": 200}
    assert D._manifest_key(old) == D._manifest_key(dict(old, start=0))
    assert D._manifest_key(old) != D._manifest_key(dict(old, start=200))


def _fake_run(tmp_path: Path) -> Path:
    """A run directory with the config and the sidecar of a checkpoint; the checkpoint itself is never loaded here."""
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text('{"target": "occfrac_128"}', encoding="utf-8")
    (run / "model_it1.pt").write_bytes(b"")
    (run / "model_it1.json").write_text('{"iteration": 1, "setting": {"occ_snap": null}}', encoding="utf-8")
    return run


def _dump_args(run: Path, out: Path, start: int) -> argparse.Namespace:
    return argparse.Namespace(run_dir=run, checkpoint="model_it1.pt", setting='{"occ_mode": "binarize"}', split="val",
                              start=start, n_shapes=5, device="cpu", dry_run=False, out=out)


def test_start_mismatch_stops_the_dump(tmp_path, monkeypatch):
    """A dump written from shape 0 is not resumed from shape 200: the dump stops before any shape is decoded."""
    monkeypatch.setattr(D, "shape_ids", lambda split, root=None: [f"s{i}" for i in range(250)])
    run = _fake_run(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    man = {"run_root": "", "run_name": "run", "run_dir": str(run), "checkpoint": "model_it1.pt", "target": "occfrac_128",
           "iteration": 1, "setting": {"occ_mode": "binarize"}, "setting_name": D.setting_name({"occ_mode": "binarize"}),
           "split": "val", "n_shapes": 5, "shape_ids": [f"s{i}" for i in range(5)], "start": 0}
    (out / D.MANIFEST).write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(SystemExit, match="another run or setting"):
        D.dump(_dump_args(run, out, start=200))


def test_old_manifest_without_start_resumes_from_zero(tmp_path, monkeypatch):
    """A manifest written before --start has no 'start' key: it matches a dump with start 0, not with start 200."""
    monkeypatch.setattr(D, "shape_ids", lambda split, root=None: [f"s{i}" for i in range(250)])
    run = _fake_run(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    man = {"run_root": "", "run_name": "run", "run_dir": str(run), "checkpoint": "model_it1.pt", "target": "occfrac_128",
           "iteration": 1, "setting": {"occ_mode": "binarize"}, "setting_name": D.setting_name({"occ_mode": "binarize"}),
           "split": "val", "n_shapes": 5, "shape_ids": [f"s{i}" for i in range(5)]}
    (out / D.MANIFEST).write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(SystemExit, match="another run or setting"):
        D.dump(_dump_args(run, out, start=200))


def test_ray_layout_is_axis_major():
    """The fraction array (3, N, 128) of a shape is the rows of all rays of one axis after the other."""
    ray_axis, ray_index, _uv = D.all_rays()
    n = D.N_AXIS
    assert ray_axis.shape == (3 * n,) and ray_index.shape == (3 * n,)
    assert np.array_equal(ray_axis.reshape(3, n), np.repeat(np.arange(3)[:, None], n, axis=1))
    assert np.array_equal(ray_index.reshape(3, n), np.tile(np.arange(n), (3, 1)))
