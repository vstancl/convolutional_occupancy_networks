"""H5-K1-128: the ray decoders honour ``model.plane_resolution`` (as the point decoders did since H5-K2-4).

    .venv/bin/python -m pytest h5/tests/test_ray_plane_res.py -q -s

a. For hits_8, hits_8_plane, occfrac_128, tsdf_128 and binary_128: the default builds 64^2 planes; with
   ``model: {plane_resolution: 128}`` it builds 128^2 planes; a non-multiple of 8 is an error.
b. Unknown ``model`` keys raise for the ray targets, as for the point targets. ``hidden`` and ``dilations`` stay allowed.
c. The default-resolution path is unchanged: a K1-1 checkpoint (hits_8, 120000 iterations) loads into the default
   hits_8 model with ``strict=True`` and the model has 64^2 planes. Skipped if the run is not on this machine.
d. hits_8_p128 and occfrac_128_p128 differ from their base configs in ``model`` and ``out_dir`` only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

H5_DIR = Path(__file__).resolve().parents[1]
if str(H5_DIR) not in sys.path:
    sys.path.insert(0, str(H5_DIR))

from models import build_model, load_trained  # noqa: E402
from train import CONFIG_DIR, load_config  # noqa: E402

RAY_TARGETS = ("hits_8", "hits_8_plane", "occfrac_128", "tsdf_128", "binary_128")
K1_1_CKPT = Path.home() / "PhD" / "runs" / "k1_1" / "hits_8" / "model_it120000.pt"


def _plane_shapes(model):
    with torch.no_grad():
        planes = model.encode(torch.rand(2, 300, 3) - 0.5)
    return {k: tuple(v.shape[-2:]) for k, v in planes.items()}


@pytest.mark.parametrize("target", RAY_TARGETS)
def test_a_plane_resolution_of_ray_models(target):
    default = build_model(target)
    assert _plane_shapes(default) == {k: (64, 64) for k in ("xz", "xy", "yz")}
    assert default.plane_resolution == 64
    m128 = build_model(target, {"plane_resolution": 128})
    assert _plane_shapes(m128) == {k: (128, 128) for k in ("xz", "xy", "yz")}
    assert m128.plane_resolution == 128
    # the parameter set does not depend on the resolution (the U-Net is the same)
    assert {k: v.shape for k, v in default.state_dict().items()} == {k: v.shape for k, v in m128.state_dict().items()}
    with pytest.raises(ValueError):
        build_model(target, {"plane_resolution": 100})  # not a multiple of 2^(depth-1) = 8


@pytest.mark.parametrize("target", RAY_TARGETS)
def test_b_unknown_model_keys_raise(target):
    with pytest.raises(ValueError, match="unknown model keys"):
        build_model(target, {"plane_res": 128})
    with pytest.raises(ValueError, match="unknown model keys"):
        build_model(target, {"plane_resolution": 128, "lr": 1e-4})


def test_b_trunk_overrides_still_allowed():
    m = build_model("hits_8", {"hidden": 16, "dilations": [1, 2]})
    assert m.trunk.hidden == 16 and len(m.trunk.blocks) == 2
    assert _plane_shapes(m) == {k: (64, 64) for k in ("xz", "xy", "yz")}


@pytest.mark.skipif(not K1_1_CKPT.is_file(), reason="K1-1 hits_8 checkpoint not on this machine")
def test_c_k1_1_checkpoint_loads_strict_into_default_hits_8():
    blob = torch.load(K1_1_CKPT, map_location="cpu", weights_only=False)
    assert blob["target"] == "hits_8"
    model = build_model("hits_8")  # the default: 64^2 planes, as the run was trained
    model.load_state_dict(blob["state_dict"], strict=True)
    assert _plane_shapes(model) == {k: (64, 64) for k in ("xz", "xy", "yz")}
    model_loaded, _ = load_trained(K1_1_CKPT, torch.device("cpu"), "hits_8")
    assert model_loaded.plane_resolution == 64 and not model_loaded.training


@pytest.mark.parametrize("name, base", [("hits_8_p128", "hits_8"), ("occfrac_128_p128", "occfrac_128")])
def test_d_p128_configs_differ_in_model_and_out_dir_only(name, base):
    a = load_config(CONFIG_DIR / f"{base}.yaml")
    b = load_config(CONFIG_DIR / f"{name}.yaml")
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"model", "out_dir"}
    assert a["model"] is None and b["model"] == {"plane_resolution": 128}
    assert b["out_dir"].endswith(f"{name}") and a["out_dir"].endswith(f"{base}")
