"""F3c-1: the ray CRF (h5/ray_crf.py), the features method of H5RayModel, and the heads on real targets. CPU, seconds.

    cd ~/PhD/convonet && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest h5/tests/test_f3c_ray_crf.py -q

Real data: the first two train shapes of ~/PhD/data/csgbox/v1 (read-only).
"""

from __future__ import annotations

import itertools
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import torch

H5_DIR = Path(__file__).resolve().parents[1]
if str(H5_DIR) not in sys.path:
    sys.path.insert(0, str(H5_DIR))

from _paths import add_external_paths  # noqa: E402

add_external_paths()

import data  # noqa: E402
import ray_crf as crf  # noqa: E402
from head_a import N_CELLS_A, decode_head_a  # noqa: E402
from ray_decode import viterbi_states  # noqa: E402
from models import H5RayModel  # noqa: E402

# (zL, zR, pair) -> type, written out as a table (independent of ray_crf's arithmetic)
TYPE_TABLE = {(0, 0, 0): 0, (0, 0, 1): 1, (1, 1, 0): 2, (1, 1, 1): 3, (0, 1, 0): 4, (1, 0, 0): 5}
TYPE_KEY = {v: k for k, v in TYPE_TABLE.items()}  # type -> (zL, zR, pair)


def direct_types(signs: np.ndarray, pair: np.ndarray) -> np.ndarray:
    """Type of every cell by a loop over the cells (the reference for path_score)."""
    N = pair.shape[-1]
    out = np.zeros(signs.shape[:-1] + (N,), dtype=np.int64)
    for idx in np.ndindex(*signs.shape[:-1]):
        for c in range(N):
            zl, zr = int(signs[idx][c]), int(signs[idx][c + 1])
            pb = int(pair[idx][c]) if zl == zr else 0  # the pair bit of a changing cell is not part of the type
            out[idx + (c,)] = TYPE_TABLE[(zl, zr, pb)]
    return out


@lru_cache(maxsize=None)
def all_valid_types(N: int) -> np.ndarray:
    """Every valid type sequence of N cells, (V, N): all 6^N sequences, kept if the boundary states chain and
    z_0 = z_N = 0. A brute force, independent of ray_crf."""
    seqs = []
    for types in itertools.product(range(6), repeat=N):
        zs = [0]
        ok = True
        for t in types:
            zl, zr, _ = TYPE_KEY[t]
            if zl != zs[-1]:
                ok = False
                break
            zs.append(zr)
        if ok and zs[-1] == 0:
            seqs.append(types)
    return np.array(seqs, dtype=np.int64)


def brute_scores(e: np.ndarray, types: np.ndarray, beta_pair: float = 0.0, beta_switch: float = 0.0) -> np.ndarray:
    """Score of every sequence in ``types`` (V, N) for one ray ``e`` (N, 6)."""
    bonus = np.array([0.0, beta_pair, 0.0, beta_pair, beta_switch, beta_switch])
    x = e + bonus
    return x[np.arange(e.shape[0])[None, :], types].sum(axis=1)


def signs_pair_of(types: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boundary states (N+1,) and pair bits (N,) of one type sequence."""
    N = types.shape[0]
    signs = np.zeros(N + 1, dtype=bool)
    pair = np.zeros(N, dtype=bool)
    for c, t in enumerate(types):
        zl, zr, pb = TYPE_KEY[int(t)]
        signs[c] = bool(zl)
        pair[c] = bool(pb)
    signs[N] = False
    return signs, pair


def random_valid_target(rng: np.random.Generator, N: int) -> tuple[np.ndarray, np.ndarray]:
    """A random valid (signs, pair) pair: pair bits only where the boundary states are equal."""
    signs = np.zeros(N + 1, dtype=bool)
    signs[1:N] = rng.random(N - 1) < 0.5
    same = signs[:-1] == signs[1:]
    pair = (rng.random(N) < 0.5) & same
    return signs, pair


# ---------------------------------------------------------------------------------------------------------------
# 1. brute force
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("betas", [(0.0, 0.0), (0.7, -0.4), (-1.2, 0.9)])
def test_partition_and_viterbi_equal_brute_force_7_cells(betas):
    rng = np.random.default_rng(1)
    N = 7
    types = all_valid_types(N)
    e = rng.normal(0.0, 2.0, size=(5, N, 6))
    e_t = torch.as_tensor(e, dtype=torch.float64)
    # log_partition takes no betas: the bonuses are added to the scores (the same shift viterbi_types applies)
    bonus = torch.tensor([0.0, betas[0], 0.0, betas[0], betas[1], betas[1]], dtype=torch.float64)
    lz = crf.log_partition(e_t + bonus).numpy()
    signs_v, pair_v = crf.viterbi_types(e_t, beta_pair=betas[0], beta_switch=betas[1])
    for r in range(e.shape[0]):
        sc = brute_scores(e[r], types, *betas)
        assert lz[r] == pytest.approx(np.logaddexp.reduce(sc), abs=1e-10)
        best = types[int(np.argmax(sc))]
        s_b, p_b = signs_pair_of(best)
        np.testing.assert_array_equal(signs_v[r].numpy(), s_b)
        np.testing.assert_array_equal(pair_v[r].numpy(), p_b)


def test_path_score_and_nll_equal_brute_force_7_cells():
    rng = np.random.default_rng(2)
    N = 7
    types = all_valid_types(N)
    e = rng.normal(0.0, 2.0, size=(4, N, 6))
    for r in range(4):
        signs, pair = random_valid_target(rng, N)
        t_true = direct_types(signs[None], pair[None])[0]
        sc = brute_scores(e[r], types)
        want_ps = e[r][np.arange(N), t_true].sum()
        got_ps = crf.path_score(torch.as_tensor(e[r:r + 1], dtype=torch.float64),
                                torch.as_tensor(signs[None]), torch.as_tensor(pair[None])).item()
        assert got_ps == pytest.approx(want_ps, abs=1e-10)
        want_nll = np.logaddexp.reduce(sc) - want_ps
        got_nll = crf.crf_nll(torch.as_tensor(e[r:r + 1], dtype=torch.float64),
                              torch.as_tensor(signs[None]), torch.as_tensor(pair[None])).item()
        assert got_nll == pytest.approx(want_nll, abs=1e-10)


# ---------------------------------------------------------------------------------------------------------------
# 2. NLL: non-negative, finite gradient, zero for dominant scores
# ---------------------------------------------------------------------------------------------------------------

def test_nll_nonnegative_finite_gradient_and_zero_when_target_dominates():
    rng = np.random.default_rng(3)
    N = 128
    targets = [random_valid_target(rng, N) for _ in range(6)]
    signs = torch.as_tensor(np.stack([s for s, _ in targets]))
    pair = torch.as_tensor(np.stack([p for _, p in targets]))

    e = torch.tensor(rng.normal(0.0, 1.0, size=(6, N, 6)), dtype=torch.float32, requires_grad=True)
    nll = crf.crf_nll(e, signs, pair)
    assert torch.all(nll >= -1e-5), nll
    nll.sum().backward()
    assert torch.isfinite(e.grad).all()

    # scores that strongly favour the target: a score of 30 on its type of every cell
    t_true = torch.as_tensor(direct_types(signs.numpy(), pair.numpy()))
    strong = torch.full((6, N, 6), -30.0)
    strong.scatter_(-1, t_true.unsqueeze(-1), 30.0)
    nll_strong = crf.crf_nll(strong, signs, pair)
    assert torch.all(nll_strong.abs() < 1e-6), nll_strong


# ---------------------------------------------------------------------------------------------------------------
# 3. real targets: valid sequences, path_score by a direct loop
# ---------------------------------------------------------------------------------------------------------------

def test_real_targets_are_valid_and_path_score_uses_cell_types():
    rng = np.random.default_rng(4)
    for sid in data.shape_ids("train")[:2]:
        shape_dir = data.DATA_ROOT / "csg" / sid
        item = data.build_item(shape_dir, np.random.default_rng(0), "head_a", n_rays=256, n_points=32, noise=0.0)
        signs, pair, mask = item["signs"], item["pair"], item["pair_mask"]
        assert signs.shape[1] == N_CELLS_A + 1 and pair.shape[1] == N_CELLS_A
        assert not signs[:, 0].any() and not signs[:, -1].any(), "z_0 and z_128 must be outside"
        assert not (pair & ~mask).any(), "a pair bit is set where the boundary states differ"
        # every target is a valid sequence: the boundary states chain by construction (cell c runs from z_c to z_{c+1}),
        # so a valid sequence needs the type of each cell to match its own boundary states
        t_true = direct_types(signs, pair)
        zl, zr = signs[:, :-1], signs[:, 1:]
        assert np.all((t_true >= 4) == (zl != zr)), "a cell changes state iff it is enter or exit"

        e = rng.normal(0.0, 1.0, size=(signs.shape[0], N_CELLS_A, 6)).astype(np.float64)
        got = crf.path_score(torch.as_tensor(e), torch.as_tensor(signs), torch.as_tensor(pair)).numpy()
        want = np.array([sum(e[r, c, t_true[r, c]] for c in range(N_CELLS_A)) for r in range(e.shape[0])])
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------------------------------------------
# 4. GrammarHead initialization
# ---------------------------------------------------------------------------------------------------------------

def test_grammar_head_has_24_parameters_and_matches_kappa_viterbi():
    head = crf.GrammarHead().double()
    assert crf.n_params(head) == 24
    rng = np.random.default_rng(5)
    R = 300
    sl = rng.uniform(-5.0, 5.0, size=(R, N_CELLS_A))  # |logit| <= 5: no clipping in ray_decode
    pl = torch.full((R, N_CELLS_A), -20.0, dtype=torch.float64)
    e = head(torch.as_tensor(sl), pl)
    signs, pair = crf.viterbi_types(e)
    assert not pair.any()
    p = 1.0 / (1.0 + np.exp(-sl[:, 1:]))
    states = viterbi_states(p, 0.25, tie_inside=False)
    np.testing.assert_array_equal(signs[:, 1:-1].numpy(), states)
    assert not signs[:, 0].any() and not signs[:, -1].any()


def test_grammar_head_prefers_pair_exactly_above_quarter():
    head = crf.GrammarHead().double()
    thr = math.log(0.25 / 0.75)  # logit(1/4) = -ln 3
    pls = [-3.0, -1.5, thr - 0.01, thr + 0.01, -0.5, 0.0, 2.0]
    rng = np.random.default_rng(8)
    # sign logits random: the comparison of the pair type with its plain type must not depend on them
    sl = torch.as_tensor(rng.uniform(-3, 3, size=(len(pls), N_CELLS_A)))
    pl = torch.full((len(pls), N_CELLS_A), -20.0, dtype=torch.float64)
    pl[:, 4] = torch.as_tensor(pls, dtype=torch.float64)  # cell 4 of each row carries the pair logit under test
    e = head(sl, pl)
    for r, val in enumerate(pls):
        p = 1.0 / (1.0 + math.exp(-val))
        assert bool(e[r, 4, 1] > e[r, 4, 0]) == (p > 0.25), ("wall", val, p)
        assert bool(e[r, 4, 3] > e[r, 4, 2]) == (p > 0.25), ("gap", val, p)


# ---------------------------------------------------------------------------------------------------------------
# 5. Viterbi output is a valid head-A decode; the rays alternate and end outside
# ---------------------------------------------------------------------------------------------------------------

def test_viterbi_output_decodes_to_alternating_rays():
    rng = np.random.default_rng(6)
    R = 200
    e = torch.as_tensor(rng.normal(0.0, 1.5, size=(R, N_CELLS_A, 6)))
    for betas in ((0.0, 0.0), (0.5, -0.5)):
        signs, pair = crf.viterbi_types(e, beta_pair=betas[0], beta_switch=betas[1])
        offsets = np.zeros((R, N_CELLS_A, 2))
        hits = decode_head_a(signs.numpy(), pair.numpy(), offsets, N_CELLS_A)
        assert hits.n_rays == R
        for r in range(R):
            seg = hits.enter[hits.offsets[r]:hits.offsets[r + 1]]
            assert len(seg) % 2 == 0, "every ray ends outside"
            np.testing.assert_array_equal(seg, np.arange(len(seg)) % 2 == 0, err_msg="enter/exit must alternate")


def test_viterbi_tie_rule_gives_empty_ray():
    e = torch.zeros(3, 9, 6)
    signs, pair = crf.viterbi_types(e)
    assert not signs.any() and not pair.any()


# ---------------------------------------------------------------------------------------------------------------
# 6. features method gives the same head-A outputs as decode; the context head shapes
# ---------------------------------------------------------------------------------------------------------------

def test_decode_with_trunk_equals_decode():
    torch.manual_seed(0)
    model = H5RayModel("head_a", {"plane_resolution": 128}).eval()
    rng = np.random.default_rng(7)
    inputs = torch.as_tensor(rng.uniform(-0.5, 0.5, size=(1, 500, 3)), dtype=torch.float32)
    ray_axis = torch.as_tensor(rng.integers(0, 3, size=(1, 24)), dtype=torch.int64)
    ray_origin_uv = torch.as_tensor(rng.uniform(-0.5, 0.5, size=(1, 24, 2)), dtype=torch.float32)
    with torch.no_grad():
        planes = model.encode(inputs)
        out_a = model.decode(planes, ray_axis, ray_origin_uv)
        out_b, feats = model.decode_with_trunk(planes, ray_axis, ray_origin_uv)
    assert feats.shape == (1, 24, 32, 64)
    assert set(out_a) == set(out_b) == {"sign_logits", "pair_logits", "off_raw"}
    for k in out_a:
        assert torch.equal(out_a[k], out_b[k]), k


def test_context_head_shapes_zero_last_layer_and_parameter_count():
    head = crf.ContextHead()
    assert crf.n_params(head) == 32 * 64 * 5 + 64 + 64 * 64 * 5 + 64 + 64 * 12 + 12
    feats = torch.randn(2, 3, 32, 64)
    e = head(feats)
    assert e.shape == (2, 3, 128, 6)
    assert torch.count_nonzero(e) == 0, "the last layer is zero-initialized"


def test_grammar_head_shapes():
    head = crf.GrammarHead()
    e = head(torch.randn(4, 128), torch.randn(4, 128))
    assert e.shape == (4, 128, 6)
