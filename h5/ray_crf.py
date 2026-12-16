"""Linear-chain CRF over the ray (phase F3c-1): the sequence model on top of the head-A network.

Boundary states ``z_0 .. z_N`` (1 = inside), ``z_0 = z_N = 0``, and one of six types per cell ``c`` (cell ``c`` lies
between ``z_c`` and ``z_{c+1}``):

    0 empty (0,0)   1 hidden wall (0,0, pair)   2 full (1,1)   3 hidden gap (1,1, pair)   4 enter (0,1)   5 exit (1,0)

Scores ``e`` (..., N, 6): the score of a ray is the sum over its cells of ``e[c, type_c]``. Only the type sequences
consistent with the boundary states are allowed; the pair bit exists only in the cells whose two boundary states are
equal (types 1 and 3). The "pair" bit of a cell whose boundary states differ is ignored by ``path_score``.

- ``log_partition``: log of the sum over the valid sequences (forward algorithm; the two types of an edge with the same
  boundary states are combined by ``logaddexp``).
- ``path_score``, ``crf_nll = log_partition - path_score``: the negative log-likelihood of the target sequence, per ray.
- ``viterbi_types``: the best sequence after adding ``beta_pair`` to types 1 and 3 and ``beta_switch`` to types 4 and 5.
  Ties (equal scores, which only exact arithmetic produces): at each boundary the predecessor with state 0 is kept
  unless the state-1 predecessor is strictly better; on an edge the plain type (0 or 2, no pair bit) is kept unless the
  pair type is strictly better. So, for all-zero scores, the result is the empty ray.
- ``GrammarHead``: 24 parameters, shared by all cells. Its score of a cell is linear in
  ``[sign logit of z_c, sign logit of z_{c+1}, pair logit of c, 1]`` per type, with the logits of ``z_0`` and
  ``z_N`` replaced by 0. Each boundary's sign logit is counted once, from the cell on its right (only types 2, 3, 4 use
  it). Initialized so that with pair logits -20 its Viterbi path is ``ray_decode.viterbi_states`` at kappa = 0.25, and
  the pair bit beats the plain cell exactly when ``sigmoid(pair_logit) > 0.25``.
- ``ContextHead``: 3 conv layers over the 64 trunk samples of a ray (features (..., 32, 64) of ``H5RayModel``); its 12
  output channels of sample ``m`` are the six types of cell ``2m`` (channels 0 to 5) and cell ``2m + 1`` (channels 6 to
  11). The last layer is zero-initialized.
- ``ContextOffsetHead`` (F3c-5): the same stack with 16 output channels, per cell the 6 type scores and 2 raw
  offsets of head A (``head_a.offsets_from_raw``); its forward returns ``(scores, off_raw)``.

The DP loops over the N cells in Python and vectorizes over the rays. Sign logits are used unclipped; the probabilities
of ``ray_decode`` are clipped to [1e-4, 1 - 1e-4], so the two agree only for |logit| <= 9.2 (the tests use |logit| <= 5).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_TYPES: int = 6
TYPE_EMPTY, TYPE_HIDDEN_WALL, TYPE_FULL, TYPE_HIDDEN_GAP, TYPE_ENTER, TYPE_EXIT = range(N_TYPES)

# Grammar head: columns of the (6, 4) weight matrix are [sign logit of z_c, sign logit of z_{c+1}, pair logit, 1].
GRAMMAR_KAPPA: float = 0.25  # the change penalty of the initialization (= ray_decode's kappa of the head-A decoder)
CONTEXT_CHANNELS: int = 32  # trunk width (RayTrunk hidden)
CONTEXT_SAMPLES: int = 64  # trunk samples per ray (N_SAMPLES of models.py)
CONTEXT_HIDDEN: int = 64


def _flat(e: torch.Tensor) -> tuple[torch.Size, torch.Tensor]:
    """Leading shape and the (M, N, 6) view of scores (..., N, 6)."""
    if e.shape[-1] != N_TYPES:
        raise ValueError(f"the last axis of e must have {N_TYPES} types, got {tuple(e.shape)}")
    return e.shape[:-2], e.reshape(-1, e.shape[-2], N_TYPES)


def log_partition(e: torch.Tensor) -> torch.Tensor:
    """log sum over the valid type sequences of exp(score), per ray; ``e`` (..., N, 6), result (...)."""
    lead, x = _flat(e)
    M, N = x.shape[0], x.shape[1]
    a0 = torch.zeros(M, dtype=e.dtype, device=e.device)  # z_0 = 0
    a1 = torch.full((M,), -math.inf, dtype=e.dtype, device=e.device)
    for c in range(N):
        ec = x[:, c]
        e00 = torch.logaddexp(ec[:, TYPE_EMPTY], ec[:, TYPE_HIDDEN_WALL])
        e11 = torch.logaddexp(ec[:, TYPE_FULL], ec[:, TYPE_HIDDEN_GAP])
        n0 = torch.logaddexp(a0 + e00, a1 + ec[:, TYPE_EXIT])  # into z_{c+1} = 0
        n1 = torch.logaddexp(a0 + ec[:, TYPE_ENTER], a1 + e11)  # into z_{c+1} = 1
        a0, a1 = n0, n1
    return a0.reshape(lead)  # z_N = 0


def _types_of(signs: torch.Tensor, pair: torch.Tensor) -> torch.Tensor:
    """Type of every cell from the boundary states ``signs`` (..., N+1) and the pair bits (..., N); long (..., N)."""
    zl = signs[..., :-1].long()
    zr = signs[..., 1:].long()
    pb = pair.long()
    same = zl == zr
    t_same = 2 * zl + pb  # (0,0): 0 or 1; (1,1): 2 or 3
    t_diff = 4 + zl  # (0,1): enter 4; (1,0): exit 5
    return torch.where(same, t_same, t_diff)


def path_score(e: torch.Tensor, signs: torch.Tensor, pair: torch.Tensor) -> torch.Tensor:
    """Score of the sequences given by the targets ``signs`` (..., N+1) bool and ``pair`` (..., N) bool, per ray."""
    t = _types_of(signs.to(torch.bool), pair.to(torch.bool))
    return e.gather(-1, t.unsqueeze(-1)).squeeze(-1).sum(-1)


def crf_nll(e: torch.Tensor, signs: torch.Tensor, pair: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of the target sequence per ray: ``log_partition - path_score`` (>= 0)."""
    return log_partition(e) - path_score(e, signs, pair)


def viterbi_types(e: torch.Tensor, beta_pair: float = 0.0, beta_switch: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Best sequence of every ray: ``signs`` (..., N+1) bool and ``pair`` (..., N) bool. See the module docstring for
    the bonuses and the tie rule."""
    with torch.no_grad():
        lead, x = _flat(e)
        M, N = x.shape[0], x.shape[1]
        bonus = torch.tensor([0.0, beta_pair, 0.0, beta_pair, beta_switch, beta_switch], dtype=x.dtype, device=x.device)
        x = x + bonus
        rows = torch.arange(M, device=x.device)
        s0 = torch.zeros(M, dtype=x.dtype, device=x.device)
        s1 = torch.full((M,), -math.inf, dtype=x.dtype, device=x.device)
        prev = torch.zeros(N, M, 2, dtype=torch.long, device=x.device)  # predecessor state zL of boundary zR, per cell
        edge_t = torch.zeros(N, M, 2, 2, dtype=torch.long, device=x.device)  # type of the edge (zL, zR), per cell
        for c in range(N):
            ec = x[:, c]
            p00 = ec[:, TYPE_HIDDEN_WALL] > ec[:, TYPE_EMPTY]  # pair bit kept on an edge 0 -> 0 only if strictly better
            b00 = torch.where(p00, ec[:, TYPE_HIDDEN_WALL], ec[:, TYPE_EMPTY])
            p11 = ec[:, TYPE_HIDDEN_GAP] > ec[:, TYPE_FULL]
            b11 = torch.where(p11, ec[:, TYPE_HIDDEN_GAP], ec[:, TYPE_FULL])
            from1_0 = (s1 + ec[:, TYPE_EXIT]) > (s0 + b00)  # into zR = 0
            from1_1 = (s1 + b11) > (s0 + ec[:, TYPE_ENTER])  # into zR = 1
            n0 = torch.where(from1_0, s1 + ec[:, TYPE_EXIT], s0 + b00)
            n1 = torch.where(from1_1, s1 + b11, s0 + ec[:, TYPE_ENTER])
            prev[c, :, 0] = from1_0.long()
            prev[c, :, 1] = from1_1.long()
            edge_t[c, :, 0, 0] = p00.long()
            edge_t[c, :, 1, 0] = TYPE_EXIT
            edge_t[c, :, 0, 1] = TYPE_ENTER
            edge_t[c, :, 1, 1] = TYPE_FULL + p11.long()
            s0, s1 = n0, n1
        # the state after the last cell is 0; walk back from it
        state = torch.zeros(M, dtype=torch.long, device=x.device)
        zl_of_cell = torch.zeros(N, M, dtype=torch.long, device=x.device)
        type_of_cell = torch.zeros(N, M, dtype=torch.long, device=x.device)
        for c in range(N - 1, -1, -1):
            zl = prev[c, rows, state]
            type_of_cell[c] = edge_t[c, rows, zl, state]
            zl_of_cell[c] = zl
            state = zl
        signs = torch.zeros(M, N + 1, dtype=torch.bool, device=x.device)
        signs[:, :N] = zl_of_cell.t().bool()
        types = type_of_cell.t()
        pair = (types == TYPE_HIDDEN_WALL) | (types == TYPE_HIDDEN_GAP)
    return signs.reshape(*lead, N + 1), pair.reshape(*lead, N)


class GrammarHead(nn.Module):
    """Shared 6 x 4 linear score per type (24 parameters); see the module docstring."""

    def __init__(self, kappa: float = GRAMMAR_KAPPA):
        super().__init__()
        w = torch.zeros(N_TYPES, 4)
        w[TYPE_HIDDEN_WALL, 2] = 1.0  # pair logit
        w[TYPE_HIDDEN_GAP, 2] = 1.0
        w[TYPE_FULL, 1] = 1.0  # right boundary inside: full, gap, enter
        w[TYPE_HIDDEN_GAP, 1] = 1.0
        w[TYPE_ENTER, 1] = 1.0
        # bias: the pair bit wins over the plain cell iff pair logit > -ln 3, i.e. sigmoid > 1/4
        w[TYPE_HIDDEN_WALL, 3] = math.log(3.0)
        w[TYPE_HIDDEN_GAP, 3] = math.log(3.0)
        w[TYPE_ENTER, 3] = -float(kappa)  # a change costs kappa (enter and exit)
        w[TYPE_EXIT, 3] = -float(kappa)
        self.weight = nn.Parameter(w)

    def forward(self, sign_logits: torch.Tensor, pair_logits: torch.Tensor) -> torch.Tensor:
        """Scores (..., 128, 6) from head A's ``sign_logits`` (..., 128; z_0 ignored) and ``pair_logits`` (..., 128)."""
        zero = torch.zeros_like(sign_logits[..., :1])
        sl = torch.cat([zero, sign_logits[..., 1:], zero], dim=-1)  # logits of z_0 .. z_128, z_0 and z_128 as 0
        left, right = sl[..., :-1], sl[..., 1:]
        w = self.weight
        return (left.unsqueeze(-1) * w[:, 0] + right.unsqueeze(-1) * w[:, 1]
                + pair_logits.unsqueeze(-1) * w[:, 2] + w[:, 3])


class ContextHead(nn.Module):
    """Conv1d stack over the trunk samples of a ray; scores (..., 128, 6) from features (..., 32, 64)."""

    def __init__(self, c_in: int = CONTEXT_CHANNELS, hidden: int = CONTEXT_HIDDEN, samples: int = CONTEXT_SAMPLES):
        super().__init__()
        self.samples = samples
        self.conv1 = nn.Conv1d(c_in, hidden, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(hidden, 2 * N_TYPES, kernel_size=1)
        nn.init.zeros_(self.conv3.weight)
        nn.init.zeros_(self.conv3.bias)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        lead = feats.shape[:-2]
        x = feats.reshape(-1, feats.shape[-2], feats.shape[-1])
        y = self.conv3(F.relu(self.conv2(F.relu(self.conv1(x)))))  # (M, 12, samples)
        y = y.permute(0, 2, 1).reshape(-1, self.samples, 2, N_TYPES)  # [m, i, t] = channel i * 6 + t
        return y.reshape(*lead, 2 * self.samples, N_TYPES)  # cell 2m + i


N_OFFSETS: int = 2  # raw offsets per cell (head A's off_raw)


class ContextOffsetHead(ContextHead):
    """``ContextHead`` with two raw offsets per cell (F3c-5): the last layer has 16 channels per sample; channel
    ``i * 8 + k`` of sample ``m`` is, for cell ``2m + i``, the score of type ``k`` (k < 6) or the raw offset ``k - 6``
    (k = 6, 7). Everything else as ``ContextHead``, including the zero-initialized last layer.

    ``forward(feats)`` returns ``(scores (..., 128, 6), off_raw (..., 128, 2))``; ``offsets_from_raw`` of head A gives
    the offsets in cell units.
    """

    def __init__(self, c_in: int = CONTEXT_CHANNELS, hidden: int = CONTEXT_HIDDEN, samples: int = CONTEXT_SAMPLES):
        super().__init__(c_in=c_in, hidden=hidden, samples=samples)
        self.per_cell = N_TYPES + N_OFFSETS
        self.conv3 = nn.Conv1d(hidden, 2 * self.per_cell, kernel_size=1)
        nn.init.zeros_(self.conv3.weight)
        nn.init.zeros_(self.conv3.bias)

    def forward(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lead = feats.shape[:-2]
        x = feats.reshape(-1, feats.shape[-2], feats.shape[-1])
        y = self.conv3(F.relu(self.conv2(F.relu(self.conv1(x)))))  # (M, 16, samples)
        y = y.permute(0, 2, 1).reshape(-1, self.samples, 2, self.per_cell)  # [m, i, k] = channel i * 8 + k
        scores = y[..., :N_TYPES].reshape(-1, 2 * self.samples, N_TYPES)
        off_raw = y[..., N_TYPES:].reshape(-1, 2 * self.samples, N_OFFSETS)
        return scores.reshape(*lead, 2 * self.samples, N_TYPES), off_raw.reshape(*lead, 2 * self.samples, N_OFFSETS)


def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
