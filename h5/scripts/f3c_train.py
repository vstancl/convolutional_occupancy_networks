"""F3c-1 training: the two linear-chain CRF heads on the frozen head-A network (h5/ray_crf.py).

    cd ~/PhD/convonet && .venv/bin/python h5/scripts/f3c_train.py h5/configs/f3c_head_a_s0.yaml [--resume] [--max-it N] [--out-dir DIR]

Frozen: the encoder, the ray trunk and HeadAHead of the head-A checkpoint (eval mode, no gradients). Its state_dict hash
is taken at the start and at the end, and the run fails if it changed. Trained: ``GrammarHead`` and ``ContextHead``,
both on the same batches (data, ray sampling, batch and target as in ``train.py`` with target ``head_a``). Their
parameters are separate; the loss is the sum of the two mean NLLs per ray.

``frozen_target: occfrac_128`` (F3c-5) or ``hits_8`` (F3c-6): the frozen network is that checkpoint, and only
``ContextOffsetHead`` is trained, on its trunk features; its loss is the mean NLL per ray plus the L1 offset term of
``head_a_loss`` (weight 1). The batches and the targets are the head-A ones in all cases. Its tune.jsonl has ``tune_nll_context`` and
``tune_offset_l1`` (the mean over the masked offset slots of the tuning rays).

Files in out_dir:

- ``config.json``; ``log.jsonl``: every ``log_every`` iterations the two NLLs of the batch, lr, s/it, peak GiB;
- ``tune.jsonl``: every ``eval_every`` iterations and at ``max_it`` the two NLLs on the tuning shapes (val positions
  ``tune_first`` .. ``tune_first + tune_count - 1``, their fixed ``tune_rays`` rays of ``data.fixed_val_rays``, with the
  head-A targets of those rays). Not used in training;
- ``model_it{N}.pt`` (both heads' state_dicts, iteration, the head-A path and hash) every ``save_every`` and at max_it;
- ``model_last.pt`` (both heads, optimizer, iteration, RNG state), written at the same saves; used by ``--resume``;
- ``frozen.json``: the head-A hash at the start and at the end, and whether they agree.

Data as in ``train.py``: sample g of the run is drawn from ``SeedSequence([seed, 2, g])``, so a resumed run draws the
same batches. The heads are initialized after ``torch.manual_seed(seed)``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

H5_DIR = Path(__file__).resolve().parents[1]
if str(H5_DIR) not in sys.path:
    sys.path.insert(0, str(H5_DIR))

from _paths import add_external_paths  # noqa: E402

add_external_paths()

from data import DATA_ROOT, fixed_val_rays, head_a_targets, read_shape_axes, shape_ids  # noqa: E402
from eval_rays import deterministic_kernels, shape_points  # noqa: E402
from models import load_trained  # noqa: E402
from head_a import offsets_from_raw  # noqa: E402
from ray_crf import ContextHead, ContextOffsetHead, GrammarHead, crf_nll, n_params  # noqa: E402
from train import lr_at, make_loader, save_checkpoint  # noqa: E402

DEFAULTS: dict = {
    "target": None, "checkpoint": None, "out_dir": None, "seed": 0, "batch_size": 32, "n_rays": 512,
    "n_points": 10000, "noise": 0.001, "num_workers": 4, "lr": 0.001, "lr_steps": None, "max_it": 20000,
    "log_every": 50, "eval_every": 2000, "save_every": 10000, "tune_first": 200, "tune_count": 50, "tune_rays": 4096,
    "train_split": "train", "train_first": 0, "train_count": None, "val_split": "val", "frozen_target": "head_a",
}
REQUIRED_TARGET: str = "head_a"  # the batch target (targets of the training shapes)
FROZEN_TARGETS: tuple[str, ...] = ("head_a", "occfrac_128", "hits_8")  # head A (default), occfrac_128 (F3c-5), hits_8 (F3c-6)
# Training shapes must avoid val positions 0 .. 249 (evaluation 0-199, tuning 200-249) and every test split.
RESERVED_VAL_POSITIONS: int = 250
TEST_SPLITS: tuple[str, ...] = ("test", "test_aligned")


def train_shape_ids(cfg: dict) -> list[str]:
    """The training shape ids: ``train_count`` ids of ``train_split`` from position ``train_first`` (null count = to the
    end of the split). Refuses (ValueError) any id that is a val position 0 .. 249 or in a test split."""
    all_ids = shape_ids(cfg["train_split"], DATA_ROOT)
    first = int(cfg["train_first"])
    end = len(all_ids) if cfg["train_count"] is None else first + int(cfg["train_count"])
    if not 0 <= first < end <= len(all_ids):
        raise ValueError(f"train positions {first}..{end - 1} are outside {cfg['train_split']} ({len(all_ids)} shapes)")
    ids = all_ids[first:end]
    reserved = set(shape_ids(cfg["val_split"], DATA_ROOT)[:RESERVED_VAL_POSITIONS])
    for split in TEST_SPLITS:
        reserved |= set(shape_ids(split, DATA_ROOT))
    overlap = [s for s in ids if s in reserved]
    if overlap:
        raise ValueError(f"{len(overlap)} training shapes are val positions 0-{RESERVED_VAL_POSITIONS - 1} or in a test "
                         f"split, e.g. {overlap[:3]}; refusing to start")
    return ids


def load_config(path: Path, overrides: dict | None = None) -> dict:
    """The config file over ``DEFAULTS``, then ``overrides``. Unknown keys are errors."""
    own = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = set(own) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
    cfg = {**DEFAULTS, **own, **(overrides or {})}
    if cfg["target"] != REQUIRED_TARGET:
        raise ValueError(f"target must be {REQUIRED_TARGET!r}, got {cfg['target']!r}")
    if cfg["frozen_target"] not in FROZEN_TARGETS:
        raise ValueError(f"frozen_target must be one of {FROZEN_TARGETS}, got {cfg['frozen_target']!r}")
    for key in ("checkpoint", "out_dir"):
        if cfg[key] is None:
            raise ValueError(f"{key} must be set")
        cfg[key] = str(Path(cfg[key]).expanduser())
    for key in ("batch_size", "n_rays", "n_points", "log_every", "eval_every", "save_every", "max_it", "tune_count",
                "tune_rays"):
        if int(cfg[key]) <= 0:
            raise ValueError(f"{key} must be > 0")
    for step in cfg["lr_steps"] or []:
        if len(step) != 2 or int(step[0]) <= 0 or float(step[1]) <= 0:
            raise ValueError(f"lr_steps entries are [iteration > 0, lr > 0], got {step!r}")
    if int(cfg["train_first"]) < 0 or (cfg["train_count"] is not None and int(cfg["train_count"]) <= 0):
        raise ValueError("train_first must be >= 0 and train_count null or > 0")
    return cfg


def state_hash(module: torch.nn.Module) -> str:
    """SHA-256 of the names and bytes of a module's state_dict, in order."""
    h = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _json_line(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=float) + "\n")


def batch_nlls(model, grammar, context, inputs, ray_axis, ray_origin_uv, signs, pair):
    """Per-ray NLL of each head, ``(nll_grammar, nll_context)`` of shape (B, R). The frozen network runs without
    gradients; only the two heads have a graph."""
    with torch.no_grad():
        planes = model.encode(inputs)
        out, feats = model.decode_with_trunk(planes, ray_axis, ray_origin_uv)
    e_g = grammar(out["sign_logits"], out["pair_logits"])
    e_c = context(feats)
    return crf_nll(e_g, signs, pair), crf_nll(e_c, signs, pair)


def offset_l1_sum(off_raw: torch.Tensor, offsets: torch.Tensor, offset_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum of the L1 offset errors (cell units) over the masked slots, and the number of masked slots. The same terms as
    ``losses.head_a_loss``'s L_off: ``offsets_from_raw(off_raw)`` against ``offsets``."""
    off = offsets_from_raw(off_raw)
    m = offset_mask.to(off.dtype)
    return ((off - offsets.to(off.dtype)).abs() * m).sum(), m.sum()


def offset_batch(model, context, inputs, ray_axis, ray_origin_uv, signs, pair, offsets, offset_mask):
    """F3c-5: per-ray NLL of ``ContextOffsetHead`` on the frozen occfrac trunk, and the offset sum and count of the batch.
    The frozen network runs without gradients."""
    with torch.no_grad():
        planes = model.encode(inputs)
        _out, feats = model.decode_with_trunk(planes, ray_axis, ray_origin_uv)
    e, off_raw = context(feats)
    l1_sum, l1_n = offset_l1_sum(off_raw, offsets, offset_mask)
    return crf_nll(e, signs, pair), l1_sum, l1_n


@torch.no_grad()
def tuning_nlls(model, grammar, context, cfg: dict, device: torch.device) -> dict:
    """Mean NLL per ray of each head over the tuning shapes and their fixed rays, with the head-A targets of those rays.
    For the occfrac frozen target: the NLL of the context head and the mean offset L1 (``tune_offset_l1``)."""
    offset_run = cfg["frozen_target"] != REQUIRED_TARGET
    ids = shape_ids(cfg["val_split"], DATA_ROOT)
    total = np.zeros(3)  # grammar NLL, context NLL, offset L1 sum (offset runs: the grammar entry stays 0)
    n_rays, n_off = 0, 0
    first, count = int(cfg["tune_first"]), int(cfg["tune_count"])
    for i in range(first, first + count):
        ray_axis, ray_index, uv = fixed_val_rays(i, n=int(cfg["tune_rays"]), split=cfg["val_split"], root=DATA_ROOT)
        tgt = head_a_targets(read_shape_axes(DATA_ROOT / "csg" / ids[i]), ray_axis, ray_index)
        with deterministic_kernels():
            inputs = torch.as_tensor(shape_points(ids[i], DATA_ROOT), device=device)[None]
            axis_t = torch.as_tensor(ray_axis, device=device)[None]
            uv_t = torch.as_tensor(uv, device=device)[None]
            signs_t = torch.as_tensor(tgt["signs"], device=device)[None]
            pair_t = torch.as_tensor(tgt["pair"], device=device)[None]
            if offset_run:
                nll_c, l1_sum, l1_n = offset_batch(
                    model, context, inputs, axis_t, uv_t, signs_t, pair_t,
                    torch.as_tensor(tgt["offsets"], device=device)[None],
                    torch.as_tensor(tgt["offset_mask"], device=device)[None])
                total += [0.0, float(nll_c.sum()), float(l1_sum)]
                n_off += int(l1_n)
                n_rays += nll_c.numel()
                continue
            nll_g, nll_c = batch_nlls(model, grammar, context, inputs, axis_t, uv_t, signs_t, pair_t)
        total += [float(nll_g.sum()), float(nll_c.sum()), 0.0]
        n_rays += nll_g.numel()
    if offset_run:
        return {"tune_nll_context": total[1] / n_rays, "tune_offset_l1": total[2] / max(n_off, 1), "tune_rays": n_rays,
                "tune_shapes": count}
    return {"tune_nll_grammar": total[0] / n_rays, "tune_nll_context": total[1] / n_rays, "tune_rays": n_rays,
            "tune_shapes": count}


def save_all(out: Path, iteration: int, grammar, context, opt, cfg: dict, frozen_hash: str) -> None:
    """model_it{N}.pt (the heads) and model_last.pt (the heads with optimizer and RNG, for --resume)."""
    heads = {"iteration": iteration, "grammar": None if grammar is None else grammar.state_dict(),
             "context": context.state_dict(), "frozen_target": cfg["frozen_target"],
             "head_a_checkpoint": cfg["checkpoint"], "head_a_sha256": frozen_hash, "config": cfg}
    torch.save(heads, out / f"model_it{iteration}.pt")
    save_checkpoint(out / "model_last.pt", {**heads, "optimizer": opt.state_dict(), "rng_cpu": torch.get_rng_state()})


def run(cfg: dict, resume: bool = False, device: torch.device | None = None) -> dict:
    """Train the two heads according to ``cfg``. Returns ``{"iteration", "frozen_unchanged", "peak_gib"}``."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shapes = train_shape_ids(cfg)  # refuses before anything is written
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log_path, tune_path = out / "log.jsonl", out / "tune.jsonl"
    if not resume and (log_path.exists() or (out / "model_last.pt").exists()):
        raise FileExistsError(f"{out} already holds a run; use --resume or another out_dir")

    offset_run = cfg["frozen_target"] != REQUIRED_TARGET
    model, head_blob = load_trained(Path(cfg["checkpoint"]), device, target=cfg["frozen_target"])
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    frozen_start = state_hash(model)

    torch.manual_seed(int(cfg["seed"]))
    grammar = None if offset_run else GrammarHead().to(device)
    context = (ContextOffsetHead() if offset_run else ContextHead()).to(device)
    trained = list(context.parameters()) if offset_run else list(grammar.parameters()) + list(context.parameters())
    opt = torch.optim.Adam(trained, lr=float(cfg["lr"]))
    iteration = 0
    if resume:
        blob = torch.load(out / "model_last.pt", map_location=device, weights_only=False)
        if blob["head_a_sha256"] != frozen_start:
            raise RuntimeError("the frozen checkpoint differs from the one this run was started with")
        if not offset_run:
            grammar.load_state_dict(blob["grammar"])
        context.load_state_dict(blob["context"])
        opt.load_state_dict(blob["optimizer"])
        iteration = int(blob["iteration"])
        torch.set_rng_state(blob["rng_cpu"].cpu())
        (out / f"config_resumed_at_{iteration}.json").write_text(json.dumps(cfg, indent=1, default=str), encoding="utf-8")
    else:
        info = {**cfg, "head_a_iteration": int(head_blob["iteration"]), "head_a_sha256": frozen_start,
                "heads": ["context"] if offset_run else ["grammar", "context"],
                "grammar_params": 0 if grammar is None else n_params(grammar), "context_params": n_params(context)}
        (out / "config.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")

    max_it, B = int(cfg["max_it"]), int(cfg["batch_size"])
    if iteration >= max_it:
        return {"iteration": iteration, "frozen_unchanged": None, "peak_gib": None}
    loader = make_loader(cfg, shapes, iteration * B, max_it * B)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    window_t, window_n = time.perf_counter(), 0
    for batch in loader:
        inputs = batch["inputs"].to(device, non_blocking=True)
        ray_axis = batch["ray_axis"].to(device, non_blocking=True)
        ray_origin_uv = batch["ray_origin_uv"].to(device, non_blocking=True)
        signs = batch["signs"].to(device, non_blocking=True)
        pair = batch["pair"].to(device, non_blocking=True)
        lr_now = lr_at(cfg["lr"], cfg["lr_steps"], iteration + 1)  # from the iteration counter: resume-safe
        for group in opt.param_groups:
            group["lr"] = lr_now
        if offset_run:
            nll_c, l1_sum, l1_n = offset_batch(model, context, inputs, ray_axis, ray_origin_uv, signs, pair,
                                               batch["offsets"].to(device, non_blocking=True),
                                               batch["offset_mask"].to(device, non_blocking=True))
            off_term = l1_sum / l1_n.clamp_min(1.0)  # weight 1, as head_a_loss's L_off
            loss = nll_c.mean() + off_term
        else:
            nll_g, nll_c = batch_nlls(model, grammar, context, inputs, ray_axis, ray_origin_uv, signs, pair)
            loss = nll_g.mean() + nll_c.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        iteration += 1
        window_n += 1
        if iteration % int(cfg["log_every"]) == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            now = time.perf_counter()
            if offset_run:
                fields = {"nll_context": float(nll_c.detach().mean()), "offset_l1": float(off_term.detach())}
            else:
                fields = {"nll_grammar": float(nll_g.detach().mean()), "nll_context": float(nll_c.detach().mean())}
            _json_line(log_path, {
                "iteration": iteration, **fields,
                "lr": lr_now, "s_per_it": (now - window_t) / window_n,
                "peak_gib": (torch.cuda.max_memory_allocated(device) / 2**30) if device.type == "cuda" else None})
            window_t, window_n = now, 0
        if iteration % int(cfg["eval_every"]) == 0 or iteration == max_it:
            t_eval = time.perf_counter()
            rec = tuning_nlls(model, grammar, context, cfg, device)
            _json_line(tune_path, {"iteration": iteration, **rec, "tune_seconds": time.perf_counter() - t_eval})
            window_t, window_n = time.perf_counter(), 0  # evaluation time is not training time
        if iteration % int(cfg["save_every"]) == 0 or iteration == max_it:
            save_all(out, iteration, grammar, context, opt, cfg, frozen_start)
            window_t, window_n = time.perf_counter(), 0

    frozen_end = state_hash(model)
    grads_none = all(p.grad is None for p in model.parameters())
    unchanged = frozen_end == frozen_start and grads_none
    (out / "frozen.json").write_text(json.dumps({
        "head_a_checkpoint": cfg["checkpoint"], "sha256_start": frozen_start, "sha256_end": frozen_end,
        "unchanged": frozen_end == frozen_start, "no_gradients": grads_none}, indent=1), encoding="utf-8")
    if not unchanged:
        raise RuntimeError("the frozen head-A network changed during the run")
    peak = (torch.cuda.max_memory_allocated(device) / 2**30) if device.type == "cuda" else None
    return {"iteration": iteration, "frozen_unchanged": unchanged, "peak_gib": peak}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-it", type=int, default=None)
    p.add_argument("--out-dir", type=str, default=None)
    args = p.parse_args(argv)
    overrides = {}
    if args.max_it is not None:
        overrides["max_it"] = args.max_it
    if args.out_dir is not None:
        overrides["out_dir"] = args.out_dir
    cfg = load_config(args.config, overrides)
    res = run(cfg, resume=args.resume)
    print(f"done: iteration {res['iteration']}, frozen head A unchanged: {res['frozen_unchanged']}, "
          f"peak GiB {res['peak_gib']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
