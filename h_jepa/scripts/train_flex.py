#!/usr/bin/env python
"""Train the segment predictor (flex_model.py) on cached latents.

  --mode flex    segment lengths drawn uniformly from {unit, 2 unit, ..., max_len}
  --mode fixed   every segment is fixed_len steps long, as in the released model

--time-mode (flex only) picks what the time head learns: "ratio" (default) log duration ratios
between the segments of a sample, with no unit; "absolute" the log duration in env steps, with the
head's output bias started at the mean log length the sampler draws.

Each sample is 3 consecutive segments of one episode, trained with teacher forcing like the
released level 3. Optimiser settings follow the released config; 46,000 steps of 128 samples is
about the released FourRoom model's number of updates. Episodes too short for 3 segments of the
longest length are left out.

Memory: by default the whole cache sits on the GPU. A float16 cache (cache_latents.py --dtype)
halves that; --latents-on cpu keeps the latents in host memory and gathers each batch there.

Usage (from h_jepa/): python scripts/train_flex.py --train <cache.pt> --val <cache.pt> --out <dir> --mode flex --seed 0
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flex_model import (HISTORY, TIME_MODES, SegmentPredictor, save_model, segment_actions,  # noqa: E402
                        time_loss, time_ratio_loss)


class SegmentSampler:
    """Random runs of HISTORY consecutive segments, drawn on the GPU. The latents may be kept on
    another device (latents_device); batches are gathered there and returned as float32 on device."""

    def __init__(self, cache: dict, unit: int, max_len: int, fixed_len: int | None, device: str = "cuda",
                 latents_device: str | None = None):
        self.device = torch.device(device)
        self.latents = cache["latents"].to(latents_device or device)
        self.actions = cache["actions"].to(device)
        ep_len, ep_offset = cache["ep_len"], cache["ep_offset"]
        long_enough = ep_len > HISTORY * max_len
        if not long_enough.any():
            raise ValueError(f"episodes must be longer than {HISTORY} x {max_len} steps")
        if not long_enough.all():
            print(f"left out {int((~long_enough).sum())} of {len(ep_len)} episodes shorter than "
                  f"{HISTORY} x {max_len} + 1 steps", flush=True)
            ep_len, ep_offset = ep_len[long_enough], ep_offset[long_enough]
        self.ep_len, self.ep_offset = ep_len.to(device), ep_offset.to(device)
        self.unit, self.max_len, self.fixed_len = unit, max_len, fixed_len

    def states(self, rows: torch.Tensor) -> torch.Tensor:
        """Latents at the given (device) row indices, as float32 on the sampler's device."""
        if self.latents.device == rows.device:
            return self.latents[rows].float()
        return self.latents[rows.to(self.latents.device)].to(self.device).float()

    def sample(self, batch: int, generator: torch.Generator):
        device = self.device
        if self.fixed_len:
            lengths = torch.full((batch, HISTORY), self.fixed_len, device=device)
        else:
            lengths = self.unit * torch.randint(1, self.max_len // self.unit + 1, (batch, HISTORY),
                                                device=device, generator=generator)
        episode = torch.randint(0, len(self.ep_len), (batch,), device=device, generator=generator)
        # Last usable row of an episode of n states is n - 1.
        room = self.ep_len[episode] - lengths.sum(1)
        first = (torch.rand(batch, device=device, generator=generator) * room).long()
        ends = (self.ep_offset[episode] + first)[:, None] + lengths.cumsum(1)
        starts = ends - lengths
        return self.states(starts), self.states(ends), segment_actions(self.actions, starts, self.max_len), lengths


def drop_shared_episodes(train: dict, val: dict) -> dict:
    """The training cache without the episodes that are also in the validation cache (same actions
    throughout). The released FourRoom validation file repeats episodes of the training file."""
    def keys(cache):
        actions = cache["actions"].numpy()
        return [actions[o:o + n].tobytes() for o, n in zip(cache["ep_offset"].tolist(), cache["ep_len"].tolist())]

    held_out = set(keys(val))
    keep = torch.tensor([key not in held_out for key in keys(train)])
    print(f"dropped {int((~keep).sum())} of {len(keep)} training episodes that are also validation episodes", flush=True)
    return {**train, "ep_len": train["ep_len"][keep], "ep_offset": train["ep_offset"][keep]}


class LengthBalance:
    """Weights that give every segment length the same share of the prediction loss.

    Errors grow with length, so in a plain mean the longest segments dominate the gradient. This
    keeps a running mean of the error at each length and weights a sample by (mean over lengths) /
    (its length's mean): every length then contributes the same on average, and the loss keeps the
    size of the plain mean. It amounts to minimising each length's error relative to its own size.
    """

    def __init__(self, unit: int, max_len: int, device: str, decay: float = 0.99):
        self.unit, self.decay = unit, decay
        self.mean = torch.zeros(max_len // unit, device=device)
        self.seen = torch.zeros(max_len // unit, dtype=torch.bool, device=device)

    @torch.no_grad()
    def weights(self, error: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """error, lengths (B, T) -> per-sample weights (B, T), after updating the running means."""
        bins = (lengths // self.unit - 1).flatten()
        counts = torch.bincount(bins, minlength=len(self.mean)).float()
        sums = torch.zeros_like(self.mean).scatter_add_(0, bins, error.flatten())
        present = counts > 0
        batch_mean = sums / counts.clamp(min=1)
        first = present & ~self.seen
        self.mean[first] = batch_mean[first]
        later = present & self.seen & ~first
        self.mean[later] = self.decay * self.mean[later] + (1 - self.decay) * batch_mean[later]
        self.seen |= present
        return (self.mean[self.seen].mean() / self.mean[bins]).view_as(error)


@torch.no_grad()
def validate(model, sampler: SegmentSampler, batches: int = 40) -> dict:
    model.eval()
    generator = torch.Generator(sampler.device).manual_seed(0)
    error = copy = duration = ratio = 0.0
    for _ in range(batches):
        z, target, actions, lengths = sampler.sample(512, generator)
        pred, score = model(z, actions, lengths)
        error += (pred.float() - target).square().mean().item() / batches
        copy += (z - target).square().mean().item() / batches
        duration += time_loss(score.float(), lengths, model.time_mode).item() / batches
        ratio += time_ratio_loss(score.float(), lengths).item() / batches
    model.train()
    out = {"val_mse": error, "val_mse_no_motion": copy, "val_time": duration}
    if model.time_mode != "ratio":   # the ratio part as well, comparable across time modes
        out["val_time_ratio"] = ratio
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("flex", "fixed"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--unit", type=int, default=5, help="segment lengths are multiples of this")
    parser.add_argument("--max-len", type=int, default=40)
    parser.add_argument("--fixed-len", type=int, default=20)
    parser.add_argument("--steps", type=int, default=46000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--time-weight", type=float, default=1.0)
    parser.add_argument("--macro-dim", type=int, default=4, help="numbers summarising a segment's actions")
    parser.add_argument("--depth", type=int, default=4, help="transformer layers in the predictor")
    parser.add_argument("--heads", type=int, default=8, help="attention heads in the predictor")
    parser.add_argument("--mlp-dim", type=int, default=1024, help="feed-forward size of the predictor's layers")
    parser.add_argument("--width", type=int, help="predictor width (default: the latent size)")
    parser.add_argument("--latents-on", choices=("cuda", "cpu"), default="cuda",
                        help="where the cached latents are kept during training")
    parser.add_argument("--length-balance", action="store_true",
                        help="weight the prediction loss so every segment length counts equally")
    parser.add_argument("--time-shapes-code", action="store_true",
                        help="let the time loss also train the macro-action encoder")
    parser.add_argument("--time-mode", choices=TIME_MODES, default="ratio",
                        help="time head target: log duration ratios within a sample (ratio) or log env steps (absolute)")
    args = parser.parse_args()
    if args.max_len % args.unit or args.fixed_len % args.unit or args.fixed_len > args.max_len:
        raise ValueError("max-len and fixed-len must be multiples of unit, and fixed-len <= max-len")
    if args.mode == "fixed" and args.time_mode != "ratio":
        raise ValueError("--time-mode only applies to --mode flex (a fixed-length model's time head is not trained)")
    if (args.out / "model.pt").exists():
        print(f"{args.out}/model.pt exists, nothing to do")
        return
    args.out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    generator = torch.Generator("cuda").manual_seed(args.seed)
    fixed_len = args.fixed_len if args.mode == "fixed" else None
    train_cache = torch.load(args.train, weights_only=True)
    val_cache = torch.load(args.val, weights_only=True)
    print(f"train latents {tuple(train_cache['latents'].shape)} {train_cache['latents'].dtype}, "
          f"kept on {args.latents_on}", flush=True)
    train = SegmentSampler(drop_shared_episodes(train_cache, val_cache), args.unit, args.max_len, fixed_len,
                           latents_device=args.latents_on)
    # Both kinds of model are validated on their own lengths and on the released fixed length.
    val_sets = {"own": SegmentSampler(val_cache, args.unit, args.max_len, fixed_len),
                "fixed": SegmentSampler(val_cache, args.unit, args.max_len, args.fixed_len)}
    del train_cache, val_cache   # the samplers hold what is needed

    model = SegmentPredictor(train.latents.size(1), train.actions.size(1), args.max_len, macro_dim=args.macro_dim,
                             depth=args.depth, heads=args.heads, mlp_dim=args.mlp_dim, width=args.width,
                             time_shapes_code=args.time_shapes_code, time_mode=args.time_mode).cuda()
    if args.time_mode == "absolute":
        # Start from the mean log length of the sampled segments, as the ratio loss has no offset to learn.
        with torch.no_grad():
            model.time_head[-1].bias.fill_(torch.arange(args.unit, args.max_len + 1, args.unit).double().log().mean().item())
    print(f"predictor parameters {sum(p.numel() for p in model.parameters())}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    warmup = max(1, args.steps // 100)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (
        (step + 1) / warmup if step < warmup
        else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))))

    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    balance = LengthBalance(args.unit, args.max_len, "cuda") if args.length_balance and not fixed_len else None
    log, t0, val_seconds = [], time.time(), 0.0
    for step in range(1, args.steps + 1):
        z, target, actions, lengths = train.sample(args.batch, generator)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, score = model(z, actions, lengths)
        error = (pred.float() - target).square().mean(-1)  # (B, T)
        loss_pred = error.mean()                            # logged unweighted
        fit = loss_pred if balance is None else (error * balance.weights(error.detach(), lengths)).mean()
        loss_time = time_loss(score.float(), lengths, args.time_mode)
        # With one fixed length there are no ratios to learn.
        loss = fit + (0.0 if fixed_len else args.time_weight) * loss_time
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step % max(1, args.steps // 20) == 0 or step == 200:
            row = {"step": step, "train_mse": loss_pred.item(), "train_time": loss_time.item(),
                   "steps_per_s": step / (time.time() - t0)}
            if args.time_mode != "ratio":
                row["train_time_ratio"] = time_ratio_loss(score.float(), lengths).item()
            # Training alone, without the time spent validating (for planning compute budgets).
            row["train_steps_per_s"] = step / (time.time() - t0 - val_seconds)
            if balance is not None:   # running mean error per length, in steps
                row.update({f"train_mse_{(k + 1) * args.unit}": v for k, v in enumerate(balance.mean.tolist())})
            v0 = time.time()
            for name, sampler in val_sets.items():
                row.update({f"{name}_{k}": v for k, v in validate(model, sampler).items()})
            val_seconds += time.time() - v0
            if not all(v == v for v in row.values()):
                raise ValueError(f"NaN in {row}")
            log.append(row)
            print(json.dumps({k: round(v, 5) for k, v in row.items()}), flush=True)
            (args.out / "log.json").write_text(json.dumps({"settings": settings, "log": log}, indent=1))
    save_model(model, args.out / "model.pt", **settings)
    print(f"saved {args.out}/model.pt after {time.time() - t0:.0f} s, "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
