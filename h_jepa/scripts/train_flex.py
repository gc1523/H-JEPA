#!/usr/bin/env python
"""Train the segment predictor (flex_model.py) on cached latents.

  --mode flex    segment lengths drawn uniformly from {unit, 2 unit, ..., max_len}
  --mode fixed   every segment is fixed_len steps long, as in the released model

Each sample is 3 consecutive segments of one episode, trained with teacher forcing like the
released level 3. Optimiser settings follow the released config; 46,000 steps of 128 samples is
about the released FourRoom model's number of updates.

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
from flex_model import HISTORY, SegmentPredictor, save_model, segment_actions, time_ratio_loss  # noqa: E402


class SegmentSampler:
    """Random runs of HISTORY consecutive segments, drawn on the GPU."""

    def __init__(self, cache: dict, unit: int, max_len: int, fixed_len: int | None, device: str = "cuda"):
        self.latents, self.actions = cache["latents"].to(device), cache["actions"].to(device)
        self.ep_len, self.ep_offset = cache["ep_len"].to(device), cache["ep_offset"].to(device)
        self.unit, self.max_len, self.fixed_len = unit, max_len, fixed_len
        if int(self.ep_len.min()) <= HISTORY * max_len:
            raise ValueError(f"episodes must be longer than {HISTORY} x {max_len} steps")

    def sample(self, batch: int, generator: torch.Generator):
        device = self.latents.device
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
        return self.latents[starts], self.latents[ends], segment_actions(self.actions, starts, self.max_len), lengths


@torch.no_grad()
def validate(model, sampler: SegmentSampler, batches: int = 40) -> dict:
    model.eval()
    generator = torch.Generator(sampler.latents.device).manual_seed(0)
    error = copy = time_loss = 0.0
    for _ in range(batches):
        z, target, actions, lengths = sampler.sample(512, generator)
        pred, score = model(z, actions, lengths)
        error += (pred.float() - target).square().mean().item() / batches
        copy += (z - target).square().mean().item() / batches
        time_loss += time_ratio_loss(score.float(), lengths).item() / batches
    model.train()
    return {"val_mse": error, "val_mse_no_motion": copy, "val_time": time_loss}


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
    parser.add_argument("--time-shapes-code", action="store_true",
                        help="let the time loss also train the macro-action encoder")
    args = parser.parse_args()
    if args.max_len % args.unit or args.fixed_len % args.unit or args.fixed_len > args.max_len:
        raise ValueError("max-len and fixed-len must be multiples of unit, and fixed-len <= max-len")
    if (args.out / "model.pt").exists():
        print(f"{args.out}/model.pt exists, nothing to do")
        return
    args.out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    generator = torch.Generator("cuda").manual_seed(args.seed)
    fixed_len = args.fixed_len if args.mode == "fixed" else None
    train_cache = torch.load(args.train, weights_only=True)
    train = SegmentSampler(train_cache, args.unit, args.max_len, fixed_len)
    val_cache = torch.load(args.val, weights_only=True)
    # Both kinds of model are validated on their own lengths and on the released fixed length.
    val_sets = {"own": SegmentSampler(val_cache, args.unit, args.max_len, fixed_len),
                "fixed": SegmentSampler(val_cache, args.unit, args.max_len, args.fixed_len)}

    model = SegmentPredictor(train.latents.size(1), train.actions.size(1), args.max_len,
                             time_shapes_code=args.time_shapes_code).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    warmup = max(1, args.steps // 100)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (
        (step + 1) / warmup if step < warmup
        else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))))

    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    log, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        z, target, actions, lengths = train.sample(args.batch, generator)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, score = model(z, actions, lengths)
        loss_pred = (pred.float() - target).square().mean()
        loss_time = time_ratio_loss(score.float(), lengths)
        # With one fixed length there are no ratios to learn.
        loss = loss_pred + (0.0 if fixed_len else args.time_weight) * loss_time
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step % max(1, args.steps // 20) == 0 or step == 200:
            row = {"step": step, "train_mse": loss_pred.item(), "train_time": loss_time.item(),
                   "steps_per_s": step / (time.time() - t0)}
            for name, sampler in val_sets.items():
                row.update({f"{name}_{k}": v for k, v in validate(model, sampler).items()})
            if not all(v == v for v in row.values()):
                raise ValueError(f"NaN in {row}")
            log.append(row)
            print(json.dumps({k: round(v, 5) for k, v in row.items()}), flush=True)
            (args.out / "log.json").write_text(json.dumps({"settings": settings, "log": log}, indent=1))
    save_model(model, args.out / "model.pt", **settings)
    print(f"saved {args.out}/model.pt after {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
