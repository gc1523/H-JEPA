#!/usr/bin/env python
"""Write prior.pt next to trained segment predictors: the macro-actions of random recorded segments
(of the lengths the model was trained on). The planner starts its search from their mean and spread
and clips to their range, as it does with the queue stored in the released models.

Usage (from h_jepa/): python scripts/add_action_prior.py --cache <cache.pt> --models <dir> [<dir> ...]
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flex_model import load_model  # noqa: E402
from train_flex import SegmentSampler  # noqa: E402

SIZE = 4000   # queue size of the released FourRoom and AntMaze models (action_encoder.queue_size)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    cache = torch.load(args.cache, weights_only=True)
    for path in args.models:
        model, info = load_model(path / "model.pt")
        sampler = SegmentSampler(cache, info["unit"], info["max_len"], info["fixed_len"] if info["mode"] == "fixed" else None)
        _, _, actions, lengths = sampler.sample(SIZE, torch.Generator("cuda").manual_seed(0))
        actions, lengths = actions[:, :1], lengths[:, :1]
        prior = model.macro_actions(actions, lengths)[:, 0].float().cpu()
        torch.save(prior, path / "prior.pt")
        print(f"{path}: {tuple(prior.shape)}, std {[round(x, 2) for x in prior.std(0).tolist()]}")


if __name__ == "__main__":
    main()
