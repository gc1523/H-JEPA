#!/usr/bin/env python
"""How well a flexible segment predictor's time-scores recover segment lengths on held-out episodes.

For random held-out segments of every trained length, the macro-action of the recorded actions is
scored against the ruler the planner uses (hierarchical_solver.py, segment_horizon / deadline_cost):
RULER_SEQUENCES random normal action sequences, seed 0, lasting one step of the level below the top.
The predicted duration is clamped to [one such step, max_len] as there. Reported per true length and
overall: the share within 5 env steps, the median relative error and the median prediction.

The ruler's length (env steps per step of the level below the top) is derived from the cache's
checkpoint: the model's unit (env steps per level-1 step) times the strides of levels 2 .. top-1.

Usage (from h_jepa/): python scripts/duration_check.py --val <val.pt> --models <dir> [<dir> ...]
         [--ckpt <object.ckpt>] [--json out.json]
Each dir holds model.pt of a model trained on that cache's checkpoint; fixed-length models are skipped.
Models of either time mode (train_flex.py --time-mode) are read through the same durations() call
the planner uses; an "absolute" model ignores the ruler's actions and only uses its length.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flex_model import load_model  # noqa: E402
from hierarchical_solver import RULER_SEQUENCES  # noqa: E402
from train_flex import SegmentSampler  # noqa: E402


def ruler_steps(ckpt: str, unit: int) -> int:
    model = torch.load(ckpt, map_location="cpu", weights_only=False)
    strides = [int(jepa.temporal_stride) for jepa in model.jepas[1:-1]]   # levels 2 .. top-1
    return unit * int(np.prod(strides))


@torch.no_grad()
def check(model, info: dict, cache: dict, ruler_len: int, samples: int, within: float) -> dict:
    unit, max_len = info["unit"], info["max_len"]
    ruler = torch.randn(RULER_SEQUENCES, ruler_len, cache["actions"].size(1),
                        generator=torch.Generator().manual_seed(0)).cuda()
    sampler = SegmentSampler(cache, unit, max_len, None)
    z, _, actions, lengths = sampler.sample(samples, torch.Generator("cuda").manual_seed(0))
    z, actions, lengths = z[:, 0], actions[:, :1], lengths[:, :1]       # first segment of each sample
    codes = model.macro_actions(actions, lengths)[:, 0]
    ratio = model.durations(z, codes, ruler)
    predicted = (ratio.clamp(1, max_len / ruler_len) * ruler_len).double().cpu().numpy()
    raw = (ratio * ruler_len).double().cpu().numpy()
    true = lengths[:, 0].double().cpu().numpy()

    def summary(mask):
        p, r, t = predicted[mask], raw[mask], true[mask]
        return {"n": int(mask.sum()), f"within_{within:g}": float(np.mean(np.abs(p - t) <= within)),
                "median_rel_error": float(np.median(np.abs(p / t - 1))),
                "median_predicted": float(np.median(p)),
                f"within_{within:g}_unclamped": float(np.mean(np.abs(r - t) <= within))}

    out = {"ruler_len": ruler_len, "time_mode": model.time_mode, "all": summary(np.ones_like(true, dtype=bool))}
    out["by_length"] = {int(n): summary(true == n) for n in np.unique(true)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--within", type=float, default=5.0, help="tolerance in env steps")
    parser.add_argument("--ckpt", help="checkpoint the cache was built from (default: as recorded in the cache)")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    cache = torch.load(args.val, weights_only=True)
    cache["latents"] = cache["latents"].float()
    results, ruler_len = {}, None
    for path in args.models:
        model, info = load_model(path / "model.pt")
        if info["mode"] == "fixed":
            print(f"{path}: fixed-length model, skipped")
            continue
        if ruler_len is None:
            ruler_len = ruler_steps(args.ckpt or cache["ckpt"], info["unit"])
        result = check(model, info, cache, ruler_len, args.samples, args.within)
        results[str(path)] = result
        a = result["all"]
        print(f"{path}: time mode {model.time_mode}, ruler {ruler_len} steps, within {args.within:g} steps {a[f'within_{args.within:g}']:.3f} "
              f"(unclamped {a[f'within_{args.within:g}_unclamped']:.3f}), median relative error "
              f"{a['median_rel_error']:.3f}")
        print("  by length (within / median prediction): " + ", ".join(
            f"{n}: {r[f'within_{args.within:g}']:.2f} / {r['median_predicted']:.1f}" for n, r in result["by_length"].items()))
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
