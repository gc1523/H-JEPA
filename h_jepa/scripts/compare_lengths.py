#!/usr/bin/env python
"""Prediction error of every trained segment predictor at every segment length, on held-out
episodes: one segment predicted from its start state alone (as in segment_test.py), averaged over
all start points that are a multiple of the unit.

Usage (from h_jepa/): python scripts/compare_lengths.py <flex_heldout dir> [--json out.json]
The dir holds seed*/val.pt and seed*/<run>_s<seed>/model.pt.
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
from segment_test import error_table  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    out = {}
    for seed_dir in sorted(args.root.glob("seed*")):
        cache = torch.load(seed_dir / "val.pt", weights_only=True)
        for path in sorted(seed_dir.glob("*_s*/model.pt")):
            model, info = load_model(path)
            unit = info["unit"]
            table = error_table(model, cache, unit)
            if info["mode"] == "fixed":   # a fixed model is only scored at its own length
                table[..., [k for k in range(table.shape[-1]) if (k + 1) * unit != info["fixed_len"]]] = np.inf
            errors = {}
            for k in range(table.shape[-1]):
                values = table[..., k][np.isfinite(table[..., k])]
                if values.size:
                    errors[(k + 1) * unit] = float(values.mean())
            out.setdefault(seed_dir.name, {})[path.parent.name] = errors
        z = cache["latents"].view(len(cache["ep_len"]), -1, cache["latents"].size(1))
        out[seed_dir.name]["no_motion"] = {n: float((z[:, n:] - z[:, :-n]).square().mean()) for n in range(5, 45, 5)}

    lengths = (5, 10, 20, 30, 40)
    for seed, runs in out.items():
        print(f"{seed}: mean error by segment length (steps)")
        print("  " + "run".ljust(12) + "".join(f"{n:>9d}" for n in lengths))
        for run, errors in runs.items():
            print("  " + run.ljust(12) + "".join(f"{errors[n]:9.4f}" if n in errors else " " * 9 for n in lengths))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
