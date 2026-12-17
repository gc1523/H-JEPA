#!/usr/bin/env python
"""Summarise the FourRoom speed-shift runs of run_hold_experiments.sh against the 1x baseline.

Per variant, pooled over model seeds and tasks:
  success    success rate, the paired difference from the baseline with a 95% bootstrap interval
             over tasks (a task's seeds are resampled together), and an exact McNemar test;
  time       median of (steps to success x speed factor) / (baseline steps), on tasks both solve:
             1 = the agent travels as efficiently as at training speed, whatever its speed;
  move       distance moved per planner call / (baseline distance x speed factor): 1 = the agent
             uses all of its changed speed;
  L1 error   median error of the level-1 plan's predicted state 10 steps ahead (Euclidean, level-2
             latent), over all calls where level 1 follows a level-2 subgoal;
  compute    rollout steps per episode relative to the baseline. Episodes allow a different
             number of planner calls at each speed, so it is also given per planner call.

Usage: python h_jepa/scripts/analyse_speed_sweep.py <OUT>/fourroom [--json out.json]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_runs import load_run
from scipy.stats import binomtest

TRAINING_SPEED = 2.5


def load_variant(variant_dir: Path) -> dict:
    """{'factor', 'tasks': {(seed, task): outcome}, 'move': per call, 'l1_error': per call}"""
    tasks, move, l1_error, factors = {}, [], [], set()
    for run_dir in sorted(variant_dir.glob("seed*")):
        run = load_run(str(run_dir))
        seed = run["config"]["seed"]
        factors.add(run["config"]["world"]["agent_speed"] / TRAINING_SPEED)
        for task, outcome in run["tasks"].items():
            tasks[(seed, task)] = outcome
        for path in sorted((run_dir / "chunks").glob("tasks_*.json")):
            for record in json.loads(path.read_text())["subgoal_records"]:
                if record["lower_level"] != 1:
                    continue
                if np.isfinite(record["tracking_error"]):
                    l1_error.append(record["tracking_error"] ** 0.5)
                state = record["state"]
                if "10" in state:
                    move.append(np.linalg.norm(np.subtract(state["10"]["xy"], state["0"]["xy"])))
    if len(factors) != 1:
        raise ValueError(f"{variant_dir}: expected one agent speed, found factors {sorted(factors)}")
    return {"factor": factors.pop(), "tasks": tasks, "move": np.array(move), "l1_error": np.array(l1_error)}


def bootstrap_difference(base: dict, other: dict, keys: list, n: int = 10000) -> list[float]:
    """95% interval of the success difference, resampling tasks (all seeds of a task together)."""
    by_task = {}
    for key in keys:
        by_task.setdefault(key[1], []).append(int(other[key]["success"]) - int(base[key]["success"]))
    sums = np.array([sum(d) for d in by_task.values()], dtype=float)
    counts = np.array([len(d) for d in by_task.values()], dtype=float)
    idx = np.random.default_rng(0).integers(0, len(sums), (n, len(sums)))
    return np.percentile(sums[idx].sum(1) / counts[idx].sum(1), [2.5, 97.5]).tolist()


def compute_per(tasks: dict, keys: list) -> tuple[float, float]:
    """Rollout steps per episode and per planner call (level 1 is solved once per call)."""
    steps = sum(sum(tasks[k]["rollout_steps"].values()) for k in keys)
    return steps / len(keys), steps / sum(tasks[k]["solves"][1] for k in keys)


def summarise(base: dict, other: dict) -> dict:
    keys = sorted(set(base["tasks"]) & set(other["tasks"]))
    b, o, factor = base["tasks"], other["tasks"], other["factor"]
    lost = sum(b[k]["success"] and not o[k]["success"] for k in keys)
    won = sum(o[k]["success"] and not b[k]["success"] for k in keys)
    both = [k for k in keys if b[k]["success"] and o[k]["success"]]
    (base_ep, base_call), (ep, call) = compute_per(b, keys), compute_per(o, keys)
    return {
        "speed": factor,
        "tasks": len(keys),
        "success": float(np.mean([o[k]["success"] for k in keys])),
        "difference": (won - lost) / len(keys),
        "difference_95ci": bootstrap_difference(b, o, keys),
        "mcnemar_p": binomtest(lost, lost + won).pvalue if lost + won else 1.0,
        "relative_time": float(np.median([o[k]["steps"] * factor / b[k]["steps"] for k in both])) if both else None,
        "relative_move": float(other["move"].mean() / (base["move"].mean() * factor)),
        "l1_error": float(np.median(other["l1_error"])),
        "compute_per_episode": ep / base_ep,
        "compute_per_call": call / base_call,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="directory holding baseline/, agent050/, all050/, ...")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    base = load_variant(args.root / "baseline")
    names = [d.name for d in sorted(args.root.iterdir()) if d.name.startswith(("agent", "all"))]
    out = {"baseline": summarise(base, base)}
    out.update({name: summarise(base, load_variant(args.root / name)) for name in names})

    print(f"{'variant':10s} speed  tasks  success   diff [95% CI]            p      time  move  L1 err  compute/ep  /call")
    for name, r in out.items():
        lo, hi = r["difference_95ci"]
        time = "   -" if r["relative_time"] is None else f"{r['relative_time']:.2f}"
        print(f"{name:10s} {r['speed']:4.2f}x {r['tasks']:5d}  {100 * r['success']:5.1f}%  "
              f"{100 * r['difference']:+6.1f} [{100 * lo:+6.1f}, {100 * hi:+6.1f}]  {r['mcnemar_p']:7.3g}  "
              f"{time}  {r['relative_move']:.2f}  {r['l1_error']:6.2f}  {r['compute_per_episode']:9.2f}x {r['compute_per_call']:5.2f}x")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
