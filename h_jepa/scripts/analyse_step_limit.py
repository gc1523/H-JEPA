#!/usr/bin/env python
"""Does the step limit set the agent's pace? Summarise the step-limit runs of run_hold_experiments.sh.

Every variant plans the same tasks at the same speed. limit<n> changes eval.eval_budget (210 in the
baseline). deadline<n> keeps it, but tells the planner n steps (planner_deadline), restarting its
countdown if they run out; its "limit" below is n. Pooled over model seeds and tasks:
  success    success rate and the paired difference from the baseline (95% bootstrap interval over
             tasks, a task's seeds resampled together);
  arrival    median steps to success, over each variant's own successes;
  ratio      median of (steps / the baseline's steps for the same seed and task), on tasks both
             solve, with a 95% bootstrap interval. If the limit sets the pace it equals
             limit / 210; if distance does, it stays at 1 for limits above the baseline's;
  pace       0 = arrival time does not follow the limit, 1 = fully proportional to it
             (log ratio / log(limit / 210)).

Usage: python h_jepa/scripts/analyse_step_limit.py <OUT>/fourroom [--json out.json]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_runs import load_run


def load_variant(variant_dir: Path) -> tuple[int, dict]:
    tasks, limits = {}, set()
    for run_dir in sorted(variant_dir.glob("seed*")):
        run = load_run(str(run_dir))
        deadline = run["config"]["hierarchical_plan_config"].get("planner_deadline")
        limits.add(deadline or run["config"]["eval"]["eval_budget"])
        for task, outcome in run["tasks"].items():
            tasks[(run["config"]["seed"], task)] = outcome
    if len(limits) != 1:
        raise ValueError(f"{variant_dir}: expected one step limit, found {sorted(limits)}")
    return limits.pop(), tasks


def bootstrap(values: dict, statistic, n: int = 5000) -> list[float]:
    """95% interval of statistic(values), resampling tasks. values: {(seed, task): number}."""
    by_task = {}
    for (_, task), value in values.items():
        by_task.setdefault(task, []).append(value)
    groups = [np.array(v) for v in by_task.values()]
    rng = np.random.default_rng(0)
    stats = [statistic(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
             for _ in range(n)]
    return np.percentile(stats, [2.5, 97.5]).tolist()


def summarise(base_limit: int, base: dict, limit: int, other: dict) -> dict:
    keys = sorted(set(base) & set(other))
    diff = {k: float(other[k]["success"]) - float(base[k]["success"]) for k in keys}
    ratio = {k: other[k]["steps"] / base[k]["steps"] for k in keys if base[k]["success"] and other[k]["success"]}
    arrivals = [other[k]["steps"] for k in keys if other[k]["success"]]
    median_ratio = float(np.median(list(ratio.values()))) if ratio else None
    compute = lambda tasks: np.mean([sum(tasks[k]["rollout_steps"].values()) for k in keys])
    return {
        "limit": limit,
        "tasks": len(keys),
        "success": float(np.mean([other[k]["success"] for k in keys])),
        "difference": float(np.mean(list(diff.values()))),
        "difference_95ci": bootstrap(diff, np.mean),
        "arrival": float(np.median(arrivals)) if arrivals else None,
        "both_solved": len(ratio),
        "ratio": median_ratio,
        "ratio_95ci": bootstrap(ratio, np.median) if ratio else None,
        "ratio_if_limit_sets_pace": limit / base_limit,
        "pace": float(np.log(median_ratio) / np.log(limit / base_limit)) if ratio and limit != base_limit else None,
        "compute": float(compute(other) / compute(base)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="directory holding baseline/, limit150/, ...")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    base_limit, base = load_variant(args.root / "baseline")
    out = {"baseline": summarise(base_limit, base, base_limit, base)}
    told = lambda d: (d.name.rstrip("0123456789"), int(d.name.lstrip("abcdefghijklmnopqrstuvwxyz")))
    for d in sorted([*args.root.glob("limit*"), *args.root.glob("deadline*")], key=told):
        out[d.name] = summarise(base_limit, base, *load_variant(d))

    print("variant      limit tasks success  diff [95% CI]           arrival  ratio [95% CI]       if limit sets pace  pace  compute/ep")
    for name, r in out.items():
        lo, hi = (100 * x for x in r["difference_95ci"])
        ratio = "-" if r["ratio"] is None else f"{r['ratio']:.2f} [{r['ratio_95ci'][0]:.2f}, {r['ratio_95ci'][1]:.2f}]"
        pace = "-" if r["pace"] is None else f"{r['pace']:.2f}"
        arrival = "-" if r["arrival"] is None else f"{r['arrival']:.0f}"
        print(f"{name:12s} {r['limit']:5d} {r['tasks']:5d}  {100 * r['success']:5.1f}%  {100 * r['difference']:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]  "
              f"{arrival:>7s}  {ratio:20s} {r['ratio_if_limit_sets_pace']:10.2f}  {pace:>10s}  {r['compute']:8.2f}x")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
