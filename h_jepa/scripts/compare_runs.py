#!/usr/bin/env python
"""Compare two planning-eval variants task by task: success, steps to success, planner compute.

Each side is one or more eval output dirs (one per model seed), as written by eval.py with
output.dir=...: eval_config.yaml plus chunks/tasks_<start>-<end>.json, which hold every task's
outcome and the GD solve records made while planning it. Dirs are paired across sides by the
eval's seed, and tasks by index, so both sides must evaluate the same tasks; run both with
+eval.seed_envs=true so env randomness replays identically and the pairing is meaningful.

Reported:
  - config differences between the sides (the toggles that define the variants);
  - success: rates, the paired 2x2 table and an exact McNemar test on discordant tasks;
  - steps to success on tasks both sides solve (Wilcoxon signed-rank);
  - planner compute: rollout steps (num_samples x horizon x GD iterations) and solves per
    level, per episode and per planner call (failed episodes run longer, so per call is the
    fairer cost of a planning change), plus wall clock, which depends on the hardware and on
    anything else running.

Usage: python scripts/compare_runs.py --a <dir> [<dir> ...] --b <dir> [<dir> ...]
                                      [--names baseline held] [--json out.json]
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import binomtest, wilcoxon

CHUNK_NAME = re.compile(r"tasks_(\d+)-(\d+)\.json$")
# Config keys that differ between any two runs without defining the variant.
IGNORED_CONFIG_KEYS = {"output.dir", "seed", "policy", "solver.solvers.level1.seed",
                       "solver.solvers.level2.seed", "solver.solvers.level3.seed",
                       "solver.solvers.level4.seed"}


def load_run(path: str) -> dict:
    """One eval dir as {config, tasks}: tasks[i] holds task i's outcome and its planner compute."""
    run_dir = Path(path)
    config = yaml.safe_load((run_dir / "eval_config.yaml").read_text())
    chunk_paths = sorted((run_dir / "chunks").glob("tasks_*.json"))
    if not chunk_paths:
        raise ValueError(f"{run_dir}: no chunks/ files (compare_runs needs a chunked eval)")

    tasks = {}
    for chunk_path in chunk_paths:
        start = int(CHUNK_NAME.search(chunk_path.name).group(1))
        chunk = json.loads(chunk_path.read_text())
        for env, success in enumerate(chunk["episode_successes"]):
            tasks[start + env] = {
                "success": bool(success),
                "steps": chunk["steps_to_success"][env],
                "rollout_steps": {}, "solves": {}, "iters": {}, "wall_clock": 0.0,
            }
        for record in chunk["solve_records"]:
            level = record["level"]
            for env, iters in enumerate(record["n_iters"]):
                if iters == 0:  # env not solved in this call (subgoal_hold: partial solve)
                    continue
                task = tasks[start + env]
                task["rollout_steps"][level] = (
                    task["rollout_steps"].get(level, 0) + record["num_samples"] * record["horizon"] * iters
                )
                task["solves"][level] = task["solves"].get(level, 0) + 1
                task["iters"][level] = task["iters"].get(level, 0) + iters
                task["wall_clock"] += record["wall_clock_per_env"][env]
    return {"dir": str(run_dir), "config": config, "tasks": tasks}


def flatten(d: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, name + "."))
        else:
            flat[name] = value
    return flat


def pair_runs(side_a: list[dict], side_b: list[dict]) -> list[tuple[dict, dict]]:
    """Pair each A run with the B run of the same eval seed."""
    by_seed = {run["config"]["seed"]: run for run in side_b}
    pairs = []
    for run in side_a:
        seed = run["config"]["seed"]
        if seed not in by_seed:
            raise ValueError(f"no B run with seed {seed} to pair with {run['dir']}")
        pairs.append((run, by_seed[seed]))
    return pairs


def check_comparable(pairs: list[tuple[dict, dict]]) -> list[str]:
    warnings = []
    for a, b in pairs:
        ca, cb = a["config"], b["config"]
        seed = ca["seed"]
        if ca["load_eval_trajs_path"] != cb["load_eval_trajs_path"]:
            warnings.append(f"seed {seed}: different task files ({ca['load_eval_trajs_path']} vs {cb['load_eval_trajs_path']})")
        if ca["eval"]["eval_budget"] != cb["eval"]["eval_budget"]:
            warnings.append(f"seed {seed}: different eval budgets")
        if not (ca["eval"].get("seed_envs") and cb["eval"].get("seed_envs")):
            warnings.append(f"seed {seed}: eval.seed_envs is not on in both runs, so env randomness differs and per-task pairing is noisy")
        if ca["policy"] != cb["policy"]:
            warnings.append(f"seed {seed}: different checkpoints ({ca['policy']} vs {cb['policy']})")
        if set(a["tasks"]) != set(b["tasks"]):
            warnings.append(f"seed {seed}: different task sets ({len(a['tasks'])} vs {len(b['tasks'])}); only shared tasks compared")
    return warnings


def config_diff(pairs: list[tuple[dict, dict]]) -> dict:
    """Config keys whose values differ between the sides, as {key: (A value, B value)}."""
    diff = {}
    for a, b in pairs:
        fa, fb = flatten(a["config"]), flatten(b["config"])
        for key in sorted(set(fa) | set(fb)):
            if key in IGNORED_CONFIG_KEYS or fa.get(key) == fb.get(key):
                continue
            diff.setdefault(key, (fa.get(key, "<unset>"), fb.get(key, "<unset>")))
    return diff


def paired_tasks(pairs: list[tuple[dict, dict]]) -> list[tuple[dict, dict]]:
    return [(a["tasks"][i], b["tasks"][i]) for a, b in pairs for i in sorted(set(a["tasks"]) & set(b["tasks"]))]


def compare_success(tasks: list[tuple[dict, dict]]) -> dict:
    a = np.array([t[0]["success"] for t in tasks])
    b = np.array([t[1]["success"] for t in tasks])
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    discordant = only_a + only_b
    return {
        "n": len(tasks),
        "rate_a": float(a.mean() * 100), "rate_b": float(b.mean() * 100),
        "both": int((a & b).sum()), "only_a": only_a, "only_b": only_b, "neither": int((~a & ~b).sum()),
        # Exact McNemar: under no difference, each discordant task is equally likely to favour either side.
        "mcnemar_p": float(binomtest(only_b, discordant).pvalue) if discordant else 1.0,
    }


def compare_steps(tasks: list[tuple[dict, dict]]) -> dict:
    both = [(t[0]["steps"], t[1]["steps"]) for t in tasks if t[0]["success"] and t[1]["success"]]
    if not both:
        return {"n": 0}
    sa, sb = np.array(both, dtype=float).T
    diff = sb - sa
    return {
        "n": len(both),
        "median_a": float(np.median(sa)), "median_b": float(np.median(sb)),
        "median_paired_diff": float(np.median(diff)),
        "wilcoxon_p": float(wilcoxon(sa, sb).pvalue) if np.any(diff != 0) else 1.0,
    }


def compare_compute(tasks: list[tuple[dict, dict]]) -> dict:
    levels = sorted({lvl for t in tasks for side in t for lvl in side["rollout_steps"]})
    out = {"levels": {}}

    def per_episode(side: int, key: str, level: int | None = None) -> np.ndarray:
        values = []
        for t in tasks:
            d = t[side][key]
            values.append(sum(d.values()) if level is None else d.get(level, 0))
        return np.array(values, dtype=float)

    def calls(side: int) -> np.ndarray:
        return per_episode(side, "solves", 1)  # every planner call solves level 1

    for level in levels:
        ra, rb = per_episode(0, "rollout_steps", level), per_episode(1, "rollout_steps", level)
        out["levels"][level] = {
            "rollout_steps_a": float(ra.mean()), "rollout_steps_b": float(rb.mean()),
            "solves_a": float(per_episode(0, "solves", level).mean()),
            "solves_b": float(per_episode(1, "solves", level).mean()),
        }
    ta, tb = per_episode(0, "rollout_steps"), per_episode(1, "rollout_steps")
    out["total_rollout_steps_a"], out["total_rollout_steps_b"] = float(ta.mean()), float(tb.mean())
    out["ratio_b_over_a"] = float(tb.sum() / ta.sum())
    out["per_call_a"] = float(ta.sum() / calls(0).sum())
    out["per_call_b"] = float(tb.sum() / calls(1).sum())
    out["per_call_ratio_b_over_a"] = out["per_call_b"] / out["per_call_a"]
    out["calls_a"], out["calls_b"] = float(calls(0).mean()), float(calls(1).mean())
    out["wall_clock_a"] = float(np.mean([t[0]["wall_clock"] for t in tasks]))
    out["wall_clock_b"] = float(np.mean([t[1]["wall_clock"] for t in tasks]))
    return out


def report(names: tuple[str, str], pairs, warnings, diff, success, steps, compute) -> None:
    na, nb = names
    print(f"A = {na}: {', '.join(a['dir'] for a, _ in pairs)}")
    print(f"B = {nb}: {', '.join(b['dir'] for _, b in pairs)}")
    for w in warnings:
        print(f"  WARNING {w}")

    print("\n== config differences (A -> B)")
    if not diff:
        print("  none (besides output dirs)")
    for key, (va, vb) in diff.items():
        print(f"  {key}: {va} -> {vb}")

    print(f"\n== success ({success['n']} paired tasks)")
    print(f"  {na}: {success['rate_a']:.1f}%   {nb}: {success['rate_b']:.1f}%   "
          f"difference: {success['rate_b'] - success['rate_a']:+.1f} points")
    print(f"  both solve {success['both']}, only {na} {success['only_a']}, only {nb} {success['only_b']}, "
          f"neither {success['neither']}")
    print(f"  exact McNemar p = {success['mcnemar_p']:.3f}  (tests the {success['only_a'] + success['only_b']} discordant tasks)")

    print(f"\n== steps to success ({steps['n']} tasks both solve)")
    if steps["n"]:
        print(f"  median {na}: {steps['median_a']:.0f}   {nb}: {steps['median_b']:.0f}   "
              f"median paired difference: {steps['median_paired_diff']:+.0f}   Wilcoxon p = {steps['wilcoxon_p']:.3f}")

    print("\n== planner compute, mean per episode")
    print(f"  {'':<10}{'rollout steps ' + na:>26}{'rollout steps ' + nb:>26}{'solves ' + na:>18}{'solves ' + nb:>18}")
    for level, c in compute["levels"].items():
        print(f"  L{level:<9}{c['rollout_steps_a']:>26,.0f}{c['rollout_steps_b']:>26,.0f}"
              f"{c['solves_a']:>18.1f}{c['solves_b']:>18.1f}")
    print(f"  {'total':<10}{compute['total_rollout_steps_a']:>26,.0f}{compute['total_rollout_steps_b']:>26,.0f}")
    print(f"  {nb} / {na}: {compute['ratio_b_over_a']:.2f}x per episode, "
          f"{compute['per_call_ratio_b_over_a']:.2f}x per planner call "
          f"({compute['calls_a']:.1f} vs {compute['calls_b']:.1f} calls per episode)")
    print(f"  wall clock per episode (hardware-dependent): {compute['wall_clock_a']:.1f}s vs {compute['wall_clock_b']:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", nargs="+", required=True, help="eval output dirs of variant A (one per seed)")
    parser.add_argument("--b", nargs="+", required=True, help="eval output dirs of variant B (one per seed)")
    parser.add_argument("--names", nargs=2, default=("A", "B"), help="labels for the two variants")
    parser.add_argument("--json", help="also write the comparison to this JSON file")
    args = parser.parse_args()

    pairs = pair_runs([load_run(p) for p in args.a], [load_run(p) for p in args.b])
    warnings = check_comparable(pairs)
    diff = config_diff(pairs)
    tasks = paired_tasks(pairs)
    success, steps, compute = compare_success(tasks), compare_steps(tasks), compare_compute(tasks)
    report(tuple(args.names), pairs, warnings, diff, success, steps, compute)

    if args.json:
        out = {
            "names": list(args.names), "a": args.a, "b": args.b, "warnings": warnings,
            "config_diff": {k: list(v) for k, v in diff.items()},
            "success": success, "steps_to_success": steps, "compute": compute,
        }
        Path(args.json).write_text(json.dumps(out, indent=2, default=str))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
