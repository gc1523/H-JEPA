#!/usr/bin/env python
"""Failure-mode analysis of Visual AntMaze episodes from the subgoal log.

Reads planning_subgoals.json from AntMaze evals run with
+hierarchical_plan_config.log_subgoals=true, which records the true env state (xy, goal_xy,
qpos) when each subgoal is set and at every later planner call. From these it rebuilds each
episode's trajectory at planner-call resolution and reports:

  - episodes: physical summaries by outcome, and every failed episode;
  - failure modes of failed episodes:
      flipped over   the torso's up-axis pointed downward at some point,
      near miss      ends at most 1 maze cell from the goal cell,
      partial        ends 2 cells away,
      no progress    ends 3 or more cells away (tasks start 3 cells away);
  - subgoals: the lower planner's expected vs actual progress (see analyze_subgoals.py) by the
    ant's posture, its maze distance to the goal, and the episode's outcome.

Maze distances are shortest paths through the grid, in cells. Only the medium maze (used by
every ant_* eval config) is supported.

Usage: python scripts/analyze_antmaze_failures.py <eval_dir_or_json> [...] [--plot out.png]
"""

import argparse
import json
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_subgoals import derive

# ogbench.locomaze.maze, maze_type='medium' (1 = wall); cell (i, j) is centred at
# x = j * UNIT - OFFSET, y = i * UNIT - OFFSET.
MAZE = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 1, 1, 0, 0, 1],
    [1, 0, 0, 1, 0, 0, 0, 1],
    [1, 1, 0, 0, 0, 1, 1, 1],
    [1, 0, 0, 1, 0, 0, 0, 1],
    [1, 0, 1, 0, 0, 1, 0, 1],
    [1, 0, 0, 0, 1, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
])
UNIT, OFFSET = 4.0, 4.0

MODES = [
    "flipped over",
    "near miss (ends <= 1 cell from goal)",
    "partial (ends 2 cells from goal)",
    "no progress (ends >= 3 cells from goal)",
]


def cell(xy) -> tuple[int, int]:
    i = int(np.clip(round((xy[1] + OFFSET) / UNIT), 0, MAZE.shape[0] - 1))
    j = int(np.clip(round((xy[0] + OFFSET) / UNIT), 0, MAZE.shape[1] - 1))
    return i, j


def maze_distances(goal_cell: tuple[int, int]) -> np.ndarray:
    """Shortest-path distance in cells from every free cell to ``goal_cell``."""
    dist = np.full(MAZE.shape, np.inf)
    dist[goal_cell] = 0
    queue = deque([goal_cell])
    while queue:
        i, j = queue.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (i + di, j + dj)
            if MAZE[n] == 0 and dist[n] == np.inf:
                dist[n] = dist[i, j] + 1
                queue.append(n)
    return dist


def upright(qpos) -> float:
    """Vertical component of the torso's up-axis: 1 upright, < 0 upside down."""
    _, x, y, _ = qpos[3:7]  # quaternion (w, x, y, z)
    return 1 - 2 * (x * x + y * y)


def load(paths: list[str]) -> list[dict]:
    records = []
    for run, p in enumerate(paths):
        p = Path(p)
        p = p / "planning_subgoals.json" if p.is_dir() else p
        for r in json.loads(p.read_text()):
            r["run"] = run
            records.append(r)
    if records and not records[0].get("state", {}).get("0"):
        raise ValueError("records have no env state; rerun the eval with this branch's logging")
    return records


def build_episodes(records: list[dict]) -> dict[tuple, dict]:
    episodes: dict[tuple, dict] = {}
    for r in records:
        ep = episodes.setdefault((r["run"], r["task"]), {"success": r["episode_success"], "states": {}})
        for elapsed, state in r["state"].items():
            if state:
                ep["states"][r["steps_taken"] + int(elapsed)] = state
    for ep in episodes.values():
        steps = sorted(ep["states"])
        states = [ep["states"][s] for s in steps]
        ep["xy"] = np.array([s["xy"] for s in states])
        ep["goal"] = np.array(states[0]["goal_xy"])
        ep["upright"] = np.array([upright(s["qpos"]) for s in states])
        to_goal = maze_distances(cell(ep["goal"]))
        ep["cells"] = np.array([to_goal[cell(xy)] for xy in ep["xy"]])
        ep["dist"] = np.linalg.norm(ep["xy"] - ep["goal"], axis=1)
        ep["mode"] = None if ep["success"] else failure_mode(ep)
    return episodes


def failure_mode(ep: dict) -> str:
    final_cells = ep["cells"][-1]
    if (ep["upright"] < 0).any():
        return MODES[0]
    if final_cells <= 1:
        return MODES[1]
    if final_cells == 2:
        return MODES[2]
    return MODES[3]


def describe_episodes(episodes: dict[tuple, dict]) -> None:
    rows = []
    for (run, task), ep in episodes.items():
        last = ep["xy"][-11:]  # the last ~100 steps
        rows.append({
            "run": run, "task": task, "success": ep["success"], "mode": ep["mode"],
            "start_cells": ep["cells"][0], "min_cells": ep["cells"].min(), "final_cells": ep["cells"][-1],
            "min_dist": ep["dist"].min(), "final_dist": ep["dist"][-1],
            "min_upright": ep["upright"].min(), "frac_flipped": (ep["upright"] < 0).mean(),
            "net_move_last100": np.linalg.norm(last[-1] - last[0]),
            "path_len_last100": np.linalg.norm(np.diff(last, axis=0), axis=1).sum(),
        })
    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c not in ("run", "task", "success", "mode")]
    n_fail = (~df.success).sum()
    print(f"== episodes: {len(df)} ({df.success.sum()} successful, {n_fail} failed)")
    print("  medians by outcome")
    print(df.groupby("success")[cols].median().round(2).T.to_string())
    print(f"\n== failure modes ({n_fail} failed episodes)")
    counts = Counter(df.loc[~df.success, "mode"])
    for mode in MODES:
        print(f"  {mode:<42} {counts[mode]:>3}")
    print("\n  failed episodes")
    failed = df[~df.success].sort_values(["mode", "final_cells", "final_dist"])
    print(failed[["run", "task", "mode", *cols]].round(2).to_string(index=False))


def describe_subgoals(records: list[dict]) -> None:
    rows = []
    for r in records:
        r = derive(r)
        start, checkpoint = r["state"]["0"], r["state"].get(str(r["checkpoint_steps"]))
        if not checkpoint or not np.isfinite(r["actual_progress"]):
            continue
        up_start, up_checkpoint = upright(start["qpos"]), upright(checkpoint["qpos"])
        goal = np.asarray(start["goal_xy"])
        rows.append({
            "boundary": f"L{r['upper_level']} -> L{r['lower_level']}",
            "success": r["episode_success"],
            "posture": "flipped" if up_start < 0 else ("flips during" if up_checkpoint < 0 else "upright"),
            "cells_to_goal": int(maze_distances(cell(goal))[cell(start["xy"])]),
            "expected": r["expected_progress"],
            "actual": r["actual_progress"],
            "gap": r["expected_progress"] - r["actual_progress"],
            "tracking": r["tracking_error"],
            "moved": np.linalg.norm(np.subtract(checkpoint["xy"], start["xy"])),
            "toward_goal": np.linalg.norm(start["xy"] - goal) - np.linalg.norm(checkpoint["xy"] - goal),
        })
    df = pd.DataFrame(rows)
    cols = ["expected", "actual", "gap", "tracking", "moved", "toward_goal"]
    print("\n== subgoals: medians of expected/actual progress (latent), tracking error, xy moved and"
          " xy progress toward the goal over the subgoal's checkpoint interval")
    for boundary, d in df.groupby("boundary"):
        up = d[d.posture == "upright"]
        print(f"\n  {boundary} ({len(d)} subgoals)")
        for title, frame, key in (
            ("by posture", d, "posture"),
            ("upright, by maze cells to goal when set", up, "cells_to_goal"),
            ("upright, by episode outcome", up, "success"),
        ):
            table = frame.groupby(key)[cols].median().round(2).assign(n=frame.groupby(key).size())
            print(f"  -- {title}\n" + table.to_string())
        rho = up[["actual", "toward_goal"]].corr("spearman").iloc[0, 1]
        print(f"  Spearman(latent actual progress, xy progress toward goal), upright: {rho:.3f}")


def plot(episodes: dict[tuple, dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, wall, series = "#0b0b0b", "#d9d8d3", "#2a78d6"
    failed = [ep for ep in episodes.values() if not ep["success"]]
    fig, axes = plt.subplots(1, len(MODES), figsize=(4.5 * len(MODES), 5))
    lo, hi = -OFFSET - UNIT / 2, (MAZE.shape[0] - 1) * UNIT - OFFSET + UNIT / 2
    for ax, mode in zip(axes, MODES):
        selected = [ep for ep in failed if ep["mode"] == mode]
        for i, j in zip(*np.nonzero(MAZE)):
            ax.add_patch(plt.Rectangle((j * UNIT - OFFSET - UNIT / 2, i * UNIT - OFFSET - UNIT / 2),
                                       UNIT, UNIT, color=wall, lw=0))
        for ep in selected:
            ax.plot(ep["xy"][:, 0], ep["xy"][:, 1], color=series, lw=1.2, alpha=0.6)
            ax.scatter(*ep["xy"][0], s=18, color=series, edgecolors="white", linewidths=0.8, zorder=3)
            ax.scatter(*ep["goal"], s=60, marker="*", color=ink, edgecolors="white", linewidths=0.6, zorder=4)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"{mode}  (n={len(selected)})", color=ink, fontsize=10, loc="left")
    fig.suptitle("Failed AntMaze episodes (dot = start, star = goal, grey = walls)",
                 color=ink, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="#fcfcfb")
    print(f"\nplot: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="eval output dirs or planning_subgoals.json files")
    parser.add_argument("--plot", help="write failed-episode trajectories by failure mode to this PNG")
    args = parser.parse_args()

    records = load(args.paths)
    episodes = build_episodes(records)
    describe_episodes(episodes)
    describe_subgoals(records)
    if args.plot:
        plot(episodes, args.plot)


if __name__ == "__main__":
    main()
