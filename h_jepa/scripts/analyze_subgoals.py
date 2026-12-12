#!/usr/bin/env python
"""How well do hierarchical subgoals work out, and do the planners' own signals see it coming?

Reads planning_subgoals.json from evals run with +hierarchical_plan_config.log_subgoals=true.
For every subgoal an upper level handed to the level below, a record holds the planners' cost
diagnostics and distances in the upper level's latent space (logged as squared errors, the
scale of the planner's cost; analysed here as plain distances, their square roots).

Subgoals are judged at their checkpoint: the due step, or the next replan if that comes first
(the subgoal is replaced there, so later distances no longer test it). Everything is
continuous, with no success threshold:
  - actual progress   = 1 - d(actual state, subgoal) / d(start state, subgoal)
  - expected progress = 1 - d(lower plan's predicted state, subgoal) / d(start state, subgoal)
    (1: on the subgoal, 0: no closer than at the start, < 0: farther away)
  - tracking error    = d(actual state, lower plan's predicted state) / d(start state, subgoal)
all at the checkpoint. A straight-line approach would have actual progress = checkpoint/due.

The main question is whether the planners' signals predict actual progress (or tracking error)
better than the distance to the subgoal alone. Each feature set is fit by cross-validated ridge
regression on log signals; the table reports the Spearman correlation between held-out
predictions and the outcome. Compare every row with the "start distance only" row.

Usage: python scripts/analyze_subgoals.py <eval_dir_or_json> [...] [--plot out.png]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EPS = 1e-8

BASELINE = ["start_dist"]
LOWER = [
    "lower_final_cost_min", "lower_init_cost_min", "lower_final_cost_std", "lower_n_iters",
    "predicted_checkpoint_dist",
]
UPPER = ["upper_final_cost_min", "upper_final_cost_std"]
FEATURE_SETS = {
    "start distance only (baseline)": BASELINE,
    "lower planner only": LOWER,
    "start + lower planner": BASELINE + LOWER,
    "start + lower + upper planner": BASELINE + LOWER + UPPER,
}
LINEAR_FEATURES = {"lower_n_iters"}  # everything else is a cost: use its log

SIGNALS = {
    "start_dist": "distance to subgoal when set (baseline, no planner)",
    "expected_progress": "lower plan's expected progress at the checkpoint",
    "lower_final_cost_min": "lower planner's predicted miss at the due step",
    "lower_improvement": "lower best final cost / best initial cost",
    "lower_final_cost_std": "spread of lower final costs across samples",
    "lower_n_iters": "lower GD iterations before early stop",
    "upper_final_cost_min": "upper planner's best final cost (to its own goal)",
}
OUTCOMES = {"actual_progress": "actual progress", "tracking_error": "tracking error"}


def load_records(paths: list[str]) -> list[dict]:
    records = []
    for run, p in enumerate(paths):
        p = Path(p)
        p = p / "planning_subgoals.json" if p.is_dir() else p
        for r in json.loads(p.read_text()):
            r["run"] = run
            records.append(r)
    return records


def realised_at(r: dict, steps: int) -> float:
    """Squared distance at the first planner call at or after ``steps`` (nan if the episode ended)."""
    later = [(int(k), v) for k, v in r["realised"].items() if int(k) >= steps]
    return min(later)[1] if later else float("nan")


def derive(r: dict) -> dict:
    start = np.sqrt(r["start_dist"]) + EPS
    checkpoint = r.get("checkpoint_steps", r["due_steps"])
    return {
        **r,
        "checkpoint_steps": checkpoint,
        "straight_line_progress": checkpoint / max(r["due_steps"], 1),
        "actual_progress": 1.0 - np.sqrt(realised_at(r, checkpoint)) / start,
        "expected_progress": 1.0 - np.sqrt(r.get("predicted_checkpoint_dist", np.nan)) / start,
        "tracking_error": np.sqrt(r.get("tracking_error", np.nan)) / start,
        "lower_improvement": r.get("lower_final_cost_min", np.nan) / (r.get("lower_init_cost_min", np.nan) + EPS),
    }


def column(rows: list[dict], key: str) -> np.ndarray:
    return np.array([r.get(key, np.nan) for r in rows], dtype=float)


def features(rows: list[dict], keys: list[str]) -> np.ndarray:
    return np.column_stack([
        column(rows, k) if k in LINEAR_FEATURES else np.log(column(rows, k) + EPS) for k in keys
    ])


def cv_spearman(X: np.ndarray, y: np.ndarray) -> float:
    """Spearman correlation between held-out ridge predictions and the outcome."""
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    pred = cross_val_predict(model, X, y, cv=KFold(5, shuffle=True, random_state=0))
    return spearmanr(pred, y).statistic


def quantiles(x: np.ndarray) -> str:
    return " ".join(f"{v:6.2f}" for v in np.nanquantile(x, [0.1, 0.25, 0.5, 0.75, 0.9]))


def describe(name: str, rows: list[dict]) -> list[dict]:
    complete = np.isfinite(features(rows, sorted(set(BASELINE + LOWER + UPPER)))).all(axis=1)
    complete &= np.isfinite(column(rows, "actual_progress")) & np.isfinite(column(rows, "tracking_error"))
    rows = [r for r, ok in zip(rows, complete) if ok]
    actual, expected = column(rows, "actual_progress"), column(rows, "expected_progress")
    straight = sorted({round(r["straight_line_progress"], 3) for r in rows})

    print(f"\n== {name}: {len(rows)} subgoals, checkpoint at "
          f"{sorted({r['checkpoint_steps'] for r in rows})} of {sorted({r['due_steps'] for r in rows})} steps "
          f"(straight-line progress there: {straight})")
    print(f"  quantiles 10/25/50/75/90%")
    print(f"    actual progress      {quantiles(actual)}")
    print(f"    expected progress    {quantiles(expected)}")
    print(f"    expected - actual    {quantiles(expected - actual)}")
    print(f"    tracking error       {quantiles(column(rows, 'tracking_error'))}   (fraction of start distance)")
    print(f"  Spearman(expected, actual progress): {spearmanr(expected, actual).statistic:.3f}")

    print(f"  held-out Spearman of ridge predictions   " + "".join(f"{o:>18}" for o in OUTCOMES.values()))
    for label, keys in FEATURE_SETS.items():
        X = features(rows, keys)
        cells = [cv_spearman(X, column(rows, o)) for o in OUTCOMES]
        print(f"    {label:<38}" + "".join(f"{c:>18.3f}" for c in cells))

    print(f"  single-signal Spearman                   " + "".join(f"{o:>18}" for o in OUTCOMES.values()))
    for key, meaning in SIGNALS.items():
        s = column(rows, key)
        cells = [spearmanr(s, column(rows, o)).statistic for o in OUTCOMES]
        print(f"    {key:<38}" + "".join(f"{c:>18.3f}" for c in cells) + f"   {meaning}")
    return rows


def describe_episodes(rows: list[dict]) -> None:
    episodes: dict[tuple, list] = {}
    for r in rows:
        episodes.setdefault((r["run"], r["task"]), []).append(r)
    progress = np.array([np.mean([x["actual_progress"] for x in eps]) for eps in episodes.values()])
    success = np.array([eps[0]["episode_success"] for eps in episodes.values()])
    print(f"\n== episodes: {len(episodes)} ({success.sum()} successful)")
    for name, mask in (("successful", success), ("failed", ~success)):
        if mask.any():
            print(f"  {name:<10} median of per-episode mean actual progress: {np.median(progress[mask]):.2f}")
    if 0 < success.sum() < len(success):
        print(f"  AUROC of (lower) mean progress for predicting failure: {roc_auc_score(~success, -progress):.3f}")


def plot(boundaries: dict[str, list[dict]], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, series = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
    fig, axes = plt.subplots(1, len(boundaries), figsize=(5.2 * len(boundaries), 5), squeeze=False)
    for ax, (name, rows) in zip(axes[0], boundaries.items()):
        x, y = column(rows, "expected_progress"), column(rows, "actual_progress")
        lo = min(np.quantile(x, 0.01), np.quantile(y, 0.01), 0.0)
        ax.plot([lo, 1], [lo, 1], color=muted, lw=1, ls="--", zorder=1)
        ax.text(1, 1, " expected = actual", color=muted, fontsize=8, ha="right", va="bottom")
        ax.scatter(x, y, s=14, color=series, alpha=0.35, edgecolors="white", linewidths=0.4, zorder=2)
        ax.set_xlim(lo, 1.02)
        ax.set_ylim(lo, 1.02)
        ax.set_title(f"{name}  (n={len(rows)})", color=ink, fontsize=11, loc="left")
        ax.set_xlabel("expected progress (lower plan's prediction)", color=muted, fontsize=9)
        ax.set_ylabel("actual progress", color=muted, fontsize=9)
        ax.grid(color=grid, lw=0.6)
        ax.tick_params(colors=muted, labelsize=8)
        for side in ax.spines.values():
            side.set_color(grid)
    fig.suptitle("Subgoal progress at the checkpoint: predicted vs actual", color=ink, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")
    print(f"\nplot: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="eval output dirs or planning_subgoals.json files")
    parser.add_argument("--plot", help="write a predicted-vs-actual progress scatter to this PNG")
    parser.add_argument("--include-anchored", action="store_true",
                        help="keep subgoals replaced by the real goal (no well-defined due step)")
    args = parser.parse_args()

    records = [derive(r) for r in load_records(args.paths)]
    n_all = len(records)
    if not args.include_anchored:
        records = [r for r in records if not r["anchored"]]
    n_anchored = n_all - len(records)
    usable = [r for r in records if r["due_steps"] > 0 and np.isfinite(r["actual_progress"])]
    print(f"{n_all} subgoal records: {n_anchored} anchored to the real goal (excluded), "
          f"{len(records) - len(usable)} with no observation at the checkpoint (episode ended), "
          f"{len(usable)} analysed")

    boundaries = {}
    for upper in sorted({r["upper_level"] for r in usable}):
        name = f"L{upper} -> L{upper - 1}"
        boundaries[name] = describe(name, [r for r in usable if r["upper_level"] == upper])
    describe_episodes(usable)
    if args.plot:
        plot(boundaries, args.plot)


if __name__ == "__main__":
    main()
