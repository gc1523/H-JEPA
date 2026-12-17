#!/usr/bin/env python
"""Do some ways of cutting a trajectory into segments suit the model better than equal cuts?

Every held-out episode is cut into the same number of segments as equal fixed_len-step cuts give.
Dynamic programming finds the cuts with the lowest total prediction error. Cuts are chosen with
one model and scored with another trained from a different seed (in both directions, averaged), so
a cut cannot win by fitting the noise of the model that chose it. All cuttings are scored by the
flexible models, as mean squared error per segment:

  best       cuts chosen by dynamic programming
  shuffled   the same segment lengths in a random order: isolates where the cuts are placed
             from which lengths are used
  random     uniformly random cuts with the same number of segments
  equal      equal cuts
  equal_by_fixed   equal cuts scored by the models trained on them: the fixed-window system

It also reports how often a crossing between rooms and (if present) a distractor teleport has a
cut within one unit of it, for the best and the shuffled cuts.

Usage (from h_jepa/): python scripts/segment_test.py --val <cache.pt> [<cache.pt> ...]
         --models <dir> [<dir> ...] --out <out.json>
Each models dir belongs to the val cache in the same position, and holds flex_s*/ and fixed_s*/.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flex_model import load_model, segment_actions  # noqa: E402

N_RANDOM = 200
WALL = 112.0          # centre of both FourRoom walls
TELEPORT_JUMP = 6.0   # a distractor moves at most 2.5 pixels per step


@torch.no_grad()
def error_table(model, cache: dict, unit: int, batch: int = 8192) -> np.ndarray:
    """table[episode, i, k]: error of the segment from step i * unit to (i + k + 1) * unit,
    predicted from its start state alone; inf where it runs past the end."""
    z, actions, offsets = cache["latents"].cuda(), cache["actions"].cuda(), cache["ep_offset"].cuda()
    n_points, n_lengths = (int(cache["ep_len"].min()) - 1) // unit, model.max_len // unit
    ep, i, k = torch.meshgrid(torch.arange(len(offsets)), torch.arange(n_points), torch.arange(n_lengths), indexing="ij")
    valid = i + k + 1 <= n_points
    ep, i, k = (x[valid].cuda() for x in (ep, i, k))
    start, length = offsets[ep] + i * unit, (k + 1) * unit
    errors = []
    for s, n in zip(start.split(batch), length.split(batch)):
        pred, _ = model(z[s][:, None], segment_actions(actions, s, model.max_len)[:, None], n[:, None])
        errors.append((pred[:, 0].float() - z[s + n]).square().mean(-1))
    table = np.full(tuple(valid.shape), np.inf)
    table[valid.numpy()] = torch.cat(errors).double().cpu().numpy()
    return table


def best_cuts(table: np.ndarray, n_segments: int) -> np.ndarray:
    """Segment lengths (in units) of the cheapest cutting of one episode into n_segments."""
    n_points, n_lengths = table.shape
    cost = np.full((n_segments + 1, n_points + 1), np.inf)
    choice = np.zeros((n_segments + 1, n_points + 1), dtype=int)
    cost[0, 0] = 0.0
    for s in range(1, n_segments + 1):
        for end in range(1, n_points + 1):
            ks = np.arange(1, min(n_lengths, end) + 1)
            totals = cost[s - 1, end - ks] + table[end - ks, ks - 1]
            best = int(totals.argmin())
            cost[s, end], choice[s, end] = totals[best], ks[best]
    lengths, end = [], n_points
    for s in range(n_segments, 0, -1):
        lengths.append(choice[s, end])
        end -= choice[s, end]
    assert end == 0
    return np.array(lengths[::-1])


def cutting_counts(total: int, n_segments: int, n_lengths: int) -> np.ndarray:
    """counts[s, t]: ways to split t units into s segments of 1..n_lengths units."""
    counts = np.zeros((n_segments + 1, total + 1))
    counts[0, 0] = 1.0
    for s in range(1, n_segments + 1):
        for k in range(1, n_lengths + 1):
            counts[s, k:] += counts[s - 1, :total + 1 - k]
    return counts


def random_cuts(counts: np.ndarray, total: int, n_segments: int, n_lengths: int, rng) -> np.ndarray:
    """Uniform draw among all cuttings."""
    lengths = []
    for s in range(n_segments, 0, -1):
        ks = np.arange(1, min(n_lengths, total) + 1)
        weights = counts[s - 1, total - ks]
        lengths.append(rng.choice(ks, p=weights / weights.sum()))
        total -= lengths[-1]
    return np.array(lengths)


def score(table: np.ndarray, lengths: np.ndarray) -> float:
    return float(table[lengths.cumsum() - lengths, lengths - 1].mean())


def events(cache: dict, episode: int) -> dict[str, np.ndarray]:
    """Steps at which something happens in an episode."""
    rows = slice(int(cache["ep_offset"][episode]), int(cache["ep_offset"][episode] + cache["ep_len"][episode]))
    side = np.sign(cache["xy"][rows].numpy() - WALL)
    out = {"room_crossing": np.flatnonzero((np.diff(side, axis=0) != 0).any(1)) + 1}
    if "distractor0_xy" in cache:
        jump = np.linalg.norm(np.diff(cache["distractor0_xy"][rows].numpy(), axis=0), axis=1)
        out["teleport"] = np.flatnonzero(jump > TELEPORT_JUMP) + 1
    return out


def hit_rate(steps: np.ndarray, lengths: np.ndarray, unit: int) -> tuple[int, int]:
    """(events with an inner cut within one unit, events)."""
    cuts = lengths.cumsum()[:-1] * unit
    return int((np.abs(steps[:, None] - cuts[None]) <= unit).any(1).sum()), len(steps)


def analyse(cache: dict, models_dir: Path, rng) -> tuple[list[dict], int]:
    flex = [load_model(p) for p in sorted(models_dir.glob("flex_s*/model.pt"))]
    fixed = [load_model(p) for p in sorted(models_dir.glob("fixed_s*/model.pt"))]
    if len(flex) < 2 or not fixed:
        raise ValueError(f"{models_dir}: need at least two flex_s* models and one fixed_s* model")
    unit, fixed_len = flex[0][1]["unit"], flex[0][1]["fixed_len"]
    if any((info["unit"], info["fixed_len"]) != (unit, fixed_len) for _, info in flex + fixed):
        raise ValueError(f"{models_dir}: models were trained with different units or fixed lengths")
    flex_tables = [error_table(m, cache, unit) for m, _ in flex]
    fixed_tables = [error_table(m, cache, unit) for m, _ in fixed]
    n_points, n_lengths = flex_tables[0].shape[1:]
    k = fixed_len // unit
    if n_points % k:
        raise ValueError("episodes are not a whole number of fixed segments long")
    n_segments = n_points // k
    equal = np.full(n_segments, k)
    counts = cutting_counts(n_points, n_segments, n_lengths)

    rows = []
    for episode in range(len(cache["ep_len"])):
        happened = events(cache, episode)
        draws = [random_cuts(counts, n_points, n_segments, n_lengths, rng) for _ in range(N_RANDOM)]
        result = {"episode": episode, "equal_by_fixed": np.mean([score(t[episode], equal) for t in fixed_tables])}
        pairs = list(itertools.permutations(range(len(flex)), 2))
        parts = {name: [] for name in ("best", "best_same_model", "shuffled", "random", "equal")}
        hits = {}
        lengths_used = []
        for chooser, judge in pairs:
            table = flex_tables[judge][episode]
            lengths = best_cuts(flex_tables[chooser][episode], n_segments)
            shuffles = [rng.permutation(lengths) for _ in range(N_RANDOM)]
            lengths_used.append(lengths.tolist())
            parts["best"].append(score(table, lengths))
            parts["best_same_model"].append(score(flex_tables[chooser][episode], lengths))
            parts["shuffled"].append(np.mean([score(table, x) for x in shuffles]))
            parts["random"].append(np.mean([score(table, x) for x in draws]))
            parts["equal"].append(score(table, equal))
            for name, steps in happened.items():
                best_hits = hit_rate(steps, lengths, unit)[0]
                shuffled_hits = np.mean([hit_rate(steps, x, unit)[0] for x in shuffles])
                h = hits.setdefault(name, [0.0, 0.0, 0])
                h[0] += best_hits / len(pairs)
                h[1] += shuffled_hits / len(pairs)
                h[2] = len(steps)
        result.update({name: float(np.mean(v)) for name, v in parts.items()})
        result["hits"], result["lengths"] = hits, lengths_used
        rows.append(result)
    return rows, unit


def interval(numerator: np.ndarray, denominator: np.ndarray, n: int = 5000) -> list[float]:
    """95% bootstrap interval of a ratio of sums over episodes (one row per episode)."""
    idx = np.random.default_rng(0).integers(0, len(numerator), (n, len(numerator)))
    return np.percentile(numerator[idx].sum(1) / denominator[idx].sum(1), [2.5, 97.5]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val", type=Path, nargs="+", required=True)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.val) != len(args.models):
        raise ValueError("give one --val cache per --models dir")

    rng = np.random.default_rng(0)
    per_seed = []
    for val, models in zip(args.val, args.models):
        rows, unit = analyse(torch.load(val, weights_only=True), models, rng)
        per_seed.append(rows)
    if len({len(rows) for rows in per_seed}) != 1:
        raise ValueError("caches hold different episodes")

    names = ("best", "best_same_model", "shuffled", "random", "equal", "equal_by_fixed")
    # Encoder seeds share episodes: average over seeds first, so episodes are the independent unit.
    # Latent scales differ between seeds, so each seed's errors are divided by its equal-cut mean.
    mean = {n: np.mean([[r[n] for r in rows] / np.mean([r["equal"] for r in rows]) for rows in per_seed], axis=0)
            for n in names}
    summary = {"episodes": len(per_seed[0]), "model_seeds": len(per_seed), "unit": unit,
               "equal_mse": [float(np.mean([r["equal"] for r in rows])) for rows in per_seed], "error_vs_equal": {}}
    print(f"{summary['episodes']} episodes, {len(per_seed)} model seed(s); mean error per segment, equal cuts = 1")
    for n in names:
        lo, hi = interval(mean[n], mean["equal"])
        summary["error_vs_equal"][n] = [float(mean[n].sum() / mean["equal"].sum()), lo, hi]
        print(f"  {n:16s} {summary['error_vs_equal'][n][0]:.3f}  [{lo:.3f}, {hi:.3f}]")
    for other in ("shuffled", "random", "equal_by_fixed"):
        lo, hi = interval(mean["best"], mean[other])
        summary[f"best_vs_{other}"] = [float(mean["best"].sum() / mean[other].sum()), lo, hi]
        print(f"  best / {other:14s} {summary[f'best_vs_{other}'][0]:.3f}  [{lo:.3f}, {hi:.3f}]")
    for event in per_seed[0][0]["hits"]:
        hits = np.mean([[r["hits"][event] for r in rows] for rows in per_seed], axis=0)  # (episodes, 3)
        lo, hi = interval(hits[:, 0], hits[:, 1])
        summary[event] = {"events": int(hits[:, 2].sum()), "best": float(hits[:, 0].sum() / hits[:, 2].sum()),
                          "shuffled": float(hits[:, 1].sum() / hits[:, 2].sum()),
                          "ratio": [float(hits[:, 0].sum() / hits[:, 1].sum()), lo, hi]}
        print(f"  {event}: {summary[event]['events']} events, cut nearby {100 * summary[event]['best']:.0f}% "
              f"(shuffled {100 * summary[event]['shuffled']:.0f}%), ratio {summary[event]['ratio'][0]:.2f} [{lo:.2f}, {hi:.2f}]")
    used = np.concatenate([np.ravel(r["lengths"]) for rows in per_seed for r in rows]).astype(int)
    summary["length_share"] = {int(k * unit): float((used == k).mean()) for k in range(1, used.max() + 1)}
    print("  best cuts' lengths:", {k: round(v, 2) for k, v in summary["length_share"].items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "per_seed": per_seed}, indent=1))


if __name__ == "__main__":
    main()
