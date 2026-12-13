"""Hold upper-level subgoals across planner calls until the agent stops closing in on them.

Used by HierarchicalSolver when ``hierarchical_plan_config.subgoal_hold.enabled``. Per env and
held level it stores the subgoal handed down (latent, macro-action, anchoring), decides at each
planner call whether to keep it, and logs every release with its reason. It also accumulates the
progress made on released subgoals per level, which drives the 'progress' and 'min' horizon
schedules.

Release rules (``release_rule``), plus the timeout under either:
  plateau (default)  d_t = distance to the subgoal at planner call t (d_0 when set), m = best so far.
                     A call improves if d_t < m * (1 - min_improvement); release once ``patience``
                     calls in a row have not. Uses only the episode's own distances (no scale).
                     Progress added on release: p = 1 - m / d_0, clipped to [0, 1].
  ratio (ablation)   reached / predicted / stalled below; progress added: 1 per reached subgoal.

Release reasons:
  plateau         no new best distance for ``patience`` calls (plateau rule)
  reached         current distance <= reach_ratio x starting distance  (reach_test observed/either)
  predicted       the level below's last plan predicted that within the lookahead (predicted/either)
                  (ablation: that prediction is the lower planner's minimised cost, so it is
                  optimistic and fires at almost every call)
  timeout         held for max_hold_factor x the subgoal's due time
  stalled         distance fell by < stall_min_progress x start over the last stall_window calls
  schedule        the level's horizon dropped to 1 (the level is skipped: aim at the real goal)
  upper_released  a held level above was released, so this level gets a new subgoal anyway
  episode_end     a new episode started
"""

from typing import Any

import numpy as np
import torch

REACH_TESTS = ('observed', 'predicted', 'either')
RELEASE_RULES = ('plateau', 'ratio')
REACHED_REASONS = ('reached', 'predicted')


class SubgoalHold:
    """Per-env held subgoals for the configured upper levels.

    Args:
        config: SubgoalHoldConfig.
        n_envs: Number of parallel environments.
        due_steps: Environment steps until each held level's subgoal is due (one upper step).
    """

    def __init__(self, config: Any, n_envs: int, due_steps: dict[int, int]) -> None:
        if config.reach_test not in REACH_TESTS:
            raise ValueError(f'subgoal_hold.reach_test must be one of {REACH_TESTS}, got {config.reach_test!r}.')
        if config.release_rule not in RELEASE_RULES:
            raise ValueError(f'subgoal_hold.release_rule must be one of {RELEASE_RULES}, got {config.release_rule!r}.')
        if config.patience < 1:
            raise ValueError(f'subgoal_hold.patience must be >= 1, got {config.patience}.')
        if any(level < 2 for level in config.levels):
            raise ValueError(f'subgoal_hold.levels must be >= 2 (level 1 always replans), got {config.levels}.')
        self.config = config
        self.n_envs = int(n_envs)
        self.levels = tuple(sorted(int(level) for level in config.levels))
        self.due_steps = {level: int(due_steps[level]) for level in self.levels}
        self.held: dict[int, list[dict | None]] = {}
        self.consumed: dict[int, np.ndarray] = {}
        self.events: list[dict] = []
        self.last_step = 0  # steps_taken at the latest planner call
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """New episode: release everything still held and zero the progress counters."""
        for level in self.held:
            for env, state in enumerate(self.held[level]):
                if state is not None:
                    self._release(level, env, 'episode_end', self.last_step)
        self.held = {level: [None] * self.n_envs for level in self.levels}
        self.consumed = {level: np.zeros(self.n_envs, dtype=float) for level in self.levels}

    def is_held(self, level: int) -> np.ndarray:
        if level not in self.held:
            return np.zeros(self.n_envs, dtype=bool)
        return np.array([state is not None for state in self.held[level]])

    def stored(self, level: int, env: int) -> dict:
        return self.held[level][env]

    def store(
        self,
        level: int,
        env: int,
        *,
        goal: torch.Tensor,
        action: torch.Tensor,
        anchored: bool,
        diagnostics: dict,
        horizon: int,
        steps_taken: int,
        current: torch.Tensor,
    ) -> None:
        """Start holding the subgoal ``level`` just handed down for ``env``."""
        start = _dist(current, goal[0])
        self.held[level][env] = {
            'goal': goal.detach().cpu().clone(),       # (num_subgoals, D), level-``level`` latent
            'action': action.detach().cpu().clone(),   # (num_subgoals, A)
            'anchored': bool(anchored),
            'diagnostics': dict(diagnostics),
            'horizon': int(horizon),
            'set_step': int(steps_taken),
            'start_dist': start,
            'dists': [start],                          # distance at each planner call since set
            'best_dist': start,                        # plateau rule: best distance so far
            'since_best': 0,                           # plateau rule: calls since a new best
            'predicted_dist': float('nan'),            # level below's predicted distance (lookahead)
            'calls': 0,
        }

    def note_prediction(self, level: int, env: int, predicted_dist: float) -> None:
        state = self.held[level][env]
        if state is not None:
            state['predicted_dist'] = float(predicted_dist)

    # --------------------------------------------------------------- decisions
    def check(self, obs_embeddings: dict[str, torch.Tensor], steps_taken: int) -> dict[int, np.ndarray]:
        """Measure every held subgoal against the current observation; release those that are
        due for release. Returns, per held level, which envs still hold."""
        self.last_step = int(steps_taken)
        for level in self.levels:
            current = obs_embeddings[f'embed_{level}'][:, -1]
            for env, state in enumerate(self.held[level]):
                if state is None:
                    continue
                dist = _dist(current[env], state['goal'][0])
                state['dists'].append(dist)
                state['calls'] += 1
                if dist < state['best_dist'] * (1.0 - self.config.min_improvement):
                    state['since_best'] = 0
                else:
                    state['since_best'] += 1
                state['best_dist'] = min(state['best_dist'], dist)
                reason = self._release_reason(level, state, dist, steps_taken)
                if reason is not None:
                    self._release(level, env, reason, steps_taken, dist=dist)
                    if self.config.release_rule == 'plateau':
                        self.consumed[level][env] += _progress(state)
                    elif reason in REACHED_REASONS:
                        self.consumed[level][env] += 1
        return {level: self.is_held(level) for level in self.levels}

    def _release_reason(self, level: int, state: dict, dist: float, steps_taken: int) -> str | None:
        cfg = self.config
        age = steps_taken - state['set_step']
        if cfg.max_hold_factor is not None and age >= cfg.max_hold_factor * self.due_steps[level]:
            return 'timeout'
        if cfg.release_rule == 'plateau':
            return 'plateau' if state['since_best'] >= cfg.patience else None
        start = max(state['start_dist'], 1e-12)
        if cfg.reach_ratio is not None:
            if cfg.reach_test in ('observed', 'either') and dist <= cfg.reach_ratio * start:
                return 'reached'
            if (cfg.reach_test in ('predicted', 'either')
                    and state['predicted_dist'] <= cfg.reach_ratio * start):  # NaN compares False
                return 'predicted'
        window = cfg.stall_window
        if window is not None and len(state['dists']) > window:
            progress = (state['dists'][-1 - window] - dist) / start
            if progress < cfg.stall_min_progress:
                return 'stalled'
        return None

    def finalise(
        self,
        keep: dict[int, np.ndarray],
        horizons: dict[int, np.ndarray],
        steps_taken: int,
    ) -> dict[int, np.ndarray]:
        """Release holds whose level is skipped this call (horizon 1), then cascade: when a held
        level is released it re-plans, so every held level below it must re-plan too."""
        for level in self.levels:
            for env in np.flatnonzero(keep[level] & (horizons[level] == 1)):
                self._release(level, int(env), 'schedule', steps_taken)
                keep[level][env] = False
        for upper in reversed(self.levels):
            released = ~keep[upper]
            for lower in self.levels:
                if lower >= upper:
                    continue
                for env in np.flatnonzero(keep[lower] & released):
                    self._release(lower, int(env), 'upper_released', steps_taken)
                    keep[lower][env] = False
        return keep

    def _release(self, level: int, env: int, reason: str, steps_taken: int, dist: float | None = None) -> None:
        state = self.held[level][env]
        if dist is None:
            dist = state['dists'][-1]
        self.events.append({
            'env': int(env),
            'level': int(level),
            'reason': reason,
            'set_step': state['set_step'],
            'release_step': int(steps_taken),
            'age': int(steps_taken) - state['set_step'],
            'due_steps': self.due_steps[level],
            'calls_held': state['calls'],
            'horizon': state['horizon'],
            'start_dist': state['start_dist'],
            'release_dist': float(dist),
            'best_dist': state['best_dist'],
            'progress': _progress(state),
            'predicted_dist': state['predicted_dist'],
            'dists': list(state['dists']),
        })
        self.held[level][env] = None

    def pop_events(self) -> list[dict]:
        """Return and clear the release log, first releasing (as 'episode_end') and
        resetting whatever is still held."""
        self.reset()
        events, self.events = self.events, []
        return events


def _progress(state: dict) -> float:
    """Fraction of the starting distance closed at best: 1 - m / d_0, clipped to [0, 1]."""
    start = max(state['start_dist'], 1e-12)
    return float(min(1.0, max(0.0, 1.0 - state['best_dist'] / start)))


def _dist(a: torch.Tensor, b: torch.Tensor) -> float:
    """Euclidean distance between two latents (any devices)."""
    return float(((a.detach().float().cpu() - b.detach().float().cpu()) ** 2).sum().sqrt())
