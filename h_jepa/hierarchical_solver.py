
"""Hierarchical planner: one gradient solver per level of a hierarchical world model, planned top-down."""

import math
from collections.abc import Mapping
from typing import Any

import gymnasium as gym
import hydra
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from stable_worldmodel.solver.solver import (
    num_planning_calls,
    planning_call_index,
    decreasing_horizon_schedule,
)
from subgoal_hold import SubgoalHold

HORIZON_SCHEDULES = ('time', 'progress', 'min')
RULER_SEQUENCES = 64  # averaged to read time-scores (segment_horizon, deadline_cost)
DEADLINE_MODES = ('off', 'start', 'end')
TOP_COUNTDOWN_MODES = ('calls', 'none', 'steps')


def build_hierarchical_solver(cfg: Any, model: Any) -> "HierarchicalSolver":
    """Build one GradientSolver per level from cfg.solver.solvers.levelN."""
    level_models = [model.get_level(level) for level in range(1, model.num_levels + 1)]
    level_solvers = {}
    for level, level_model in enumerate(level_models, start=1):
        adapted_model = LevelCostModel(
            model=level_model,
            upper_models=level_models[level:],
        )
        level_solvers[level] = hydra.utils.instantiate(
            cfg.solver.solvers[f'level{level}'], model=adapted_model
        )

    return HierarchicalSolver(level_solvers=level_solvers, level_models=level_models)


class HierarchicalSolver:
    """Hierarchical wrapper that orchestrates one child solver per model level.

    Args:
        level_solvers: Mapping from 1-based level index to initialized solver.
        level_models: Per-level JEPA models of the hierarchical model, level 1 first.
    """

    def __init__(
        self,
        level_solvers: Mapping[int, Any],
        level_models: list[Any],
    ) -> None:
        self.level_solvers = dict(level_solvers)
        self.level_models = level_models

        self._n_envs: int | None = None
        self._action_dim: int | None = None
        self._config: Any = None
        self._clock_scale: float | None = None  # config.clock_scale

        # Subgoal reliability log (config.log_subgoals): finished records, and the subgoals
        # still being tracked against later observations as (record, subgoal latent, lower
        # plan's predicted latent at the checkpoint or None).
        self.subgoal_records: list[dict] = []
        self._pending_subgoals: list[tuple[dict, torch.Tensor, torch.Tensor | None]] = []
        self._raw_state: dict[str, np.ndarray] = {}
        self._hold: SubgoalHold | None = None  # config.subgoal_hold.enabled
        # config.warm_start: per warm-started level, each env's last plan as
        # (best action sequence on CPU, env step it was planned at), or None.
        self._warm_plans: dict[int, list[tuple[torch.Tensor, int] | None]] = {}

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:
        """Configure all child solvers with shared environment settings."""
        self._n_envs = n_envs
        self._config = config
        self._action_dim = int(np.prod(action_space.shape[1:]))

        hold_cfg = getattr(config, 'subgoal_hold', None)
        mode = getattr(config, 'horizon_schedule', 'time')
        if mode not in HORIZON_SCHEDULES:
            raise ValueError(f'horizon_schedule must be one of {HORIZON_SCHEDULES}, got {mode!r}.')
        if hold_cfg is not None and hold_cfg.enabled:
            top = len(self.level_models)
            bad = [level for level in hold_cfg.levels if level > top]
            if bad:
                raise ValueError(f'subgoal_hold.levels {bad} exceed the {top} model levels.')
            # A held subgoal is the upper plan's first prediction: one upper step ahead.
            due = {level: self._env_steps_per_step(level) for level in hold_cfg.levels}
            self._hold = SubgoalHold(hold_cfg, n_envs=n_envs, due_steps=due)
        else:
            if mode != 'time':
                raise ValueError(f"horizon_schedule={mode!r} needs subgoal_hold.enabled (it counts reached subgoals).")
            self._hold = None

        top_countdown = str(getattr(config, 'top_countdown', 'calls'))
        if top_countdown not in TOP_COUNTDOWN_MODES:
            raise ValueError(f'top_countdown must be one of {TOP_COUNTDOWN_MODES}, got {top_countdown!r}.')
        if top_countdown != 'calls':
            name = f'top_countdown={top_countdown!r}'
            if str(getattr(config, 'deadline_cost', 'off')) not in ('start', 'end'):
                raise ValueError(f"{name} needs deadline_cost 'start' or 'end': nothing else tells the top level "
                                 'the step limit.')
            if getattr(config, 'planner_deadline', None) is not None:
                raise ValueError(f'{name} cannot be combined with planner_deadline (it restarts the call countdown).')
            if getattr(config, 'cap_horizon', False):
                raise ValueError(f'{name} cannot be combined with cap_horizon.')
            if self._hold is not None:
                raise ValueError(f'{name} cannot be combined with subgoal_hold (hold schedules read the countdown).')
            warm_cfg = getattr(config, 'warm_start', None)
            if warm_cfg is not None and warm_cfg.enabled:
                raise ValueError(f'{name} cannot be combined with warm_start.')
            if getattr(config, 'time_cost', False):
                raise ValueError(f'{name} cannot be combined with time_cost.')
            if top_countdown == 'none' and int(self._level_plan_config(len(self.level_models)).horizon) == 1:
                raise ValueError(f'{name} needs a top-level horizon above 1 (at 1 the top level is always skipped).')

        self._clock_scale = getattr(config, 'clock_scale', None)
        if self._clock_scale is not None:
            self._clock_scale = float(self._clock_scale)
            if not self._clock_scale > 0:
                raise ValueError(f'clock_scale must be positive, got {self._clock_scale}.')
            if str(getattr(config, 'deadline_cost', 'off')) not in ('start', 'end'):
                raise ValueError("clock_scale needs deadline_cost 'start' or 'end': only they compare the steps "
                                 'left with predicted durations.')

        deadline = getattr(config, 'planner_deadline', None)
        if deadline is not None:
            if deadline <= 0:
                raise ValueError(f'planner_deadline must be positive, got {deadline}.')
            if self._hold is not None:
                raise ValueError('planner_deadline cannot be combined with subgoal_hold.')
            if getattr(config, 'cap_horizon', False) or str(getattr(config, 'deadline_cost', 'off')) != 'off':
                raise ValueError('planner_deadline cannot be combined with cap_horizon or deadline_cost.')

        warm_cfg = getattr(config, 'warm_start', None)
        self._warm_plans = {}
        if warm_cfg is not None and warm_cfg.enabled:
            top = len(self.level_models)
            bad = [level for level in warm_cfg.levels if not 1 <= level <= top]
            if bad:
                raise ValueError(f'warm_start.levels {bad} are not model levels (1..{top}).')
            self._warm_plans = {int(level): [None] * n_envs for level in warm_cfg.levels}

        self._segment_horizon = bool(getattr(config, 'segment_horizon', False))
        time_cost = bool(getattr(config, 'time_cost', False))
        top = len(self.level_models)
        segments = getattr(self.level_models[-1], 'segment_model', None)
        if self._segment_horizon or time_cost:
            if segments is None:
                raise ValueError('segment_horizon and time_cost need a top level with a time head (top_level_model).')
            if top < 3 or self._hold is not None or self._warm_plans:
                raise ValueError('segment_horizon and time_cost need 3+ levels, without subgoal_hold or warm_start.')
        self._deadline = str(getattr(config, 'deadline_cost', 'off'))
        if self._deadline not in DEADLINE_MODES:
            raise ValueError(f'deadline_cost must be one of {DEADLINE_MODES}, got {self._deadline!r}.')
        if self._deadline != 'off':
            if time_cost or getattr(config, 'cap_horizon', False):
                raise ValueError('deadline_cost cannot be combined with time_cost or cap_horizon.')
            if top < 2:
                raise ValueError('deadline_cost needs 2+ levels.')
            if int(self._level_plan_config(top).cost_last_n) != 1:
                raise ValueError('deadline_cost needs cost_last_n 1 at the top level.')
        predicted_lengths = self._deadline != 'off' and segments is not None and segments.fixed_len is None
        if self._segment_horizon or time_cost or predicted_lengths:
            # Random (normalised) actions lasting one step of the level below: the ruler that
            # relative time-scores are read against. The same sequences at every call.
            device = next(self.level_models[-1].parameters()).device
            self._ruler = torch.randn(
                RULER_SEQUENCES, self._env_steps_per_step(top - 1), self._action_dim,
                generator=torch.Generator().manual_seed(0),
            ).to(device)
        top_model = self.level_solvers[top].model
        top_model.time_cost = time_cost
        top_model.deadline = self._deadline
        if self._deadline != 'off':
            if predicted_lengths:
                top_model.deadline_step_len = None
                top_model.deadline_ruler = self._ruler
                top_model.deadline_unit = self._env_steps_per_step(top - 1)
            else:  # one length: fixed-length SegmentPredictor, or the original top level
                top_model.deadline_step_len = (
                    self._env_steps_per_step(top) if segments is None else segments.fixed_len
                )

        for level in sorted(self.level_solvers):
            self.level_solvers[level].configure(
                action_space=action_space,
                n_envs=n_envs,
                config=self._level_plan_config(level),
                level=level,
            )

    @property
    def n_envs(self) -> int:
        """Number of parallel environments."""
        return self._n_envs

    @property
    def action_dim(self) -> int:
        """Flattened action dimension including action_block grouping."""
        return self._action_dim * self._level_plan_config(1).action_block

    @property
    def horizon(self) -> int:
        """Planning horizon in timesteps."""
        return self._level_plan_config(1).horizon

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        """Make solver callable, forwarding to solve()."""
        return self.solve(*args, **kwargs)

    def solve(
        self,
        info_dict: dict,
        steps_taken: int,
        eval_budget: int,
    ) -> dict:
        """Plan top-down: each level's predicted latents become the goals of the level below.

        A level with planning horizon 1 (other than level 1) is skipped. Each planned level then
        takes its goal from one of two sources:
          - no plan from the level above (top level, or every level above was skipped): the real
            goal, measured at this level or, through skipped levels with
            ``horizon_one_goal_cost_space='upper'``, at the highest of them;
          - the level above planned: its first predicted latent (and macro-action), measured in
            the upper level's space.

        Horizons, skipping and goal sources are tracked per env. With the baseline config every
        env agrees, so each level is one solve over all envs. With ``subgoal_hold`` (or a
        per-env horizon schedule) envs can differ; each level is then solved once per group of
        envs that share a horizon and goal source, and a held level is not solved at all for
        envs that keep their subgoal (nor are the levels above it).
        """
        n = self._n_envs
        top = len(self.level_models)
        horizon_schedules = self._horizon_schedules(eval_budget=eval_budget)
        call_idx = planning_call_index(
            replanning_interval=self._replanning_interval(),
            steps_taken=steps_taken,
        )
        obs_embeddings = self._encode_all_levels(info_dict=info_dict, key='pixels')
        goal_embeddings = self._encode_all_levels(info_dict=info_dict, key='goal')
        log_subgoals = bool(getattr(self._config, 'log_subgoals', False))
        if log_subgoals:
            self._track_pending_subgoals(obs_embeddings, steps_taken)

        hold = self._hold
        keep: dict[int, np.ndarray] = {}
        if hold is not None:
            if steps_taken == 0:
                hold.reset()
            keep = hold.check(obs_embeddings, steps_taken)
        if steps_taken == 0:
            for plans in self._warm_plans.values():  # new episode: no previous plans
                plans[:] = [None] * n
        horizons = {
            level: self._level_horizons(level, horizon_schedules, call_idx)
            for level in range(1, top + 1)
        }
        if hold is not None:
            keep = hold.finalise(keep, horizons, steps_taken)

        # Per-env state carried down the hierarchy.
        handoff = None  # subgoals from the level above (see _handoff_from_groups)
        # Highest consecutively skipped level whose real goal the next planned level aims at
        # (horizon_one_goal_cost_space='upper'); 0 = none.
        skipped_goal_level = np.zeros(n, dtype=int)
        level1_groups = []

        for level in range(top, 0, -1):
            level_cfg = self._level_plan_config(level)
            level_h = horizons[level]
            kept = keep.get(level, np.zeros(n, dtype=bool))
            # A held level below keeps its subgoal, so this level's plan would not be used.
            idle = np.zeros(n, dtype=bool)
            for held_level, held_keep in keep.items():
                if held_level < level:
                    idle |= held_keep
            skip = (level_h == 1) if level > 1 else np.zeros(n, dtype=bool)
            has_sub = handoff['has'] if handoff is not None else np.zeros(n, dtype=bool)
            if self._segment_horizon and level == top - 1 and has_sub.any():
                # Plan for the predicted duration of the top level's first segment, even if
                # that is a single step of this level.
                handoff['segment_steps'] = self._segment_steps(handoff, obs_embeddings)
                level_h = np.where(has_sub, handoff['segment_steps'].round().astype(int), level_h)
                skip = skip & ~has_sub

            # A one-step upper plan produces no useful subgoal for the lower level, so skip
            # that solve and pass through an actual goal. 'upper' keeps the goal of the
            # highest skipped level so a chain of skipped levels projects the lower plan all
            # the way up to it.
            if level_cfg.horizon_one_goal_cost_space == 'upper':
                skipped_goal_level = np.where(
                    skip, np.where(skipped_goal_level > 0, skipped_goal_level, level), skipped_goal_level,
                )
            else:
                skipped_goal_level = np.where(skip, 0, skipped_goal_level)

            solve_mask = ~skip & ~idle & ~kept
            groups = []
            for h in sorted(set(level_h[solve_mask].tolist())):
                at_h = solve_mask & (level_h == h)
                envs = np.flatnonzero(at_h & has_sub)
                if envs.size:
                    groups.append(self._solve_group(
                        level, int(h), envs, info_dict, obs_embeddings, goal_embeddings,
                        handoff=handoff, goal_level=None,
                        steps_taken=steps_taken, eval_budget=eval_budget,
                    ))
                no_sub = at_h & ~has_sub
                goal_levels = np.where(skipped_goal_level > 0, skipped_goal_level, level)
                for goal_level in sorted(set(goal_levels[no_sub].tolist())):
                    envs = np.flatnonzero(no_sub & (goal_levels == goal_level))
                    groups.append(self._solve_group(
                        level, int(h), envs, info_dict, obs_embeddings, goal_embeddings,
                        handoff=None, goal_level=int(goal_level),
                        steps_taken=steps_taken, eval_budget=eval_budget,
                    ))

            for group in groups:
                if log_subgoals and group['handoff'] is not None:
                    self._record_subgoal(
                        level=level,
                        envs=group['envs'],
                        handoff=group['handoff'],
                        lower_diagnostics=group['result'].get('diagnostics', {}),
                        lower_predictions=group['result']['predictions']['predicted_embed_0'],
                        obs_embeddings=obs_embeddings,
                        steps_taken=steps_taken,
                        call_idx=call_idx,
                        lower_horizon=group['horizon'],
                    )
                if hold is not None and group['handoff'] is not None:
                    self._note_hold_predictions(level + 1, group, obs_embeddings)

            solved = np.zeros(n, dtype=bool)
            for group in groups:
                solved[group['envs']] = True
            skipped_goal_level = np.where(solved | kept, 0, skipped_goal_level)

            if level == 1:
                level1_groups = groups
                break
            handoff = self._handoff_from_groups(
                level, groups, kept, goal_embeddings, obs_embeddings, steps_taken,
            )

        return {'actions': self._merge_actions(level1_groups)}

    def _level_horizons(
        self,
        level: int,
        horizon_schedules: dict[int, list[int]],
        call_idx: int,
    ) -> np.ndarray:
        """This call's planning horizon at ``level`` for every env.

        'time' (baseline): the per-call timetable. For held levels, 'progress' uses the
        starting horizon minus subgoals reached (min 1), but still drops to 1 wherever the
        timetable does, so the planner aims straight at the goal at the end of the budget
        (progress = the fraction of distance closed on each released subgoal, summed);
        'min' takes the smaller of timetable and progress.
        """
        timetable = int(horizon_schedules[level][call_idx])
        horizons = np.full(self._n_envs, timetable, dtype=int)
        mode = getattr(self._config, 'horizon_schedule', 'time')
        if mode == 'time' or self._hold is None or level not in self._hold.levels:
            return horizons
        progress = np.maximum(
            1, np.ceil(int(horizon_schedules[level][0]) - self._hold.consumed[level] - 1e-9).astype(int),
        )
        if mode == 'progress':
            return np.where(timetable == 1, 1, progress)
        return np.minimum(horizons, progress)  # 'min'

    def _solve_group(
        self,
        level: int,
        planning_horizon: int,
        envs: np.ndarray,
        info_dict: dict,
        obs_embeddings: dict[str, torch.Tensor],
        goal_embeddings: dict[str, torch.Tensor],
        *,
        handoff: dict | None,
        goal_level: int | None,
        steps_taken: int,
        eval_budget: int,
    ) -> dict:
        """Solve ``level`` for the envs ``envs``, which share a horizon and a goal source:
        the level above's subgoals (``handoff``) or the real goal at ``goal_level``."""
        level_cfg = self._level_plan_config(level)
        level_info = dict(info_dict)
        level_info['embed_0'] = obs_embeddings[f'embed_{level}']
        level_info['action_cost_weight'] = level_cfg.action_cost_weight
        deadline = self._deadline != 'off' and level == len(self.level_models)
        if deadline:
            call_idx = planning_call_index(replanning_interval=self._replanning_interval(), steps_taken=steps_taken)
            level_info['steps_left'] = int(eval_budget) - call_idx * self._replanning_interval()
            if self._clock_scale is not None:
                # The same budget in the clock of the predicted durations it is compared with.
                level_info['steps_left_model'] = level_info['steps_left'] * self._clock_scale

        if handoff is None:
            # No plan from the level above: this is the top level, or every level above
            # was skipped (horizon 1). Aim at the real goal. It is measured at this level,
            # unless skipped levels with horizon_one_goal_cost_space='upper' passed down a
            # higher level; then every predicted step is encoded up to that level
            # (stride 1) and compared with the real goal there. This is also how the
            # _project configs measure level-1 cost in a level-k latent.
            level_info['goal_embed_0'] = goal_embeddings[f'embed_{goal_level}']
            level_info['goal_embed_0_level'] = goal_level
            level_info['goal_embed_0_in_upper_space'] = goal_level > level
            level_info['dense_upper_goal_projection'] = goal_level > level
            anchored = np.ones(len(envs), dtype=bool)
        else:
            # The level above planned (or holds a subgoal): follow it. The goal is its next
            # predicted latent (the next waypoint), compared in the upper level's latent
            # space after encoding this level's predictions at the upper level's stride.
            # The upper plan's macro-action is also a target (used when action_cost_weight > 0).
            level_info['goal_embed_0'] = handoff['goal']
            level_info['goal_action'] = handoff['action']
            level_info['goal_embed_0_in_upper_space'] = True
            if 'segment_steps' in handoff:  # any horizon: compare every step, cost_last_n picks the end
                level_info['goal_embed_0_level'] = level + 1
                level_info['dense_upper_goal_projection'] = True
            anchored = handoff['anchored'][envs]

        # num_subgoals, upper JEPA stride, and planning_horizon are coupled:
        # after stride-subsampling the level-N rollout (T+1 frames → ceil((T+1)/stride))
        # and dropping the context frame, exactly ceil((T+1)/stride)-1 frames remain to
        # compare against the subgoals. If num_subgoals doesn't match, criterion's
        # expand_as either crashes or — if cost_last_n accidentally equals num_subgoals —
        # silently compares the wrong temporal positions.
        goal_emb = level_info.get('goal_embed_0')
        if (
            level_info.get('goal_embed_0_in_upper_space', False)
            and torch.is_tensor(goal_emb)
            and goal_emb.shape[-2] > 1
        ):
            _stride = self.level_solvers[level].model.upper_models[0].temporal_stride
            _expected = (planning_horizon + _stride) // _stride - 1
            assert goal_emb.shape[-2] == _expected, (
                f'Level {level}: {goal_emb.shape[-2]} subgoals but upper temporal_stride={_stride} '
                f'with planning_horizon={planning_horizon} expects {_expected}'
            )

        all_envs = len(envs) == self._n_envs
        warm = level in self._warm_plans
        extra = {} if all_envs else {'active_envs': envs.tolist()}
        if warm:
            extra['init_action'], shifts = self._warm_init(level, planning_horizon, steps_taken)
        solver = self.level_solvers[level]
        result = solver.solve(
            info_dict=level_info,
            planning_horizon=planning_horizon,
            steps_taken=steps_taken,
            eval_budget=eval_budget,
            **extra,
        )
        if deadline:
            index, ends = solver.model.pop_deadline_choices()
            if len(index) != len(envs):
                raise RuntimeError(f'expected one final cost per env ({len(envs)}), got {len(index)}.')
            row = {env: i for i, env in enumerate(envs.tolist())}
            record = solver.solve_records[-1]
            record['steps_left'] = level_info['steps_left']
            if 'steps_left_model' in level_info:
                record['steps_left_model'] = level_info['steps_left_model']
            # Per env, for the returned plan: the scored latent (1 = first segment's end) and the
            # predicted env steps at each segment's end. None: env not solved in this call.
            record['deadline_index'] = [int(index[row[env]]) if env in row else None for env in range(self._n_envs)]
            record['deadline_steps'] = [
                [round(float(x), 2) for x in ends[row[env]]] if env in row else None for env in range(self._n_envs)
            ]
            if getattr(self._config, 'top_countdown', 'calls') != 'calls':
                # Per env: predicted env steps to the end of the scored segment.
                record['deadline_reach'] = [
                    round(float(ends[row[env]][int(index[row[env]]) - 1]), 2) if env in row else None
                    for env in range(self._n_envs)
                ]
        if warm:
            plans = self._warm_plans[level]
            for env in envs.tolist():
                plans[env] = (result['actions'][env].detach().cpu().clone(), steps_taken)
            # Per env: planning steps the warm plan was shifted by; -1 = cold start
            # (no usable plan); None = env not solved in this call.
            in_group = set(envs.tolist())
            solver.solve_records[-1]['warm_shift'] = [
                shifts[env] if env in in_group else None for env in range(self._n_envs)
            ]
        return {
            'envs': envs,
            'horizon': planning_horizon,
            'result': result,
            'handoff': handoff,     # where this group's goal came from (None: real goal)
            'anchored': anchored,   # per group env: is this level's goal anchored to the real goal
        }

    def _segment_steps(self, handoff: dict, obs_embeddings: dict[str, torch.Tensor]) -> np.ndarray:
        """Per env, the predicted duration of the top level's first segment in steps of the level
        below, kept within one step and the longest segment the model was trained on."""
        top = len(self.level_models)
        segments = self.level_models[-1].segment_model
        per_step = self._env_steps_per_step(top - 1)
        if segments.fixed_len is not None:  # trained on one length: nothing to predict
            return np.full(self._n_envs, segments.fixed_len / per_step)
        states = obs_embeddings[f'embed_{top}'][:, -1].float()
        steps = segments.durations(states, handoff['action'][:, 0].to(states), self._ruler)
        return steps.clamp(1, segments.max_len / per_step).cpu().numpy()

    def _warm_init(
        self, level: int, planning_horizon: int, steps_taken: int,
    ) -> tuple[torch.Tensor, list[int]]:
        """Initial plans for every env at ``level``: the env's previous plan with the steps
        executed since dropped from its front, else the prior mean (the cold start).

        Returns the (n_envs, planning_horizon, action_dim) initial plans and, per env, the
        planning steps its previous plan was shifted by (-1: cold start).
        """
        n = self._n_envs
        mean = self.level_solvers[level].prior_action_mean().detach().cpu()
        init = mean.view(1, 1, -1).repeat(n, planning_horizon, 1)
        shifts = [-1] * n
        per_step = self._env_steps_per_step(level)
        for env, stored in enumerate(self._warm_plans[level]):
            if stored is None:
                continue
            plan, planned_at = stored
            shift = (steps_taken - planned_at) // per_step
            rest = plan[shift:]
            if len(rest) == 0:
                continue  # plan fully executed: nothing left to start from
            m = min(len(rest), planning_horizon)
            init[env, :m] = rest[:m]
            shifts[env] = int(shift)
        return init, shifts

    def _handoff_from_groups(
        self,
        level: int,
        groups: list[dict],
        kept: np.ndarray,
        goal_embeddings: dict[str, torch.Tensor],
        obs_embeddings: dict[str, torch.Tensor],
        steps_taken: int,
    ) -> dict | None:
        """Subgoals ``level`` hands to the level below, per env.

        From each solved group: the plan's first predicted latent(s) and macro-action(s).
        If that slice includes the plan's last prediction and this level's own goal was the
        real goal (anchored), the last subgoal is replaced by the real goal's embedding.
        From held subgoals (``kept``): the stored ones. Envs with neither get ``has=False``.
        """
        n = self._n_envs
        parts = []  # (envs, goal, action, anchored, diagnostics, horizon, first_pred_idx)
        num_subgoals = self._level_plan_config(level).num_subgoals
        for group in groups:
            envs = group['envs']
            latents = group['result']['predictions']['predicted_embed_0']
            actions = group['result']['actions']
            first_pred_idx = 1 if latents.shape[1] > 1 else 0
            first_action_idx = max(0, first_pred_idx - 1)
            includes_last = first_pred_idx + num_subgoals >= latents.shape[1]
            next_goal = latents[:, first_pred_idx:first_pred_idx + num_subgoals].clone()
            next_action = actions[:, first_action_idx:first_action_idx + num_subgoals].clone()
            if next_action.shape[1] != next_goal.shape[1]:
                raise ValueError(
                    f"Level {level - 1}: got {next_action.shape[1]} action "
                    f"subgoals for {next_goal.shape[1]} state subgoals."
                )
            anchored = np.zeros(n, dtype=bool)
            if includes_last:
                # The upper planner's last prediction should converge to its goal, so
                # replace it with the ground truth goal embedding directly. Only valid if
                # the entire chain above is anchored — otherwise this level was not
                # optimizing toward goal_embeddings[level].
                anchored[envs] = group['anchored']
                if anchored.all():
                    next_goal[:, -1] = goal_embeddings[f'embed_{level}'].squeeze(1)
                elif anchored.any():
                    rows = torch.as_tensor(np.flatnonzero(anchored))
                    next_goal[rows, -1] = (
                        goal_embeddings[f'embed_{level}'].squeeze(1)[rows.to(goal_embeddings[f'embed_{level}'].device)]
                        .to(next_goal.device)
                    )
            parts.append((envs, next_goal, next_action, anchored, group['result'].get('diagnostics', {}),
                          group['horizon'], first_pred_idx))

        hold = self._hold
        held_here = hold is not None and level in hold.levels
        if len(parts) == 1 and len(parts[0][0]) == n and not kept.any() and not held_here:
            # Every env solved in one group and nothing to hold (always the case in the baseline).
            envs, goal, action, anchored, diagnostics, horizon, first_pred_idx = parts[0]
            return {
                'has': np.ones(n, dtype=bool), 'goal': goal, 'action': action, 'anchored': anchored,
                'diagnostics': {k: list(v) for k, v in diagnostics.items()},
                'upper_horizon': np.full(n, horizon), 'first_pred_idx': np.full(n, first_pred_idx),
                'age': np.zeros(n, dtype=int), 'held': np.zeros(n, dtype=bool),
            }
        if not parts and not kept.any():
            return None

        template = parts[0] if parts else None
        if template is not None:
            goal_shape, action_shape = template[1].shape[1:], template[2].shape[1:]
            dtype, action_dtype = template[1].dtype, template[2].dtype
        else:
            env = int(np.flatnonzero(kept)[0])
            goal_shape, action_shape = hold.stored(level, env)['goal'].shape, hold.stored(level, env)['action'].shape
            dtype, action_dtype = hold.stored(level, env)['goal'].dtype, hold.stored(level, env)['action'].dtype
        out = {
            'has': np.zeros(n, dtype=bool),
            'goal': torch.zeros((n, *goal_shape), dtype=dtype),
            'action': torch.zeros((n, *action_shape), dtype=action_dtype),
            'anchored': np.zeros(n, dtype=bool),
            'diagnostics': {},
            'upper_horizon': np.zeros(n, dtype=int),
            'first_pred_idx': np.ones(n, dtype=int),
            'age': np.zeros(n, dtype=int),
            'held': np.zeros(n, dtype=bool),
        }

        def set_diag(env: int, diagnostics: dict, index: int) -> None:
            for k, v in diagnostics.items():
                out['diagnostics'].setdefault(k, [float('nan')] * n)[env] = v[index]

        current = obs_embeddings[f'embed_{level}'][:, -1]
        for envs, goal, action, anchored, diagnostics, horizon, first_pred_idx in parts:
            for env in envs.tolist():
                out['has'][env] = True
                out['goal'][env] = goal[env]
                out['action'][env] = action[env]
                out['anchored'][env] = anchored[env]
                out['upper_horizon'][env] = horizon
                out['first_pred_idx'][env] = first_pred_idx
                set_diag(env, diagnostics, env)
                if held_here:
                    hold.store(
                        level, env, goal=goal[env], action=action[env], anchored=bool(anchored[env]),
                        diagnostics={k: v[env] for k, v in diagnostics.items()},
                        horizon=horizon, steps_taken=steps_taken, current=current[env],
                    )
                    out['held'][env] = True
        for env in np.flatnonzero(kept).tolist():
            state = hold.stored(level, env)
            out['has'][env] = True
            out['goal'][env] = state['goal']
            out['action'][env] = state['action']
            out['anchored'][env] = state['anchored']
            out['upper_horizon'][env] = state['horizon']
            out['age'][env] = steps_taken - state['set_step']
            out['held'][env] = True
            for k, v in state['diagnostics'].items():
                out['diagnostics'].setdefault(k, [float('nan')] * n)[env] = v
        return out

    def _note_hold_predictions(self, held_level: int, group: dict, obs_embeddings: dict) -> None:
        """For the 'predicted' reach test: where the plan just made by the level below a held
        level expects to be, ``predict_lookahead_calls`` planner calls after the next one,
        measured against the held subgoal."""
        hold = self._hold
        if (held_level not in hold.levels or hold.config.release_rule != 'ratio'
                or hold.config.reach_test == 'observed'):
            return
        steps = (1 + hold.config.predict_lookahead_calls) * self._replanning_interval()
        predictions = group['result']['predictions']['predicted_embed_0']
        device = obs_embeddings[f'embed_{held_level}'].device
        predicted = self._lower_prediction_up(held_level - 1, predictions, steps, device)
        if predicted is None:
            return
        for env in group['envs'].tolist():
            state = hold.stored(held_level, env)
            if state is not None:
                hold.note_prediction(
                    held_level, env, float(((predicted[env].float().cpu() - state['goal'][0].float().cpu()) ** 2).sum().sqrt()),
                )

    def _merge_actions(self, groups: list[dict]) -> torch.Tensor:
        """Level-1 actions for all envs from the level-1 solve groups."""
        if len(groups) == 1:
            return groups[0]['result']['actions']
        if len({group['horizon'] for group in groups}) != 1:
            raise ValueError('Level-1 groups must share one horizon.')
        actions = groups[0]['result']['actions'].clone()
        for group in groups[1:]:
            rows = torch.as_tensor(group['envs'])
            actions[rows] = group['result']['actions'][rows]
        return actions

    def pop_hold_events(self) -> list[dict]:
        """Return and clear the subgoal-hold release log (empty unless subgoal_hold is on)."""
        return [] if self._hold is None else self._hold.pop_events()

    # True environment state logged with each subgoal (whichever keys the env provides).
    RAW_STATE_KEYS = ('xy', 'goal_xy', 'qpos', 'distractor_xy')

    def observe_raw_info(self, info_dict: dict) -> None:
        """Keep the latest unnormalised env state (called by the policy every step)."""
        if not getattr(self._config, 'log_subgoals', False):
            return
        self._raw_state = {}
        for key in self.RAW_STATE_KEYS:
            if key in info_dict:
                value = np.asarray(info_dict[key], dtype=np.float64)
                self._raw_state[key] = value[:, -1] if value.ndim >= 3 else value  # drop history

    def _raw_state_of(self, env: int) -> dict[str, list]:
        return {key: value[env].tolist() for key, value in self._raw_state.items()}

    def _env_steps_per_step(self, level: int) -> int:
        """Environment steps covered by one planning step at ``level``."""
        steps = int(self._level_plan_config(1).action_block)
        for upper in range(2, level + 1):
            steps *= int(getattr(self.level_models[upper - 1], 'temporal_stride', 1))
        return steps

    def _lower_prediction_up(
        self,
        level: int,
        predictions: torch.Tensor,
        steps: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """The level-``level`` plan's predicted latent ``steps`` environment steps ahead,
        encoded up to level ``level + 1``; None if no predicted frame falls exactly there."""
        idx, rem = divmod(steps, self._env_steps_per_step(level))
        if rem or idx >= predictions.shape[1]:
            return None
        frame = predictions[:, idx:idx + 1].to(device).unsqueeze(1)  # (n_envs, 1 sample, 1 frame, D)
        with torch.no_grad():
            up, _ = self.level_solvers[level].model._project_to_goal_space(
                frame, None, use_upper_space=True, dense=True, goal_level=level + 1,
            )
        return up[:, 0, -1]

    def _record_subgoal(
        self,
        *,
        level: int,
        envs: np.ndarray,
        handoff: dict,
        lower_diagnostics: dict,
        lower_predictions: torch.Tensor,
        obs_embeddings: dict[str, torch.Tensor],
        steps_taken: int,
        call_idx: int,
        lower_horizon: int,
    ) -> None:
        """Start tracking the subgoals level ``level + 1`` just handed to ``level`` (for ``envs``).

        Distances are summed squared errors in level ``level + 1``'s latent space, the space
        (and scale) of the lower planner's own cost. Only the nearest subgoal is tracked
        when the upper level passes down several.

        The checkpoint is the first planner call at which the subgoal can be judged: its due
        step, or the next replan if that comes first (the subgoal is replaced there). The
        lower plan's predicted state at the checkpoint gives the distance it expects to the
        subgoal, and later the tracking error between that prediction and where the agent is.
        With subgoal_hold, a held subgoal is handed down again at later calls: ``held`` marks
        it and ``subgoal_age`` is the env steps since it was set (due/checkpoint are counted
        from this call either way).
        """
        upper = level + 1
        start = obs_embeddings[f'embed_{upper}'][:, -1].detach()
        subgoal = handoff['goal'][:, 0].detach().to(start.device)  # (n_envs, D)
        start_dist = ((start - subgoal) ** 2).sum(dim=-1).tolist()
        for first_pred_idx in sorted(set(handoff['first_pred_idx'][envs].tolist())):
            due_steps = int(first_pred_idx) * self._env_steps_per_step(upper)
            if 'segment_steps' in handoff:
                due_steps = int(lower_horizon) * self._env_steps_per_step(level)
            checkpoint_steps = min(due_steps, self._replanning_interval())
            predicted = self._lower_prediction_up(level, lower_predictions, checkpoint_steps, start.device)
            predicted_dist = (
                ((predicted - subgoal) ** 2).sum(dim=-1).tolist()
                if predicted is not None else [float('nan')] * subgoal.shape[0]
            )
            for env in envs[handoff['first_pred_idx'][envs] == first_pred_idx].tolist():
                record = {
                    'env': env,
                    'call_idx': int(call_idx),
                    'steps_taken': int(steps_taken),
                    'lower_level': level,
                    'upper_level': upper,
                    'lower_horizon': int(lower_horizon),
                    'upper_horizon': int(handoff['upper_horizon'][env]),
                    'due_steps': int(due_steps),
                    'checkpoint_steps': int(checkpoint_steps),
                    'anchored': bool(handoff['anchored'][env]),
                    'held': bool(handoff['held'][env]),
                    'subgoal_age': int(handoff['age'][env]),
                    'start_dist': start_dist[env],
                    'predicted_checkpoint_dist': predicted_dist[env],
                    **{f'lower_{k}': v[env] for k, v in lower_diagnostics.items()},
                    **{f'upper_{k}': v[env] for k, v in handoff['diagnostics'].items()},
                    **({'segment_steps': float(handoff['segment_steps'][env]) * self._env_steps_per_step(level)}
                       if 'segment_steps' in handoff else {}),  # predicted env steps, before rounding
                    'realised': {},  # env steps since the subgoal was set -> distance to it
                    'tracking_error': float('nan'),  # checkpoint: actual vs lower plan's prediction
                    'state': {0: self._raw_state_of(env)},  # env steps since set -> true env state
                }
                self._pending_subgoals.append(
                    (record, subgoal[env], None if predicted is None else predicted[env])
                )

    def _track_pending_subgoals(
        self,
        obs_embeddings: dict[str, torch.Tensor],
        steps_taken: int,
    ) -> None:
        """Measure each tracked subgoal against the current observation.

        A subgoal is tracked until one replanning interval past its due step, so the
        record holds the distance at (or just after) the moment it should be reached.
        """
        if steps_taken == 0:  # a new episode: earlier subgoals can no longer be reached
            self._flush_pending_subgoals()
            return

        still_pending = []
        for record, subgoal, predicted in self._pending_subgoals:
            elapsed = steps_taken - record['steps_taken']
            current = obs_embeddings[f"embed_{record['upper_level']}"][record['env'], -1]
            record['realised'][elapsed] = float(((current - subgoal) ** 2).sum())
            record['state'][elapsed] = self._raw_state_of(record['env'])
            if elapsed == record['checkpoint_steps'] and predicted is not None:
                record['tracking_error'] = float(((current - predicted) ** 2).sum())
            if elapsed < record['due_steps'] + self._replanning_interval():
                still_pending.append((record, subgoal, predicted))
            else:
                self.subgoal_records.append(record)
        self._pending_subgoals = still_pending

    def _flush_pending_subgoals(self) -> None:
        self.subgoal_records.extend(record for record, *_ in self._pending_subgoals)
        self._pending_subgoals = []

    def pop_subgoal_records(self) -> list[dict]:
        """Return and clear the subgoal log, including subgoals still being tracked."""
        self._flush_pending_subgoals()
        records, self.subgoal_records = self.subgoal_records, []
        return records

    def _level_plan_config(self, level: int) -> Any:
        """Return planning config for a specific hierarchy level."""
        return getattr(self._config, f'level{level}')

    def _replanning_interval(self) -> int:
        """Return the environment-step interval between solver calls."""
        return int(self._config.receding_horizon) * int(
            self._level_plan_config(1).action_block
        )

    def _pre_decay_horizon(self, level: int, *, fallback: int) -> int:
        level_cfg = self._level_plan_config(level)
        configured = getattr(level_cfg, 'pre_decay_horizon', None)
        if configured is None:
            configured = getattr(self.level_models[level], 'temporal_stride', fallback)

        horizon = int(configured)
        if horizon <= 0:
            raise ValueError(
                f'pre_decay_horizon must be positive for level {level}, got {horizon}.'
            )
        return horizon

    def _horizon_schedules(
        self,
        *,
        eval_budget: int,
    ) -> dict[int, list[int]]:
        """Build per-level horizon schedules for one evaluation: one countdown over the eval
        budget, or with ``planner_deadline`` one per deadline-long stretch of it."""
        calls = num_planning_calls(
            eval_budget=int(eval_budget),
            replanning_interval=self._replanning_interval(),
        )
        deadline = getattr(self._config, 'planner_deadline', None)
        if deadline is None:
            # Steps left at each call, for cap_horizon (refused together with planner_deadline).
            left = [int(eval_budget) - call * self._replanning_interval() for call in range(calls)]
            schedules = self._countdown_schedules(calls, steps_left=left)
        else:
            per_countdown = num_planning_calls(
                eval_budget=int(deadline),
                replanning_interval=self._replanning_interval(),
            )
            schedules = {level: [] for level in range(1, len(self.level_models) + 1)}
            for start in range(0, calls, per_countdown):
                countdown = self._countdown_schedules(min(per_countdown, calls - start))
                for level, schedule in countdown.items():
                    schedules[level] += schedule
        return schedules

    def _shortest_top_step(self) -> int:
        """Env steps of the shortest step the top level can take: its one length (original top
        level or fixed-length SegmentPredictor), else one step of the level below (the lower
        bound on predicted segments in _deadline_index and _segment_steps)."""
        top = len(self.level_models)
        segments = getattr(self.level_models[-1], 'segment_model', None)
        if segments is None:
            return self._env_steps_per_step(top)
        if segments.fixed_len is not None:
            return int(segments.fixed_len)
        return self._env_steps_per_step(top - 1)

    def _countdown_schedules(self, calls: int, steps_left: list[int] | None = None) -> dict[int, list[int]]:
        """Build recursive per-level horizon schedules for one countdown of ``calls`` calls.
        steps_left: env steps left at each call (needed by cap_horizon and top_countdown='steps').
        The top level counts down over the calls (top_countdown 'calls'), keeps its horizon
        ('none'), or keeps it as long as that many of its shortest steps fit in the steps left
        ('steps'). Lower levels count down once the level above reaches horizon 1."""
        schedules: dict[int, list[int]] = {}
        highest_level = len(self.level_models)

        for level in range(highest_level, 0, -1):
            level_cfg = self._level_plan_config(level)
            horizon = level_cfg.horizon
            if level == highest_level:
                top_countdown = getattr(self._config, 'top_countdown', 'calls')
                if top_countdown == 'none':
                    schedules[level] = [int(horizon)] * calls
                    continue
                if top_countdown == 'steps':
                    if steps_left is None:
                        raise ValueError("top_countdown='steps' needs the steps left at each call.")
                    step = self._shortest_top_step()
                    if self._clock_scale is not None:  # steps left in the clock of the top level's steps
                        steps_left = [math.ceil(n * self._clock_scale) for n in steps_left]
                    schedules[level] = [min(int(horizon), max(1, -(-n // step))) for n in steps_left]
                    continue
                schedules[level] = decreasing_horizon_schedule(
                    num_calls=calls,
                    configured_horizon=horizon,
                )
                if getattr(self._config, 'cap_horizon', False):
                    segments = getattr(self.level_models[-1], 'segment_model', None)
                    step = self._env_steps_per_step(level) if segments is None else segments.fixed_len
                    if step is None:
                        raise ValueError('cap_horizon needs top-level steps of one fixed length.')
                    if steps_left is None:
                        raise ValueError('cap_horizon needs the steps left at each call.')
                    schedules[level] = [min(h, max(1, -(-n // step))) for h, n in zip(schedules[level], steps_left)]
                continue

            upper_schedule = schedules[level + 1]
            pre_decay_horizon = self._pre_decay_horizon(level, fallback=horizon)
            try:
                tail_start = upper_schedule.index(1)
            except ValueError:
                schedules[level] = [pre_decay_horizon] * calls
                continue

            tail = decreasing_horizon_schedule(
                num_calls=calls - tail_start,
                configured_horizon=horizon,
            )
            schedules[level] = [pre_decay_horizon] * tail_start + tail

        return schedules

    def _encode_all_levels(
        self,
        info_dict: dict,
        key: str = 'pixels',
    ) -> dict[str, torch.Tensor]:
        """Encode one pixel-like stream through all hierarchy levels.

        Returns a dict with HJEPA-style keys: embed_1..embed_N.
        Actions are intentionally ignored.
        """
        encoded = self._level1_encode_info(info_dict, key)
        if encoded.get('pixels') is None:
            raise KeyError(f"Missing '{key}' key in info_dict for hierarchical planning.")

        goal_pixels = encoded['pixels']
        if not torch.is_tensor(goal_pixels):
            goal_pixels = torch.as_tensor(goal_pixels)

        model_device = next(self.level_models[0].parameters()).device
        goal_pixels = goal_pixels.to(model_device)

        # Match JEPA get_cost behavior if a sample axis is present.
        if goal_pixels.ndim >= 6:
            goal_pixels = goal_pixels[:, 0]

        encoded['pixels'] = goal_pixels
        for info_key, value in list(encoded.items()):
            if info_key == 'pixels':
                continue
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            value = value.to(model_device)
            if value.ndim >= 4:
                value = value[:, 0]
            encoded[info_key] = value

        outputs: dict[str, torch.Tensor] = {}

        # These observation/goal embeddings are fixed conditioning inputs for planning.
        # Detach them so repeated GD steps do not try to backprop through the same
        # encoder graph multiple times.
        with torch.no_grad():
            for level in range(1, len(self.level_models) + 1):
                jepa = self.level_models[level - 1]
                input_key = self._level_input_key(level)
                if input_key not in encoded:
                    raise KeyError(
                        f"Missing '{input_key}' for level {level} encoding."
                    )

                if level > 1:
                    encoded[input_key] = self._latest_context_window(
                        encoded[input_key],
                        jepa.temporal_window_size,
                    )

                level_out = jepa.encode(
                    encoded,
                    key=input_key,
                    chunk_temporal_inputs=level > 1,
                )

                encoded[f'embed_{level}'] = level_out['embed_0']
                outputs[f'embed_{level}'] = level_out['embed_0'][:, -1:].detach()

        return outputs

    def _level1_encode_info(self, info_dict: dict, key: str) -> dict[str, Any]:
        if key == 'goal':
            encoded = {'pixels': info_dict.get('goal')}
            if 'goal_proprio' in info_dict:
                encoded['proprio'] = info_dict['goal_proprio']
        else:
            encoded = {'pixels': info_dict.get(key)}
            if 'proprio' in info_dict:
                encoded['proprio'] = info_dict['proprio']

        return encoded

    @staticmethod
    def _level_input_key(level: int) -> str:
        return 'pixels' if level == 1 else f'embed_{level - 1}'

    @staticmethod
    def _latest_context_window(x: torch.Tensor, window_size: int) -> torch.Tensor:
        if x.shape[1] >= window_size:
            return x[:, -window_size:]

        prefix = x[:, :1].expand(-1, window_size - x.shape[1], *x.shape[2:])
        return torch.cat([prefix, x], dim=1)


class LevelCostModel(nn.Module):
    """Cost model for one level: rolls out in the level's own latent space and scores the
    predictions against the goal in the goal's latent space.

    ``get_cost`` runs three stages:
      1. roll out this level's predictor from ``embed_0`` with the candidate actions;
      2. if the goal lives at a higher level, encode the predicted latents (and, for the
         action cost, the candidate actions) up to that level with the upper JEPA encoders.
         The goal is usually the next waypoint of the level above, compared at that level's
         stride. When every level in between was skipped at horizon 1 with
         ``horizon_one_goal_cost_space='upper'``, the goal is the real goal at the highest
         skipped level, and the predictions are encoded up the chain at stride 1 ("dense"), so
         every predicted step is scored;
      3. compare with ``goal_embed_0`` (``JEPA.criterion``), plus the weighted action cost.
    """

    def __init__(
        self,
        model: Any,
        upper_models: list[Any],
    ) -> None:
        super().__init__()
        self.model = model
        self.upper_models = upper_models
        self.level = self.model.level
        self.time_cost = False  # config.time_cost, top level only
        self.deadline = 'off'   # config.deadline_cost, top level only (set by the hierarchical solver)
        self._deadline_choices = []  # per env batch: (scored index, segment ends) of each batch's best plan

    def rollout(self, info_dict: dict, action_candidates: torch.Tensor) -> dict:
        return self.model.rollout(info_dict, action_candidates)

    def get_latent_action_queue(self) -> torch.Tensor | None:
        """Forward latent-action queue access to the wrapped level model."""
        return self.model.get_latent_action_queue()

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        info_dict = self.rollout(info_dict, action_candidates)

        pred_emb = info_dict["predicted_embed_0"]
        use_upper_space = bool(info_dict.get('goal_embed_0_in_upper_space', True))
        goal_level = int(info_dict.get('goal_embed_0_level', self.level + 1))
        action_weight = float(info_dict.get("action_cost_weight", 0.0))
        pred_for_cost, action_for_cost = self._project_to_goal_space(
            pred_emb,
            action_candidates if action_weight != 0.0 else None,
            use_upper_space=use_upper_space,
            dense=bool(info_dict.get("dense_upper_goal_projection", False)),
            goal_level=goal_level,
        )

        if self.deadline != 'off':
            if self.upper_models:
                raise ValueError('deadline_cost applies to the top level only.')
            # Keep the current state (index 0, which the criterion drops) and the chosen latent.
            steps_left = (float(info_dict['steps_left_model']) if 'steps_left_model' in info_dict
                          else int(info_dict['steps_left']))
            index, ends = self._deadline_index(pred_emb, action_candidates, steps_left)
            chosen = pred_for_cost.gather(
                2, index[..., None, None].expand(*index.shape, 1, pred_for_cost.shape[-1]))
            pred_for_cost = torch.cat([pred_for_cost[:, :, :1], chosen], dim=2)

        cost_info = dict(info_dict)
        cost_info["predicted_embed_0"] = pred_for_cost
        cost = self.model.criterion(cost_info)
        if action_weight != 0.0:
            action_cost = self._action_cost(action_for_cost, cost_info)
            if action_cost is not None:
                cost = cost + action_weight * action_cost
        if self.time_cost:
            # A product needs no weight, and the unknown unit of the time-scores cancels when
            # plans are compared.
            log_time = self.model.segment_model.log_time(
                pred_emb[..., :-1, :], self.model.action_embed(action_candidates.flatten(0, 1)).view(
                    *action_candidates.shape[:-1], -1))
            cost = cost * log_time.exp().sum(dim=-1)
        if self.deadline != 'off' and not torch.is_grad_enabled():
            # The solver's final, gradient-free costs pick the returned plan (lowest cost).
            best = torch.argsort(cost, dim=1)[:, 0]
            rows = torch.arange(len(best), device=best.device)
            self._deadline_choices.append((index[rows, best].cpu(), ends[rows, best].cpu()))
        return cost

    def _deadline_index(
        self, pred_emb: torch.Tensor, action_candidates: torch.Tensor, steps_left: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per candidate plan: the index (1..H) of the predicted latent the cost scores, and the
        predicted env steps at the end of each segment, (B, S) and (B, S, H)."""
        b, s, h = action_candidates.shape[:3]
        if self.deadline_step_len is not None:
            lengths = pred_emb.new_full((b, s, h), float(self.deadline_step_len))
        else:
            segments = self.model.segment_model
            states = pred_emb[..., :-1, :].detach().flatten(0, 2).float()
            codes = action_candidates.detach().flatten(0, 2).to(states)
            steps = segments.durations(states, codes, self.deadline_ruler)
            # The same bounds as segment_horizon: one step of the level below to the longest
            # trained segment.
            steps = steps.clamp(1, segments.max_len / self.deadline_unit)
            lengths = (steps * self.deadline_unit).view(b, s, h).to(pred_emb.dtype)
        ends = lengths.cumsum(dim=-1)
        if self.deadline == 'start':
            index = (ends - lengths < steps_left).sum(dim=-1)
        else:  # 'end'
            index = (ends <= steps_left).sum(dim=-1)
        return index.clamp(min=1), ends

    def pop_deadline_choices(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Scored index and segment ends of the best plan per env, from the last solve's final
        costs, in the order the envs were solved."""
        choices, self._deadline_choices = self._deadline_choices, []
        return torch.cat([c[0] for c in choices]), torch.cat([c[1] for c in choices])

    def _project_to_goal_space(
        self,
        pred_emb: torch.Tensor,
        action_candidates: torch.Tensor | None,
        *,
        use_upper_space: bool,
        dense: bool,
        goal_level: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode predicted latents (and candidate actions) up to the goal's level."""
        if not self.upper_models or not use_upper_space:
            return pred_emb, None

        # Front-pad the predicted stream so that every window of the upper encoder is full.
        # Real-stride projection uses causal windows: pad window_size - 1. Dense (stride-1)
        # projection slides full windows over the stream: pad only when the stream is
        # shorter than one window. Actions get the same front pad, with zeros. With
        # window_size 1 (all paper models) the pad is 0.
        window_size = self.upper_models[0].temporal_window_size
        pad = max(0, window_size - pred_emb.shape[-2]) if dense else window_size - 1
        states = self._prefix_repeat_first(pred_emb, pad)

        pred_for_cost = self._encode_states_up(states, dense=dense, goal_level=goal_level)
        action_for_cost = None
        if action_candidates is not None:
            action_for_cost = self._encode_actions_up(
                states, action_candidates, pad=pad, dense=dense
            )
        return pred_for_cost, action_for_cost

    def _encode_states_up(
        self,
        states: torch.Tensor,
        *,
        dense: bool,
        goal_level: int,
    ) -> torch.Tensor:
        """Encode the padded predicted stream with the level above, then chain up to goal_level."""
        # None: each upper encoder uses its own temporal_stride.
        temporal_stride = 1 if dense else None
        b, s = states.shape[:2]
        input_key = f'embed_{self.level}'
        upper_out = self.upper_models[0].encode(
            {input_key: states.flatten(0, 1)},
            key=input_key,
            chunk_temporal_inputs=True,
            temporal_stride=temporal_stride,
        )
        for upper_level in range(self.level + 2, goal_level + 1):
            input_key = f'embed_{upper_level - 1}'
            upper_out = self.upper_models[upper_level - self.level - 1].encode(
                {input_key: upper_out['embed_0']},
                key=input_key,
                chunk_temporal_inputs=True,
                temporal_stride=temporal_stride,
            )
        return upper_out["embed_0"].unflatten(0, (b, s))

    def _encode_actions_up(
        self,
        states: torch.Tensor,
        action_candidates: torch.Tensor,
        *,
        pad: int,
        dense: bool,
    ) -> torch.Tensor:
        """Pool the candidate actions into the upper level's macro-actions."""
        upper_model = self.upper_models[0]
        b, s = states.shape[:2]
        # Embed, front-pad like the states, and pad the end to the state length so the
        # upper model chunks states and actions with the same windows.
        action_emb = self.model.action_embed(action_candidates)
        action_emb = self._prefix_zeros(action_emb, pad)
        action_emb = self._pad_zeros_to_length(action_emb, states.shape[-2])
        input_key = f'embed_{self.level}'
        chunked = upper_model._chunk_temporal_info(
            {input_key: states.flatten(0, 1), "action": action_emb.flatten(0, 1)},
            key=input_key,
            stride=1 if dense else upper_model.temporal_stride,
            window_size=upper_model.temporal_window_size,
        )
        pooled = upper_model.action_encoder(chunked["action"], chunked["action_mask"])

        # The final pooled action points beyond the final encoded upper state.
        return pooled.unflatten(0, (b, s))[..., :-1, :]

    def _action_cost(
        self,
        pred_action: torch.Tensor | None,
        info_dict: dict,
    ) -> torch.Tensor | None:
        target_action = info_dict.get("goal_action")
        if pred_action is None or target_action is None:
            return None

        cost_last_n = max(1, int(info_dict.get("cost_last_n", 1)))
        cost_window = min(cost_last_n, pred_action.shape[-2], target_action.shape[-2])
        pred_action = pred_action[..., -cost_window:, :]
        target_action = target_action[..., -cost_window:, :].expand_as(pred_action)

        cost = F.mse_loss(
            pred_action,
            target_action.detach(),
            reduction="none",
        )
        return cost.sum(dim=tuple(range(2, cost.ndim)))

    @staticmethod
    def _prefix_repeat_first(x: torch.Tensor, count: int) -> torch.Tensor:
        if count <= 0:
            return x

        prefix_shape = (*x.shape[:-2], count, x.shape[-1])
        prefix = x[..., :1, :].expand(prefix_shape)
        return torch.cat([prefix, x], dim=-2)

    @staticmethod
    def _prefix_zeros(x: torch.Tensor, count: int) -> torch.Tensor:
        if count <= 0:
            return x

        prefix = x.new_zeros(*x.shape[:-2], count, x.shape[-1])
        return torch.cat([prefix, x], dim=-2)

    @staticmethod
    def _pad_zeros_to_length(x: torch.Tensor, target_len: int) -> torch.Tensor:
        pad_len = target_len - x.shape[-2]
        if pad_len == 0:
            return x

        suffix = x.new_zeros(*x.shape[:-2], pad_len, x.shape[-1])
        return torch.cat([x, suffix], dim=-2)
