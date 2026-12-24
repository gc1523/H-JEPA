from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from collections.abc import Callable

import numpy as np
import torch
from loguru import logger as logging
from torchvision import tv_tensors

import stable_worldmodel as swm
from stable_worldmodel.solver import Solver


@dataclass(frozen=True)
class PlanConfig:
    """Configuration for the MPC planning loop.

    Attributes:
        horizon: Planning horizon; each call uses a decreasing schedule derived
            from it and the eval budget.
        receding_horizon: Number of steps to execute before re-planning.
        action_block: Number of times each action is repeated (frameskip).
        action_dim: Optional explicit per-step action dimension used by solvers.
        pre_decay_horizon: Optional lower-level horizon used before its
            resolved decay segment starts in hierarchical planning.
        horizon_one_goal_cost_space: For skipped upper levels with horizon 1,
            choose lower-level goal cost space: 'lower' keeps current behavior,
            'upper' projects lower predictions to the actual upper-level goal.
    """

    horizon: int
    receding_horizon: int
    action_block: int = 1
    action_dim: int | None = None
    pre_decay_horizon: int | None = None
    num_subgoals: int = 1
    cost_last_n: int = 1
    intermediate_cost_weight: float = 1.0
    action_cost_weight: float = 0.0
    horizon_one_goal_cost_space: str = 'lower'


@dataclass(frozen=True)
class SubgoalHoldConfig:
    """Hold an upper level's subgoal across planner calls until it is released.

    While a level's subgoal is held, that level (and every level above it) is not
    re-solved; the levels below keep replanning towards the held subgoal every call.
    Distances are Euclidean, in the held level's latent space.

    Attributes:
        enabled: Master switch; False reproduces the baseline exactly.
        levels: Upper levels whose subgoals are held (levels >= 2).
        release_rule: 'plateau' (default): release once the distance to the subgoal has
            not set a new best for ``patience`` calls in a row; uses only the episode's
            own distances. 'ratio' (ablation): the reach_* and stall_* thresholds below.
        patience: Plateau rule: calls without a new best distance before release.
        min_improvement: Plateau rule: a new best must beat the old one by this fraction
            (0.01 matches the gradient solver's early stopping).
        max_hold_factor: Release as timed out once held for this multiple of the
            subgoal's due time (one upper-level step), under either rule. None: never.

        The rest apply to release_rule='ratio' only; each can be switched off (None).
        Distances there are relative to the distance when the subgoal was set.
        reach_ratio: Release as reached once the remaining distance is at most this
            fraction of the starting distance. A larger value releases earlier,
            while the agent is still moving towards the subgoal. None: never.
        reach_test: How "reached" is judged: 'observed' (current distance),
            'predicted' (the level below's last plan predicted reaching it within
            ``predict_lookahead_calls`` more calls), or 'either'. 'predicted' is an
            ablation only: the predicted frame is the one the lower planner minimised its
            cost on, so it is biased low and releases at almost every call.
        predict_lookahead_calls: Lookahead of the 'predicted' test, in planner calls.
        stall_window: Release as stalled if the distance fell by less than
            ``stall_min_progress`` (fraction of the starting distance) over the last
            this-many planner calls. None: never.
        stall_min_progress: See ``stall_window``.
    """

    enabled: bool = False
    levels: tuple[int, ...] = (3,)
    release_rule: str = 'plateau'
    patience: int = 1
    min_improvement: float = 0.01
    reach_ratio: float | None = 0.3
    reach_test: str = 'observed'
    predict_lookahead_calls: int = 1
    stall_window: int | None = 2
    stall_min_progress: float = 0.05
    max_hold_factor: float | None = 3.0


@dataclass(frozen=True)
class WarmStartConfig:
    """Initialise a level's gradient solve from that level's previous plan.

    After each solve, every env's best action sequence is stored with the env step it
    was planned at. At the next solve of that level, the plan is shifted forward by the
    planning steps the env has since executed (elapsed env steps // env steps per step
    of that level) and used as the initial plan: sample 0 starts exactly on it, the
    other samples on it plus the usual prior noise. The solver pads a plan that is
    too short with the prior mean and truncates one that is too long. Envs with no
    stored plan (episode start) or whose plan was shifted away entirely start from
    the prior mean, as in the baseline. Works at any level, including level 1.

    Warm starting alone changes where GD starts, not when it stops: early stopping
    still waits for the solver's ``min_its``.

    Attributes:
        enabled: Master switch; False reproduces the baseline exactly.
        levels: Levels whose solves are warm-started.
    """

    enabled: bool = False
    levels: tuple[int, ...] = (3,)


@dataclass(frozen=True)
class HierarchicalPlanConfig:
    """Configuration container for hierarchical MPC planning.

    Attributes:
        receding_horizon: Number of high-level steps to execute before re-planning.
        levels: Per-level planning configs, ordered from level 1 upward. Also
            exposed as ``level1``, ``level2``, ... attributes.
        log_subgoals: Record every subgoal passed down a level boundary, with the
            planners' cost diagnostics and how close the agent actually got to it.
            Planning itself is unchanged.
        subgoal_hold: Hold upper-level subgoals until reached (see SubgoalHoldConfig).
        horizon_schedule: How held levels' horizons shrink. 'time': the fixed
            per-call timetable (baseline). 'progress': starting horizon minus the
            progress made on released subgoals (rounded up; release_rule 'plateau' adds
            each subgoal's fraction of distance closed, 'ratio' adds 1 per reached
            subgoal), switching to horizon 1 only where the timetable does.
            'min': the smaller of the two. 'progress' and 'min' need subgoal_hold.
        warm_start: Start each solve from the level's previous plan (see WarmStartConfig).
        segment_horizon: The level below the top plans for as long as the top level's first
            segment is predicted to take (or always takes, if the top level was trained on one
            length), instead of one fixed top-level step. Needs a flex_model.SegmentPredictor.
        time_cost: The top level minimises (distance to its goal) x (predicted duration of the
            whole plan) instead of the distance alone. Same requirement.
        cap_horizon: The top level never plans past the step limit: its horizon is at most the
            steps left divided by the length of one of its steps, rounded up. Needs top-level
            steps of one fixed length.
        deadline_cost: Which predicted top-level latent the cost scores, given the steps left.
            'off' (baseline): the last one. 'start': the end of the last segment that starts
            before the step limit. 'end': the end of the last segment that finishes within it
            (the first segment if none does). Segment lengths are predicted per candidate plan
            (fixed-length top levels: their one length), so for fixed lengths 'start' scores
            the same latent as cap_horizon. Needs cost_last_n 1 at the top level, and neither
            time_cost nor cap_horizon.
        top_countdown: How the top level's horizon changes over an episode. 'calls'
            (baseline): it counts down with the number of planning calls left. 'none': the
            configured horizon at every call. 'steps': the configured horizon, cut to the steps
            left divided by the shortest top-level step (rounded up), so only segments that
            cannot start before the step limit are dropped. 'none' and 'steps' need
            deadline_cost 'start' or 'end', and neither planner_deadline, cap_horizon,
            subgoal_hold, warm_start nor time_cost.
        planner_deadline: Env steps the horizon countdown is spread over, when shorter than
            the eval budget. If the goal is not reached by then, the countdown restarts over
            the next ``planner_deadline`` steps, or the steps left if fewer. None (baseline):
            one countdown over the whole eval budget.
        clock_scale: Model-clock steps per env step, given to the planner. Where the steps
            left meet predicted top-level durations (deadline_cost, top_countdown 'steps'),
            the steps left are multiplied by it. None (baseline): 1, with no conversion.
            Lower levels and segment_horizon are unchanged. Needs deadline_cost 'start' or 'end'.
    """

    receding_horizon: int
    levels: tuple[PlanConfig, ...] = ()
    log_subgoals: bool = False
    subgoal_hold: SubgoalHoldConfig = SubgoalHoldConfig()
    horizon_schedule: str = 'time'
    warm_start: WarmStartConfig = WarmStartConfig()
    segment_horizon: bool = False
    time_cost: bool = False
    cap_horizon: bool = False
    deadline_cost: str = 'off'
    top_countdown: str = 'calls'
    planner_deadline: int | None = None
    clock_scale: float | None = None

    def __getattr__(self, name: str) -> PlanConfig:
        index = name.removeprefix('level')
        if name.startswith('level') and index.isdigit() and 1 <= int(index) <= len(self.levels):
            return self.levels[int(index) - 1]
        raise AttributeError(name)


class Transformable(Protocol):
    """Protocol for reversible data transformations (e.g., normalizers, scalers)."""

    def transform(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover
        """Apply preprocessing to input data.

        Args:
            x: Input data as a numpy array.

        Returns:
            Preprocessed data as a numpy array.
        """
        ...

    def inverse_transform(
        self, x: np.ndarray
    ) -> np.ndarray:  # pragma: no cover
        """Reverse the preprocessing transformation.

        Args:
            x: Preprocessed data as a numpy array.

        Returns:
            Original data as a numpy array.
        """
        ...


class BasePolicy:
    """Base class for agent policies.

    Attributes:
        env: The environment the policy is associated with.
        type: A string identifier for the policy type.
    """

    env: Any
    type: str

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the base policy.

        Args:
            **kwargs: Additional configuration parameters.
        """
        self.env = None
        self.type = 'base'
        for arg, value in kwargs.items():
            setattr(self, arg, value)

    def get_action(self, obs: Any, **kwargs: Any) -> np.ndarray:
        """Get action from the policy given the observation.

        Args:
            obs: The current observation from the environment.
            **kwargs: Additional parameters for action selection.

        Returns:
            Selected action as a numpy array.

        Raises:
            NotImplementedError: If not implemented by a subclass.
        """
        raise NotImplementedError

    def set_env(self, env: Any) -> None:
        """Associate this policy with an environment.

        Args:
            env: The environment to associate.
        """
        self.env = env

    def reset(self) -> None:
        """Reset any internal policy state before a new rollout."""
        return None

    def _prepare_info(self, info_dict: dict) -> dict[str, torch.Tensor]:
        """Pre-process and transform observations.

        Applies preprocessing (via `self.process`) and transformations (via `self.transform`)
        to observation data. Used by subclasses like WorldModelPolicy.

        Args:
            info_dict: Raw observation dictionary from the environment.

        Returns:
            A dictionary of processed tensors.

        Raises:
            ValueError: If an expected numpy array is missing for processing.
        """
        self._align_proprio_to_processor(info_dict)

        for k, v in info_dict.items():
            is_numpy = isinstance(v, (np.ndarray | np.generic))

            if hasattr(self, 'process') and k in self.process:
                if not is_numpy:
                    raise ValueError(
                        f"Expected numpy array for key '{k}' in process, got {type(v)}"
                    )

                # flatten extra dimensions if needed
                shape = v.shape
                if len(shape) > 2:
                    v = v.reshape(-1, *shape[2:])

                # process and reshape back
                v = self.process[k].transform(v)
                v = v.reshape(shape)

            # collapse env and time dimensions for transform (e, t, ...) -> (e * t, ...)
            # then restore after transform
            if hasattr(self, 'transform') and k in self.transform:
                shape = None
                if is_numpy or torch.is_tensor(v):
                    if v.ndim > 2:
                        shape = v.shape
                        v = v.reshape(-1, *shape[2:])
                if k.startswith('pixels') or k.startswith('goal'):
                    # permute channel first for transform
                    if is_numpy:
                        v = np.transpose(v, (0, 3, 1, 2))
                    else:
                        v = v.permute(0, 3, 1, 2)
                v = torch.stack(
                    [self.transform[k](tv_tensors.Image(x)) for x in v]
                )
                is_numpy = isinstance(v, (np.ndarray | np.generic))

                if shape is not None:
                    v = v.reshape(*shape[:2], *v.shape[1:])

            if is_numpy and v.dtype.kind not in 'USO':
                v = torch.from_numpy(v)

            info_dict[k] = v

        return info_dict

    @staticmethod
    def _processor_dim(processor: Transformable | None) -> int | None:
        mean = getattr(processor, 'mean_', None)
        if mean is None:
            return None
        mean = np.asarray(mean)
        if mean.ndim == 0:
            return None
        return int(mean.shape[-1])

    @staticmethod
    def _merge_qpos_qvel_for_dim(
        info_dict: dict,
        *,
        prefix: str,
        target_dim: int,
    ) -> np.ndarray | None:
        qpos = info_dict.get(f'{prefix}qpos')
        qvel = info_dict.get(f'{prefix}qvel')
        if qpos is None or qvel is None:
            return None
        if not isinstance(qpos, (np.ndarray | np.generic)) or not isinstance(
            qvel,
            (np.ndarray | np.generic),
        ):
            return None

        candidates = (
            np.concatenate([qpos, qvel], axis=-1),
            np.concatenate([qpos[..., 2:], qvel], axis=-1),
        )
        for candidate in candidates:
            if candidate.shape[-1] == target_dim:
                return candidate
        return None

    def _align_proprio_to_processor(self, info_dict: dict) -> None:
        if not hasattr(self, 'process'):
            return

        for key, prefix in (('proprio', ''), ('goal_proprio', 'goal_')):
            if key not in info_dict or key not in self.process:
                continue
            value = info_dict[key]
            if not isinstance(value, (np.ndarray | np.generic)):
                continue

            target_dim = self._processor_dim(self.process.get(key))
            if target_dim is None or value.shape[-1] == target_dim:
                continue

            merged = self._merge_qpos_qvel_for_dim(
                info_dict,
                prefix=prefix,
                target_dim=target_dim,
            )
            if merged is not None:
                info_dict[key] = merged
                continue

            if value.shape[-1] - 2 == target_dim:
                info_dict[key] = value[..., 2:]


class RandomPolicy(BasePolicy):
    """Policy that samples random actions from the action space."""

    def __init__(self, seed: int | None = None, **kwargs: Any) -> None:
        """Initialize the random policy.

        Args:
            seed: Optional random seed for the action space.
            **kwargs: Additional configuration parameters.
        """
        super().__init__(**kwargs)
        self.type = 'random'
        self.seed = seed

    def get_action(self, obs: Any, **kwargs: Any) -> np.ndarray:
        """Get a random action from the environment's action space.

        Args:
            obs: The current observation (ignored).
            **kwargs: Additional parameters (ignored).

        Returns:
            A randomly sampled action.
        """
        return self.env.action_space.sample()

    def set_seed(self, seed: int) -> None:
        """Set the random seed for action sampling.

        Args:
            seed: The seed value.
        """
        if self.env is not None:
            self.env.action_space.seed(seed)


class WorldModelPolicy(BasePolicy):
    """Policy using a world model and planning solver for action selection."""

    def __init__(
        self,
        solver: Solver,
        config: PlanConfig | HierarchicalPlanConfig,
        process: dict[str, Transformable] | None = None,
        transform: dict[str, Callable[[torch.Tensor], torch.Tensor]]
        | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the world model policy.

        Args:
            solver: The planning solver to use.
            config: MPC planning configuration.
            process: Dictionary of data preprocessors for specific keys.
            transform: Dictionary of tensor transformations (e.g., image transforms).
            **kwargs: Additional configuration parameters.
        """
        super().__init__(**kwargs)

        self.type = 'world_model'
        self.cfg = config
        self.solver = solver
        self.process = process or {}
        self.transform = transform or {}
        self._action_buffer: deque[torch.Tensor] | None = None
        self.eval_budget: int | None = getattr(self, 'eval_budget', None)
        self._steps_taken = 0
        self._policy_call_count = 0

    @property
    def execution_plan_config(self) -> PlanConfig:
        """Return the low-level plan config used to execute environment actions."""
        if isinstance(self.cfg, PlanConfig):
            return self.cfg

        if self.cfg.level1 is None:
            raise ValueError(
                'HierarchicalPlanConfig.level1 must be provided for action execution.'
            )

        return self.cfg.level1

    @property
    def flatten_receding_horizon(self) -> int:
        """Receding horizon in environment steps (with frameskip)."""
        plan_cfg = self.execution_plan_config
        return self.cfg.receding_horizon * plan_cfg.action_block

    def set_env(self, env: Any) -> None:
        """Configure the policy and solver for the given environment.

        Args:
            env: The environment to associate with the policy.
        """
        self.env = env
        n_envs = getattr(env, 'num_envs', 1)
        self.solver.configure(
            action_space=env.action_space, n_envs=n_envs, config=self.cfg
        )
        self.reset()

        assert isinstance(self.solver, Solver), (
            'Solver must implement the Solver protocol'
        )

    def reset(self) -> None:
        """Clear action buffers and step counters for a new rollout."""
        self._action_buffer = deque(maxlen=self.flatten_receding_horizon)
        self._steps_taken = 0
        self._policy_call_count = 0

    def _remaining_eval_steps(self) -> int | None:
        """Return the remaining environment-step budget, if one is set."""
        if self.eval_budget is None:
            return None
        return max(0, self.eval_budget - self._steps_taken)

    def get_action(self, info_dict: dict, **kwargs: Any) -> np.ndarray:
        """Get action via planning with the world model.

        Args:
            info_dict: Current state information from the environment.
            **kwargs: Additional parameters for planning.

        Returns:
            The selected action(s) as a numpy array.
        """
        assert hasattr(self, 'env'), 'Environment not set for the policy'
        assert 'pixels' in info_dict, "'pixels' must be provided in info_dict"
        assert 'goal' in info_dict, "'goal' must be provided in info_dict"

        # Solvers that log the true environment state see it before preprocessing
        # normalises it in place.
        observe_raw_info = getattr(self.solver, 'observe_raw_info', None)
        if observe_raw_info is not None:
            observe_raw_info(info_dict)

        info_dict = self._prepare_info(info_dict)

        # need to replan if action buffer is empty
        if len(self._action_buffer) == 0:
            remaining_steps = self._remaining_eval_steps()
            if remaining_steps is not None and remaining_steps <= 0:
                raise RuntimeError('Evaluation step budget exhausted.')

            self._policy_call_count += 1
            print(f'policy call number: {self._policy_call_count}')
            outputs = self.solver(
                info_dict,
                steps_taken=self._steps_taken,
                eval_budget=self.eval_budget,
            )

            actions = outputs['actions']  # (num_envs, horizon, action_dim)
            keep_horizon = min(self.cfg.receding_horizon, actions.shape[1])
            plan = actions[:, :keep_horizon]

            # frameskip back to timestep
            plan = plan.reshape(
                self.env.num_envs,
                keep_horizon * self.execution_plan_config.action_block,
                -1,
            )

            self._action_buffer.extend(plan.transpose(0, 1))

        action = self._action_buffer.popleft()
        action = action.reshape(*self.env.action_space.shape)
        action = action.numpy()

        # post-process action
        if 'action' in self.process:
            action = self.process['action'].inverse_transform(action)

        self._steps_taken += 1
        return action  # (num_envs, action_dim)


def _load_model_with_attribute(run_name, attribute_name, cache_dir=None):
    """Helper function to load a model checkpoint and find a module with the specified attribute.

    Args:
        run_name: Path or name of the model run
        attribute_name: Name of the attribute to look for in the module (e.g., 'get_action', 'get_cost')
        cache_dir: Optional cache directory path

    Returns:
        The module with the specified attribute

    Raises:
        RuntimeError: If no module with the specified attribute is found
    """
    run_path = Path(run_name).expanduser()
    if run_path.suffix == '.ckpt':
        path = run_path
        if not path.exists() and not path.is_absolute():
            path = Path(cache_dir or swm.data.utils.get_cache_dir(), run_name)

        assert path.exists(), (
            f'Checkpoint path does not exist: {path}. Launch pretraining first.'
        )
    else:
        if not run_path.exists():
            run_path = Path(cache_dir or swm.data.utils.get_cache_dir(), run_name)

        if run_path.is_dir():
            ckpt_files = list(run_path.glob('*_object.ckpt'))
            ckpt_files.sort(key=lambda x: x.stat().st_ctime, reverse=True)
            path = ckpt_files[0]
            logging.info(f'Loading model from checkpoint: {path}')
        else:
            path = Path(f'{run_path}_object.ckpt')
            assert path.exists(), (
                f'Checkpoint path does not exist: {path}. Launch pretraining first.'
            )

    spt_module = torch.load(path, weights_only=False, map_location='cpu')

    def scan_module(module):
        if hasattr(module, attribute_name):
            if isinstance(module, torch.nn.Module):
                module = module.eval()
            return module
        for child in module.children():
            result = scan_module(child)
            if result is not None:
                return result
        return None

    result = scan_module(spt_module)
    if result is not None:
        return result

    raise RuntimeError(
        f"No module with '{attribute_name}' found in the loaded world model."
    )


def AutoCostModel(
    run_name: str, cache_dir: str | Path | None = None
) -> torch.nn.Module:
    """Load a model checkpoint and return the module with a `get_cost` method.

    Automatically scans the checkpoint for a module implementing a cost function
    (i.e., has a `get_cost` method) for use with planning solvers.

    Args:
        run_name: Path or name of the model run/checkpoint.
        cache_dir: Optional cache directory path. Defaults to HJEPA_HOME.

    Returns:
        The module with a `get_cost` method, set to eval mode.

    Raises:
        RuntimeError: If no module with `get_cost` is found in the checkpoint.
    """
    return _load_model_with_attribute(run_name, 'get_cost', cache_dir)


# Alias for backward compatibility and type hinting
Policy = BasePolicy
