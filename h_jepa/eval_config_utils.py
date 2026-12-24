from omegaconf import DictConfig

import stable_worldmodel as swm


def _is_hierarchical_solver(cfg: DictConfig) -> bool:
    """Return True when eval config selects HierarchicalSolver."""
    target = cfg.solver.get('_target_', '')
    return str(target).endswith('HierarchicalSolver')


def _optional_int(value) -> int | None:
    return None if value is None else int(value)


def _optional_float(value) -> float | None:
    return None if value is None else float(value)


def _build_hierarchical_plan_config(cfg: DictConfig) -> swm.HierarchicalPlanConfig:
    """Build HierarchicalPlanConfig from hierarchical_plan_config section."""
    hp_cfg = cfg.hierarchical_plan_config
    receding_horizon = int(hp_cfg.receding_horizon)

    def _build_level(level_key: str) -> swm.PlanConfig:
        level_cfg = hp_cfg[level_key]
        return swm.PlanConfig(
            horizon=int(level_cfg.horizon),
            receding_horizon=receding_horizon,
            action_block=int(level_cfg.get('action_block', 1)),
            action_dim=_optional_int(level_cfg.get('action_dim', None)),
            pre_decay_horizon=_optional_int(level_cfg.get('pre_decay_horizon', None)),
            num_subgoals=int(level_cfg.get('num_subgoals', 1)),
            cost_last_n=int(level_cfg.get('cost_last_n', 1)),
            intermediate_cost_weight=float(level_cfg.get('intermediate_cost_weight', 1.0)),
            action_cost_weight=float(level_cfg.get('action_cost_weight', 0.0)),
            horizon_one_goal_cost_space=str(
                level_cfg.get('horizon_one_goal_cost_space', 'lower')
            ),
        )

    num_levels = sum(1 for key in hp_cfg if str(key).startswith('level'))
    return swm.HierarchicalPlanConfig(
        receding_horizon=receding_horizon,
        levels=tuple(_build_level(f'level{level}') for level in range(1, num_levels + 1)),
        log_subgoals=bool(hp_cfg.get('log_subgoals', False)),
        subgoal_hold=_build_subgoal_hold_config(hp_cfg.get('subgoal_hold', None)),
        horizon_schedule=str(hp_cfg.get('horizon_schedule', 'time')),
        warm_start=_build_warm_start_config(hp_cfg.get('warm_start', None)),
        segment_horizon=bool(hp_cfg.get('segment_horizon', False)),
        time_cost=bool(hp_cfg.get('time_cost', False)),
        cap_horizon=bool(hp_cfg.get('cap_horizon', False)),
        deadline_cost=str(hp_cfg.get('deadline_cost', 'off')),
        top_countdown=str(hp_cfg.get('top_countdown', 'calls')),
        planner_deadline=_optional_int(hp_cfg.get('planner_deadline', None)),
        clock_scale=_optional_float(hp_cfg.get('clock_scale', None)),
    )


def _build_warm_start_config(warm_cfg: DictConfig | None) -> swm.WarmStartConfig:
    """Build WarmStartConfig; missing keys keep the dataclass defaults."""
    default = swm.WarmStartConfig()
    if warm_cfg is None:
        return default
    return swm.WarmStartConfig(
        enabled=bool(warm_cfg.get('enabled', default.enabled)),
        levels=tuple(int(level) for level in warm_cfg.get('levels', default.levels)),
    )


def _build_subgoal_hold_config(hold_cfg: DictConfig | None) -> swm.SubgoalHoldConfig:
    """Build SubgoalHoldConfig; missing keys keep the dataclass defaults."""
    if hold_cfg is None:
        return swm.SubgoalHoldConfig()
    default = swm.SubgoalHoldConfig()

    def opt(key, cast):
        value = hold_cfg.get(key, getattr(default, key))
        return None if value is None else cast(value)

    return swm.SubgoalHoldConfig(
        enabled=bool(hold_cfg.get('enabled', default.enabled)),
        levels=tuple(int(level) for level in hold_cfg.get('levels', default.levels)),
        release_rule=str(hold_cfg.get('release_rule', default.release_rule)),
        patience=int(hold_cfg.get('patience', default.patience)),
        min_improvement=float(hold_cfg.get('min_improvement', default.min_improvement)),
        reach_ratio=opt('reach_ratio', float),
        reach_test=str(hold_cfg.get('reach_test', default.reach_test)),
        predict_lookahead_calls=int(hold_cfg.get('predict_lookahead_calls', default.predict_lookahead_calls)),
        stall_window=opt('stall_window', int),
        stall_min_progress=float(hold_cfg.get('stall_min_progress', default.stall_min_progress)),
        max_hold_factor=opt('max_hold_factor', float),
    )


def _build_policy_plan_config(
    cfg: DictConfig,
) -> swm.PlanConfig | swm.HierarchicalPlanConfig:
    """Build policy plan config from eval yaml structure."""
    if _is_hierarchical_solver(cfg) and 'hierarchical_plan_config' in cfg:
        return _build_hierarchical_plan_config(cfg)

    plan_cfg = cfg.plan_config
    return swm.PlanConfig(
        horizon=int(plan_cfg.horizon),
        receding_horizon=int(plan_cfg.receding_horizon),
        action_block=int(plan_cfg.get('action_block', 1)),
        action_dim=_optional_int(plan_cfg.get('action_dim', None)),
        pre_decay_horizon=_optional_int(plan_cfg.get('pre_decay_horizon', None)),
        cost_last_n=int(plan_cfg.get('cost_last_n', 1)),
    )
