#!/usr/bin/env bash
# Paired baseline vs runtime-planning variants (subgoal hold, warm start): one process per (env, variant, seed), all in parallel,
# spread round-robin over the visible GPUs. Every run writes to $OUT/<env>/<variant>/seed<s>/
# (eval_config.yaml, metrics.yaml, planning_*.json, chunks/) plus a log in $OUT/logs/.
# A finished task is skipped on rerun, so rerunning the script resumes interrupted runs.
#
# Usage (from the repo root, venv active so HJEPA_HOME is set):
#   bash h_jepa/scripts/run_hold_experiments.sh                    # everything below
#   ENVS="ant" VARIANTS="baseline hold_progress" bash h_jepa/scripts/run_hold_experiments.sh
#   EXTRA="eval.num_eval=2" OUT=~/canary bash h_jepa/scripts/run_hold_experiments.sh   # quick test
#   OUT=~/warm_results VARIANTS="baseline min0 warm warm_min0" bash h_jepa/scripts/run_hold_experiments.sh
#   OUT=~/speed_results ENVS=fourroom VARIANTS="baseline agent050 agent150 agent200 all050 all150 all200" \
#     bash h_jepa/scripts/run_hold_experiments.sh   # speed shift; summarise with analyse_speed_sweep.py
#   OUT=~/limit_results ENVS=fourroom VARIANTS="baseline limit150 limit300 limit420 deadline90 deadline120 deadline150" \
#     bash h_jepa/scripts/run_hold_experiments.sh   # step limit / deadline told to the planner (210 in the baseline); analyse_step_limit.py
# On Slurm, submit h_jepa/scripts/slurm/hold_experiments.sbatch instead (it calls this script).
# Compare afterwards, e.g.:
#   python h_jepa/scripts/compare_runs.py --a $OUT/ant/baseline/seed* --b $OUT/ant/hold_progress/seed* --names base hold
set -euo pipefail
set -f  # no globbing: hydra list overrides contain [ ]

OUT=${OUT:-$HOME/hold_results}
ENVS=${ENVS:-"ant fourroom"}
SEEDS=${SEEDS:-"42 43 44"}
VARIANTS=${VARIANTS:-"baseline hold_time hold_progress hold_min"}
EXTRA=${EXTRA:-}   # extra hydra overrides for every run
: "${HJEPA_HOME:?activate the venv (sets HJEPA_HOME) first}"

# Common to every run: seeded env resets (needed for paired comparisons) and the subgoal log.
COMMON="+eval.seed_envs=true +hierarchical_plan_config.log_subgoals=true"
HOLD="+hierarchical_plan_config.subgoal_hold.enabled=true"
WARM="+hierarchical_plan_config.warm_start.enabled=true"   # L3 by default
MIN0="++solver.solvers.level3.min_its=0"   # L3 early stopping decided by the solver's own rule alone
MIN0_L2="++solver.solvers.level2.min_its=0"
MIN0_L1="++solver.solvers.level1.min_its=0"

# FourRoom speed shift: the released model with the agent at a multiple of its training speed
# (2.5 px/step). The step limit is divided by the same factor (210 at 1x), so a run allows the
# same travel distance at every speed.
#   agent<pct>: only the agent changes speed; the distractors keep theirs.
#   all<pct>:   the distractors' speed and mean time between teleports (35 steps at 1x) scale
#               too, i.e. the same world played faster or slower.
AGENT050="world.agent_speed=1.25 eval.eval_budget=420"
AGENT150="world.agent_speed=3.75 eval.eval_budget=140"
AGENT200="world.agent_speed=5.0 eval.eval_budget=105"
WORLD050="world.distractor_speed=1.25 world.distractor_explore.teleport_tau=70"
WORLD150="world.distractor_speed=3.75 world.distractor_explore.teleport_tau=23.3333333"
WORLD200="world.distractor_speed=5.0 world.distractor_explore.teleport_tau=17.5"

variant_overrides() {
  case "$1" in
    baseline)      echo "" ;;                                                        # unchanged planner
    hold_time)     echo "$HOLD" ;;                                                   # #3 only
    hold_progress) echo "$HOLD +hierarchical_plan_config.horizon_schedule=progress" ;; # #3 + #4
    hold_min)      echo "$HOLD +hierarchical_plan_config.horizon_schedule=min" ;;    # #3 + #4 (min form)
    min0)          echo "$MIN0" ;;                                                   # no L3 min_its
    warm)          echo "$WARM" ;;                                                   # L3 warm start
    warm_min0)     echo "$WARM $MIN0" ;;                                             # both
    w23)           echo "$WARM +hierarchical_plan_config.warm_start.levels=[2,3] $MIN0 $MIN0_L2" ;;        # + L2
    w123)          echo "$WARM +hierarchical_plan_config.warm_start.levels=[1,2,3] $MIN0 $MIN0_L2 $MIN0_L1" ;; # + L1
    agent050)      echo "$AGENT050" ;;                                               # speed shift (FourRoom only)
    agent150)      echo "$AGENT150" ;;
    agent200)      echo "$AGENT200" ;;
    all050)        echo "$AGENT050 $WORLD050" ;;
    all150)        echo "$AGENT150 $WORLD150" ;;
    all200)        echo "$AGENT200 $WORLD200" ;;
    seg_*)         echo "$(variant_overrides "top_${1#seg_}") +hierarchical_plan_config.segment_horizon=true" ;; # + level 2 plans for the predicted segment duration
    segtime_*)     echo "$(variant_overrides "seg_${1#segtime_}") +hierarchical_plan_config.time_cost=true" ;;     # + level 3 also minimises time
    cap_*)         echo "$(variant_overrides "${1#cap_}") +hierarchical_plan_config.cap_horizon=true" ;; # any fixed-length variant, never planning past the step limit
    dl_*)          echo "$(variant_overrides "${1#dl_}") +hierarchical_plan_config.deadline_cost=start" ;; # top level scores the last segment starting before the step limit
    dlend_*)       echo "$(variant_overrides "${1#dlend_}") +hierarchical_plan_config.deadline_cost=end" ;; # ... the last segment ending within it
    long_*)        echo "$(variant_overrides "top_${1#long_}") hierarchical_plan_config.level3.horizon=12" ;; # top_<run> looking twice as far ahead: 12 x 20 steps, the reach of 6 segments of 40
    longeq_*)      echo "$(variant_overrides "long_${1#longeq_}") solver.solvers.level3.num_samples=100" ;;    # same, with half the samples, so level 3 costs about the same per iteration as top_<run>
    top_*)         echo "+top_level_model=${FLEX_MODELS:?set FLEX_MODELS to the folder with seed*/<run>_s<TRAIN_SEED>}/seed${seed:-}/${1#top_}_s${TRAIN_SEED:-1}" ;; # retrained top level, e.g. top_fixedm8 (FourRoom only)
    limit150)      echo "eval.eval_budget=150" ;;                                    # step limit alone (FourRoom only)
    limit300)      echo "eval.eval_budget=300" ;;
    limit420)      echo "eval.eval_budget=420" ;;
    deadline[0-9]*) echo "+hierarchical_plan_config.planner_deadline=${1#deadline}" ;; # planner told <n> steps; the episode keeps its own limit (any env)
    ahead10)       echo "hierarchical_plan_config.level3.horizon=10" ;;              # level 3 looks twice as far ahead: 10 x 20 steps (AntMaze only)
    ahead10eq)     echo "hierarchical_plan_config.level3.horizon=10 solver.solvers.level3.num_samples=200" ;; # same with half the samples: about the baseline's compute per iteration
    levels4)       echo "" ;;                                                        # released 4-level model and its own planner config (<env>_l4); top level steps 40 env steps
    *) echo "unknown variant $1" >&2; return 1 ;;
  esac
}

# Check every variant before starting anything: an error inside a run's command line is ignored
# by the shell, and the run would silently use the baseline settings.
for variant in $VARIANTS; do
  variant_overrides "$variant" > /dev/null || exit 1
  case "$variant" in agent[0-9]*|all[0-9]*|limit[0-9]*|top_*|long_*|longeq_*|seg_*|segtime_*|cap_*|dl_*|dlend_*)
    if [ "$ENVS" != "fourroom" ]; then echo "$variant needs ENVS=fourroom" >&2; exit 1; fi ;;
  ahead10|ahead10eq)
    if [ "$ENVS" != "ant" ]; then echo "$variant needs ENVS=ant" >&2; exit 1; fi ;;
  esac
done

# GPUs to spread runs over: the ones Slurm (or the user) made visible, else all.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=, read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
else
  mapfile -t GPUS < <(seq 0 $(($(nvidia-smi -L | wc -l) - 1)))
fi
N_GPUS=${#GPUS[@]}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$OUT/logs"

# CPU threads per run: an even share of the CPUs available (the Slurm allocation, else all
# cores), at least 1. Without this every process starts one OpenMP thread per core of the
# node, which exceeds Slurm's limits ("libgomp: Thread creation failed").
N_RUNS=$(( $(wc -w <<< "$ENVS") * $(wc -w <<< "$VARIANTS") * $(wc -w <<< "$SEEDS") ))
N_CPUS=${SLURM_CPUS_PER_TASK:-$(nproc)}
THREADS=${THREADS:-$(( N_CPUS / N_RUNS > 0 ? N_CPUS / N_RUNS : 1 ))}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS NUMEXPR_NUM_THREADS=$THREADS
echo "writing to $OUT: $N_RUNS runs on $N_GPUS GPU(s), $THREADS CPU thread(s) each"

i=0
for env in $ENVS; do
  for variant in $VARIANTS; do
    for seed in $SEEDS; do
      dir="$OUT/$env/$variant/seed$seed"
      log="$OUT/logs/${env}_${variant}_seed${seed}.log"
      levels=3; [ "$variant" = levels4 ] && levels=4
      ckpt="$HJEPA_HOME/ckpts/$env/${env}_hjepa_l$levels/seed$seed/${env}_hjepa_l${levels}_object.ckpt"
      gpu=${GPUS[$((i % N_GPUS))]}; i=$((i + 1))
      (
        cd "$REPO/h_jepa"
        # Up to 3 attempts: CUDA start-up sometimes fails with "device(s) is/are busy or
        # unavailable" when many processes start on one GPU. Only that error is retried;
        # finished tasks are kept, so a retry resumes where the run stopped.
        for attempt in 1 2 3; do
          if CUDA_VISIBLE_DEVICES=$gpu MUJOCO_GL=egl PYTHONUNBUFFERED=1 python eval.py --config-name "${env}_l$levels" \
              seed="$seed" policy="$ckpt" output.dir="$dir" $COMMON $(variant_overrides "$variant") $EXTRA \
              > "$log" 2>&1; then
            echo "done   $env $variant seed$seed"; break
          elif [ "$attempt" -lt 3 ] && grep -q "busy or unavailable" "$log"; then
            cp "$log" "$log.attempt$attempt"
            echo "retry  $env $variant seed$seed (CUDA busy, attempt $attempt)"; sleep 60
          else
            echo "FAILED $env $variant seed$seed (see $log)"; break
          fi
        done
      ) &
      sleep "${STAGGER:-20}"  # start runs apart: simultaneous CUDA start-ups can fail ("device busy")
    done
  done
done
wait
echo "all runs finished; results in $OUT"
set +f  # globbing back on for the log check
grep -l "Traceback" "$OUT"/logs/*.log 2>/dev/null | sed 's/^/  traceback in /' || true
