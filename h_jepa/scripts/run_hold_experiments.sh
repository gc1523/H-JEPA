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
    *) echo "unknown variant $1" >&2; exit 1 ;;
  esac
}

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
      ckpt="$HJEPA_HOME/ckpts/$env/${env}_hjepa_l3/seed$seed/${env}_hjepa_l3_object.ckpt"
      gpu=${GPUS[$((i % N_GPUS))]}; i=$((i + 1))
      (
        cd "$REPO/h_jepa"
        # Up to 3 attempts: CUDA start-up sometimes fails with "device(s) is/are busy or
        # unavailable" when many processes start on one GPU. Only that error is retried;
        # finished tasks are kept, so a retry resumes where the run stopped.
        for attempt in 1 2 3; do
          if CUDA_VISIBLE_DEVICES=$gpu MUJOCO_GL=egl PYTHONUNBUFFERED=1 python eval.py --config-name "${env}_l3" \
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
