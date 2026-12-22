#!/bin/bash
#SBATCH --job-name=dist
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --output=/vol/bitbucket/%u/hold_slurm/%x_%j.out
# Evaluate on tasks at another start-goal distance: make the task file (once), set the step limit
# to match, then run the variants on it (run_hold_experiments.sh), all seeds in this one job.
#   ENVS=fourroom DIST=3   rooms crossed (1-3; the released tasks cross 2)
#   ENVS=ant      DIST=9   grid cells (1-11; the released tasks are 3 apart). Needs the OGBench ant
#                          expert in $HJEPA_HOME/ogbench_experts/ant (README 3.1)
#   for d in 6 9; do ENVS=ant DIST=$d sbatch --export=ALL --job-name=dist_ant$d h_jepa/scripts/slurm/distance_tasks.sbatch; done
# The step limit keeps the released ratio of step limit to the expert's median path length.
# Resubmitting resumes: the task file and finished tasks are kept.
# VARIANTS (default baseline), SEEDS, NUM_TASKS (default 50), TASKS (task folder), OUT_ROOT, REPO_DIR.
# TASK_SEED draws a different task set (unset: seed 42, the original sets and paths). When set, it is
# added to the task file name and to the output folder (dist<DIST>_seed<TASK_SEED>), so results on
# different task sets never share a folder (finished tasks are skipped by file name).
set -euo pipefail
BB=${BB:-/vol/bitbucket/$USER}
export HJEPA_HOME=${HJEPA_HOME:-$BB/hjepa_data}
source "${VENV:-$BB/H-JEPA/.venv}/bin/activate"
REPO_DIR=${REPO_DIR:-$BB/H-JEPA}
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}" MUJOCO_GL=egl
: "${ENVS:?set ENVS to fourroom or ant}" "${DIST:?set DIST}"
NUM_TASKS=${NUM_TASKS:-50}
TASKS=${TASKS:-$BB/distance_tasks}
SUFFIX=${TASK_SEED:+_seed$TASK_SEED}
NAME=${ENVS}_dist${DIST}_n${NUM_TASKS}$SUFFIX
FILE=$TASKS/$NAME.pt
export OUT=${OUT_ROOT:-$BB/distance_results}/dist$DIST$SUFFIX VARIANTS=${VARIANTS:-baseline} SEEDS=${SEEDS:-"42 43 44"}
cd "$REPO_DIR/h_jepa"
echo "code $REPO_DIR  commit $(git rev-parse --short HEAD)  host $(hostname)  tasks $NAME"
ulimit -u "$(ulimit -Hu)" 2>/dev/null || true

if [ ! -f "$FILE" ]; then
  tmp=$TASKS/tmp_${NAME}_$$
  mkdir -p "$tmp"
  export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
  case "$ENVS" in
    fourroom)
      # Expert path per distance, close to the median shortest path (as 75 is for 2 rooms).
      case "$DIST" in 1) steps=40 ;; 2) steps=75 ;; 3) steps=115 ;; *) echo "FourRoom DIST is 1-3" >&2; exit 1 ;; esac
      python scripts/generate_fourroom_eval_tasks.py --data-config-path ../scripts/data/config/fourroom_tp35_d0to5.yaml \
        --output-dir "$tmp" --output-stem t --cross-n-rooms "$DIST" --max-steps $steps --num-episodes "$NUM_TASKS" --seed "${TASK_SEED:-42}"
      mv "$tmp"/t_*_d1.pt "$FILE" ;;  # one active distractor, as in the released evals
    ant)
      # The expert's step allowance grows with distance (125 for the released 3 cells).
      python scripts/generate_maze_expert_grid_eval_tasks.py --config-name ant_flat --output-path "$tmp/t.pt" \
        --d-low "$DIST" --d-high "$DIST" --num-episodes "$NUM_TASKS" --rollout-budget $(( (125 * DIST + 2) / 3 )) --seed "${TASK_SEED:-42}"
      mv "$tmp/t.pt" "$FILE" ;;
    *) echo "ENVS must be fourroom or ant" >&2; exit 1 ;;
  esac
  rm -r "$tmp"
  unset OMP_NUM_THREADS
fi

LIMIT=$(python -W ignore - "$ENVS" "$FILE" <<'PY'
import sys
import numpy as np, torch
from omegaconf import OmegaConf
cfg = OmegaConf.load(f"config/eval/{sys.argv[1]}_l3.yaml")
median = lambda p: np.median(torch.load(p, map_location="cpu", weights_only=False)["segment_lengths"])
released, new = median(cfg.load_eval_trajs_path), median(sys.argv[2])
limit = int(round(cfg.eval.eval_budget / released * new / 10)) * 10
print(f"expert median {new:g} steps (released {released:g}): step limit {limit}", file=sys.stderr)
print(limit)
PY
)
export EXTRA="load_eval_trajs_path=$FILE eval.eval_budget=$LIMIT eval.num_eval=$NUM_TASKS ${EXTRA:-}"
echo "overrides: $EXTRA"
[ -n "${GENERATE_ONLY:-}" ] && exit 0
bash scripts/run_hold_experiments.sh
