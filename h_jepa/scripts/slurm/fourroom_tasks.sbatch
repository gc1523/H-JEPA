#!/bin/bash
#SBATCH --job-name=tasks
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH --output=/vol/bitbucket/%u/flex_slurm/%x_%j.out
# Generate a FourRoom task file with the released generator. CROSSINGS = rooms crossed (0-3),
# GOAL = expert steps from start to goal, N = number of tasks. Keeps the 1-distractor file, as the
# evals use, in $TASKS. TASK_SEED draws a different set (added to the file name). Set REPO_DIR to run from a git worktree.
set -euo pipefail
BB=/vol/bitbucket/$USER
export HJEPA_HOME=${HJEPA_HOME:-$BB/hjepa_data}
CROSSINGS=${CROSSINGS:-3} GOAL=${GOAL:-100} N=${N:-100} TASKS=${TASKS:-$BB/fourroom_tasks}
REPO_DIR=${REPO_DIR:-$BB/H-JEPA}
source "$BB/H-JEPA/.venv/bin/activate"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}" MUJOCO_GL=egl OMP_NUM_THREADS=4
ulimit -u "$(ulimit -Hu)" 2>/dev/null || true
cd "$REPO_DIR/h_jepa"
made=fourroom_tp35_cross${CROSSINGS}_goal${GOAL}_n${N}_d1.pt                  # as the generator names it
name=${made%_d1.pt}${TASK_SEED:+_seed$TASK_SEED}_d1.pt
[[ -f $TASKS/$name ]] && { echo "$TASKS/$name exists, nothing to do"; exit 0; }
tmp=$(mktemp -d "$BB/fourroom_tasks_tmp.XXXX")
trap 'rm -rf "$tmp"' EXIT
python scripts/generate_fourroom_eval_tasks.py --data-config-path ../scripts/data/config/fourroom_tp35_d0to5.yaml \
  --output-dir "$tmp" --output-stem fourroom_tp35 --cross-n-rooms "$CROSSINGS" --max-steps "$GOAL" --num-episodes "$N" ${TASK_SEED:+--seed "$TASK_SEED"}
mkdir -p "$TASKS"
mv "$tmp/$made" "$TASKS/$name"
ls -la "$TASKS"
echo "all done"
