#!/bin/bash
#SBATCH --job-name=hold
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --output=/vol/bitbucket/%u/hold_slurm/%x_%j.out
# Subgoal-hold experiments on the Imperial DoC GPU cluster: one GPU per job, all of the job's
# runs in parallel on it (via run_hold_experiments.sh). The per-user limit is 3 GPUs / 32 cores /
# 200GB, so the full set is split into 3 jobs, one per seed:
#   for s in 42 43 44; do SEEDS=$s sbatch --export=ALL h_jepa/scripts/slurm/hold_experiments.sbatch; done
# Canary (2 tasks per run, FourRoom only, one seed):
#   SEEDS=42 ENVS=fourroom EXTRA="eval.num_eval=2" OUT=/vol/bitbucket/$USER/hold_canary \
#     sbatch --export=ALL --time=01:00:00 --job-name=canary h_jepa/scripts/slurm/hold_experiments.sbatch
# To run another checkout (e.g. a git worktree) while jobs use the main one, set REPO_DIR to it. The
# venv still comes from $BB/H-JEPA, but all code is imported from REPO_DIR.
# Submit from the repo root. ENVS, VARIANTS, SEEDS, EXTRA, OUT pass through (see run_hold_experiments.sh).
set -euo pipefail
BB=/vol/bitbucket/$USER
export HJEPA_HOME=${HJEPA_HOME:-$BB/hjepa_data}
export OUT=${OUT:-$BB/hold_results}
source "$BB/H-JEPA/.venv/bin/activate"
REPO_DIR=${REPO_DIR:-$BB/H-JEPA}
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"  # ahead of the venv's editable install
echo "code $REPO_DIR  commit $(git rev-parse --short HEAD)  branch $(git branch --show-current)"
python -c "import stable_worldmodel; print('stable_worldmodel from', stable_worldmodel.__file__)"
# Processes+threads per user on a node are capped (ulimit -u; 100 on the A30 nodes). Each eval
# process uses ~11 threads, so about 8 runs fit per node, counting all of your jobs on it. Raise
# the soft cap to the hard cap where allowed, and print both.
ulimit -u "$(ulimit -Hu)" 2>/dev/null || true
echo "max user processes/threads: soft $(ulimit -u), hard $(ulimit -Hu)"
echo "host $(hostname)  gpus ${CUDA_VISIBLE_DEVICES:-none}  seeds ${SEEDS:-default}  envs ${ENVS:-default}"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,compute_mode --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda ok:', torch.cuda.is_available())"
bash h_jepa/scripts/run_hold_experiments.sh
