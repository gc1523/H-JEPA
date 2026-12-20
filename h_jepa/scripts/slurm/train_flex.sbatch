#!/bin/bash
#SBATCH --job-name=flex
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/vol/bitbucket/%u/flex_slurm/%x_%j.out
# One job per released FourRoom model seed: cache its latents, train the segment predictors in
# parallel on the job's GPU, then run the segment test on the validation episodes.
#   mkdir -p /vol/bitbucket/$USER/flex_slurm
#   SEED=42 sbatch --export=ALL h_jepa/scripts/slurm/train_flex.sbatch
# Short test first (few episodes and steps, separate output folder):
#   CANARY=1 SEED=42 sbatch --export=ALL --time=01:00:00 --job-name=flexcanary h_jepa/scripts/slurm/train_flex.sbatch
# To run another checkout (e.g. a git worktree), set REPO_DIR to it. The venv still comes from
# $BB/H-JEPA, but all code is imported from REPO_DIR.
# RUNS picks the models (default "flex fixed"); each is trained once per TRAIN_SEEDS seed, in <run>_s<seed>/:
#   flex, fixed    flexible lengths / fixed 20-step segments, 4-number action summary
#   flexm8, fixedm8   the same with an 8-number summary
#   fixed10, fixed40  fixed segments of 10 / 40 steps
#   fixed40m8         fixed40 with an 8-number summary
#   flexm8bal         flexm8 with every segment length weighted equally in the loss (--length-balance)
#   flexm8deep        flexm8 with 6 predictor layers instead of 4
#   flexm8baldeep     both
# The segment test runs if SEGMENT_TEST=1 (the default); it uses flex_s* and fixed_s* only.
# Submit from the repo root. Finished caches and models are skipped, so a job can be resubmitted.
set -euo pipefail
BB=/vol/bitbucket/$USER
export HJEPA_HOME=${HJEPA_HOME:-$BB/hjepa_data}
SEED=${SEED:?set SEED to 42, 43 or 44}
TRAIN_SEEDS=${TRAIN_SEEDS:-"0 1"}
RUNS=${RUNS:-"flex fixed"}
SEGMENT_TEST=${SEGMENT_TEST:-1}
STEPS=${STEPS:-46000}
OUT=${OUT:-$BB/flex_results}
TRAIN_H5=${TRAIN_H5:-$HJEPA_HOME/fourroom_tp35_d1.h5}
VAL_H5=${VAL_H5:-$HJEPA_HOME/fourroom_tp35_d1_val.h5}
CKPT=${CKPT:-$HJEPA_HOME/ckpts/fourroom/fourroom_hjepa_l3/seed$SEED/fourroom_hjepa_l3_object.ckpt}
EPISODES=()
if [[ -n ${CANARY:-} ]]; then
  STEPS=500 OUT=${OUT}_canary EPISODES=(--episodes 100)
fi
source "$BB/H-JEPA/.venv/bin/activate"
REPO_DIR=${REPO_DIR:-$BB/H-JEPA}
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"  # ahead of the venv's editable install
cd "$REPO_DIR/h_jepa"
echo "code $REPO_DIR  commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
python -c "import stable_worldmodel; print('stable_worldmodel from', stable_worldmodel.__file__)"
ulimit -u "$(ulimit -Hu)" 2>/dev/null || true
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "host $(hostname)  seed $SEED  steps $STEPS  out $OUT  threads $(ulimit -u)"
nvidia-smi --query-gpu=name,memory.total --format=csv

for f in "$CKPT" "$TRAIN_H5" "$VAL_H5"; do
  [[ -f $f ]] || { echo "missing file: $f" >&2; exit 1; }
done

dir=$OUT/seed$SEED
mkdir -p "$dir"
python scripts/cache_latents.py --ckpt "$CKPT" --data "$VAL_H5" --out "$dir/val.pt" "${EPISODES[@]}"
python scripts/cache_latents.py --ckpt "$CKPT" --data "$TRAIN_H5" --out "$dir/train.pt" "${EPISODES[@]}"

run_args() {
  case "$1" in
    flex)    echo "--mode flex" ;;
    fixed)   echo "--mode fixed" ;;
    flexm8)  echo "--mode flex --macro-dim 8" ;;
    fixedm8) echo "--mode fixed --macro-dim 8" ;;
    fixed10) echo "--mode fixed --fixed-len 10" ;;
    fixed40) echo "--mode fixed --fixed-len 40" ;;
    fixed40m8) echo "--mode fixed --fixed-len 40 --macro-dim 8" ;;
    flexm8bal)     echo "--mode flex --macro-dim 8 --length-balance" ;;
    flexm8deep)    echo "--mode flex --macro-dim 8 --depth 6" ;;
    flexm8baldeep) echo "--mode flex --macro-dim 8 --length-balance --depth 6" ;;
    *) echo "unknown run $1" >&2; return 1 ;;
  esac
}
for run in $RUNS; do run_args "$run" > /dev/null || exit 1; done

pids=()
for run in $RUNS; do
  for s in $TRAIN_SEEDS; do
    python scripts/train_flex.py --train "$dir/train.pt" --val "$dir/val.pt" --out "$dir/${run}_s$s" \
      $(run_args "$run") --seed "$s" --steps "$STEPS" > "$dir/${run}_s$s.txt" 2>&1 &
    pids+=($!)
  done
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
tail -n 2 "$dir"/*_s*.txt
(( failed == 0 )) || { echo "a training run failed" >&2; exit 1; }

# The planner needs each model's prior.pt.
for run in $RUNS; do
  for s in $TRAIN_SEEDS; do
    [[ -f $dir/${run}_s$s/prior.pt ]] || python scripts/add_action_prior.py --cache "$dir/val.pt" --models "$dir/${run}_s$s"
  done
done

if [[ $SEGMENT_TEST == 1 ]]; then
  python scripts/segment_test.py --val "$dir/val.pt" --models "$dir" --out "$dir/segment_test.json"
fi
echo "all done"
