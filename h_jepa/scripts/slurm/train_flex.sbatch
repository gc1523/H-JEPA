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
# Submit from the repo root. Finished caches and models are skipped, so a job can be resubmitted.
set -euo pipefail
BB=/vol/bitbucket/$USER
export HJEPA_HOME=${HJEPA_HOME:-$BB/hjepa_data}
SEED=${SEED:?set SEED to 42, 43 or 44}
TRAIN_SEEDS=${TRAIN_SEEDS:-"0 1"}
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
cd "$BB/H-JEPA/h_jepa"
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

pids=()
for mode in flex fixed; do
  for s in $TRAIN_SEEDS; do
    python scripts/train_flex.py --train "$dir/train.pt" --val "$dir/val.pt" --out "$dir/${mode}_s$s" \
      --mode "$mode" --seed "$s" --steps "$STEPS" > "$dir/${mode}_s$s.txt" 2>&1 &
    pids+=($!)
  done
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
tail -n 2 "$dir"/*_s*.txt
(( failed == 0 )) || { echo "a training run failed" >&2; exit 1; }

python scripts/segment_test.py --val "$dir/val.pt" --models "$dir" --out "$dir/segment_test.json"
echo "all done"
