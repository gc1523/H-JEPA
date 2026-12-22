#!/bin/bash
#SBATCH --job-name=flex
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/vol/bitbucket/%u/flex_slurm/%x_%j.out
# One job per released model seed: cache its latents, train the segment predictors in parallel on
# the job's GPU, then run the segment test on the validation episodes.
#   mkdir -p /vol/bitbucket/$USER/flex_slurm
#   SEED=42 sbatch --export=ALL h_jepa/scripts/slurm/train_flex.sbatch
# Short test first (few episodes and steps, separate output folder):
#   CANARY=1 SEED=42 sbatch --export=ALL --time=01:00:00 --job-name=flexcanary h_jepa/scripts/slurm/train_flex.sbatch
# The training logs report steps per second without validation (train_steps_per_s) and the peak GPU
# memory. With STEPS=auto (the ant default) the job also prints the full files' sizes and the step count.
# To run another checkout (e.g. a git worktree), set REPO_DIR to it. The venv still comes from
# $BB/H-JEPA, but all code is imported from REPO_DIR.
# ENV picks the environment's defaults (each can still be overridden):
#   fourroom (default)  FourRoom files and checkpoints, 46,000 steps, segment test on
#   ant                 visual AntMaze medium files and 3-level checkpoints, segment test off, level-1
#                       proprio built as in config/train/base/ant.yaml, float16 training cache, predictor
#                       sizes of the released AntMaze level 3 (ant_hjepa_l3.yaml level3.predictor),
#                       STEPS=auto (the released model's number of updates, see below)
# One model per job (AntMaze: the training cache is ~7.7 GB as float16, 15.4 GB as float32, held on the
# GPU once per model): RUNS=<one run> TRAIN_SEEDS=<one seed>. Build a seed's caches first in one job
# (CACHE_ONLY=1) and start its training jobs after it (sbatch --dependency=afterok:<job id>).
# Memory knobs: TRAIN_CACHE_DTYPE (float32 | float16 | bfloat16; val.pt stays float32), LATENTS_ON=cpu
# (training latents stay in host memory), PREDICTOR_ARGS (train_flex.py size flags; a run's own flags win).
# RUNS picks the models (default "flex fixed"); each is trained once per TRAIN_SEEDS seed, in <run>_s<seed>/:
#   flex, fixed    flexible lengths / fixed 20-step segments, 4-number action summary
#   flexm8, fixedm8   the same with an 8-number summary
#   fixed10, fixed40  fixed segments of 10 / 40 steps
#   fixed40m8         fixed40 with an 8-number summary
#   flexm8bal         flexm8 with every segment length weighted equally in the loss (--length-balance)
#   flexm8deep        flexm8 with 6 predictor layers instead of 4
#   flexm8baldeep     both
#   flexm8balabs      flexm8bal with a time head that predicts log env steps (--time-mode absolute)
#                     instead of unit-free duration ratios
# The segment test runs if SEGMENT_TEST=1 (the FourRoom default); it uses flex_s* and fixed_s* only.
# Submit from the repo root. Finished caches and models are skipped, so a job can be resubmitted.
set -euo pipefail
BB=/vol/bitbucket/$USER
export HJEPA_HOME=${HJEPA_HOME:-$BB/hjepa_data}
SEED=${SEED:?set SEED to 42, 43 or 44}
ENV=${ENV:-fourroom}
TRAIN_SEEDS=${TRAIN_SEEDS:-"0 1"}
RUNS=${RUNS:-"flex fixed"}
LATENTS_ON=${LATENTS_ON:-cuda}
CACHE_ARGS=()
case $ENV in
  fourroom)
    SEGMENT_TEST=${SEGMENT_TEST:-1}
    STEPS=${STEPS:-46000}
    OUT=${OUT:-$BB/flex_results}
    TRAIN_H5=${TRAIN_H5:-$HJEPA_HOME/fourroom_tp35_d1.h5}
    VAL_H5=${VAL_H5:-$HJEPA_HOME/fourroom_tp35_d1_val.h5}
    CKPT=${CKPT:-$HJEPA_HOME/ckpts/fourroom/fourroom_hjepa_l3/seed$SEED/fourroom_hjepa_l3_object.ckpt}
    TRAIN_CACHE_DTYPE=${TRAIN_CACHE_DTYPE:-float32}
    PREDICTOR_ARGS=${PREDICTOR_ARGS:-}
    ;;
  ant)
    SEGMENT_TEST=${SEGMENT_TEST:-0}   # its room-crossing and teleport checks are FourRoom's
    STEPS=${STEPS:-auto}
    OUT=${OUT:-$BB/antflex}
    TRAIN_H5=${TRAIN_H5:-$HJEPA_HOME/visual_antmaze_medium_explore_stitch_train.h5}
    VAL_H5=${VAL_H5:-$HJEPA_HOME/visual_antmaze_medium_stitch_val.h5}
    CKPT=${CKPT:-$HJEPA_HOME/ckpts/ant/ant_hjepa_l3/seed$SEED/ant_hjepa_l3_object.ckpt}
    TRAIN_CACHE_DTYPE=${TRAIN_CACHE_DTYPE:-float16}
    PREDICTOR_ARGS=${PREDICTOR_ARGS:-"--depth 5 --heads 12 --mlp-dim 1536 --width 224"}
    CACHE_ARGS=(--train-config config/train/base/ant.yaml)
    ;;
  *) echo "unknown ENV $ENV (fourroom | ant)" >&2; exit 1 ;;
esac
EPISODES=()
FULL_STEPS=$STEPS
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
echo "host $(hostname)  env $ENV  seed $SEED  out $OUT  threads $(ulimit -u)"
nvidia-smi --query-gpu=name,memory.total --format=csv

for f in "$CKPT" "$TRAIN_H5" "$VAL_H5"; do
  [[ -f $f ]] || { echo "missing file: $f" >&2; exit 1; }
done

# STEPS=auto: as many updates as the released model had, epochs x training clips / batch 128.
# AntMaze (config/train/base/ant.yaml, ant_hjepa_l3.yaml): 5 epochs; a level-3 clip needs 13 level-1
# steps x frameskip 5 = 65 frames (stable_worldmodel HDF5Dataset span), so an episode of n frames gives
# n - 64 clips. The same count gives the 46,000 used for FourRoom (7 epochs, ~1M frames of 401-frame episodes).
if [[ $FULL_STEPS == auto ]]; then
  FULL_STEPS=$(python - "$TRAIN_H5" "$VAL_H5" "$TRAIN_CACHE_DTYPE" <<'PY'
import sys, h5py, hdf5plugin, numpy as np
epochs, span, batch = 5, 65, 128
for path in sys.argv[1:3]:
    with h5py.File(path, "r") as f:
        n = f["ep_len"][:].astype(np.int64)
        print(f"{path}: {len(n)} episodes, {n.sum()} frames, lengths {n.min()}-{n.max()}, "
              f"pixels {f['pixels'].shape} {f['pixels'].dtype}, keys {sorted(f.keys())}", file=sys.stderr)
        if path == sys.argv[1]:
            train_n = n
size = {"float32": 4, "float16": 2, "bfloat16": 2}[sys.argv[3]] * 384 * int(train_n.sum()) / 2**30
print(f"full training cache: {size:.1f} GiB of latents as {sys.argv[3]}", file=sys.stderr)
print(epochs * int(np.maximum(train_n - span + 1, 0).sum()) // batch)
PY
)
  echo "released-matching step count: $FULL_STEPS"
  [[ $STEPS == auto ]] && STEPS=$FULL_STEPS
fi
echo "steps $STEPS  training cache $TRAIN_CACHE_DTYPE on $LATENTS_ON  predictor args '$PREDICTOR_ARGS'"

dir=$OUT/seed$SEED
mkdir -p "$dir"
python scripts/cache_latents.py --ckpt "$CKPT" --data "$VAL_H5" --out "$dir/val.pt" "${EPISODES[@]}" "${CACHE_ARGS[@]}"
python scripts/cache_latents.py --ckpt "$CKPT" --data "$TRAIN_H5" --out "$dir/train.pt" "${EPISODES[@]}" \
  "${CACHE_ARGS[@]}" --dtype "$TRAIN_CACHE_DTYPE"
if [[ -n ${CACHE_ONLY:-} ]]; then echo "caches done"; exit 0; fi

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
    flexm8balabs)  echo "--mode flex --macro-dim 8 --length-balance --time-mode absolute" ;;
    *) echo "unknown run $1" >&2; return 1 ;;
  esac
}
for run in $RUNS; do run_args "$run" > /dev/null || exit 1; done

pids=()
for run in $RUNS; do
  for s in $TRAIN_SEEDS; do
    python scripts/train_flex.py --train "$dir/train.pt" --val "$dir/val.pt" --out "$dir/${run}_s$s" \
      $PREDICTOR_ARGS $(run_args "$run") --seed "$s" --steps "$STEPS" --latents-on "$LATENTS_ON" \
      > "$dir/${run}_s$s.txt" 2>&1 &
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
