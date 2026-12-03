#!/bin/bash
# ---------------------------------------------------------------------------
# 61 — Weight-decay sweep on Atkinson et al. (2026): train one deft-raptor adapter per value.
#
#   sbatch --account="$TORCH_ACCOUNT" --chdir="$REPO" --array=0-3 cluster/61_atk_train.sbatch
#   (or bash cluster/63_atk_submit.sh, which also queues the evaluation)
#
# Task i trains with weight decay WDS[i] (default "0 0.01 0.1 1"; 0.01 is the paper's value).
# Everything else is the paper's deft-raptor config (configs/deft-raptor.yaml): Qwen3-32B, its 100
# characters and exact 1M-example training set, rank-8 LoRA on all layers, AdamW lr 1e-4, 1,600
# warmup steps then cosine over the epoch, effective batch 32, stop at step 4000.
# Deliberate differences, all overridable:
#   QUANT=none       bf16 base model (the paper used 8-bit; QUANT=8 for that, ~3x slower)
#   ATK_MICRO=8      micro-batch 8 instead of 4 (same effective batch of 32, so the same update)
#   CKPT_EVERY=250   checkpoints every 250 steps (adapter only, ~130 MB each)
# Extra train.py flags: ATK_TRAIN_ARGS (e.g. "--set stop_at_step=6000").
# Not resumable (the paper's trainer saves adapters only): a killed task restarts from step 0,
# so the job is skipped only when the final checkpoint exists.  Outputs: $ATK_RUNS/wd<value>/.
# ---------------------------------------------------------------------------
#SBATCH --job-name=atk-train
#SBATCH --account=torch_pr_1363_cds
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200"
#SBATCH --time=24:00:00
#SBATCH --output=logs/atk-train-%A_%a.out
#SBATCH --error=logs/atk-train-%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=kk6081@nyu.edu
set -euo pipefail
source "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}/cluster/job_common.sh"
read -r -a WDS_ARR <<< "${WDS:-0 0.01 0.1 1}"
WD="${WDS_ARR[${SLURM_ARRAY_TASK_ID:-0}]}"
STOP="${ATK_STOP:-4000}"
OUT="$ATK_RUNS/wd${WD}"
[ -d "$ATK_DIR/src/introspection" ] || { echo "ERROR: run cluster/60_atk_setup.sh first" >&2; exit 1; }
if [ -f "$OUT/checkpoint-$STOP/adapter_model.safetensors" ]; then
  echo "$OUT already has checkpoint-$STOP; nothing to do"; exit 0
fi
echo "host=$(hostname) weight_decay=$WD quant=${QUANT:-none} out=$OUT"
nvidia-smi || true
mkdir -p "$OUT"
in_container "
  export PYTHONPATH=$ATK_DIR/src:$ATK_DEPS
  cd $ATK_DIR/experiments/1_multi_character_training
  python train.py --config configs/deft-raptor.yaml --output-dir $OUT --quant ${QUANT:-none} \
    --set optim.weight_decay=$WD --set optim.micro_batch_size=${ATK_MICRO:-8} \
    --set 'checkpoints.steps=[]' --set checkpoints.every=${CKPT_EVERY:-250} \
    --set stop_at_step=$STOP ${ATK_TRAIN_ARGS:-}
"
