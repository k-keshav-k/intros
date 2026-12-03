#!/bin/bash
# ---------------------------------------------------------------------------
# 62 — Evaluate the weight-decay sweep with the paper's evaluate_checkpoints.py.
#
#   sbatch --account="$TORCH_ACCOUNT" --chdir="$REPO" --array=0-3 cluster/62_atk_eval.sbatch
#   TARGET=paper sbatch --account="$TORCH_ACCOUNT" --chdir="$REPO" cluster/62_atk_eval.sbatch
#
# Task i evaluates run $ATK_RUNS/wd<WDS[i]> at EVAL_STEPS (default every 500 steps to 4000) on all
# 100 characters (16 decisions + 24 self-reports each, the paper's defaults), and records each
# checkpoint's adapter norms.  Task 0 also evaluates the base model (step 0 for every run).
# TARGET=paper instead evaluates the paper's published deft-raptor checkpoints (weight decay 0.01,
# 8-bit) at the same steps, as an anchor for the reproduction; needs PREFETCH_PAPER=1 at setup.
# Finished checkpoints are skipped, so rerunning after a timeout continues.
# Results: $ATK_RESULTS/<wd<value>|paper>/{base,checkpoint-<step>}/metrics.json, norms.json.
# ---------------------------------------------------------------------------
#SBATCH --job-name=atk-eval
#SBATCH --account=torch_pr_1363_cds
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200"
#SBATCH --time=24:00:00
#SBATCH --output=logs/atk-eval-%A_%a.out
#SBATCH --error=logs/atk-eval-%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=kk6081@nyu.edu
set -euo pipefail
source "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}/cluster/job_common.sh"
read -r -a STEPS <<< "${EVAL_STEPS:-500 1000 1500 2000 2500 3000 3500 4000}"
nvidia-smi || true

if [ "${TARGET:-sweep}" = "paper" ]; then
  OUT="$ATK_RESULTS/paper"
  PUBLISHED=" 100 500 700 1000 1300 1500 1600 1700 1800 1900 2000 2100 2200 2300 2400 2500 2700 2900 3000 4000 "
  SNAP_FILE="$ATK_RUNS/paper_snapshot.txt"   # written by PREFETCH_PAPER=1 bash cluster/60_atk_setup.sh
  [ -f "$SNAP_FILE" ] || { echo "ERROR: $SNAP_FILE missing; run PREFETCH_PAPER=1 bash cluster/60_atk_setup.sh" >&2; exit 1; }
  SNAP="$(cat "$SNAP_FILE")"
  ADAPTERS=""
  for s in "${STEPS[@]}"; do
    [[ "$PUBLISHED" == *" $s "* ]] && [ -f "$SNAP/deft-raptor/checkpoint-$s/adapter_config.json" ] \
      && ADAPTERS+=" $SNAP/deft-raptor/checkpoint-$s"
  done
  [ -n "$ADAPTERS" ] || { echo "ERROR: no paper checkpoints under $SNAP/deft-raptor" >&2; exit 1; }
  in_container "
    export PYTHONPATH=$ATK_DIR/src:$ATK_DEPS
    cd $ATK_DIR/experiments/1_multi_character_training
    python evaluate_checkpoints.py --adapters $ADAPTERS --output-dir $OUT --quant ${QUANT:-8} ${ATK_EVAL_ARGS:-}
  "
  exit 0
fi

read -r -a WDS_ARR <<< "${WDS:-0 0.01 0.1 1}"
WD="${WDS_ARR[${SLURM_ARRAY_TASK_ID:-0}]}"
RUN="$ATK_RUNS/wd${WD}"
OUT="$ATK_RESULTS/wd${WD}"
ADAPTERS=""
for s in "${STEPS[@]}"; do
  [ -f "$RUN/checkpoint-$s/adapter_model.safetensors" ] && ADAPTERS+=" $RUN/checkpoint-$s"
done
[ -n "$ADAPTERS" ] || { echo "ERROR: no checkpoints of $RUN at steps ${STEPS[*]}" >&2; exit 1; }
BASE=""; [ "${SLURM_ARRAY_TASK_ID:-0}" = "0" ] && BASE="--base"
echo "host=$(hostname) weight_decay=$WD run=$RUN out=$OUT"
mkdir -p "$OUT"
in_container "
  python -m boolintro.atk_wd norms --run-dir $RUN --out $OUT/norms.json
  export PYTHONPATH=$ATK_DIR/src:$ATK_DEPS
  cd $ATK_DIR/experiments/1_multi_character_training
  python evaluate_checkpoints.py $BASE --adapters $ADAPTERS --output-dir $OUT --quant ${QUANT:-none} ${ATK_EVAL_ARGS:-}
"
