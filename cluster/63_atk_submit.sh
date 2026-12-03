#!/bin/bash
# ---------------------------------------------------------------------------
# Submit the weight-decay sweep (run on the login node, after cluster/60_atk_setup.sh):
#   train (one task per weight decay)  ->  eval (task i waits for train task i)
#
#   source /scratch/$USER/intros/cluster/env.sh
#   bash $REPO/cluster/63_atk_submit.sh                       # wd 0, 0.01, 0.1, 1
#   WDS="0 0.01 0.1 1 3" bash $REPO/cluster/63_atk_submit.sh  # add a stronger value
#   PAPER=1 bash $REPO/cluster/63_atk_submit.sh               # also evaluate the paper's checkpoints
#   QUANT=8 ATK_MICRO=4 ATK_TRAIN_TIME=48:00:00 bash ...      # the paper's exact setting (8-bit, micro 4)
# The same WDS (and QUANT, EVAL_STEPS) must be set for both jobs; this script exports them.
# ---------------------------------------------------------------------------
set -euo pipefail
REPO="${REPO:-/scratch/$USER/intros}"
source "$REPO/cluster/env.sh"
cd "$REPO"
mkdir -p logs
export WDS="${WDS:-0 0.01 0.1 1}"
read -r -a W <<< "$WDS"
ARR="--array=0-$(( ${#W[@]} - 1 ))"
COMMON=(--parsable --account="$TORCH_ACCOUNT" --chdir="$REPO" --export=ALL)
TRAIN=$(sbatch "${COMMON[@]}" "$ARR" ${ATK_TRAIN_TIME:+--time=$ATK_TRAIN_TIME} cluster/61_atk_train.sbatch)
EVAL=$(sbatch "${COMMON[@]}" "$ARR" --dependency="aftercorr:$TRAIN" cluster/62_atk_eval.sbatch)
echo "train=$TRAIN eval=$EVAL  weight decays: $WDS"
if [ "${PAPER:-0}" = "1" ]; then
  PJ=$(TARGET=paper sbatch "${COMMON[@]}" cluster/62_atk_eval.sbatch)
  echo "paper checkpoints eval=$PJ"
fi
echo "watch: squeue --me ; results in $ATK_RESULTS ; then locally:"
echo "  bash cluster/sync_from_torch.sh && python -m boolintro.atk_wd report --results runs/atk_wd --out runs/atk_wd_analysis"
