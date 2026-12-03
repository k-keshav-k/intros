#!/bin/bash
# ---------------------------------------------------------------------------
# 64 — Layer ablations (the paper's Figure 3) on the weight-decay runs: does weight decay move where in
# the layers the decision / self-report information sits?
#
#   source /scratch/$USER/intros/cluster/env.sh
#   sbatch --account="$TORCH_ACCOUNT" --chdir="$REPO" --array=0-7 cluster/64_atk_ablate.sbatch
#
# Tasks = ABL_WDS x {prev, later} x N_CHUNKS (defaults: wd 0 and 1, 2 chunks -> 8 tasks, --array=0-7).
#   prev  at L: adapter removed from layers 0..L      later at L: adapter removed from layers L..63
# Each task loads Qwen3-32B once, then evaluates its share of ABL_LAYERS (default every 4th layer,
# 0..60) on all 100 characters with the sweep's evaluation settings.  Finished layers are skipped, so
# resubmitting the same array after a timeout continues where it stopped.
#   ABL_WDS="0 1"   ABL_STEP=4000   ABL_LAYERS="0:64:4"   N_CHUNKS=2   QUANT=none
# Results: $ATK_ABLATE/wd<WD>/<prev|later>/layer_<L>/metrics.json
# ---------------------------------------------------------------------------
#SBATCH --job-name=atk-ablate
#SBATCH --account=torch_pr_1363_cds
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200"
#SBATCH --time=24:00:00
#SBATCH --output=logs/atk-ablate-%A_%a.out
#SBATCH --error=logs/atk-ablate-%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=kk6081@nyu.edu
set -euo pipefail
source "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}/cluster/job_common.sh"

read -r -a WDS_ARR <<< "${ABL_WDS:-0 1}"
DIRS=(prev later)
NC="${N_CHUNKS:-2}"
T="${SLURM_ARRAY_TASK_ID:-0}"
NT=$(( ${#WDS_ARR[@]} * 2 * NC ))
[ "$T" -lt "$NT" ] || { echo "task $T >= $NT tasks (${#WDS_ARR[@]} wd x 2 directions x $NC chunks)"; exit 0; }
WD="${WDS_ARR[$(( T / (2 * NC) ))]}"
DIR="${DIRS[$(( (T / NC) % 2 ))]}"
CHUNK=$(( T % NC ))
STEP="${ABL_STEP:-4000}"
ADAPTER="$ATK_RUNS/wd${WD}/checkpoint-$STEP"
[ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "ERROR: no adapter at $ADAPTER" >&2; exit 1; }

# this chunk's layers: every NC-th entry of the full list, starting at CHUNK (spreads early and late layers)
LIST=()
IFS=', ' read -r -a PARTS <<< "${ABL_LAYERS:-0:64:4}"
for P in "${PARTS[@]}"; do
  if [[ "$P" == *:* ]]; then
    IFS=: read -r A B C <<< "$P"
    for (( L=A; L<B; L+=${C:-1} )); do LIST+=("$L"); done
  else
    LIST+=("$P")
  fi
done
mapfile -t LIST < <(printf '%s\n' "${LIST[@]}" | sort -n -u)
MINE=()
for (( i=CHUNK; i<${#LIST[@]}; i+=NC )); do MINE+=("${LIST[$i]}"); done
ALL=$(IFS=,; echo "${MINE[*]}")
OUT="$ATK_ABLATE/wd${WD}/$DIR"
echo "host=$(hostname) wd=$WD direction=$DIR step=$STEP layers=$ALL out=$OUT quant=${QUANT:-none}"
nvidia-smi || true
mkdir -p "$OUT"
in_container "
  export PYTHONPATH=$ATK_DIR/src:$ATK_DEPS:$REPO
  python -m boolintro.atk_ablate run --adapter $ADAPTER --direction $DIR --layers $ALL \
    --output-dir $OUT --quant ${QUANT:-none} ${ATK_ABLATE_ARGS:-}
"
