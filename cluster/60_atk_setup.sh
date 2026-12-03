#!/bin/bash
# ---------------------------------------------------------------------------
# 60 — One-time setup for the weight-decay sweep on Atkinson et al. (2026), run on the
# LOGIN node (needs internet; compute nodes are offline).
#
#   source /scratch/$USER/intros/cluster/env.sh
#   bash $REPO/cluster/60_atk_setup.sh                    # code + Python packages + check
#   PREFETCH_PAPER=1 bash $REPO/cluster/60_atk_setup.sh   # also the paper's deft-raptor adapters
#
# 1. Clones github.com/diatkinson/identifying-introspection-from-the-inside into $ATK_DIR at
#    $ATK_COMMIT.
# 2. Installs the packages it needs that the shared overlay lacks (peft, loguru, frozendict,
#    scikit-learn, pyarrow, bitsandbytes) into $ATK_DEPS with --no-deps, so the overlay's torch
#    and transformers are reused, not replaced.  Jobs add $ATK_DEPS to PYTHONPATH.
# 3. Checks that the paper's package imports, and that Qwen3-32B is in the HF cache.
# ---------------------------------------------------------------------------
set -euo pipefail
REPO="${REPO:-/scratch/$USER/intros}"
source "$REPO/cluster/env.sh"

if [ ! -d /ext3 ] && [ "${BI_IN_CONTAINER:-0}" != "1" ]; then
  if [ ! -d "$ATK_DIR/.git" ]; then
    git clone https://github.com/diatkinson/identifying-introspection-from-the-inside "$ATK_DIR"
  fi
  git -C "$ATK_DIR" fetch -q origin
  git -C "$ATK_DIR" checkout -q "$ATK_COMMIT"
  echo "paper code: $ATK_DIR @ $(git -C "$ATK_DIR" log --oneline -1)"
  [ -f "$OVERLAY" ] || { echo "ERROR: overlay not found: $OVERLAY" >&2; exit 1; }
  export BI_IN_CONTAINER=1
  exec apptainer exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash "$REPO/cluster/60_atk_setup.sh"
fi

source /ext3/env.sh
PY="$(command -v python)"
"$PY" -c 'import sys; assert sys.version_info >= (3, 12), f"the paper code needs Python 3.12+, found {sys.version}"'
mkdir -p "$ATK_DEPS" "$ATK_RUNS" "$TMPDIR" "$PIP_CACHE_DIR"
PKGS=(peft loguru frozendict scikit-learn scipy joblib threadpoolctl pyarrow bitsandbytes)
# pip, not uv: uv locks the interpreter's own environment, which lives on the read-only overlay
# ("Could not acquire lock / Could not create temporary file"). pip only writes to --target.
if "$PY" -m pip --version >/dev/null 2>&1; then
  "$PY" -m pip install --target "$ATK_DEPS" --no-deps --upgrade "${PKGS[@]}"
else
  UV_NO_CACHE=1 uv pip install --python "$PY" --target "$ATK_DEPS" --no-deps "${PKGS[@]}"
fi

export PYTHONPATH="$ATK_DIR/src:$ATK_DEPS"
"$PY" - <<'PY'
import importlib, os, sys
for m in ["peft", "loguru", "frozendict", "sklearn", "pyarrow", "yaml", "accelerate",
          "introspection.training", "introspection.evaluation", "introspection.legacy_data"]:
    importlib.import_module(m)
import peft, transformers, torch
print(f"imports ok: torch {torch.__version__}, transformers {transformers.__version__}, peft {peft.__version__}")
from huggingface_hub import snapshot_download
# Check the files the model loader needs, not the whole repo: 02_prefetch.sh skips README/LICENSE,
# which makes snapshot_download(local_files_only=True) call the snapshot "incomplete".
import json
from huggingface_hub import try_to_load_from_cache
idx = try_to_load_from_cache("Qwen/Qwen3-32B", "model.safetensors.index.json")
if not isinstance(idx, str) or try_to_load_from_cache("Qwen/Qwen3-32B", "config.json") is None:
    sys.exit("Qwen3-32B is not in the HF cache; run cluster/02_prefetch.sh")
shards = set(json.load(open(idx))["weight_map"].values())
missing = [f for f in shards if not isinstance(try_to_load_from_cache("Qwen/Qwen3-32B", f), str)]
if missing:
    sys.exit(f"Qwen3-32B cache is missing {len(missing)} weight shard(s); run cluster/02_prefetch.sh")
print(f"Qwen3-32B cached ({len(shards)} shards) at", os.path.dirname(idx))
if os.environ.get("PREFETCH_PAPER") == "1":
    p = snapshot_download("datkinson/identifying-introspection", allow_patterns=["deft-raptor/*"])
    # Compute nodes are offline: the paper eval job reads the checkpoints from this local path.
    open(os.path.join(os.environ["ATK_RUNS"], "paper_snapshot.txt"), "w").write(p + "\n")
    print("paper adapters at", p)
PY
echo "setup done"
