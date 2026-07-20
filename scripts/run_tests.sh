#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/run_tests.sh
#
# Train models under models/fiducial using the fiducial dataset.
# The dataset (data/data_fiducial) must already exist — run notebooks
# 1_training_set and 2_test_set first.
#
# USAGE
#   ./scripts/run_tests.sh --run zaug_holdval zaug_merged
#   ./scripts/run_tests.sh --run zaug_holdval --backend zlbg --nproc 16
#   ./scripts/run_tests.sh --run zaug_holdval --train knn classifier
#
# OPTIONS
#   --model-dir PATH                (default: models/fiducial)
#   --run       NAME [NAME ...]     run names from training_config.yaml
#                                   (default: all four zaug/noaug variants)
#   --backend   zlbg|quasarnet|both (default: both)
#   --train     encoder|knn|classifier [...]  zlbg sub-stages (default: all)
#   --nproc     N                   TF thread count (default: 8)
#   --cpu                           force CPU-only
#   --overwrite                     retrain even if artifacts exist
# ---------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

MODEL_DIR="$REPO_ROOT/models/fiducial"
RUNS="zaug_holdval zaug_merged noaug_holdval noaug_merged"
BACKEND="both"
TRAIN_STAGES=""
NPROC=8
EXTRA_FLAGS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-dir)  MODEL_DIR="$2"; shift 2 ;;
        --backend)    BACKEND="$2";   shift 2 ;;
        --nproc)      NPROC="$2";     shift 2 ;;
        --cpu)        EXTRA_FLAGS="$EXTRA_FLAGS --cpu";       shift ;;
        --overwrite)  EXTRA_FLAGS="$EXTRA_FLAGS --overwrite"; shift ;;
        --run)
            shift; RUNS=""
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                RUNS="$RUNS $1"; shift
            done
            RUNS="${RUNS# }"
            ;;
        --train)
            shift; TRAIN_STAGES=""
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                TRAIN_STAGES="$TRAIN_STAGES $1"; shift
            done
            TRAIN_STAGES="${TRAIN_STAGES# }"
            ;;
        *) echo "ERROR: unknown option '$1'" >&2; exit 1 ;;
    esac
done

log() { echo "[$(date '+%H:%M:%S')] $*"; }

# ---- pre-flight checks (loud failures, no fallbacks) ----
if [ ! -f "$MODEL_DIR/training_config.yaml" ]; then
    echo "ERROR: $MODEL_DIR/training_config.yaml not found." >&2
    echo "  Create it with: python scripts/train.py --print-template > $MODEL_DIR/training_config.yaml" >&2
    exit 1
fi

if [ ! -f "$REPO_ROOT/data/data_fiducial/data_train.parquet" ]; then
    echo "ERROR: data/data_fiducial/data_train.parquet not found." >&2
    echo "  Run notebooks 1_training_set.ipynb and 2_test_set.ipynb first." >&2
    exit 1
fi

if [ ! -f "$REPO_ROOT/data/data_fiducial/data_ext_test.parquet" ]; then
    echo "ERROR: data/data_fiducial/data_ext_test.parquet not found." >&2
    echo "  Run notebook 2_test_set.ipynb first." >&2
    exit 1
fi

echo "========================================================"
echo "  model-dir : $MODEL_DIR"
echo "  runs      : $RUNS"
echo "  backend   : $BACKEND"
echo "  nproc     : $NPROC"
[[ -n "$TRAIN_STAGES" ]] && echo "  stages    : $TRAIN_STAGES"
[[ -n "$EXTRA_FLAGS"  ]] && echo "  flags     : $EXTRA_FLAGS"
echo "========================================================"

TRAIN_ARGS=(
    --model-dir "$MODEL_DIR"
    --run $RUNS
    --backend "$BACKEND"
    --nproc "$NPROC"
)
[[ -n "$TRAIN_STAGES" ]] && TRAIN_ARGS+=(--train $TRAIN_STAGES)
# shellcheck disable=SC2206
[[ -n "$EXTRA_FLAGS"  ]] && TRAIN_ARGS+=($EXTRA_FLAGS)

log "Starting training ..."
python "$SCRIPT_DIR/train.py" "${TRAIN_ARGS[@]}"
log "Done."
