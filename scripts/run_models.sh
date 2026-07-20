#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/run_models.sh
#
# Train one or more model experiments sequentially.
# Edit MODELS and RUNS below, or override on the command line.
#
# USAGE
#   ./scripts/run_models.sh
#   ./scripts/run_models.sh --models fiducial model_dl2A
#   ./scripts/run_models.sh --models fiducial --runs aug no_aug
#   ./scripts/run_models.sh --models fiducial --backend both --nproc 16
#   ./scripts/run_models.sh --models fiducial --data data_dl2A
#
# OPTIONS
#   --models    NAME [NAME ...]         model dir names under models/
#                                       (default: see MODELS below)
#   --runs      NAME [NAME ...]         run kinds from DEFAULT_SHARED_TRAINING_CONFIGS
#                                       (default: see RUNS below)
#   --data      NAME                    data sub-dir under data/ (default: data_fiducial)
#   --backend   zlbg|quasarnet|both     (default: zlbg)
#   --train     encoder|knn|classifier  zlbg sub-stages (default: all)
#   --nproc     N                       TF thread count (default: 8)
#   --cpu                               force CPU-only
#   --overwrite                         retrain even if artifacts exist
# ---------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

# ---------------------------------------------------------------------------
# ---- Edit these to change which models and runs are executed by default ----
# ---------------------------------------------------------------------------
MODELS=(sigma_z_0p15 delta_z_0p15) #(fiducial) #(sigma_z_0p005 sigma_z_0p0075 sigma_z_0p075 delta_z_0p005 delta_z_0p0075 delta_z_0p075)
RUNS=(aug)
# ---------------------------------------------------------------------------

DATA="data_fiducial"
BACKEND="zlbg"
NPROC=256
TRAIN_STAGES=()
EXTRA_FLAGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --models)
            shift; MODELS=()
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                MODELS+=("$1"); shift
            done
            ;;
        --runs)
            shift; RUNS=()
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                RUNS+=("$1"); shift
            done
            ;;
        --data)       DATA="$2";    shift 2 ;;
        --backend)    BACKEND="$2"; shift 2 ;;
        --nproc)      NPROC="$2";   shift 2 ;;
        --cpu)        EXTRA_FLAGS+=(--cpu);       shift ;;
        --overwrite)  EXTRA_FLAGS+=(--overwrite); shift ;;
        --train)
            shift; TRAIN_STAGES=()
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                TRAIN_STAGES+=("$1"); shift
            done
            ;;
        *) echo "ERROR: unknown option '$1'" >&2; exit 1 ;;
    esac
done

log() { echo "[$(date '+%H:%M:%S')] $*"; }

# ---- pre-flight: data directory ----
DATA_DIR="$REPO_ROOT/data/$DATA"
if [ ! -f "$DATA_DIR/data_train.parquet" ]; then
    echo "ERROR: $DATA_DIR/data_train.parquet not found." >&2
    echo "  Run notebooks 1_training_set.ipynb and 2_test_set.ipynb first." >&2
    exit 1
fi

echo "========================================================"
echo "  models    : ${MODELS[*]}"
echo "  runs      : ${RUNS[*]}"
echo "  data      : $DATA"
echo "  backend   : $BACKEND"
echo "  nproc     : $NPROC"
[[ ${#TRAIN_STAGES[@]} -gt 0 ]] && echo "  stages    : ${TRAIN_STAGES[*]}"
[[ ${#EXTRA_FLAGS[@]}  -gt 0 ]] && echo "  flags     : ${EXTRA_FLAGS[*]}"
echo "========================================================"

for MODEL_NAME in "${MODELS[@]}"; do
    MODEL_DIR="$REPO_ROOT/models/$MODEL_NAME"

    if [ ! -f "$MODEL_DIR/training_config.yaml" ]; then
        echo "ERROR: $MODEL_DIR/training_config.yaml not found." >&2
        echo "  Create it with: python scripts/train.py --print-template > $MODEL_DIR/training_config.yaml" >&2
        exit 1
    fi

    log "=== Model: $MODEL_NAME | runs: ${RUNS[*]} ==="

    TRAIN_ARGS=(
        --model-dir "$MODEL_DIR"
        --run "${RUNS[@]}"
        --backend "$BACKEND"
        --nproc "$NPROC"
        --data "$DATA"
    )
    [[ ${#TRAIN_STAGES[@]} -gt 0 ]] && TRAIN_ARGS+=(--train "${TRAIN_STAGES[@]}")
    [[ ${#EXTRA_FLAGS[@]}  -gt 0 ]] && TRAIN_ARGS+=("${EXTRA_FLAGS[@]}")

    python "$SCRIPT_DIR/train.py" "${TRAIN_ARGS[@]}"

    log "=== Finished: $MODEL_NAME ==="
done

log "All models done."
