#!/usr/bin/env bash
# Submit one inverse problem per model; Slurm's %20 cap runs at most 20 at once.
set -euo pipefail

PIPELINE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$PIPELINE_DIR")"
CONFIG="${1:-${CONFIG:-$PIPELINE_DIR/config/default.json}}"
PYTHON_BIN="${PYTHON_BIN:-/storage/arushi/envs/torchfem/bin/python}"
LOG_DIR="${SLURM_LOG_DIR:-$PIPELINE_DIR/logs}"

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    cd "$PROJECT_DIR"
    exec "$PYTHON_BIN" "$PIPELINE_DIR/run_one_model.py" \
        --config "$CONFIG" --task-id "$SLURM_ARRAY_TASK_ID"
fi

mkdir -p "$LOG_DIR"
CONFIG="$(realpath "$CONFIG")"
MODEL_COUNT="$("$PYTHON_BIN" "$PIPELINE_DIR/run_one_model.py" --config "$CONFIG" --count)"
if (( MODEL_COUNT < 1 )); then
    echo "No model entries found; nothing to submit." >&2
    exit 1
fi

echo "Submitting $MODEL_COUNT model jobs (maximum 20 tasks running at once)."
sbatch \
    --array="0-$((MODEL_COUNT - 1))%20" \
    --cpus-per-task=1 \
    --mem=16G \
    --time=48:00:00 \
    --output="$LOG_DIR/helmholtz_%A_%a.out" \
    --error="$LOG_DIR/helmholtz_%A_%a.err" \
    --export="ALL,CONFIG=$CONFIG,PYTHON_BIN=$PYTHON_BIN" \
    "$PIPELINE_DIR/submit_slurm.sh"
