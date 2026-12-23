#!/usr/bin/env bash
# Submit NUM_CHAINS (default 20) self-respawning chains; chain k handles model ids
# START_ID+k, START_ID+k+NUM_CHAINS, ... Each job runs for TIME_LIMIT (default 1h45m),
# then resubmits itself if its chain still has unfinished models and made progress.
# Env: DEV_CHAINS (chains on skx-dev, default 2), NUM_CHAINS, START_ID, TIME_LIMIT, WORKERS, SLURM_PARTITION (default skx), SLURM_ACCOUNT.
set -euo pipefail

# Slurm runs a copy of this script from its spool dir, so the real location is passed in via PIPELINE_DIR.
PIPELINE_DIR="${PIPELINE_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
PROJECT_DIR="$(dirname "$PIPELINE_DIR")"
SELF="$PIPELINE_DIR/submit_slurm.sh"
CONFIG="${1:-${CONFIG:-$PIPELINE_DIR/config/default.json}}"
PYTHON_BIN="${PYTHON_BIN:-/scratch/09579/a2097855/conda_envs/torchfem_new/bin/python}"
LOG_DIR="${SLURM_LOG_DIR:-$PIPELINE_DIR/logs}"
RUNNER=("$PYTHON_BIN" "$PIPELINE_DIR/run_one_model.py" --config "$CONFIG")

SLURM_PARTITION="${SLURM_PARTITION:-skx}"
NUM_CHAINS="${NUM_CHAINS:-20}"
WORKERS="${WORKERS:-8}"
TIME_LIMIT="${TIME_LIMIT:-01:45:00}"
DEV_CHAINS="${DEV_CHAINS:-2}"   # chains 0..DEV_CHAINS-1 run on skx-dev (QOS: 2 running, 4 submitted, 2h max)

submit() {  # $1 = array spec or "" ; $2 = chain id (for a single respawned job) ; $3 = partition
    local target=(); [[ -n "$1" ]] && target=(--array="$1")
    sbatch \
        --partition="$3" \
        ${SLURM_ACCOUNT:+--account="$SLURM_ACCOUNT"} \
        "${target[@]}" \
        --job-name=helmholtz \
        --nodes=1 --ntasks=1 --cpus-per-task="$WORKERS" \
        --time="$TIME_LIMIT" \
        --output="$LOG_DIR/helmholtz_%j.out" \
        --error="$LOG_DIR/helmholtz_%j.err" \
        --export="ALL,PIPELINE_DIR=$PIPELINE_DIR,CONFIG=$CONFIG,PYTHON_BIN=$PYTHON_BIN,START_ID=$START_ID,NUM_CHAINS=$NUM_CHAINS,WORKERS=$WORKERS,TIME_LIMIT=$TIME_LIMIT,DEV_CHAINS=$DEV_CHAINS,SLURM_PARTITION=$SLURM_PARTITION,SLURM_ACCOUNT=${SLURM_ACCOUNT:-},CHAIN_ID=$2" \
        "$SELF"
}

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    # ---- running inside a Slurm job ----
    CHAIN="${SLURM_ARRAY_TASK_ID:-$CHAIN_ID}"
    # Activate the conda env of PYTHON_BIN so DOLFIN (pkg-config, libs) works regardless of who submitted.
    ENV_PREFIX="$(dirname "$(dirname "$PYTHON_BIN")")"
    set +u
    source "${CONDA_SH:-/work2/09579/a2097855/stampede3/miniconda3/etc/profile.d/conda.sh}"
    conda activate "$ENV_PREFIX"
    set -u
    cd "$PROJECT_DIR"
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    # TACC's Intel oneAPI modules put Intel MPI headers on CPATH, which breaks the JIT build against conda's MPICH PETSc.
    unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH
    # JIT cache on node-local disk: concurrent dijitso compiles race on shared filesystems
    # ("Destination file should exist at this point!"). Shared by the workers of this job only.
    export DIJITSO_CACHE_DIR="${DIJITSO_CACHE_DIR:-/tmp/dijitso_${USER}_${SLURM_JOB_ID}}"
    mkdir -p "$DIJITSO_CACHE_DIR"
    IFS=: read -r h m s <<< "$TIME_LIMIT"
    RUN_SECONDS=$(( 10#$h * 3600 + 10#$m * 60 + 10#${s:-0} - 600 ))   # leave 10 min to respawn

    pending() { "${RUNNER[@]}" --list-pending --start "$((START_ID + CHAIN))" --step "$NUM_CHAINS"; }
    before=$(pending | wc -l)
    echo "Chain $CHAIN: $before models pending."
    # Warm-up: run one model alone so dijitso compiles every form without concurrent writers
    # (parallel first-time compiles race: "Destination file should exist at this point!").
    start_ts=$SECONDS
    first=$(pending | sed -n '1p')   # sed reads all input, so no BrokenPipe in the lister
    if [[ -n "$first" ]]; then
        timeout "$RUN_SECONDS" "${RUNNER[@]}" --task-id "$first" || true
    fi
    left=$(( RUN_SECONDS - (SECONDS - start_ts) ))
    if (( left > 0 )); then
        pending | timeout "$left" xargs -P "$WORKERS" -I{} "${RUNNER[@]}" --task-id {} || true
    fi
    after=$(pending | wc -l)
    echo "Chain $CHAIN: $after models pending after this job."
    if (( after > 0 && after < before )); then
        echo "Respawning chain $CHAIN."
        if (( CHAIN < DEV_CHAINS )); then part=skx-dev; else part="$SLURM_PARTITION"; fi
        submit "" "$CHAIN" "$part" || echo "Respawn failed (compute nodes may not be allowed to run sbatch); rerun submit_slurm.sh from a login node to continue." >&2
    elif (( after > 0 )); then
        echo "Chain $CHAIN made no progress; not respawning." >&2
    fi
    exit 0
fi

# ---- login-node entry point ----
mkdir -p "$LOG_DIR"
CONFIG="$(realpath "$CONFIG")"
RUNNER=("$PYTHON_BIN" "$PIPELINE_DIR/run_one_model.py" --config "$CONFIG")
MODEL_COUNT="$("${RUNNER[@]}" --count)"
if (( MODEL_COUNT < 1 )); then echo "No model entries found." >&2; exit 1; fi
# Resume after the last completed model unless START_ID is given (START_ID=0 retries earlier gaps).
START_ID="${START_ID:-$("${RUNNER[@]}" --next-id)}"
if (( START_ID >= MODEL_COUNT )); then echo "Nothing left to do." >&2; exit 0; fi
(( NUM_CHAINS > MODEL_COUNT - START_ID )) && NUM_CHAINS=$((MODEL_COUNT - START_ID))

(( DEV_CHAINS > NUM_CHAINS )) && DEV_CHAINS=$NUM_CHAINS
echo "Submitting models $START_ID..$((MODEL_COUNT - 1)) as $NUM_CHAINS self-respawning chains ($WORKERS parallel each, $TIME_LIMIT per job): $DEV_CHAINS on skx-dev, $((NUM_CHAINS - DEV_CHAINS)) on $SLURM_PARTITION."
(( DEV_CHAINS > 0 )) && submit "0-$((DEV_CHAINS - 1))" "" skx-dev
(( NUM_CHAINS > DEV_CHAINS )) && submit "$DEV_CHAINS-$((NUM_CHAINS - 1))" "" "$SLURM_PARTITION"
true
