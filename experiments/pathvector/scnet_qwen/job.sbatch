#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
workload=${1:?workload}
steps=${2:?measured steps}
shift 2
case "$workload" in 3d|fsdp) ;; *) exit 2 ;; esac
[[ "$steps" =~ ^[1-9][0-9]*$ ]] && (( $# >= 1 ))
module load compiler/gcc/12.2.0 compiler/dtk/26.04
if [[ -n "${CCLD_QWEN_NET_MODULE:-}" ]]; then module load "$CCLD_QWEN_NET_MODULE"; fi
if [[ -n "${CCLD_QWEN_NET_NAME:-}" ]]; then export NCCL_NET="$CCLD_QWEN_NET_NAME"; fi
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$CCLD_QWEN_ENV/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NCCL_ALGO=Ring NCCL_PROTO=Simple NCCL_NVLS_ENABLE=0
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET HSA_FORCE_FINE_GRAIN_PCIE=1
export NCCL_CCLD_MODE=1 NCCL_CCLD_COMPLETION="${CCLD_QWEN_COMPLETION:-hostfunc}" NCCL_CCLD_POLL_US=200
export NCCL_CCLD_FRAME_BLOCKS="${CCLD_QWEN_FRAMES:-64}" NCCL_CCLD_QUEUE_SLOTS=4096 NCCL_CCLD_DUMP_MS="${CCLD_QWEN_SNAPSHOT_MS:-60000}"
export NCCL_CCLD_WAIT_ENABLE=0 NCCL_CCLD_TREE_WAIT_ENABLE=0 NCCL_CCLD_TREE_SNAPSHOT_MS=60000
export TORCH_NCCL_ENABLE_TIMING=0 TORCH_NCCL_TRACE_BUFFER_SIZE=0 TORCH_NCCL_DUMP_ON_TIMEOUT=0
export CCLD_PV_WARMUP_STEPS=6 CCLD_PV_PROBE_MS=30 CCLD_PV_HANG_MS=500 CCLD_PV_TIMEOUT_MS=150
unset NCCL_CCLD_OUT_DIR NCCL_CCLD_FAULT_KIND NCCL_CCLD_NODE_SOCKET LD_PRELOAD
sha256sum --quiet -c inputs.sha256
sha256sum --quiet -c library.sha256
run="$PWD/receipts.$SLURM_JOB_ID"
mkdir "$run"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$run/hosts"
printf '%s\n' "$workload" "$steps" "$CCLD_QWEN_CARDS" "$@" > "$run/plan"
index=0
for mode in "$@"; do
    case "$mode" in off|on) ;; *) exit 2 ;; esac
    printf -v name 'arm-%02d-%s' "$index" "$mode"
    mkdir "$run/$name"
    if [[ "$mode" == on && -n "${CCLD_QWEN_PASSIVE_SHIM:-}" ]]; then
        mkdir -m 700 "$run/$name/handoff-stats"
    fi
    printf '%s %s starts\n' "$(date -Is)" "$name"
    "$CCLD_QWEN_ENV/bin/python" -u session.py "$run/$name" "$workload" "$CCLD_QWEN_CARDS" "$steps" "$mode"
    printf '%s %s complete\n' "$(date -Is)" "$name"
    index=$((index + 1))
done
"$CCLD_QWEN_ENV/bin/python" score.py "$run"
