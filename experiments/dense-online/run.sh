#!/usr/bin/env bash
# One step inside an existing allocation. Use a new result directory for each arm.
set -euo pipefail
umask 077
export CAD_NODES=${SLURM_JOB_NUM_NODES:?requires an allocated job}
[[ $CAD_NODES == 8 ]] || { echo "The bundled GPT-70B example requires eight full nodes." >&2; exit 2; }
export DEST=${1:?new absolute directory on shared storage}
export CASE=${2:-on}
case "$CASE" in on|off|dual|late) ;; *) exit 2;; esac
[[ $DEST = /* ]]
export KIT=$(cd "$(dirname "$0")" && pwd)
export TOP=$(cd "$KIT/../.." && pwd)
export PY=$(command -v "${PYTHON:-python3}")
export ACTUAL_LIB=$(realpath "${RCCL_LIB:?absolute path to librccl.so}")
export SIDE=$(realpath "${DENSE_LIB:?output directory from build.sh}")
test -f "$ACTUAL_LIB"
[[ $(basename "$ACTUAL_LIB") == librccl.so* ]] || { echo "Expected librccl.so or a versioned library." >&2; exit 2; }
test -f "$SIDE/libccld_passive_hip.so"
test -f "$SIDE/publisher.so"
mkdir "$DEST"
mkdir "$DEST/stats"
touch "$DEST"/{central.ready,monitor.json}
for ((i=0;i<8;i++));do touch "$DEST/endpoint$i";done
for ((i=0;i<64;i++));do touch "$DEST/done.$i";done
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
export MASTER_PORT=${MASTER_PORT:-29500}
export CCLD_PULL_TOKEN=$("$PY" -c 'import secrets;print(secrets.token_hex(32))')
export RCCL_MSCCL_ENABLE=0 RCCL_MSCCLPP_ENABLE=0
export NCCL_ALGO=Ring NCCL_PROTO=Simple NCCL_MAX_NCHANNELS=4 NCCL_MIN_NCHANNELS=1 NCCL_BUFFSIZE=1048576
export NCCL_CCLD_MODE=1 NCCL_CCLD_COUNT_MODE=1 NCCL_CCLD_DUMP_MS=16
export NCCL_CCLD_POLL_US=100 NCCL_CCLD_COMPLETION=event NCCL_CCLD_QUEUE_SLOTS=2048
export NCCL_CCLD_WAIT_ENABLE=1 NCCL_CCLD_TREE_WAIT_ENABLE=0 NCCL_CCLD_INIT_FRAMES=128 NCCL_CCLD_MAX_FRAMES=256
export NCCL_CCLD_FUSED_END_EVENT=1 NCCL_CCLD_COMMON_PROBE=1
unset CCLD_CADENCE_PAGE CCLD_CADENCE_RECEIPT NCCL_CCLD_NODE_SOCKET CCLD_HANDOFF_DIR CCLD_HANDOFF_STATS_DIR
export CCLD_EVENT21=1 CCLD_BACKGROUND_MS=0 CCLD_PROOF_MS=150 CCLD_DEADLINE_MS=1000
export CAD_MODE=auto SAVE_RAW=0 TRAIN_WARM=4 TRAIN_N=8
export LIVE=1
if [[ $CASE == off ]];then export LIVE=0;fi
export NCCL_CCLD_ENABLE=$LIVE
unset NCCL_CCLD_FAULT_KIND NCCL_CCLD_FAULT_RANK NCCL_CCLD_FAULT_OP NCCL_CCLD_FAULT_REPEATS NCCL_CCLD_FAULT_CYCLES
srun --exact --mpi=none --input=none --kill-on-bad-exit=1 -N8 -n64 --ntasks-per-node=8 -c10 --cpu-bind=cores --distribution=block:block --output="$DEST/rank%t.log" --error="$DEST/rank%t.err" bash "$KIT/rank.sh"
