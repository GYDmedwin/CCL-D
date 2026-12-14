#!/bin/bash
set -euo pipefail
umask 077
run=$1
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${DENSE_TRAINER:-"$kit/train_wide.py"}
driver="$kit/fault_train.py"
if [[ ${model##*/} == train70_cp.py ]]; then
    case "$EDGE_ARM" in
        stock|off) driver="$kit/control70_cp.py" ;;
        *)         driver="$kit/fault_train70_cp.py" ;;
    esac
fi
save="$run/diagnosis"
rank=$SLURM_PROCID local_rank=$SLURM_LOCALID node=$SLURM_NODEID
export RANK=$rank LOCAL_RANK=$local_rank WORLD_SIZE=$SLURM_NTASKS
scratch="${DENSE_LOCAL_TMP:-/tmp}/ccld-dense-fault.${SLURM_JOB_ID}.${SLURM_STEP_ID}"
export CCLD_HANDOFF_DIR="$scratch/handoff" NCCL_CCLD_NODE_SOCKET="$scratch/agent.sock"
export CCLD_HANDOFF_STATS_DIR="$run/stats"
read -r trainer_cpus agent_cpu reader_cpu observer_cpu owner_cpus worker_cpu < <("$FR_PYTHON" -c '
import os
c=sorted(os.sched_getaffinity(0))
local=int(os.environ["SLURM_LOCALID"])
node=int(os.environ["SLURM_NODEID"])
assert len(c)>=10
root=not local and not node
mask=lambda x:",".join(map(str,x))
print(mask(c[:3] if root else c[:7]),c[-2],c[-7] if root else c[-3],c[-6],mask(c[-5:-2]),c[-1])')
export CCLD_PERCENT_WORKER_CPU="$worker_cpu"
if [[ "$local_rank" == 0 ]]; then
    export DENSE_READER_CPU="$reader_cpu"
    export DENSE_OWNER_CPUS="$owner_cpus"
fi
echo "seal-cpus $rank $trainer_cpus $worker_cpu $agent_cpu $reader_cpu $observer_cpu $owner_cpus"
if [[ "$local_rank" == 0 ]];then
    "${DENSE_HY_SMI:-hy-smi}" --showpids |grep -Ei 'No (KFD PIDs?|KFD processes|compute processes?|active PIDs?)' >/dev/null || { echo "node not idle"; exit 40; }
    touch "$scratch.permit"
else
    for ((j=0;j<200;j++)); do test ! -f "$scratch.permit" || break;sleep .05;done
    test -f "$scratch.permit"
fi
agent= observer= relay=
export DENSE_DIAG_DIR="$scratch/diag"
if [[ "$local_rank" == 0 ]];then
    mkdir -m700 "$scratch" "$DENSE_DIAG_DIR"
fi
cleanup() {
    if [[ -n "$agent" ]]; then kill -TERM "$agent" 2>/dev/null || true; wait "$agent" || true; fi
    if [[ -n "$relay" ]]; then kill -TERM "$relay" 2>/dev/null || true; wait "$relay" || true; fi
    if [[ -n "$observer" ]]; then kill -TERM "$observer" 2>/dev/null || true; wait "$observer" || true; fi
}
trap cleanup EXIT
if [[ "$EDGE_ARM" == stock || "$EDGE_ARM" == off ]];then
    for setting in ${!NCCL_CCLD_@} ${!CCLD_@} ; do unset "$setting";done
    export DENSE_DP_PRE_EVENT=0 DENSE_CALL_SCOPE=0 NCCL_CCLD_ENABLE=0
    preload=$HPDC_RCCL
    if [[ "$EDGE_ARM" == stock ]];then preload=;unset NCCL_CCLD_ENABLE;fi
    printf '%s\n' "$SCHEDULE" | taskset -c "$trainer_cpus" env LD_PRELOAD="$preload" "$FR_PYTHON" -Bu "$driver" "$model" "$run"
    exit 0
fi
export CCLD_HANDOFF_ADMISSION="${CCLD_HANDOFF_ADMISSION:-1}"
if [[ "${DENSE_DP_LIFETIME:-0}" == 1 ]]; then
    export DENSE_DP_PAGE="${DENSE_DP_PAGE:-1}"
    export DENSE_DP_PREBIND="${DENSE_DP_PREBIND:-1}"
    export CCLD_DP_READER="${CCLD_DP_READER:-$(dirname -- "$HPDC_SHIM")/libccld_dp_reader.so}"
    if [[ "$DENSE_DP_PAGE" == 1 && ! -r "$CCLD_DP_READER" && "$local_rank" == 0 ]]; then
        printf '%s\n' 'DP status reader unavailable. Singleton live input evidence will be withheld.' >&2
    fi
fi
if [[ "$local_rank" == 0 ]]; then
    mkdir -m700 "$CCLD_HANDOFF_DIR"
    taskset -c "$agent_cpu" "$FR_PYTHON" -Bu "$kit/fault_node.py" "$NCCL_CCLD_NODE_SOCKET" \
        "$DENSE_DIAG_DIR/node-$node.jsonl" "$DENSE_DIAG_DIR/phase-$node.jsonl" "$CCLD_HANDOFF_DIR" \
        >"$run/diagnosis/agent-$node.log" 2>&1 &
    agent=$!
    if [[ "$node" == 0 ]]; then
        taskset -c "$observer_cpu" "$FR_PYTHON" -Bu "$kit/fault_observer.py" "$run" "$scratch/feed-stop" >"$run/diagnosis/observer.log" 2>&1 &
        observer=$!
    else
        taskset -c "$reader_cpu" "$FR_PYTHON" -Bu "$kit/fault_feed.py" "$run" "$scratch/feed-stop" "$node" \
            >"$run/diagnosis/relay-$node.log" 2>&1 &
        relay=$!
    fi
fi
for ((i=0;i<240;i++)); do
    [[ ! -S "$NCCL_CCLD_NODE_SOCKET.wait" ]] || break
    sleep .05
done
test -S "$NCCL_CCLD_NODE_SOCKET.wait"
adapter="$ROOT/ccld/bootstrap:"
libs="$HPDC_RCCL:$HPDC_SHIM"
if [[ "$EDGE_ARM" == raw ]]; then
    adapter=
    libs=$HPDC_RCCL
    for setting in ${!CCLD_HANDOFF_@};do unset "$setting";done
fi
printf '%s\n' "$SCHEDULE" | taskset -c "$trainer_cpus" env \
    PYTHONPATH="${adapter}$PYTHONPATH" LD_PRELOAD="$libs" \
    "$FR_PYTHON" -Bu "$driver" "$model" "$run"
touch "$scratch/done-$local_rank"
if [[ "$local_rank" == 0 ]]; then
    for ((i=0;i<190;i++)); do
        count=$(find "$scratch" -maxdepth 1 -name 'done-[0-7]' | wc -l)
        ((count != 8)) || break
        sleep .08
    done
    test "$count" -eq 8
    kill -TERM "$agent"
    wait "$agent"
    agent=
    date +%s%N >"$run/diagnosis/node-$node.closed"
    if [[ -s "$scratch/calls.jsonl" ]]; then
        cp "$scratch/calls.jsonl" "$run/diagnosis/calls-$node.jsonl"
    fi
    touch "$scratch/feed-stop"
    if [[ -n "$relay" ]]; then
        wait "$relay"
        relay=
    fi
    if [[ -n "$observer" ]]; then
        wait "$observer"
        observer=
    fi
    if test -f "$DENSE_DIAG_DIR/bind-$node.jsonl";then
        cp "$DENSE_DIAG_DIR/bind-$node.jsonl" "$save/"
    fi
    if test -f "$DENSE_DIAG_DIR/reserve-$node.jsonl";then
        cp "$DENSE_DIAG_DIR/reserve-$node.jsonl" "$save/"
    fi
    cp "$DENSE_DIAG_DIR"/{phase,node}-$node.jsonl "$save/"
    if test -f "$DENSE_DIAG_DIR/node-$node.ccldbin";then
        mv "$DENSE_DIAG_DIR/node-$node.ccldbin" "$save/"
    fi
    if test -f "$DENSE_DIAG_DIR/node-$node.summary.json";then
        cp "$DENSE_DIAG_DIR/node-$node.summary.json" "$save/"
    fi
    rm -f "$DENSE_DIAG_DIR"/{phase,node}-$node.jsonl "$scratch/calls.jsonl"
fi
