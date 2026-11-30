#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=$(realpath "${1:?staged experiment}")
export PYTHONPATH="${2:?installed candidate}"
export HPDC_NCCL_LIB="${3:?reviewed libnccl directory}"
export HPDC_TORCH_PYTHON="${4:?training python}"
test -r "$HPDC_NCCL_LIB/libnccl.so.2"
test -r "$PYTHONPATH/ccld/tools/pathvector/notices.py"
(cd "$stage" && sha256sum -c --quiet inputs.sha256)
(cd "$PYTHONPATH" && sha256sum -c --quiet inputs.sha256)
mapfile -t hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST_HET_GROUP_0")
observer=$(scontrol show hostnames "$SLURM_JOB_NODELIST_HET_GROUP_1")
test "${#hosts[@]}" -eq 2
test "$observer" != "${hosts[0]}" && test "$observer" != "${hosts[1]}"
if [[ -n ${5:-} ]]; then
    srun --mpi=none --het-group=0 -N2 -n2 --ntasks-per-node=1 -c1 --gres=gpu:h100:1 \
        bash -c 'python3 "$1" "$2/device-${SLURMD_NODENAME}.json" 1' _ "$5" "$stage"
fi
export HPDC_TRAIN_HOSTS="$(IFS=,; echo "${hosts[*]}")"
printf '%s\n' "$SLURM_JOB_ID" > "$stage/job"
printf '%s %s\n' "$HPDC_TRAIN_HOSTS" "$observer" > "$stage/placement"
sha256sum "$HPDC_NCCL_LIB/libnccl.so.2" > "$stage/library.sha256"
index=0
arm_failed=0
holdout_plan="${6:-}"
rank_plan_env=()
if [[ -n "$holdout_plan" ]]; then
    holdout_plan=$(realpath "$holdout_plan")
    mapfile -t metadata < <(PYTHONPATH="$stage" python3 - "$holdout_plan/execution.json" <<'PY'
import json
import sys
from holdout_contract import FR_COORD_MS, FR_PROGRESS_STALL_MS
with open(sys.argv[1]) as fd:
    p = json.load(fd)
if p["arena"] != "h100-dp2":
    raise ValueError("wrong H100 execution arena")
print(p["profile"], p["warmup"], p["measured"], FR_PROGRESS_STALL_MS)
for arm in p["arms"]:
    print(p["profile"], arm, 1, 60000, FR_COORD_MS)
PY
)
    read -r HPDC_HOLDOUT_PROFILE HPDC_HOLDOUT_WARMUP HPDC_HOLDOUT_MEASURED HPDC_PROGRESS_STALL_MS <<< "${metadata[0]}"
    export HPDC_HOLDOUT_PROFILE HPDC_HOLDOUT_WARMUP HPDC_HOLDOUT_MEASURED HPDC_PROGRESS_STALL_MS
    export HPDC_FR_CAPTURE_COMPLETED=1 HPDC_FR_START_STATE_RULE=1 TORCH_NCCL_ENABLE_TIMING=1
    rank_plan_env=(HPDC_HOLDOUT_PLAN_DIRECTORY="$holdout_plan/trainers")
    arms=("${metadata[@]:1}")
else
    mapfile -t arms < "$stage/order.tsv"
fi
for arm in "${arms[@]}"; do
    read -r case mode fault_rank dump_ms coord_ms <<< "$arm"
    index=$((index+1))
    run="$stage/$(printf '%02d' "$index")-$case-$mode"
    mkdir -m700 "$run"
    python3 -c 'import secrets;print(secrets.token_hex(32))' > "$run/token"
    # The rendezvous port is reserved on rank zero's training host.
    srun --mpi=none --het-group=0 --gres=none -w "${hosts[0]}" -N1 -n1 -c1 python3 -c \
      'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1])' > "$run/port"
    srun --mpi=none --het-group=1 --gres=none -N1 -n1 -c4 /usr/bin/python3 -u "$stage/observer.py" \
        "$run" "$case" "$mode" 2 > "$run/observer.log" 2>&1 &
    observer_pid=$!
    train_status=0
    srun --mpi=none --het-group=0 -N2 -n2 --ntasks-per-node=1 -c8 --gres=gpu:h100:1 --cpu-bind=cores \
        --kill-on-bad-exit=0 env HPDC_FAULT_RANK="${fault_rank:-1}" HPDC_RING_DUMP_MS="${dump_ms:-60000}" HPDC_FR_COORD_MS="${coord_ms:-100}" \
        "${rank_plan_env[@]}" \
        /usr/bin/python3 -u "$stage/node.py" "$run" "$case" "$mode" \
        > "$run/nodes.log" 2>&1 || train_status=$?
    observer_status=0
    wait "$observer_pid" || observer_status=$?
    printf '%s %s\n' "$train_status" "$observer_status" > "$run/status"
    if ((train_status || observer_status)); then
        echo "Incomplete arm $index ($case $mode); see $run" >&2
        if [[ -z "$holdout_plan" ]]; then exit 1; fi
        arm_failed=1
    fi
done
if [[ -n "$holdout_plan" ]]; then exit "$arm_failed"; fi
python3 "$stage/summarize.py" "$stage" > "$stage/summary.json"
