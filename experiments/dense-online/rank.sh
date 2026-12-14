set -eu
umask 077
root=$TOP
cd "$DEST"
g=$SLURM_PROCID
r=$SLURM_LOCALID
i=$SLURM_NODEID
test "$((8*i+r))" = "$g"
place=/tmp/dense.$UID.$SLURM_JOB_ID.$SLURM_STEP_ID
wait_file(){
    local j;for ((j=0;j<600;j++));do read -r stamp <"$1" && return 0; sleep .05; done
    echo "timeout $1"
    exit 11
}
if [[ $LIVE = 1 ]];then
  if [[ $r = 0 ]];then
    mkdir -m 700 "$place" "$place/h"
    clean=(env -i "CAD_NODES=$CAD_NODES" "CAD_MODE=$CAD_MODE" "CCLD_CENTER_BUDGET=${CCLD_CENTER_BUDGET:-12000}" "CCLD_SAFE_MS=${CCLD_SAFE_MS:-16}" "CCLD_MIN_MS=${CCLD_MIN_MS:-4}" "CCLD_MAX_MS=${CCLD_MAX_MS:-32}" "PATH=$PATH" "CCLD_DENSE_PUBLISHER=$SIDE/publisher.so" "PYTHONPATH=$root" "PYTHONDONTWRITEBYTECODE=1" "PYTHONNOUSERSITE=1" "CCLD_PULL_TOKEN=$CCLD_PULL_TOKEN" "SAVE_RAW=$SAVE_RAW" "GUARD_S=1" "SPLIT_LOCAL=1" "HANDOFF=$place/h")
    "${clean[@]}" "$PY" -m ccld.analyzer.dense_runtime.live node "$i" "$place" >"node$i.log" 2>&1 &
    agent_pid=$!
    if [[ $i = 0 ]];then
      "${clean[@]}" "$PY" -m ccld.analyzer.dense_runtime.live center >central.log 2>&1 &
      main_pid=$!
    fi
  fi
  wait_file central.ready
  if [[ "$CAD_MODE" = auto ]];then export CCLD_CADENCE_PAGE="$place/control" CCLD_CADENCE_RECEIPT=1;fi
  export NCCL_CCLD_NODE_SOCKET="$place/r$r"
fi
unset CCLD_PULL_TOKEN

export RANK=$g LOCAL_RANK=$r WORLD_SIZE=$((8*CAD_NODES))
export PYTHONPATH="$root:${PYTHONPATH:-}"
export TORCH_NCCL_BLOCKING_WAIT=0 TORCHDYNAMO_DISABLE=1
export XDG_CACHE_HOME="$place.cache/$r" TRITON_CACHE_DIR="$place.cache/$r/triton" MIOPEN_USER_DB_PATH="$place.cache/$r/miopen"
mkdir -p "$XDG_CACHE_HOME"
if [[ $LIVE == 1 ]];then
export CCLD_HANDOFF_DIR="$place/h" CCLD_HANDOFF_STATS_DIR="$DEST/stats"
export CCLD_HANDOFF_PYTHON_ADAPTER=1 CCLD_HANDOFF_SHADOW_EVENTS=1 CCLD_HANDOFF_TRANSPARENT_WAITS=1 CCLD_HANDOFF_MIXED_SHADOW_EVENTS=1
export CCLD_HANDOFF_KEEP_COLLECTIVE_WAIT=1 CCLD_HANDOFF_ADMISSION=1
export CCLD_PRIVATE_COMPLETION_BYPASS=1 CCLD_HANDOFF_FAST_PATH=1 CCLD_HANDOFF_IMPLICIT_WAIT_FAST_PATH=1
export CCLD_HANDOFF_NATIVE_PYTHON=1 CCLD_HANDOFF_INLINE_WAIT=1
export CCLD_HANDOFF_SHARED_NULL=1 CCLD_HANDOFF_NATIVE_LINKS=1
export CCLD_HANDOFF_WRAP_P2P=1 NCCL_CCLD_P2P_ENABLE=1 NCCL_CCLD_PP_FUSED_END_EVENT=1
export PYTHONPATH="$KIT/bootstrap:$PYTHONPATH"
preload="$ACTUAL_LIB:$SIDE/libccld_passive_hip.so"
else
preload="$ACTUAL_LIB"
fi
driver="$KIT/gpt70.py"
if [[ $CASE == dual ]] && ((g==63 || g==14));then
  export NCCL_CCLD_FAULT_KIND=H3 NCCL_CCLD_FAULT_REPEATS=1 NCCL_CCLD_FAULT_CYCLES=13500000000
  if ((g==63));then
    export NCCL_CCLD_FAULT_RANK=3 NCCL_CCLD_FAULT_OP=3680
  else
    export NCCL_CCLD_FAULT_RANK=0 NCCL_CCLD_FAULT_OP=10
  fi
elif [[ $CASE == late ]];then
  driver="$KIT/framework_delay.py"
fi
echo "$TRAIN_WARM $TRAIN_N" | LD_PRELOAD="$preload" "$PY" -B -u "$driver"
unset LD_PRELOAD
if [[ $LIVE = 1 ]];then
 echo done >"done.$g"
 if [[ $r = 0 ]];then
   if [[ $i = 0 ]];then
     for ((j=0;j<8*CAD_NODES;j++));do wait_file done.$j;done
     sleep .35
     kill -TERM "$main_pid"
     wait "$main_pid"
   fi
   wait_file monitor.json
   kill -TERM "$agent_pid"
   wait "$agent_pid"
 fi
fi
