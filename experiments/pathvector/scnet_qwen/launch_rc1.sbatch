#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
build=$(realpath "${1:?diagnostic build root}")
steps=${2:?measured steps}
(cd "$build" && sha256sum --status -c library.sha256)
export CCLD_QWEN_RCCL="$build/build/librccl.so.1.0"
export CCLD_QWEN_PHASE_FIXTURE="$build/libphasefixture.so"
export CCLD_QWEN_PASSIVE_SHIM="$build/libccld_passive_hip.so"
if [[ -z "${CCLD_QWEN_HOLDOUT_RANK_PLANS:-}" ]]; then
    export CCLD_QWEN_PHASE_PLAN="$PWD/control-plan.json"
else
    unset CCLD_QWEN_PHASE_PLAN
fi
export CCLD_QWEN_FRAMES=256 CCLD_QWEN_SNAPSHOT_MS="${CCLD_QWEN_SNAPSHOT_MS:-200}"
export NCCL_CCLD_SKIP_EMPTY_SNAPSHOTS="${NCCL_CCLD_SKIP_EMPTY_SNAPSHOTS:-1}"
sha256sum "$CCLD_QWEN_RCCL" "$CCLD_QWEN_PASSIVE_SHIM" "$CCLD_QWEN_PHASE_FIXTURE" > library.sha256
bash job.sbatch 3d "$steps" on
if [[ -n "${CCLD_QWEN_PHASE_PLAN:-}" ]]; then
    receipt="$PWD/receipts.$SLURM_JOB_ID/arm-00-on"
    "$CCLD_QWEN_ENV/bin/python" score_rc1.py "$receipt" "$CCLD_QWEN_PHASE_PLAN" > "$receipt/phase-score.json"
fi
