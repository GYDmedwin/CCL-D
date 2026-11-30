"""Add training-only phase controls to a private RCCL source copy."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys


PV = Path(__file__).resolve().parents[1]


def replace(path, before, after):
    data = path.read_text()
    if data.count(before) != 1:
        raise ValueError(f"unexpected control anchor in {path}: {before}")
    path.write_text(data.replace(before, after))


def prepare(source, out):
    shutil.copytree(source, out, symlinks=True, ignore=shutil.ignore_patterns(".git", "build"))
    original = out / "src/misc/ccld.cc"
    patched = out / "ccld-host-patched.cc"
    subprocess.run([sys.executable, str(PV/"passive_handoff/patch_host.py"), str(original), str(patched)], check=True)
    patched.replace(original)
    add_snapshot_filter(original)
    entry = "uint64_t ccldEnter(struct ncclComm* comm, const struct ncclInfo* info) {"
    hook = ('extern "C" __attribute__((weak,visibility("default"))) uint32_t '
            'ccldTakeTrainingControl(uint64_t,uint64_t,int,uint64_t*);')
    replace(original, entry, hook + "\n" + entry)
    a = "  uint64_t faultKind = 0, faultRank"
    replace(original, a, "  uint64_t controlledOp = 0, controlledGate = 0;\n  uint32_t controlledKind = 0;\n" + a)
    a = "  CcldLogEvent entered ="
    replace(original, a, '''#ifdef CCLD_FAULT_INJECTION
  if (ccldTakeTrainingControl && info->coll == ncclFuncAllReduce) {
    uint64_t gate = 0;
    const uint32_t kind = ccldTakeTrainingControl(comm->commHash, seq, comm->rank, &gate);
    if (kind == 3 || kind == 4) {
      state->controlledKind = kind;
      state->controlledOp = seq;
      state->controlledGate = gate;
    }
  }
#endif
''' + a)
    a = "  work->ccldFaultCycles = 0;"
    replace(original, a, a + '''
  if (state->controlledKind && state->controlledOp == plan->ccldSeq) {
    work->ccldFaultKind = state->controlledKind;
    work->ccldFaultCycles = state->controlledGate;
  }''')
    primitives = out / "src/device/prims_simple.h"
    # This RCCL release hipifies an explicit file list. Put the test-only
    # gate in the known device translation path.
    gate = (PV / "training_phase_controls/fault_gate.cuh").read_text().removeprefix("#pragma once\n")
    prefix = '#ifdef CCLD_FAULT_INJECTION\n#include <hip/hip_runtime.h>\n' + gate + "\n#endif\n"
    primitives.write_text(prefix + primitives.read_text())

    def dwell(kind):
        return f"""    if (Send && tid == 0 && group == 0 && ccldFaultKind == {kind} && !ccldHangDone) {{
      ccldHangDone = true;
      phaseDelay(reinterpret_cast<PhaseGate*>(ccldFaultCycles), blockIdx.x == 0);
    }}"""

    a = "    if (Send) ccldInject(ccldFaultKind, ccldFaultCycles, tid, ccldHangDone);"
    replace(primitives, a, dwell(3) + "\n" + a.replace("if (Send)", "if (Send && ccldFaultKind < 3)"))
    a = "    ccldCount(ccldChannel, tid, group, Send != 0, Recv != 0);"
    replace(primitives, a, a + "\n#ifdef CCLD_FAULT_INJECTION\n" + dwell(4) + "\n#endif")


def add_snapshot_filter(path):
    field = "  uint64_t dumpNs = 1000000000ull;"
    replace(path, field, field + "\n  bool skipEmptySnapshots = false;")
    setup = '  state->dumpNs = ccldEnvNumber("NCCL_CCLD_DUMP_MS", 1000, 1, 60000) * 1000000ull;'
    replace(path, setup, setup + '''
  state->skipEmptySnapshots = ccldEnvNumber("NCCL_CCLD_SKIP_EMPTY_SNAPSHOTS", 0, 0, 1) == 1;''')
    old = """  } else if (finishing || (now >= slot.lastDumpNs && now - slot.lastDumpNs >= state->dumpNs)) {
    ccldEmit(state, index, false, ccldNow());
  }"""
    new = """  } else if (finishing || (now >= slot.lastDumpNs && now - slot.lastDumpNs >= state->dumpNs)) {
    // Preserve terminal sampling, wait extensions and the two-rank Ring peer hint.
    const bool peerHint = state->nranks == 2 && strcmp(slot.algorithm, "Ring") == 0;
    if (finishing || !state->skipEmptySnapshots || slot.firstProgressNs || state->waitFrame || peerHint)
      ccldEmit(state, index, false, ccldNow());
    else
      slot.lastDumpNs = now;
  }"""
    replace(path, old, new)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    prepare(args.source, args.output)
