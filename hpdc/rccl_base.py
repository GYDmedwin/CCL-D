"""Check a Dense RCCL export or advance the HPDC lock to a verified published head."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "backends/versions.json"
COMMON = tuple(
    f"ccld/{folder}/{module}.py"
    for folder, modules in (
        ("analyzer", (
            "alltoall", "exchange_progress",
            "single_operation", "async_input", "incidents",
            "domain_online",
            "ccld_analyze", "results", "live", "parallel", "cross_domain", "admission",
            "hang_evidence", "entry_proof", "phase_reference", "ring_roles", "service_evidence",
            "ring_wait", "tree_wait", "tree_hang", "tree_s1_vote", "clock_bounds", "rolling_pairs",
            "wait_history", "elastic", "capacity", "calibrate", "admission_order", "dense_batch",
            "online_ring_wait", "hierarchy", "call_boundary", "stream_chain", "owner_pool", "rank_evidence",
            "joint", "joint_live", "dp_phase", "dp_prefix", "dp_proof", "adaptive_wait", "frame_coverage",
            "communicator_bindings", "context_parallel", "cp_admission", "cp_path",
            "dense_lifecycle", "pipeline_tail",
        )),
        ("tools", (
            "build_snapshot",
            "affinity",
            "decode_async_wait", "decode_ccld_binary", "pipeline_trace", "wait_memory",
            "wait_observation", "trace_storage", "trace_agent", "pathvector/__init__",
            "pathvector/pp_attribution", "pathvector/pp_evidence", "pathvector/evidence",
            "pathvector/passive_decision", "pathvector/protocol",
        )),
        ("tests", (
            "test_tail_and_placement",
            "test_single_operation", "test_async_input", "test_incidents",
            "test_alltoall", "test_root_vote", "test_exchange_boundaries", "test_exchange_proof", "test_native_input", "test_joint_input", "test_tree_wait", "test_tree_plateau",
            "test_pull_inflate",
            "test_parallel_witnesses",
            "test_live_pairs",
            "test_live_clock_history",
            "test_independent_service",
            "test_domain_queue",
            "test_domain_online",
            "test_batch_evidence",
            "test_rank_results", "test_early_recovery", "test_stream_chain", "test_wait_lifetime", "test_dense_parity", "test_broadcast_sequence", "test_dense_pipeline",
            "test_native_pipeline", "test_pipeline_evidence", "test_hierarchy", "test_adaptive",
            "test_joint", "test_joint_live", "test_pair_wait", "test_dp_phase", "test_dp_prefix", "test_dp_proof", "test_adaptive_wait", "test_frame_production", "test_slow_settings",
            "test_lossless_archive", "test_rank_diagnosis_evidence",
            "test_active_stall", "test_admission_episodes", "test_analyzer",
            "test_binary_series", "test_bounded_joint_admission",
            "test_clock_consistency", "test_entry_proof", "test_hang_history", "test_incremental_progress",
            "test_inherited_service", "test_live_ingest", "test_live_pull", "test_mixed_episode",
            "test_mixed_witnesses", "test_pair_admission", "test_rolling_pairs", "test_progress_reuse", "test_ring_roles",
            "test_role_arbitration", "test_service_arbitration", "test_service_evidence",
            "test_service_windows", "test_split_adversarial", "test_wait_reference",
        )),
    )
    for module in modules
) + ("ccld/analyzer/dense_batch.cc", "experiments/dense-hierarchy/call_scope.py",
     "experiments/dense-hierarchy/placement.py")
COMMON += (
    "ccld/tools/snapshot_batch.c",
    "backends/handoff/Makefile",
    "backends/handoff/dp_page.hpp",
    "backends/handoff/dp_reader.cc",
    "backends/handoff/patch_host.py",
    "backends/handoff/service.cc",
    "backends/handoff/service.hpp",
    "backends/handoff/shim.cc",
    "backends/handoff/test_elf.py",
    "backends/handoff/test_tracker.cc",
    "backends/handoff/test_transparent.cc",
    "backends/handoff/tracker.hpp",
    "ccld/analyzer/dense_runtime/__init__.py",
    "ccld/analyzer/dense_runtime/adjacent.py",
    "ccld/analyzer/dense_runtime/backward.py",
    "ccld/analyzer/dense_runtime/boot.py",
    "ccld/analyzer/dense_runtime/coalesce.py",
    "ccld/analyzer/dense_runtime/cohort.py",
    "ccld/analyzer/dense_runtime/eligibility.py",
    "ccld/analyzer/dense_runtime/execution_pair.py",
    "ccld/analyzer/dense_runtime/memoize.py",
    "ccld/analyzer/dense_runtime/cadence.py",
    "ccld/analyzer/dense_runtime/chain.py",
    "ccld/analyzer/dense_runtime/fanout.py",
    "ccld/analyzer/dense_runtime/impact.py",
    "ccld/analyzer/dense_runtime/join.py",
    "ccld/analyzer/dense_runtime/live.py",
    "ccld/analyzer/dense_runtime/pulse.py",
    "ccld/analyzer/dense_runtime/renew.py",
    "ccld/analyzer/dense_runtime/residual.py",
    "ccld/analyzer/dense_runtime/routing.py",
    "ccld/analyzer/dense_runtime/submission.py",
    "ccld/analyzer/dense_runtime/transport.py",
    "ccld/analyzer/dense_runtime/wait.py",
    "ccld/analyzer/multiring.py",
    "ccld/tests/test_backward.py",
    "ccld/tests/test_bounds.py",
    "ccld/tests/test_cohort.py",
    "ccld/tests/test_cross_host.py",
    "ccld/tests/test_pipeline_admission.py",
    "ccld/tests/test_dense_runtime.py",
    "ccld/tests/test_multiring.py",
    "ccld/tools/compact_codec.cc",
    "ccld/tools/compact_codec.py",
    "ccld/tools/compact_transport.py",
    "ccld/tools/node_heartbeat.py",
    "ccld/tools/numeric_tcp.py",
    "ccld/tools/transparent_handoff.py",
    "experiments/dense-online/README.md",
    "experiments/dense-online/bootstrap/sitecustomize.py",
    "experiments/dense-online/build.sh",
    "experiments/dense-online/check.py",
    "experiments/dense-online/framework_delay.py",
    "experiments/dense-online/gpt70.py",
    "experiments/dense-online/gpt_small.py",
    "experiments/dense-online/publisher.cc",
    "experiments/dense-online/rank.sh",
    "experiments/dense-online/run.sh",
    "experiments/dense-online/tests/test_depth.cc",
    "experiments/dense-online/tests/test_native.cc",
    "experiments/dense-online/tests/test_pool.cc",
    "experiments/dense-online/tests/test_pressure.cc",
    "experiments/dense-online/tests/test_witness.cc",
)
COMMON += (
    "ccld/analyzer/exchange_batch.cc",
    "ccld/analyzer/exchange_batch.py",
    "ccld/tests/test_ep_launch.py",
    "ccld/tests/test_exchange_batch.py",
    "ccld/tests/test_sparse_receivers.py",
    "ccld/tests/test_first_send.py",
    "ccld/tests/test_sequence_scope.py",
    "ccld/tests/test_stream_roles.py",
    "ccld/tools/ep_launch.py",
    "ccld/tools/megatron_sp.py",
    "ccld/tools/seats.py",
)
NATIVE = (
    "src/include/ccld_pp/ccld_plan_pool.inc",
    "src/device/all_gather.h",
    "src/device/primitives.h",
    "src/device/reduce_scatter.h",
    "src/include/ccld_pp/ccld_peer.inc",
    "src/include/device.h",
    "src/device/sendrecv.h",
    "src/device/prims_simple.h",
    "src/device/prims_ll.h",
    "src/collectives.cc",
    "src/include/ccld_pp/ccld_alltoall.h",
    "src/include/ccld_pp/ccld_exchange.inc",
    "src/include/ccld_pp/ccld_exchange_submit.inc",
    "src/include/ccld_host_input.hpp", "src/include/ccld_async_input.hpp",
    "src/include/ccld_cadence.hpp", "src/include/ccld_witness.hpp",
    "CMakeLists.txt", "src/misc/ccld.cc", "src/enqueue.cc",
    "src/include/ccld_launch_fence.h", "src/include/ccld_pending.h",
    "src/include/ccld_frame_pool.h", "src/include/ccld_budget.h", "src/include/ccld_queue.h",
    "src/include/ccld_log.h", "src/include/ccld_global_rank.h", "src/include/ccld_plan.h",
    "src/include/ccld_pp/ccld_pp_endpoint.h",
    "src/include/ccld_pp/ccld_pp_endpoint.inc",
    "src/include/ccld_pp/ccld_pp_submit.inc",
)
TRANSPORT = "ccld/tools/live_transport.py"


def remote_head(versions):
    if versions["rccl"]["branch"] != "rccl":
        raise ValueError("expected the rccl branch")
    ref = "refs/heads/rccl"
    line = subprocess.check_output(
        ["git", "ls-remote", "--exit-code", "--refs", versions["repository"], ref],
        text=True,
    ).strip().split()
    if len(line) != 2 or line[1] != ref or not re.fullmatch("[0-9a-f]{40}", line[0]):
        raise ValueError("missing or ambiguous remote rccl head")
    return line[0]


def require_current(versions):
    actual = remote_head(versions)
    pin = versions["rccl"]["commit"]
    if actual != pin:
        raise ValueError(f"RCCL version mismatch: HPDC requires {pin}, published rccl is {actual}")
    return actual


def native_digests(rc):
    return {name: sha256((rc / name).read_bytes()).hexdigest() for name in NATIVE}


def fingerprint(digests):
    return sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def receiver(root):
    text = (root / TRANSPORT).read_bytes()
    start = text.index(b"\nPROTOCOL =")
    return text[start:text.index(b"\nasync def serve_pull", start)]


def verify(hp, rc, selection=None):
    """Compare shared code. Git identity is checked by build.unpack_source."""
    if selection is None:
        selection = json.loads((hp / "backends/versions.json").read_bytes())["rccl"]
    if (hp / "backends/rccl/transparent").exists():
        raise ValueError("unexpected second copy of the RCCL host implementation")
    evidence = native_digests(rc)
    if fingerprint(evidence) != selection["native_sha256"]:
        raise ValueError("RCCL host or CMake input differs from the locked version")
    for name in COMMON:
        data = (rc / name).read_bytes()
        if (hp / name).read_bytes() != data:
            raise ValueError(f"Dense source drift at {name}")
        evidence[name] = sha256(data).hexdigest()
    if receiver(rc) != receiver(hp):
        raise ValueError("node protocol or receiver drift")
    evidence[TRANSPORT + "#receiver"] = sha256(receiver(rc)).hexdigest()
    return {"base": selection["commit"], "sha256": evidence}


def install_common(rc, python_dir, proof):
    """Keep HPDC extensions, installing the checked common code from RCCL."""
    for name in COMMON:
        destination = python_dir / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(rc / name, destination)
        if sha256(destination.read_bytes()).hexdigest() != proof["sha256"][name]:
            raise ValueError(f"changed during packaging: {name}")
    if sha256(receiver(python_dir)).hexdigest() != proof["sha256"][TRANSPORT + "#receiver"]:
        raise ValueError("packaged node receiver drift")


def sync(checkout):
    from .build import unpack_source

    initial = LOCK.read_bytes()
    versions = json.loads(initial)
    selection = versions["rccl"]
    selection["commit"] = remote_head(versions)
    with tempfile.TemporaryDirectory() as scratch:
        export = Path(scratch) / "rccl"
        unpack_source(selection, export, checkout, None)
        selection["native_sha256"] = fingerprint(native_digests(export))
        verify(ROOT, export, selection)
    require_current(versions)
    if LOCK.read_bytes() != initial:
        raise RuntimeError("lock changed during validation")
    with tempfile.TemporaryDirectory(dir=LOCK.parent) as scratch:
        update = Path(scratch) / "versions.json"
        update.write_text(json.dumps(versions, indent=2) + "\n")
        shutil.copymode(LOCK, update)
        os.replace(update, LOCK)
    return selection["commit"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-remote", action="store_true")
    action.add_argument("--sync", action="store_true")
    parser.add_argument("--checkout", type=Path)
    args = parser.parse_args()
    if args.sync and args.checkout is None:
        parser.error("--sync needs a Git repository via --checkout")
    print(sync(args.checkout) if args.sync else require_current(json.loads(LOCK.read_bytes())))


if __name__ == "__main__":
    main()
