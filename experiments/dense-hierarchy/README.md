# Dense training adapter

These files implement the per-rank part of a Megatron-Core experiment.
Use a site launcher with a dedicated allocation, eight ranks per node,
one device per rank and a private run directory on shared storage.
Run `bash experiments/dense-hierarchy/rank_fault.sh "$run"` once per rank
under Slurm. Start each arm with a new run directory. The launcher must
prepare the communicator layout, schedule, rendezvous, `diagnosis/` and
`truth/plans.json`. Keep evaluation truth separate from the observer.
The batch submission script and site environment are deployment specific.

- Put the matched HPDC Python tree on `PYTHONPATH` and set `ROOT` to its
  parent directory containing `ccld/`. Set `FR_PYTHON` to the Python
  interpreter, `HPDC_RCCL` to the built RCCL library, and `HPDC_SHIM` to
  its matching HIP handoff library. See the [build guide](../../README.md).
- The launcher uses `hy-smi` from PATH for the idle-device check.
  Set `DENSE_HY_SMI` to its executable if needed. A failed check stops
  the rank. Set `DENSE_LOCAL_TMP` to a node-local directory shared by
  ranks on that node. The default is the system temporary directory.
- `train_wide.py` and `audit_node.py` are included alongside the adapter.
  Override the model path with `DENSE_TRAINER`. Set `SCHEDULE` to the
  training schedule and `EDGE_ARM` to `stock`, `off` or `on`.
  Reserve ten or more distinct CPU slots per rank in the step.
- The measured configuration used model width 4096, 32 heads, sequence
  length 1024, six microbatches and four layers per pipeline stage.
  Set `DENSE_TP=4`, `DENSE_PP` to the number of nodes, and
  `DENSE_DOMAIN_OWNERS=3`. The default model arguments differ.
  See [runtime controls and the evidence contract](../../HIERARCHY.md).
  Per-input binding audit files were enabled only in the control arm.

## Timing profiles for Dense passive diagnosis

Use identical settings on the coordinator and every relay. The harness defaults
to adaptive candidate ages and a rolling completed-operation baseline. Set
`DENSE_ADAPTIVE_WAIT=0` and `DENSE_ROLLING_BASELINE=0` together for a fixed
control. To separate schedule slots in this non-interleaved workload set
`DENSE_PP_DIRECTIONAL_PERIOD` to the verified number of exchanges with a
specific peer in one direction per training step. Six is appropriate for the
six-microbatch single-transfer schedule. Leave it unset for unknown schedules.
It affects only the timing prior. Endpoints still match by full native ordinal.

For completed DP windows the coordinator honors `CCLD_SLOW_MULTIPLIER`
(default 4) and `CCLD_SLOW_REPEATS` (default 2). Same-host DP2 live evidence
uses `CCLD_DP_LOCAL_LIVE_MULTIPLIER` (default 4). See the
[configuration table](../../README.md#configuring-slow-detection).

* The relay learns elapsed receipt time on folded, matched TP operations.
  The first forwarded record carries the review age to the domain owner.
* PP learns arrival differences on matched endpoints. Previously reported,
  concurrent, uncertain and gapped pairs cannot train that profile.
* DP keeps different elapsed ages for incomplete admission and waiting for
  first completion after full admission. Both ages start at first observation.
  Wait for all completions with consistent signatures before learning.
  Exclude startup, partial cuts, coverage gaps and suspect reviews. A reviewed
  transfer can rejoin the service history only if every check found everyone
  present with no localizable fault and every member showed positive progress
  between fresh snapshots. A sustained stall, counter rollback or stale
  sample interval disqualifies it. Independent stall and pending-input
  evidence can still trigger review at the 500 ms fallback when the learned
  service age is longer.

The fallback is 500 ms. After six eligible samples, the reference is the
largest of the lower empirical 90th percentile, 1.25 times the median, and
the median plus four scaled median absolute deviations. Review starts after
that reference plus two observer periods, subject to a 200 ms evidence floor
and a minimum of four periods. TP also respects the local forwarding delay.
The sampling period is measured on the local observer. Each owner or relay
keeps 2,048 timing keys with a 31-sample history per key. Eviction restores
the conservative cold setting. Large systematic shifts that never produce
eligible completions can leave a profile cold or stale. Recalibrate under
verified healthy conditions in that case.

`candidate.review_ns` and `p2p-registry.json` review ages report review triggers.
Read `source_decision` for primary alerts and honor the [DP2 revision rules](../../HIERARCHY.md#confirmed-dp2-execution-alerts). Primary roots require matching membership, native operation identity and an independent
witness. DP2 provisional roles, clock confidence, freshness, generation
checks and the progress dwell remain separate. No extra device events or
changes to the binary frame format are required.

## Distinguishing delayed records from missing workers

Rebuild the matching handoff library in `backends/handoff` and start fresh
processes on all nodes. The Dense launcher defaults to
`CCLD_HANDOFF_ADMISSION=1` in instrumented arms. Apply the same value to
ranks, relays and analysis processes when using a custom launcher.
Use `CCLD_HANDOFF_ADMISSION=0` everywhere only to reproduce the old
journal-only control. The feature uses host memory and a local socket.
The RCCL frame and event layouts are unchanged.

The handoff records separate contiguous prefixes for collective calls and
pipeline endpoints per communicator and local rank. For a claim about
a missing collective participant, the observer checks that the local native
prefix and the received journal both end at the previous operation.
PP checks the prefix across both Send and Recv while retaining the original
directional per-peer ordinal for matching. In this placement TP groups are
node-local. The relay polls missing TP lanes after a long open call and also
checks inactive DP and PP lanes to cover remote peers.

The observer requires a fresh sample taken after the operation became
visible. The originating node must own the member. Clock uncertainty above
10 ms, a query interval above 75 ms or a sample older than 160 ms prevents
confirmation. An advanced native prefix indicates journal delay. Missing
or non-contiguous evidence leaves the case unresolved. This also applies
to the first PP operation before a prefix exists, old handoff binaries, and
lanes beyond the per-process limit of 4,096 per prefix type. A broken
prefix stays invalid for that process and key. Check the `guard_*` counters
in `p2p-registry.json` under `safeguards`. Counts measure checks and can
include multiple observations of one operation.

## Pilot mode for single coalesced DP AllReduce

This path was evaluated on HIP with a fixed Dense layout. Build the matching
HIP handoff and reader from this checkout. Use a fresh local directory and
the same software version for ranks, node relays and owners. Keep the reader
out of LD_PRELOAD. The RCCL package builder records its SHA-256.

```bash
make -C backends/handoff hip-production dp-reader OUT="$PACKAGE/lib" DTK_HOME="$ROCM_PATH"
export HPDC_SHIM="$PACKAGE/lib/libccld_passive_hip.so"
export CCLD_DP_READER="$PACKAGE/lib/libccld_dp_reader.so"
export DENSE_DP_LIFETIME=1 DENSE_DP_PAGE=1 DENSE_DP_PREBIND=1
export DENSE_CALL_SCOPE=1 DENSE_DP_PRE_EVENT=1
export CCLD_HANDOFF_TRANSPARENT_WAITS=1 CCLD_HANDOFF_KEEP_COLLECTIVE_WAIT=1
export CCLD_HANDOFF_ADMISSION=1
```

The existing framework wrapper captures a receipt only across an unambiguous
single-item dispatch. A changed queue tail is necessary. Its stream epoch
is distinct from the process instance and tracker token. Queue identity
contains communicator, operation, local member, first consecutive operation
and stream epoch. The process ID, process start marker and operation token
complete the record. The registration and native journal must also agree
on rank, bucket, type, count and dispatch interval. Use a new run directory
and registration for process replacement or membership changes.

The producer owns one 4 KiB file-backed page with 63 fixed slots. It creates
the page once, outside steady-state submission. The relay uses a read-only
mapping and checks the owner lock and slot identity. A completion marks the
token terminal, a discard invalidates it and an overwrite cannot reactivate
the earlier operation. A slot miss is unknown. In the presence of a gap,
stale writer, process reset, lost page or ambiguous identity, do not promote
missing input evidence to a root. Keep the local directory private and on a
node-local filesystem with shared mappings and POSIX process record locks.
Run the reader in a separate process in the same PID namespace. A surviving
loader child must not extend its parent's validity. A missing owner lock,
including a lock lost by a second close, disables promotion. Retire files only
after their processes exit. Never truncate a mapped page.

Early registration records the identity at the node only. The full native
record is still required before the owner receives an input fence.
A second status check follows journal validation. Even a matching live
fence requires independent wait and progress evidence for attribution.
Keep only 16 outstanding bucket ordinals per lane, a maximum of 128 pending
records per relay and a 30 s garbage-collection horizon for missing journal
records. A matching ticket cannot recover records evicted for capacity.
These bounds protect memory. They do not assert absence or readiness.

Report `dp_prebound`, `dp_prebind_verified`, `dp_prebind_unverified`,
`dp_receipts_verified`, `dp_live_rechecked`, `late_after_terminal`,
`dp_lifecycle_unknown`, `dp_gap_or_eviction`, `dp_capacity_drop`,
`dp_identity_unavailable`, `dp_inputs_unresolved`, `dp_page_reads`,
`dp_probe_ns` and the sidecar's `dp_page_collisions`. Measure delivery at
the owner independently under `dp_owner`. Counts can overlap.
`dp_live_over_250ms` is a comparison counter only. In audit mode the relay
writes a separate reserve file with rank, communicator, operation, check
time and publication time, both on the local monotonic clock.

Start in shadow mode without automated remediation. Review the channel for
`source_decision` separately from advisory output. For an ablation set
`DENSE_DP_PREBIND=0` to wait for the journal before the first status check.
`DENSE_DP_PAGE=0` selects the slower socket experiment. Avoid that setting
for a deployment. To roll back, set `DENSE_DP_LIFETIME=0` and
`DENSE_DP_PAGE=0` and restart the run. Do not switch modes mid-run.

### Account for coverage separately from alarms

Use the offline check on the directory containing the completion marker
and the diagnosis directory. Supply independently known input counts,
including warm-up. For example, eight local ranks with one eligible input
over each of 32 steps require 256 inputs per node.

```bash
python3 tools/audit_dense_lifetime.py "$RUN" --nodes 8 --expected-per-node 256 --healthy-control
```

Omit the last flag for fault controls or jobs of unknown health. Verify
fault identity, phase and pre-recovery timing separately. Exit code 2
indicates a failed check or incomplete data. An accounted run can include
retired tickets. Check the live count, timing at the owner, unknowns and
late evidence separately. A gap count measures notifications. A binary
overflow notification can represent several records. Do not add those
two fields to count missing operations. The checker is for homogeneous,
single-item DP plans with an independent denominator. It does not verify
the absence of unreported losses or heterogeneous model coverage.

On a pilot, inspect the peak per communicator and count failed growths,
synchronous growths, frame misses and dropped records. A fixed equal
initial and maximum disables growth. A tested opt-in RCCL profile for
bursty TP traffic on DTK 26.04 follows. Set it after sourcing the training
environment and before launching ranks. Budget host memory per communicator.

```bash
export NCCL_CCLD_INIT_FRAMES=256 NCCL_CCLD_MAX_FRAMES=1024
export NCCL_CCLD_GROW_HSA_MAPPING=1 NCCL_CCLD_QUEUE_SLOTS=1024
```

This profile trades host memory for burst tolerance. Queue cells alone
use about 2.12 MiB per communicator per process. A sustained backlog still
requires a coverage warning. Never use a gap to diagnose a missing rank.

## Context parallel training

The 70B example runs a non-interleaved, single-threaded pipeline on 128
ranks with eight ranks per host. Each stage has TP8, CP2 and DP2. The DP
gradient communicator has four members because gradients also span CP.
The implementation splits queries into mirrored sequence blocks, gathers
BF16 keys and values, and uses reduce-scatter in the backward pass.
Gradient buckets use FP32. It uses synthetic inputs and real AdamW updates.

Use the launcher, private node scratch, rendezvous, matched libraries,
and DP lifetime configuration described above. Set these values before
the rank processes start. Run from the checkout root.

```bash
kit="$PWD/experiments/dense-hierarchy"
export DENSE_TRAINER="$kit/train70_cp.py"
export MODEL_WIDTH=8192 MODEL_HEADS=64 MODEL_LAYERS=80 MODEL_SEQ=1024 MICROBATCHES=4
export DENSE_TP=8 DENSE_PP=4 DENSE_CP=2 DENSE_RING_DP=4 HPDC_PP_PLACEMENT=cross
unset DENSE_DP_PLACEMENT
export DENSE_DOMAIN_OWNERS=3 DENSE_RECOVERY_SPARE=1 DENSE_STARTUP_PAIRS=6
export DENSE_ORDER_HINTS=1 DENSE_ALIGNED_DP_BUCKETS=1 DENSE_PP_DIRECTIONAL_PERIOD=1
export DENSE_ADAPTIVE_WAIT=1 DENSE_ROLLING_BASELINE=1 DENSE_FRAME_RECOVERY=1
export DENSE_DP_MULTI=1 DENSE_CALL_SCOPE=1 DENSE_DP_PRE_EVENT=1
export DENSE_RELAY_VECTOR=1 DENSE_CP_CALLS=1 DENSE_CP_LONG_ONLY=1
export SCHEDULE="4 14" EDGE_ARM=on DENSE_BIND_AUDIT=0
```

Use a new run directory for each launch. Have the controller create
`diagnosis/`, `truth/` and `stats/` below it. Run
`python3 "$kit/plans70_cp.py" "$run"` once on the controller.
A basename starting with `fault` selects a six-step, seven-endpoint
host-delay plan. Use `SCHEDULE="4 13"`, `EDGE_ARM=on` and
`DENSE_BIND_AUDIT=1` for that plan. Other basenames select healthy runs.
Keep the plan out of the observer. Use the same private per-run
`CCLD_PULL_TOKEN` on all nodes.

The rank launcher selects `fault_train70_cp.py` for this trainer and
`control70_cp.py` for its Stock and Off controls. Set `DENSE_CP_CALLS=0`
and use a fresh process group for either control. Other trainers retain
the original entry point. Turn on `DENSE_RELAY_VECTOR` only with matching
node and coordinator code. Each message preserves CP entry and terminal
identity and order within a communicator. Node journals retain the raw
snapshots.

With `DENSE_CP_LONG_ONLY=1`, the public-call worker checks whether a CP
call is still open after 25 ms. This controls publication cost. A root
also requires fresh samples and the exact missing native endpoint.
Use `source_decision` for primary alerts. A `cp_incident` can close
without a diagnosis. A `pp_local_wait` retains the downstream waiter and
references its CP predecessor without adding another root. The send
dependency requires a verified native prefix, a matching next peer and
ordinal, and the non-interleaved schedule on the same thread. Do not
infer this relation from timestamps or membership alone.

Run the host-only publication and dependency checks with
`PYTHONPATH="$PWD:$kit" python3 "$kit/check_long_scope.py"`.
