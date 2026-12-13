# Hierarchical Dense attribution

This is the HPDC design for registered Dense hybrid parallel training.
There is one logical decision per observation cut. Multiple independent CPU
processes own communicator histories. The coordinator is a single process in
this implementation. Its ingress and availability remain scaling constraints.

## Ownership and evidence

1. A node agent captures the original 2,088-byte event. For passive experiments
   the node folds a local TP operation only after all members close with a
   matching signature. It retains frontiers and forwards open operations, PP
   endpoints, shadow samples, and wait transitions. Native pull uses the
   existing cursor, buffer bounds, token, and epoch checks.
2. The dispatcher assigns all streams of a communicator to the same owner
   using the unsigned 64-bit hash modulo the configured owner count. It retains
   per-endpoint decoder state, including split directional wait records. The
   owner count and registered membership are fixed for a run. Use a new
   session for new membership. Both endpoints of a PP operation go to its PP
   owner even if their hosts differ.
3. In phase one, owners ingest one observation cut and report changes in PP
   phase progress, aged queries, stable TP waiters, diagnoses and exact
   evidence requests. PP identity includes communicator, directional ranks and
   peer ordinal. The backward proof key includes communicator, operation and
   local endpoint. Each live PP wait also includes its waiter and wait ID.
4. In phase two, the coordinator returns phase grants and requests live
   producer evidence from the appropriate owner. No later training rows can
   enter the same cut. Only a missing consumer and an active producer on the
   same global rank can form a witnessed edge. At every intermediate hop all
   missing ranks require support. Cycles with exits remain unresolved. Independent
   leaves remain separate. A late PP witness can revise H1 within three seconds.
   Signature mismatch H2 and internal stall H3 retain their own scopes.
5. Retire a PP pair only after both terminal events. Keep native wait tokens
   separate from the endpoint history. Overflow or stream loss is a coverage
   event. An incomplete pull prevents partial hang and PP promotion. The
   callback reports an explicit clearance when a collective link closes.

For four or more observed lanes, at least half the phase must have matched
for up to 75 ms of stable support before isolating a PP late rank. Supply
pipeline_families for independent replicas with the same depth. Each family
must contain only homologous PP lanes. The fallback groups by depth. A group
delay is diagnostic context and cannot certify a particular late member.

## Native pull CLI

Use an existing job credential supplied through CCLD_PULL_TOKEN. Do not put it
in command arguments. List every node agent once. For example, with two agents
running locally on ports 41001 and 41002, run the following command from the
source root.

~~~sh
python3 -m ccld.analyzer.live --node 127.0.0.1:41001 --node 127.0.0.1:41002 \
  --baseline-ms 1 --hang-s 0.5 --pipeline-layout layout.json \
  --decode-workers 3 --poll-s 0.05
~~~

The times are illustrative. Use the workload's calibrated thresholds. A
layout is a JSON object. In this minimal excerpt only two of the domains are
shown. Register actual 16-digit hexadecimal hashes and members in local-rank
order. Include every rank in hosts and the actual schedule period per domain.

~~~json
{
  "hosts": {"0":"n0","1":"n0","2":"n1","3":"n1"},
  "communicators": {
    "000000000000000a":{"ranks":[0,2],"period":1,"axis":"pp"},
    "000000000000000b":{"ranks":[0,1],"period":1,"axis":"tp"}
  },
  "pipeline_families":{"000000000000000a":"replica-0"}
}
~~~

With a pipeline layout, one decoder selects the serial reference and two or
more select domain ownership. Do not combine the latter with completion
coalescing. Without a layout the existing parallel rank decoder is unchanged.
The hierarchy_summary includes distinct counts for native bytes, local IPC
dispatch, replies and checkpoint bytes. IPC byte counts include serialized
payloads but exclude pipe framing. They cannot estimate network savings.

## Passive handoff adapter

This branch includes the shared call wrapper in `experiments/dense-hierarchy`.
Use the matching HPDC branch for the full experiment with the node journal,
relay and training launcher. Set DENSE_DOMAIN_OWNERS to the number of owners. Reserve CPU affinity
for one coordinator plus those owners, in addition to the trainer and agent.
The passive adapter attaches communicator IDs using the training calibration
collectives. Its first DP boundary and startup PP ordinals are workload
metadata. DENSE_STARTUP_PAIRS specifies the number of startup pairs per
direction. Startup observations stay visible for up to 30 seconds before
escalation. The guard does not filter H2. A short fault during warmup can
remain a startup observation.

The operator view is a reversible priority list. A coincident TP and PP
late admission for one global rank produces same_rank_late. The domain is
initially ambiguous. After recovery, rank_local_order reports the first local
entry and offsets for those exact keys. Entry order is observational. It does
not create a causal edge. All single-domain classifications and independent
sources remain available. Use DENSE_ALIGNED_DP_BUCKETS=1 only for a registered
schedule with identical DP bucket order and count relative to calibration.
The default disables cohort comparison. During a 120 ms settling interval the
adapter checks other domains for the same relative bucket. A precise isolated
DP observation can trigger isolated_dp. Later competition or lost coverage
withdraws it. Concurrency is retained as a candidate set in dp_unresolved.
Never treat a missing priority notification as a clean run.

## Restart and limits

Each owner verifies generation, owner and sequence on private local pipes.
An exact duplicate of the last request returns its original response. A
conflicting sequence fails closed. Every 32 commands or after the local
journal exceeds 8 MiB, persist a checkpoint in the private temporary directory.
The threshold is a trigger and a large batch can exceed it. The supervisor
retains the digest and the uncheckpointed suffix. On transport loss restore
that owner, verify its checkpoint, replay the suffix without publishing old
outputs, then retry the current command once. Python serialization remains
inside the private process tree. Never deserialize a node-supplied checkpoint.
Checkpoints disappear on clean shutdown. Coordinator loss requires a new
session. Agent restarts and overwritten node cursors stop with a coverage gap.

This implementation targets a single host for the owner pool. The ingress
still sees all submitted bytes. Cross-host owners, durable coordinator failover,
skew-aware online resharding and production throughput at 10,240 devices
remain unverified. Benchmark the slowest owner, cut latency, ingress backlog,
and checkpoint pressure separately from training step overhead.

~~~sh
python3 -m unittest ccld.tests.test_hierarchy ccld.tests.test_pipeline_evidence
~~~

### Confirmed DP2 execution alerts

Use the matching Dense observer and both input probes. Enable the Ring wait
probe, call scopes, DP pre-events and coalesced input binding on all ranks.
The observer joins a one-item input fence and a stable ready generation for
**each** member to the same communicator, native operation, entry time and
element count. An incomplete observation cut disables promotion for that
operation. The coordinator requires a warm, signature-specific reference
and two disjoint sets of three snapshots after both inputs are ready.
Keep earlier advisory and local Ring records for inspection.

| Primary kind | Evidence and interpretation |
|---|---|
| H3 | One endpoint has no send, receive or wait activity while every peer channel has sent and keeps waiting for data. The stalled endpoint is localized. `kernel_started` is unknown. GPU scheduling and a stall inside the kernel remain possible. |
| S2 | The sender continues to make progress and the peer receives while waiting for data on every channel. |
| S3 | The same operation also has a separately proven late framework call. Its global rank, call ID and enqueue start must match the bound input. |

For `source_decision` with `phase=in_flight`, route the full global `roots`
set. The singular `rank` indicates the sending endpoint. Preserve
`compute_roots` and `communication_roots` even when they share a rank.
Index by run, communicator lifetime and `source_id`. A `supersedes` field
replaces the earlier decision for this operation. For example, an admission
of rank 43 followed by slow sending on rank 35 produces one updated S3
alert with roots [35, 43]. Count the operation once. Retain the timestamp of
the first component separately from the time the complete set was known.

Remove the referenced decision on `source_withdrawn`. A verified upstream
edge, invalid clock registration, conflicting telemetry or a gap can revoke
the execution claim during evidence retention. A clean end seals it.
A completed Ring window and in-flight evidence have separate gates. A
window with empty roots does not erase an in-flight decision.

## First DP bucket in a coalesced submission

For registered DP AllReduce calls, set `DENSE_CALL_SCOPE=1` and
`DENSE_DP_PRE_EVENT=1` in the experiment. Megatron-Core 0.15 on PyTorch 2.9
can enqueue a tensor in `all_reduce` and submit it only when
`_coalescing_manager` exits. The adapter retains the existing input event,
checks tensor identity, reduction and order in the framework queue, and
records the interval around the actual batch submission. This uses private
c10d state. Revalidate the adapter before changing framework versions.

The reader checks the rank, communicator, batch generation, index, bucket
order, element count, datatype and consecutive native operation numbers.
The initial 25 ms and subsequent 5 ms allowances start at submission return.
An input must be fresh within 250 ms. Ambiguous, incomplete, nested or
stale batches and gaps or closed communicators cannot produce a live match.
Check `coalesced_dp_inputs_bound` as well as coverage and expiry counters.
A match before communicator closure can arrive after the local host
observes operation completion.

The physical runs used one FP32 gradient bucket per rank per step at TP4,
DP2 and PP2, PP8 or PP16. Multiple buckets were tested in replay only.
The delay injections followed warmup. A matched startup bucket alone
does not establish detection during initialization.
