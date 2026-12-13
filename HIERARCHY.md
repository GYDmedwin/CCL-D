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
   leaves remain separate. An open PP witness can revise an outstanding H1.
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

## Live waits and historical revisions

A single missing participant in H1 has a communicator-local rank and, with a
registered layout, a global identity in `missing_global_ranks`. A PP peer alert
carries its exact source rank and witness. These observations remain separate
until a measured wait links them. A provisional rank identifies where to
inspect first. It cannot certify a cause in a different communicator.

* Owners keep an unmatched PP witness and a diagnosed absence until the
  corresponding operation changes. Matching the peer, completing an endpoint,
  closing a wait, or losing coverage removes live support. A PP link can be
  withdrawn independently of the remaining collective path. The coordinator
  emits `pp_attribution_cleared` when a previously supported PP claim disappears.
* Active scopes may produce `witnessed_wait`. Transparent bindings contain the
  consumer key only after the capture layer has identified it. A binding
  received before its entry record cannot establish an active absence.
  A single-cut pulse can revise an earlier decision with `scope=history`.
* A transparent wait open uses type 9, version 1, in the existing 2,088 bytes.
  The marker 0x57425431 occupies frameBytes. The low and high 32 bits of the
  rank-local monotonic wait start occupy frameChannels and frameGroups.
  The binding time remains in nowNs. The producer identity stays in startNs,
  count and bytes. The 16-byte device frame is unchanged. Use the matching
  agent and analyzer. An older transparent record without this extension
  can supply a binding hint only.
* A prior single absence, its actual entry, and an exact producer proof on
  the same global rank permit a `wait_history` event. The producer must
  start by the wait start, and any available terminal must follow it.
  The wait must start before entry. Times are compared only on that rank.
  An open operation with no observed end has a null producer_end_ns. The
  event has empty roots. It does not imply the wait lasted until entry or
  identify how much time the consumer lost. A missing key, stream gap or
  signature conflict prevents an upgrade. Keep the job membership fixed.
* Observer time bounds each closed join window to three seconds. There are
  4,096 absence tickets per owner, at most 32 sources per ticket and 4,096
  pending historical joins at the coordinator. A separate limit of 256
  distinct collective producer queries per cut and an exponential retry
  interval from 25 to 800 ms leave live queries independent of this quota.
  Historical PP lookups use the retained witness at the coordinator.
  Inspect history_capacity, history_incomplete, history_queries,
  history_pending and history_peak_deferred when interpreting partial results.
  A missing proof cannot certify a healthy participant.

Rebuild the optional dense_batch.cc extension with this checkout and
recalibrate owner counts. The private materialized endpoint layout and
calibration identity have changed. Discard old in-memory checkpoints.
The raw node record size and CLI arguments remain unchanged.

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

The experiment adapter is in experiments/dense-hierarchy. It uses the
experiment's node journal, audit_node, existing authenticated relay and training
launcher. Set DENSE_DOMAIN_OWNERS to the number of owners. Reserve CPU affinity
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
python3 -m unittest ccld.tests.test_hierarchy ccld.tests.test_pipeline_evidence ccld.tests.test_wait_lifetime
~~~

## Early upstream location in the Dense experiment

The optional adapter in `experiments/dense-hierarchy/` assumes the registered
TP, PP and DP groups of the non-interleaved trainer, blocked placement with
eight ranks per node and the passive RCCL handoff. The launch harness still
requires a site launcher, training environment and built libraries. These probes are off by default. Enabling a probe in the stock
analyzer alone does not instrument an arbitrary trainer.

* Set `DENSE_CALL_SCOPE=1` on all ranks and relays. Install the public-call
  wrapper around the monitored code after defining the distributed groups.
  The node sampler sees a per-rank sequence, operation arguments and local
  time. The relay joins a currently open call to the next missing endpoint
  on that rank before folding TP. The coordinator requires an independent
  native absence with matching size and sequence. PP additionally requires
  the peer and direction. Older samples, gaps and ambiguous joins abstain.
* To inspect the input to large DP AllReduces, also set
  `DENSE_DP_PRE_EVENT=1`. The experiment records one non-timing event on the
  current stream for each registered DP AllReduce over one million elements.
  This assumes an ordered stream of buckets with one corresponding native
  entry per call. Count, per-rank ordinal and the node-local time interval
  must agree. For an ordinary call the native worker may enter up to
  5 ms after the API returns.
  The immediate successor of registration has a 25 ms guard to accommodate
  first-use initialization. Startup suppression still applies. An input
  event observed ready must precede at least two independent pending shadow
  queries in the same generation, spanning at least 120 ms. The normal
  classifier must also identify a single pending endpoint. The contract
  excludes delayed pre-call work and unregistered schedules. Coalesced
  DP calls require the batch checks below.
* Read the live `boundary_evidence` rows of `diagnosis/online.jsonl`. Each
  records the global rank, axis, exact communicator and native operation or
  directional PP ordinal. `upstream_admission` and `upstream_input` identify
  an observed boundary. These records leave `roots` empty. They cannot
  establish a missing cross-domain dependency. Earlier tentative operator
  views, independent classifications and retrospective links remain separate.
  Absolute monotonic timestamps are local to a node. Only evaluation uses
  the independently measured offset bounds and fault plan.

## Fixed-pool recovery

Set `"recovery_spare": true` in the layout for two or more fixed workers to
start one additional interpreter shared by all owners. The Dense experiment
adapter exposes this option through `DENSE_RECOVERY_SPARE=1`. Inline mode stays
local. Elastic mode rejects the option. The spare has no replicated owner
state. On broken-pipe recovery it accepts the original generation and shard,
checks the last committed checkpoint and replays the acknowledged suffix
before retrying the in-flight command. Until a complete cut is available,
publication stays suspended. A failed integrity check stops the round.
A missing spare falls back to a cold replacement. Replenishment runs in the
background. This adds one process and memory for imports. It does not shorten
the timeout for a live but unresponsive owner or survive coordinator loss.

## Dense training evidence on HIP

The experimental adapter in `experiments/dense-hierarchy` uses Megatron-Core
with registered TP, PP and DP groups. The measured placement has one pipeline
stage per node, four tensor peers and two data replicas. One FP32 gradient
bucket per rank overlaps the final TP collective. The observer has no input
for injection plans, training steps or recovery labels. Keep the trainer's
`truth` directory separate from the `diagnosis` inputs.

Use the matched RCCL library, the HIP handoff sidecar and the native Work
adapter built together. The experiment sets these options in addition to the
existing transparent wait, PP capture, shadow event and mixed shadow options.

| Switch | What it enables |
| --- | --- |
| `CCLD_HANDOFF_KEEP_COLLECTIVE_WAIT=1` | Preserve a wait witnessed on a live producer generation through the next submission. Check the device, stream, event generation and submission identity on mixed streams. |
| `DENSE_CALL_SCOPE=1` | Sample unfinished framework calls and PP device synchronization on the registered ranks. |
| `DENSE_DP_PRE_EVENT=1` | Probe the input to a large DP reduction and a learned TP tail using events without timing. |
| `DENSE_DIAG_DIR` | Node-local scratch directory. The job launcher saves the receipts for subsequent analysis. |

Three consecutive equal TP counts between large DP buckets arm a tail probe.
An observed run of submissions on the same explicit stream supplies its
first and last operation and stream epoch. A queue receipt can be published
immediately. A ready input requires a separate successful query. A submitter
or generation mismatch prevents use of that evidence. The collector retains
short terminal intervals for TP producers selected by observed DP waits so
that folding the TP stream does not erase the evidence needed by a late DP
consumer. Post-terminal input matches are accounted for separately and never
become live input fences.

The adapter writes records to `diagnosis/online.jsonl`. Use `source_decision`
for the operational summary. Each event names one global rank, axis and
communicator, plus the operation sequence or PP peer, direction and ordinal.
The original `boundary_evidence` documents its basis. Concurrent sources
keep separate identities. A held API and a missing native endpoint identify
the late call boundary. They do not identify the reason for the delay inside
the application. The device path also checks a ready input, peer progress
and sustained lack of progress on the operation.

`chain_evidence` explains a symptom. It never adds a second root. A TP link
requires the exact wait and simultaneous downstream input blocking. A PP
ingress requires the active matching peer and a synchronization pulse. A
multi-hop continuation also requires consecutive live TP operations on a
different member's stream and its own wait on the way to the DP bucket.
Pin the first blocked TP ingress until PP completion. An advancing frontier
during recovery cannot create another path on the same witness.

### Ring evidence in the Dense adapter

Enable `NCCL_CCLD_WAIT_ENABLE=1` on the training ranks and set
`DENSE_RING_DP` on the node agents to the DP group size (default 2).
The coordinator checks registered membership before evaluating a DP
completion. It normally uses one-second windows per operation signature. A stable
burst of 32 matching operations within the first 125 ms can select
125 ms windows on the same host. Two-member Simple Ring AllReduce
requires progress evidence and repeated directional observations.
The adapter checks host identity at communicator initialization.

With framework call boundaries and input probes enabled, a verified
single-item enqueue interval can confirm late admission. Inspect
`dp_phase_decision` after completion for global `compute_roots` and
`communication_roots`. A common rank can occur in both fields.
Apply `dp_phase_withdrawn` by `parent_verdict_id`. Keep this evidence
separate from alerts issued during an active delay.

Route alerts from `source_decision`. Use `ring_verdict` for local inspection.
Within a run and communicator lifetime, the coordinator requires an exact
consumer communicator and operation count, a verified source, and a native
`tp_dp_stream` or `pp_tp_dp_queue` edge. A match sets `presentation` to
`downstream` and clears `roots`. Use `members` to translate `local_roots`
to global ranks and `upstream_links` to follow the verified source.
Independent local candidates alone cannot establish a cross-domain cause.

Index the current view by `verdict_id`. Within 2.5 seconds, replace the
entry identified by `supersedes` when `ring_downstream_attached` arrives.
A coverage gap can retract an association with `ring_attachment_withdrawn`.
Keep the original records for audit. The coordinator retains source and
edge evidence for up to 65 seconds, with at most 4,096 entries per table.
Use a new coordinator for a new registration generation.

`operator_view` is advisory. In particular `isolated_dp` can occur during a
healthy compute delay, and `dp_unresolved` refers to the grouping of DP
symptoms. Count neither as a source alert. Keep coverage gaps, incomplete
history, unbound inputs and terminal matches visible. The HIP test does not
establish support for arbitrary schedules, multiple overlapping buckets, MoE,
the standalone JSON analyzer, or CUDA.

### Live DP2 evidence

Run the Dense observer and all node feeds from the same revision.
The feed now exchanges clock samples both at startup and at shutdown.
The tested layout places eight consecutive global ranks on each node,
with node index `global_rank // 8`. In the `cross` experiment, set
`DENSE_DP_PLACEMENT=inter` consistently for training and registration
to use Megatron order `tp-cp-ep-pp-dp`. For TP4, PP16 and DP2, the two
members then differ by 64 global ranks. Leaving the variable unset
preserves the previous order.

Enable the Ring and framework probes described above, including
`DENSE_CALL_SCOPE=1` and `DENSE_DP_PRE_EVENT=1`. Cross-host attribution
requires a consistent node registration and a clock offset interval
no wider than 1 ms on each participant. The observer allows another
10 ms of uncertainty per remote node. Missing or inconsistent clock
evidence suppresses cross-host decisions.

Treat `dp_live_decision` as provisional. Within a run and communicator
lifetime, index it by `(comm_hash, op_count)` and replace the entry on
each update. The fields `compute_roots` and `communication_roots` contain
global ranks. An `admission` update reports a late rank while its peer
waits. It cannot rule out a second delay. A `direction` update requires
two consistent intervals of sender progress and receiver waiting after
both members enter. For a mixed delay it retains the late rank and adds
the sender, which can be the same rank. Remove the entry on
`dp_live_withdrawn`. Continue to route primary alerts from
`source_decision`.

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
