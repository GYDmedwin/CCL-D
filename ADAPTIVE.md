# Owner sizing and selective review of Dense PP evidence

These options extend [the fixed-layout Dense analyzer](HIERARCHY.md). All
changes are CPU-side. A job uses a single coordinator. The job runs either
inline or with local child processes. The implementation has no distributed
coordinator failover or in-flight repartitioning.

## Choose an owner count

Calibrate on a trusted private prefix with representative bursts. Capture
from the beginning of a job so that communicator registrations and directional
ordinals are present. Include all agent endpoints in the live commands.
Use the job's normal environment for CCLD_PULL_TOKEN. The example assumes a
local agent and a fixed registered layout. No capture is made by default.

~~~sh
python3 -m ccld.analyzer.live --node 127.0.0.1:41001 --poll-s .025 \
  --pipeline-layout layout.json --baseline-ms 1 --hang-s .5 \
  --decode-workers auto --record-owner-cuts private.cuts
python3 -m ccld.analyzer.calibrate layout.json private.cuts plan.json \
  --analysis-cores 7 --baseline-ms 1 --hang-s .5
python3 -m ccld.analyzer.live --node 127.0.0.1:41001 --poll-s .025 \
  --pipeline-layout layout.json --baseline-ms 1 --hang-s .5 \
  --decode-workers auto --owner-profile plan.json --analysis-cores 7
~~~

Capture is exclusive, mode 0600 and limited to 512 MiB. Treat the file as
private job telemetry. Keep it off shared mailboxes. Use at least 16 complete
pulls and inspect the active fraction. A short idle prefix gives an optimistic
plan. Reject partial cuts, gaps, invalid input and inconsistent decisions.
The profile is bound to host, platform, Python version, layout, decision
settings and interval. Recalibrate after code, CPU, placement, or workload
changes. A new communicator hash changes the layout. Replaying a profile
requires the exact registered identity. With no profile auto starts inline
and explicitly reports uncalibrated_inline. Default numeric 1 uses the
original serial analyzer unless the compact backend is selected.

The calibration tries ascending and descending owner counts with the same
input. It compares cut-indexed decisions and event counts to inline replay.
This checks consistency. Ground truth still needs independent fault cases.
For service time s and interval T, an initially empty FIFO incurs latency
L[i] = s[i] + max(0, L[i-1] - T). The default policy requires mean service
at most 0.75 T, p95 latency at most T, peak latency at most 2 T and final
backlog at most T, in both passes. Use the smallest feasible CPU reservation.
Inline costs one budget slot. Multiple owners cost k+1 including the coordinator.
These are planning budgets, not CPU pinning. Explicit CPU ceiling, process
affinity and SLURM_CPUS_PER_TASK bound the available choices. If no correct
plan meets all timing constraints, report overload_best_effort and select
the least normalized violation. An absence of correct plans stops selection.
The offline interval excludes network, emitter I/O and startup. Live pressure
includes pulls and raises recalibrate after two bad 32-cut windows, clearing
after three low-pressure windows. By default the running job keeps its owners.

## Optional batch backend and review policy

Build in the chosen checkout for the Python architecture. Rebuild after
changing the sources. This module is local, little-endian and C++17.

~~~sh
cd ccld/analyzer
c++ -O3 -std=c++17 -fPIC -shared dense_batch.cc -o _dense_batch.so
~~~

Add dense_batch_v1 set to true to the top level of the existing layout.
The node wire format remains 2,088 bytes. The dispatcher compacts v1 PP
enter, complete and PP producer waits to private 64-byte records.
Other native records retain the usual decoder. Require contiguous directional
ordinals, complete registration, matching sizes and bounded state. A malformed
or overflowing compact ledger stops partial attribution. Owner checkpoints
retain endpoint, wait, deferral and notification state.

Set aggregate_concurrent_pp to true to check another in-flight peer before
expanding Python endpoint objects. This emits owner-level concurrent_hold
and concurrent_hold_ended changes. The ordinary path retains per-endpoint
concurrency notices. A concurrent peer in the same PP communicator must have
been active for half the guard. Recheck after release and a quiet interval
of min(75 ms, guard/5). A reported pair can still be a concurrency witness.
A delayed PP peer is a symptom. Only an explicit matching wait on the same
global rank can make it an upstream explanation.

The following optional fields require both switches. Keep both limits
absent by default. Set one positive limit only.

* pp_review_limit caps new unlinked reviews per owner per complete cut.
* pp_review_total shares a job budget across active owners. Set at least one
  slot per configured owner. The coordinator counts aged candidates in granted
  phases before the local concurrency veto. Reserve one per active owner,
  then apportion remaining slots by residual demand using largest remainders.
  This is a demand estimate. Vetoes can leave quota unused.
* An exact producer request from a tracked H1 wait or short pulse bypasses
  the cap. Already expanded cases keep their revision state. Thus the budget
  controls optional new work, without bounding total CPU or all true faults.
  Oldest arrivals go first within the unlinked queue with stable tie breaks.

Inspect review_expanded, review_busy, review_priority, review_deferred,
review_max_extra_ns and review_expired in hierarchy_summary. Counts of held
or queued work count repeated cuts. An expiry raises an explicit coverage_gap
with reason pp_closed_before_review. Reject such a run even if the endpoint
of interest was found. The live summary's communicator gap count alone cannot
certify coverage. The selector tests owner counts for the configured policy.
Review budgets are explicit experimental inputs, not inferred from GPU count.

## Passive experimental adapter

DENSE_ORDER_HINTS=1 enables schedule hints in the passive adapter. A DP
boundary delimits a step in this workload. The node checks three equal full
TP/PP sequences, current prefix, exact communicator, operation, peer, direction
and ordinal. A 160 ms dwell and agreement of both candidate keys are required.
A broken prefix or coverage gap prevents a new hint. The domain estimate
carries tentative=true. It never enters the wait graph. Membership, schedule
changes and ambiguous observations require independent validation.


## Experimental resizing of local workers

Use fixed owners for a tight latency objective. The experimental path requires
an explicit elastic_v1 object in the layout, for example
`{"shards":4,"window":16,"max_bytes":134217728}`. An integer worker count
then fixes the physical processes under those shards. Only auto with a matching
profile enables runtime decisions. The number of logical shards stays fixed.
Use pp_review_total for a fixed global budget across changes in process count.
For this mode the floor is one slot per logical shard. Control works only for
native pull. The passive experiment adapter remains statically configured.

* Each communicator always maps to hash modulo shard count. Worker assignment
  maps each shard index modulo physical worker count. The coordinator retains
  the evidence graph and the cut clock.
* Measure service inside each analysis cut, excluding ingress, emitter-independent
  transport and resize cost. Count sustained risk only when mean utilization
  exceeds 75% or at least a quarter of cuts miss their period. After one such
  window prewarm a pool with no training state. After two, jump to the faster
  calibrated tier with lowest worst-trial p95 service, requiring at least 5%
  predicted improvement. The offline profile must include that tier with
  matching decisions and no gaps. No feasible faster tier emits an overload notice.
* Consider a smaller pool only after four consecutive windows below 0.7 risk
  without pending evidence in the tracked frontier. For each smaller count,
  scale mean utilization by the current-to-target count ratio, divide by 0.75
  and add the largest measured switch cost amortized over four windows.
  Require this sum below 0.75. Use the smallest passing tier. Default windows
  have 32 cuts. A partial pull resets evidence of pressure. Cooldown lasts
  at least two windows and covers the longest measured transfer.
* At a committed boundary serialize private shard state. Verify checksums,
  identities and full membership before switching. If installation fails or
  serialized bytes exceed the configured limit, retain the source. A failure
  to read authoritative state remains fail-closed. A local owner can restore
  the install packet through the existing checkpoint journal. Inline mode has
  no separate worker to restart. Temporary double residency, standby startup
  and serialization impose costs. max_bytes guards installation after export.
  It is not a peak memory bound. Throughput, CPU time and wall latency need
  separate measurements. Never schedule a switch solely from accelerator count.
