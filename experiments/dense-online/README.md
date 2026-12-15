# Online Dense diagnosis with RCCL

This opt-in experiment runs a non-interleaved Megatron-Core GPT pipeline.
The library reports communicator and operation identities. A small runtime
adapter observes tensor, pipeline and data parallel dependencies (TP, PP and
DP). The node agents keep same-node Ring state. One coordinator checks
cross-node dependencies and writes separate source and affected records.
The example uses RCCL. A CUDA launch has not been validated for this example.

## What qualifies as evidence

* A shadow event retains a particular generation of an input dependency across
  reuse of the framework event. A pending input can explain a stalled DP
  operation. A ready input can preserve an independent DP cause even when
  another member is waiting on TP. A missing sample cannot establish readiness.
* For a native cross-stream wait, verify the recorded event, its generation,
  the submitting thread, the stream scope and the consumer submission. A
  completed producer may still describe an input after a slow initialization.
  The tracker checks its exact operation incarnation in bounded storage.
  The two-second cache for generic observations does not expire this verified
  chain. A completed operation cannot be reported as a live cause.
* HIP can submit a collective directly on the legacy null stream, with no
  incoming cross-stream wait. Link that producer only if the same submitter
  recorded a private shadow on the same device and the next collective
  explicitly waited on that generation in the same submission. Do not
  infer an edge from bucket position, rank overlap, or elapsed time.
  Per-rank statistics expose `ordered_links` for this path and
  `revalidated_links` for completed native waits. Count these separately
  from successful input queries and from root alerts.
* During local TP initialization, missing members can still be setting up
  other groups. Apply startup grace only when every missing member has a
  matching TP layout and has yet to complete its first DP bucket at the
  initial vote. Each distinct new arrival during grace can extend the
  deadline to one quiet window after that arrival. Repeated snapshots
  cannot extend it. Report the remaining members if progress stops.
* Before declaring a single rank absent from the first DP bucket, check
  its completed PP receives. Check the ordinal stride at consecutive
  first-bucket entries. With only one local checkpoint, require a complete
  stride on each admitted replica and a matching previous ordinal. All
  admitted replicas must have reached the same expected ordinal. If the missing rank is behind, defer
  the DP absence and track PP progress. A stalled or invalid predecessor
  leaves an unresolved candidate. If the required receive completes but
  the rank stays absent, restart the normal absence check from that point.
  An actual DP entry releases the provisional vote so an independent
  device stall can still be diagnosed.
* Match native Send and Recv endpoints by communicator, peer, direction,
  sequence number and count. A live receive barrier can also be waiting
  for a send that the upstream process has yet to submit.
* For that missing-send case, require a last-stage single-bucket DP absence,
  the last three completed steps with a consistent order of DP and backward
  sends, the next expected send ordinal and a current receipt from the
  matching PP receiver. A TP queue link requires a contiguous set of open
  operations with the same missing participant. Verify downstream DP edges
  with two pending probes of the same generation. A conflicting ready receipt
  vetoes that link. Preserve the original candidate if this proof fails.
* This rule applies to a stable schedule. Cold starts, changed microbatch
  order, stale barriers or multiple viable paths can still leave separate
  candidates. The rolling history is bounded. The online decisions do not
  read rank logs, case names or injection settings.

## Large jobs

The node agent coalesces repeated pairs of identical idle Ring/Simple
snapshots only behind another outstanding operation. The first two pairs,
progress changes, frontier, entry, completion and loss records pass through.
The coordinator uses a separate check for two-member groups. An independent
execution fault requires both input receipts, consistent clock bounds and
two disjoint windows of directional progress. Missing evidence alone
cannot confirm the second source.

## Build

Use a shared directory for the checkout and generated libraries. Build the
instrumented RCCL library using the RCCL branch instructions. If working
from HPDC, set RCCL_SOURCE to the matching source tree pinned in
`backends/versions.json` on the HPDC branch.
The RCCL checkout itself defaults to its own headers. Use a C++17 compiler,
GNU Make, the site DTK and a Python environment with PyTorch and Megatron-Core.
The measured setup used RCCL 2.22.3, DTK 26.04, PyTorch 2.9 and Megatron-Core
0.15.0. Load the site transport plugin and ensure the libraries and Python
modules are visible on every training rank.

```bash
export DTK_HOME=/path/to/dtk
export RCCL_LIB=/path/to/training/librccl.so
export DENSE_LIB=/shared/build/dense
bash experiments/dense-online/build.sh "$DENSE_LIB"
```

Set HOST_TESTS_ONLY=1 for the native CPU checks without the HIP build.
Run the Python tests with the repository root on PYTHONPATH.

```bash
python3 -m pytest -q ccld/tests/test_dense_runtime.py ccld/tests/test_backward.py
```

## Run one arm at a time

Use an existing allocation of eight full nodes with eight devices and at
least 80 assigned CPU cores per node. The example uses Slurm block rank
order, a shared result directory and private node-local sockets. Adjust
site resource flags and networking to the allocation. Supply a new absolute
path for each arm. The launcher starts one step and leaves the allocation
intact. All four health arms must use the same training library and settings.

```bash
run=experiments/dense-online/run.sh
bash "$run" /shared/result/B1 on
bash "$run" /shared/result/A1 off
bash "$run" /shared/result/A2 off
bash "$run" /shared/result/B2 on
```

For isolated test allocations, use the following two checks. The first
retains the normal training build and delays rank 14 at the tenth call to
the gradient synchronization function. The second requires a separate
RCCL build configured with `-DCCLD_FAULT_INJECTION=ON`. Never deploy
the injection build for production training.

```bash
bash "$run" /shared/result/framework late
RCCL_LIB=/path/to/test/librccl.so bash "$run" /shared/result/library dual
```

The dual example uses communicator-local ranks. In the measured layout,
global rank 63 is TP rank 3 at operation 3680 and global rank 14 is DP
rank 0 at operation 10. Verify the actual TESTONLY_RCCL_INJECT records in
rank stderr. Recalibrate the operation numbers when the schedule changes.
For the framework check, verify FRAMEWORK_LATE in the rank log. Use the
clock bounds from clock.jsonl when comparing hosts. An observed completion
time is distinct from the instant an injected stall ends.

Inspect alerts.jsonl for source and affected entries. Match each source
by rank, communicator membership, operation and type. Check monitor.json
for pending or partial operations, the node logs for lost records and the
per-rank stats for pool pressure. Keep the logs on protected storage.
Run this example for short diagnostic sessions. Its audit logs grow over
the course of a run.

## Controls and limits

| Setting | Default | Meaning |
| --- | --- | --- |
| `CCLD_EVENT21` | 0 in RCCL, 1 in this example | Opt in to progress-triggered acquisition |
| `CCLD_SHADOW_PROCESS_LIMIT` | 256 | Process budget for shadow events, 1 through 4096 |
| `CCLD_CLASS_LIMIT` | 32 | Bounded operation profile count, 8 through 128 |
| `CCLD_CENTER_BUDGET` | 12000 | Target cross-node snapshot records per second |
| `CCLD_MIN_MS`, `CCLD_SAFE_MS`, `CCLD_MAX_MS` | 4, 16, 32 | Fast, fallback and slow polling intervals in milliseconds |

The cadence controller adjusts acquisition to active work, drain lag and
the coordinator budget. Its leases expire to a safe interval. The example
uses a one-second alarm guard. This is independent of the snapshot cadence.

## Recheck the recorded runs

Run the checker from the repository root. The health directory must contain
the four subdirectories shown above. Preserve rank stdout and stderr, including
those for the disabled arms. The fault checker compares the source records
against the injection receipts and rejects extra sources, duplicate roots and
unresolved reports. It also validates the reported frontier of affected records.
It does not prove that every possible downstream dependency was captured.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 experiments/dense-online/check.py health /shared/result
python3 experiments/dense-online/check.py late /shared/result/framework
python3 experiments/dense-online/check.py dual /shared/result/library
```

The health checker requires matching layouts, logged losses and sparse
parameter probes across the four arms. These probes sample one parameter
tensor per rank. They do not establish bitwise equality of every weight.
Some platforms have nondeterministic training kernels. Investigate differences
on those platforms with repeated disabled controls.

## Evidence from the GPT-70B run

The test used 64 BW1000 devices in an eight-node TP4 × PP4 × DP4 layout.
The model has 70,268,624,896 unique parameters, 88 layers, width 8192,
64 attention heads and an FFN width of 32256. We used random initialization,
fixed-seed synthetic tokens, sequence length 512 and four microbatches.
Steps performed BF16 forward and backward computation, FP32 gradient
reduction and AdamW updates. The cluster used site-specific launch scripts.
The scripts here expose the same training cases with configurable paths.

| Test | Primary diagnoses | Affected records | Upper bound on time to primary alert |
| --- | --- | --- | --- |
| Framework delay of 3.5 s | H1 on DP rank 14, operation 10 | 13 | 1.018 s |
| Two concurrent RCCL stalls | H3 on TP rank 63, operation 3680 and H3 on DP rank 14, operation 10 | 16 | 0.245 s and 1.067 s |

Ranks in this table are global. Before tracing missing sends, the same
framework delay produced 14 primary reports. The corrected run had one
source and the warning preceded the return from the delay by at least 2.482 s.
In the dual case, the DP group contained both an independent source at
rank 14 and a participant at rank 62 waiting on TP. Both native alerts
preceded the first observed completion of their respective operation.
These are two controlled runs with three injected sources.

Timing compares diagnostics enabled and disabled on the same RCCL build.
Each arm contains four warmup steps and eight measured steps. Take the
maximum elapsed time over all ranks per step, then compare the arithmetic
means. The measured interval includes the training schedule, optimizer
and device synchronization. The two short pairs cannot bound long-run
tail overhead.

<!-- timing -->
| Order | Disabled mean (ms) | Enabled mean (ms) | Relative change |
| --- | ---: | ---: | ---: |
| On then off | 7334.991 | 7340.310 | +0.073% |
| Off then on | 7333.851 | 7335.317 | +0.020% |
| Pooled | 7334.421 | 7337.814 | +0.046% |

Across the 24 healthy enabled steps including warmup, the observer emitted
no alerts. The logged losses and sampled parameter hashes matched. All
1,536 first DP buckets had direct TP bindings. Across all bucket positions,
18,432 of 26,880 inputs had a direct TP edge. The remaining positions
occurred repeatedly on the first pipeline stage. The framework delay
and dual stall cases had 763 and 764 direct first-bucket bindings out of
768 each. Their missing bindings are accounted for by the absent sender
or by verified PP paths. They remain excluded from the direct count.

A previous 1.25B GPT test on 64 devices measured +1.253% with the earlier
observer. Treat these measurements as configuration-specific. They do not
give a universal overhead ceiling.
