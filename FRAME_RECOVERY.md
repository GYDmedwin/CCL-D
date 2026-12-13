# Dense RCCL frame budgets and recovery

This is an opt-in candidate. Use the matching RCCL host code, HIP handoff
library, reader, node relay and HPDC Dense coordinator. Check the loaded
library hashes and all group registrations before interpreting a silent run.
The logger ABI is unchanged. The capacity policy only applies to RCCL.

## Example settings

Set these before loading RCCL, in addition to the normal Dense launch
configuration. The numbers here describe a test configuration. Size the
memory limit for the actual set of communicators and queue depths.

```sh
export NCCL_CCLD_PROCESS_BUDGET_BYTES=33554432
export NCCL_CCLD_QUEUE_SLOTS=1024 NCCL_CCLD_POLL_US=750
export NCCL_CCLD_INIT_FRAMES=8 NCCL_CCLD_MAX_FRAMES=1024
export NCCL_CCLD_GROW_HSA_MAPPING=1 NCCL_CCLD_GROW_PREALLOCATE=0
export NCCL_CCLD_ELASTIC=1 NCCL_CCLD_QUIET_WINDOWS=8
export DENSE_FRAME_RECOVERY=1 NCCL_CCLD_BATCH_FENCE=1
export CCLD_HANDOFF_ADMISSION=1 CCLD_HANDOFF_KEEP_COLLECTIVE_WAIT=1
export DENSE_CALL_SCOPE=1 DENSE_DP_PRE_EVENT=1
export DENSE_DP_LIFETIME=1 DENSE_DP_PREBIND=1 DENSE_DP_PAGE=1 DENSE_DP_MULTI=1
```

Set CCLD_DP_READER to the absolute path to the matching reader shared
library. Run the reader on the node relay in a different process. Use a
private per-run local handoff directory shared by the rank and relay.
Set NCCL_DEBUG=INFO and NCCL_DEBUG_SUBSYS=INIT for teardown accounting.

## Reading the evidence

* All communicators in one loaded RCCL instance share a process counter.
  It reserves storage before allocation. It covers instrumented state,
  the two ring buffers, the pending table, PP journal, provision for
  topology, slot metadata, samples and page-rounded frame and wait storage.
  CPU worker stacks, allocator overhead, opaque driver and HIP objects,
  framework state, reader pages and relay or analyzer memory are outside
  this counter. Multiple RCCL copies in one process have separate counters.
  The limit is decimal bytes. Unset or empty keeps the legacy unlimited
  setting. Zero, malformed and overflowing values refuse registration.
* Read the maximum peak and cumulative denial count over communicator exit
  lines **per process**. Summing the repeated peaks double counts usage.
  A refused initial reservation disables that communicator's telemetry.
  Treat a missing registration as unavailable coverage. There is no per-group
  minimum guarantee. Choose a budget that leaves headroom for all base charges.
  When reclaiming a sealed idle tail, metadata and completion events remain
  reusable. Refund the mapped portion only after successful release.
  The active probe can retry a budget denial once the requested storage
  fits. The background worker still has to win an atomic reservation.
  Driver allocation failures retain slower heartbeat-based backoff.
* A c10d coalesced DP dispatch may carry up to 16 independently keyed large
  AllReduce buckets on the same stream. A full manifest, registered group,
  ordinals, data type, count, stream generation, writer instance and unique
  operation tokens must agree. For this Dense adapter the bucket filter is
  more than 1,000,000 elements. A common dispatch interval cannot determine
  per-bucket enqueue delay. Only live tokens can supply input fences.
  Expired, discarded, mixed, fused with missing lifetimes and incomplete
  records are unavailable. For the opt-in grouped-plan fence, RCCL must
  supply a nonpersistent, homogeneous 2–16 item AllReduce plan, contiguous
  native IDs, one work item per bucket, and event completion. All tasks
  retain their own entry times and IDs. Each receives the same plan end
  time and plan_completion_only coverage. The input fence carries
  evidence_scope=coalesced_dispatch. An open plan alone cannot identify
  a single stalled bucket. No per-bucket Ring samples are synthesized.
  A live page receipt can outlast a conflict with an unrelated PP or TP
  identity in the tracker. Under the slot lock the writer can retain two
  displaced receipt addresses and their exact operation keys and tokens.
  Only a matching token can be completed or invalidated. Repeated keys and
  evictions invalidate the affected token. Page reuse cannot resurrect it.
  This costs 512 KiB of fixed handoff storage per tracker on a 64-bit host,
  outside the RCCL pool budget. The socket fallback remains conservative
  and does not reconstruct identities after displacement.
  See dp_multi_verified, dp_batch_open, dp_identity_unavailable,
  dp_live_rechecked, late_after_terminal and dp_lifecycle_unknown.
* For an admitted TP or DP AllReduce with a known frame loss, the relay
  preserves the raw loss and sends an explicit marker. The coordinator
  emits coverage_paused with no roots and retires affected joins.
  Re-entry requires a complete coordinator cut, two consecutive matching
  AllReduce operations with all members, correct origins and exact start
  and finish identities. The first eligible ordinal follows the certificate.
  After a DP certificate seals, its verified completions also satisfy
  the existing startup check for these exact members on TP. A partial
  cut, a single clean operation or a TP certificate cannot prime DP.
  A later loss restarts certification. The preceding gap remains in the
  audit record. Relay caches use the last 256 admitted ordinals per lane
  and expose up to 32 TP successors after a loss for certification.
* Unlocated loss, queue overflow, PP loss, invalid registration or a dead
  stream cannot use this recovery path. Retain an explicit incomplete
  result. Re-register a fresh communicator or start a new monitored run.
  Internal candidates, classified symptoms and root alerts have different
  denominators. Count coverage_paused and coverage_restored separately
  from source_decision. A missing frame never counts as a correct diagnosis.
