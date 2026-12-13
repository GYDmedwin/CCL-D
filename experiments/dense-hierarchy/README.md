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

* The relay learns elapsed receipt time on folded, matched TP operations.
  The first forwarded record carries the review age to the domain owner.
* PP learns arrival differences on matched endpoints. Previously reported,
  concurrent, uncertain and gapped pairs cannot train that profile.
* DP keeps different elapsed ages for incomplete admission and waiting for
  first completion after full admission. Both ages start at first observation.
  Learning requires all members and consistent signatures. A candidate,
  incomplete cut, startup DP operation or coverage gap prevents learning.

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
Read `source_decision` for primary alerts. Unchanged evidence rules still
require matching membership, native operation identity and an independent
witness. DP2 provisional roles, clock confidence, freshness, generation
checks and the progress dwell remain separate. No extra device events or
changes to the binary frame format are required.
