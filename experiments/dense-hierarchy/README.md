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
