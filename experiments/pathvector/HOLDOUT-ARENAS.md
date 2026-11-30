# Independent holdout input contract

The custodian supplies the exact UTF-8 JSON bytes and their SHA-256 after the freeze. Use one file for an independent healthy or fault acquisition. The acquisition receives a validated per-rank projection, the evaluator later receives the full file.

## Arena A

Use four Hygon BW 64 GB nodes, eight cards on each, with Qwen3-8B in TP2×PP2×DP8. Run six warmup and 42 measured steps in profile `steady`. The arm list is `["ccld"]`. Each rank's global ID is its node index times eight plus its local rank. For a rank `r`, the pipeline stage is `(r % 4) // 2` and its tensor lane is `r % 2`. The DP group contains all ranks congruent to `r` modulo four. TP groups pair successive even/odd ranks within the same stage and replica. Twenty native domains register these member lists and run-local communicator hashes. Each DP step has 127 gradient buckets. Bind an operation using the registered first sequence plus `(step - 1) * 127 + bucket - 1`.

The topology supports trainer-side `host`, delayed stream input `input`, and Ring/Simple kernel gate `pre_send` or `post_send`. `input` can address any bucket, including `"last"`. A repeated `last_step` range is one sustained event with separate stage timestamps per step. Two independent sources may share a step when their DP groups are disjoint. Controls use steps 18–47, bucket 1–127 or `"last"`, and a duration from 100 to 3,000 ms. Use the H100 cold profile for a permanent first-operation skip.

The tested build uses 256 frames and a 200 ms snapshot interval with the empty-frame filter enabled. The analyzer is pinned to a separate CPU core on the first node. Use the staged Qwen environment and library manifests. Run `holdout_stage.py qwen REFERENCE STAGE` and submit `STAGE/launch_rc1.sbatch BUILD 42` from that stage with `CCLD_QWEN_HOLDOUT_RANK_PLANS` pointing to the projected trainer directory. Use eight allocated cards per node and 48 physical CPU slots per node as in qualification.

## Arena B

Use two H100 training nodes, one GPU and one process per node, with an independent CPU observer. The tested microbenchmark trains a shared 2048×2048 residual linear layer with real forward, backward, SGD and one 16 MiB FP32 AllReduce per step. Its full-world communicator has members `[0,1]`, period one, and first sequence one, so the registered sequence equals the step. Use the previously qualified two-host placement or an equivalent two-host allocation. The executable accepts this one-rank-per-node configuration.

- `steady` has 20 warmup and 42 measured steps. A fault plan uses the ordered permutation of `["ccld","fr_request","off"]` and one `host` or `input` control on rank 0 or 1, at bucket 1 and steps 31–61, for 100–3,000 ms. A contiguous repeat can use `last_step`. A clean plan has zero controls and a second `off` arm to measure Off/Off. V2 reads the same instrumented arm as Path-Vector. The FIFO takes an additional completed-duration capture after 250 ms of final-step retirement allowance. Duration-only scores its first actual answer when available.
- `cold` has one measured step and no warmup. The arm order is a permutation of `["ccld","fr_watchdog"]`. Use exactly one permanent `skip` control at step and bucket 1 and omit the duration. Transport connects before the first collective. The watchdog timeout is 10 seconds, and observer-based cleanup is armed at 15 seconds. V2 and duration-only require a completed communication for their steady comparison and use no cold score.

Stage with `holdout_stage.py h100 REFERENCE STAGE`. Submit `STAGE/trial/run.sbatch STAGE/trial STAGE/candidate NCCL_LIB TORCH_PYTHON PREFLIGHT PROJECTION` with two H100 training hosts in Slurm group 0 and the independent CPU observer in group 1. The optional preflight positional argument may be an empty string. Include the matching H100 toolchain and reference transport in the runtime manifest.

## JSON fields and custody

| Field | Meaning |
| --- | --- |
| `version` | Integer `1` |
| `arena` | `qwen-dp8-32` or `h100-dp2` |
| `profile` | `steady` or `cold` |
| `arms` | Ordered array of mode strings from the chosen profile |
| `cases` | Array of controls. Use an empty array for a healthy arm |
| `cases[].id` | Unique stable identifier, 1–48 ASCII letters, digits, underscores or hyphens |
| `cases[].step`, `cases[].last_step` | First step and optional inclusive last step for a sustained event |
| `cases[].source`, `cases[].kind` | Global source rank and the intervention name |
| `cases[].bucket` | One-based bucket number or `"last"` in arena A |
| `cases[].duration_ms` | Integer hold duration for steady controls; omit in a permanent skip |

Prepare trainer inputs with `python3 experiments/pathvector/holdout_contract.py PLAN PLAN_SHA256 PROJECTION`. The resulting `trainers` directory contains per-rank inputs and `execution.json` contains observer-visible metadata. Keep both outside the raw capture.

After acquisition, write a capture manifest using `python3 experiments/pathvector/holdout_run.py seal RUN RAW_SHA256.json`. Record the returned manifest digest before allowing evaluation. Use `holdout_run.py score RUN RAW_SHA256.json CAPTURE_SHA256 PLAN PLAN_SHA256 BACKEND OUTPUT` to produce the first evaluation. Backend choices are `pathvector` and `v2` for the instrumented steady capture, `flight` and `duration` for the native FIFO arm, `watchdog` for the native cold watchdog and `off` for the uninstrumented arm. Each acquisition arm carries independent run receipts and observer timing.
