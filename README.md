# CCL-D control plane for NCCL and RCCL

> **Ring 方向归因**　每次操作先检查自身的输入等待，已经能由前驱解释的方向不能为后续操作投票。请同步更新对应 RCCL 分支的分析器和滚动采集工具。

> **[连续弱 S1](ccld/ALLTOALL.md#连续弱-s1-的推定依据)**　AllToAll 和 AllToAllv 会核对独立晚到及接收方等待。完整结果中，`global_roots` 给出优先排查的全局 Rank，`admission_series` 列出支持这次推定的操作。回放返回 2 时，请在对应 RCCL 分支的部署工具中查看 `coverage_issues` 与 `coverage_examples`。从上一版升级无需重编 RCCL。

> **Dense 长跑与大规模 Watch**　按下方链接同步各节点对应版本的 RCCL 部署工具和分析器。使用同版本采集库时无需重编 RCCL。用运行分析器的 Python 执行 `python3 -B ccld/tools/build_snapshot.py` 可启用新版 CPU 快照解码。要确认所有已提交证据都完成判定，请同时核对读取、判定与提交游标，并检查各节点未读回收计数。

> **Watch 异常收尾**　查看 `watch-status.json` 的 `drain_complete` 核实是否读完封存末批，再读 `coverage_issues`。H1 退出允许保留局部推定和全局覆盖警告。已有匹配采集库的用户请同步更新分析器和各节点采集工具。丢失节点 `status.json` 时，使用对应 RCCL 分支的标准回放检查已提交的记录。未验证进程退出时，`process_exit_verified=false` 的 H1 仅表示推定缺席。参见 [RCCL 客户部署手册](https://github.com/GYDmedwin/CCL-D/blob/b0c2b67344bc10919bf7e51e131c7f5ec7dee3c2/tools/ccld-deploy/DEPLOYMENT.md)。

> **滚动 Watch 跨域追踪**　滚动 Watch 会分开保留入场晚到和通信服务阻塞的证据。使用原生 PP 收发记录时，按收发方向和对端序号核对。多域出现等待时，先看 `wait_chain` 的上游候选，再查各通信域的局部告警。

> **[如何读取根因与晚到记录](ccld/ALLTOALL.md#先看诊断结果)**　请同步更新控制面、分析器和对应分支的部署工具。 `global_roots` 给出全局根因，`root_kind` 补充异常类别，`inferred` 标记多数证据推定。Ring 可由多数通道的双侧等待或排除入场影响后的连续证据提前定位 S2。MoE 的单次晚到若有清晰的前序边界、独立偏差和多数接收端佐证，可以先给推定。`attributed_ops` 列出后续证据能够追认的操作。

> **跨机专家并行**　老版本若缺少通信计划分片采集，需升级并重新编译相应 RCCL 分支。支持分片的库可以沿用 RCCL 默认通道设置。

> **连续慢通信诊断**　单机与多机都先检查输入就绪边界，再根据连续通信的剩余服务时间或双侧等待增量确认 S2。个别 Rank 越过耗时门槛时，连续的双侧等待证据仍参与复核。慢速倍率默认 4，可用 `--slow-multiplier` 调整。

> **采集与部署**　两套 RCCL 适配共享逐对端解码、并行域标注与方向性等待分析。计划槽的自动扩缩在 RCCL 采集库中执行，滚动库锁等待恢复由配套 Watch 执行。[DTK 26.04 部署说明](https://github.com/GYDmedwin/CCL-D/blob/b0c2b67344bc10919bf7e51e131c7f5ec7dee3c2/tools/ccld-deploy/DEPLOYMENT.md) · [DTK 26.10 部署说明](https://github.com/GYDmedwin/CCL-D/blob/41ffae2078100e460710b35d82b5d806049e47fd/tools/ccld-deploy/DEPLOYMENT.md)


> [RCCL AlltoAll 和 AlltoAllv 逐对端进度与故障诊断](ccld/ALLTOALL.md)默认关闭。升级采集库、节点工具和分析器后，在所有训练进程设置 `NCCL_CCLD_ALLTOALL_ENABLE=1`。

Training ranks publish telemetry to node-local agents. The agents trace stalls
to the participating ranks using their local and peer observations. The central
CPU observer reads compact summaries and verifies the training or
communication boundary using targeted runtime queries. Both paths use the
same registration, notice protocol, and scorer across NCCL and RCCL.

### RCCL input and queue evidence

Use the matching RCCL kit for group_layout.py and recover.py. Set CCLD_DOMAIN_MAP
on the analyzer to label the observed communicator. A registered SP operation
keeps TP as its group. Missing or ambiguous group data leaves the domain unknown.
An interrupted store can provide committed evidence only. Keep recovery output
separate from complete replay results.

Use the [RCCL deployment guide](https://github.com/GYDmedwin/CCL-D/blob/b0c2b67344bc10919bf7e51e131c7f5ec7dee3c2/tools/ccld-deploy/DEPLOYMENT.md)
and [online input guide](https://github.com/GYDmedwin/CCL-D/blob/b0c2b67344bc10919bf7e51e131c7f5ec7dee3c2/tools/ccld-deploy/NATIVE_INPUT.md)
from the pinned RCCL checkout. For DTK 26.10 use the separate
[RCCL 2.27.7 kit](https://github.com/GYDmedwin/CCL-D/blob/41ffae2078100e460710b35d82b5d806049e47fd/tools/ccld-deploy/DEPLOYMENT.md)
with its own [native build instructions](https://github.com/GYDmedwin/CCL-D/blob/41ffae2078100e460710b35d82b5d806049e47fd/tools/ccld-deploy/NATIVE_INPUT.md).
The HPDC builder still pins RCCL 2.22.3-1. It leaves the optional
`CCLD_HOST_INPUT` build switch off. To collect this evidence, follow the
appropriate RCCL kit and run its library, node agents and analyzer together.
Existing traces cannot supply missing synchronization boundaries.

The online analyzer checks pre-submit execution separately from the
consumer stream queue on the same Ring AllReduce. Verified queue time
can only explain that part of service. An input observation alone does
not establish a whole-operation root. For local Tree analysis, enable
`NCCL_CCLD_TREE_WAIT_ENABLE=1` before training. A late participant and an
unresolved branch may both remain visible without a definitive diagnosis.

Pass `--incident-jsonl` with a new output path to `ccld.analyzer.live` to
coalesce repeated pending Hang notices. Preserve the primary stream for
per-operation evidence. Use verified global rank mappings and distinguish
provisional notices, confirmed roots and subsequent recovery.

### Independent evidence within one cross-host Ring operation

The optional RCCL analyzer setting `--single-operation-proof` requires
`--ring-wait-phases --baseline-scope=signature`, a rolling baseline and
bounded host clocks. It uses a direct wait before admission and bilateral
pressure after all members could start to distinguish late entry, service
stalls and mixed cases. This mode is off by default. It can retain multiple
phase observations for one operation. Count a confirmed operation once.
The resulting ranks identify the boundary of the observed collective.
The matching RCCL deployment guide below covers capture and replay.

### Rolling offline replay on RCCL

This branch shares the decoder and decision logic of the
[locked RCCL revision](backends/versions.json). For a fresh CPU replay of a
sealed job, use the [deployment kit from that revision](https://github.com/GYDmedwin/CCL-D/blob/b0c2b67344bc10919bf7e51e131c7f5ec7dee3c2/tools/ccld-deploy/DEPLOYMENT.md#封存后并行回放)
in its own checkout. Set `CCLD_HOME` to that RCCL checkout and `CCLD_RUN` to
the private job directory. The kit reads the node stores in parallel,
preserves the order of each communicator and writes a new checkpoint.

```bash
out="${CCLD_RUN%/}-replay-$(date +%Y%m%d-%H%M%S)-$$"
python3 "$CCLD_HOME/tools/ccld-deploy/follow.py" "$CCLD_RUN" --replay-to "$out"
```

Verify the exit code, `coverage_ok`, and the committed and evaluated cursors
in `$out/watch-status.json` before interpreting `$out/watch.jsonl`.
The rolling format does not capture transparent cross-domain wait edges.
Keep the online Dense path below for those dependencies.

### Online Dense diagnostics on RCCL

The [opt-in GPT example](experiments/dense-online/README.md) tracks wait
dependencies through TP, PP and DP. It includes a bounded pool of shadow
events, adaptive progress reports and separate framework and RCCL fault
checks. See the example for the 64-device GPT-70B results and limits.

### Context parallelism in Dense training

The [Dense adapter](experiments/dense-hierarchy/README.md#context-parallel-training)
now tracks CP endpoints, batches node reports, and distinguishes a live
upstream CP admission from dependent PP sends. The 70B example uses
Megatron-Core, sharded queries, gathered keys and values, and gradient
reduce-scatter. Use the RCCL revision in
[the backend lock](backends/versions.json) with the matching handoff library.

### Hierarchical Dense attribution

Use the [domain-owner design and operating contract](HIERARCHY.md) for
registered TP, PP and DP jobs. The native pull analyzer supports multiple
communicator owners with a pipeline layout. The Dense experiment adapter also
accepts passive handoff observations. These two inputs have different evidence
coverage. The original single-process mode remains available.
See [owner sizing and PP review](ADAPTIVE.md) for the optional native backend,
offline calibration, observed overload and review coverage metrics.

| Accelerator | Collective library | Source branch | Example target |
| --- | --- | --- | --- |
| NVIDIA H100 | NCCL 2.24.3 | `main` | `sm_90` |
| Hygon BW1000 | RCCL 2.22.3-1 | `rccl` | `gfx936` |

The builder exports one pinned base into a private directory. RCCL already
contains the host hooks. For NCCL the builder adds the hook to the export.
Each build produces the collective library and its CUDA or HIP handoff sidecar. [Backend revisions](backends/versions.json)

## Dense diagnosis with the shared RCCL backend

[DP batch matching and limits](HIERARCHY.md#first-dp-bucket-in-a-coalesced-submission) · [Dense experiment prerequisites](experiments/dense-hierarchy/README.md)

Use the same revision of the decoder, node agent and analyzer on every node.
The `rccl` branch owns the native HIP implementation, including the
completion and PP hooks in `src/misc/ccld.cc` and `src/enqueue.cc`.
Build in a fresh directory after updating these files. Native endpoint
capture requires the matching library and Python tools.

[backends/versions.json](backends/versions.json) locks the RCCL commit.
The build exports that tree, checks the shared decoder, receiver and analyzer
against this checkout and uses the RCCL copies of shared Python modules in
the installed package. HPDC supplies its own sidecar and control plane.
An ordinary build stays reproducible with the recorded commit, even offline.

From the HPDC root, compare a source tree, then check the published head.

```sh
python3 tools/check_dense_parity.py /path/to/paired-rccl-source
python3 -m hpdc.rccl_base --check-remote
```

To advance the pin, first integrate any shared Python changes in HPDC.
Run `python3 -m hpdc.rccl_base --sync --checkout /path/to/rccl-repo`
with a local Git repository containing the published RCCL head. This
checks a clean export and updates only the RCCL entry after validation.
Review the diff and rerun regressions. Use `--release` on the RCCL build
for publication. It requires network access and rejects an unreachable
remote or a changed branch head before compilation and again before
writing the manifest. Never use a historical performance result as a
measurement of a new pin.

The short single-node Dense regression enables the following options in
addition to the standard training environment. The frame pool sizes apply
per communicator and increase the mapped host-memory budget. Review the
reported peak and skipped operations on the target workload.

```sh
export NCCL_CCLD_ENABLE=1 NCCL_CCLD_MODE=1 NCCL_CCLD_COUNT_MODE=1
export NCCL_CCLD_COMPLETION=event NCCL_CCLD_FUSED_END_EVENT=1
export NCCL_CCLD_COMMON_PROBE=1 NCCL_CCLD_P2P_ENABLE=1
export NCCL_CCLD_INIT_FRAMES=128 NCCL_CCLD_MAX_FRAMES=256
export NCCL_CCLD_GROW_HSA_MAPPING=1
```

With `--baseline-scope signature`, completed Ring AllReduces can share a
long interval with no observed progress. If every rank has a late zero
snapshot, a positive completion and a closely overlapping neighboring
operation, the first such interval is recorded as an `overlapping_wait`
observation. This does not prove a kernel stall or identify a source rank.
Repetition is counted independently of localized slowdowns. Missing
snapshots, earlier progress or directional probes keep the ordinary path.
When a single Ring rank enters late and its own duration is within the
slow threshold, confirmation requires repeated evidence for that rank.
A preceding communication slowdown cannot confirm a new late entrant.
Use `roots` for the reported ranks. Ring reports reserve `compute_roots`
and `communication_roots` for confirmed components. The corresponding
`*_candidates` fields retain unconfirmed evidence for inspection.

For mixed slowdowns, enable `NCCL_CCLD_WAIT_ENABLE=1` on the ranks and
`--baseline-scope signature --ring-wait-phases` on the analyzer.
Live agents on multiple hosts supply clock bounds. A single rank can now
be both the late submitter and the slow sender if two distinct post-entry
snapshots per rank independently preserve its directional lead and the
result repeats in at least two of three windows. Missing clock evidence
blocks this inference across hosts. The usual low-overhead profile keeps
these optional directional probes off.
For communication-only delays this mode also keeps a summary of consecutive
slow operations. At least three consistent directional votes and at least
two consecutive slow windows are required for this additional evidence
path. A larger configured repetition count still applies.

Use the native event stream for diagnosis. For PP online attribution pass
`--pipeline-layout` with the ordered global rank map for each communicator
and set `--pipeline-warmup-pairs` to match actual startup traffic.
A PP ordinal is independent of the collective sequence. Broadcast, Reduce
and eligible mixed plans provide entry and completion evidence without
channel counters. Incomplete evidence blocks downstream certainty. Legacy
unsupported operations do not count as completed.

H1 describes provisional local absence. Several absences with no upstream
proof remain candidates, which can still be linked by explicit wait edges.
An API signature conflict requires a full group and a strict majority for a
rank decision. A complete set of conflicting entries can establish H2 before
a GPU snapshot. A recovered late entry on a common host clock is reported as
`resolved` with `late_entry_ranks`. It does not by itself establish recurring S1.
Use communicator membership to translate local collective ranks to global
training ranks. The native PP decision already reports global ranks.

The default 300 s hang threshold cannot diagnose an unrecovered 180 s
watchdog timeout in time. Calibrate `--hang-s` to exceed healthy waits and
leave headroom for sampling, analysis and shutdown before the watchdog.
The 1 s setting in the short regression is specific to the injected test.
Retain all candidate lists, coverage skips and recovery updates in evaluation.

### Adaptive analysis of completed operations

The initial calibration still uses `--baseline-rounds` and `--baseline-s`.
After calibration the default estimator keeps up to 31 eligible completions per
profile. A round is scored against the prior reference. Positive peak and
fastest durations inside the slow gate enter the next estimate. The median
is refreshed after five accepted rounds and then at multiples of four.
The local two-rank Ring estimate also accepts eligible rounds after warmup.
Use `--freeze-baseline` to retain the startup estimate for a comparison.
The default CLI scope is one communicator. Use `--baseline-scope signature`
to separate operations, element counts, data types, algorithms, protocols,
channel counts and reductions. Dense live Ring analysis uses signature
scope and supports `DENSE_ROLLING_BASELINE=0` for the frozen control.

For registered PP streams the Python analyzer learns separate arrival gaps
for each communicator, ordered endpoint pair and payload. An optional positive
integer `pp_directional_period` in the layout splits a known repeating schedule
by directed ordinal. With no verified schedule use the default of one.
Set `adaptive_pp_wait` to false in the layout for a fixed trigger. The compact
`dense_batch_v1` ledger still uses its original trigger. Adaptive review never
replaces the evidence checks, phase progress gate or the independent hang
timeout. Re-register for a new job or changed membership. A sustained
out-of-gate change requires a trusted recalibration.

### Confirmed DP2 alerts

With matched input fences, ready snapshots and sustained Ring evidence,
the Dense coordinator can identify a stalled endpoint (H3), a slow sender
(S2), or both a late call and a slow sender (S3) before completion.
Apply `supersedes` and `source_withdrawn` by source ID and display all
global `roots`. See the [evidence and update rules](HIERARCHY.md#confirmed-dp2-execution-alerts).

### Configuring slow detection

| Setting | Default | Meaning |
|---|---:|---|
| `CCLD_SLOW_MULTIPLIER` or `--slow-multiplier M` | 4 | A completed operation enters slow detection when its longest duration strictly exceeds M times the baseline for its profile. M must be finite and greater than 1. |
| `CCLD_SLOW_REPEATS` or `--repeats N` | 2 | Positive integer count of qualifying detections required for confirmation. Evidence requirements still apply. |
| `CCLD_DP_LOCAL_LIVE_MULTIPLIER` | 4 | Same-host, two-member DP in-flight service floor relative to median shared service. A separate absolute floor and directional checks still apply. Cross-node in-flight checks use clock bounds and robust dispersion. |

For example, set these variables in the analyzer environment before launch.
This example keeps two confirmations and lowers the completed-operation gate to three times baseline.

~~~sh
export CCLD_SLOW_MULTIPLIER=3
export CCLD_SLOW_REPEATS=2
~~~

At a 100 ms baseline this flags durations above 300 ms. The legacy
`--slow-threshold 2` has the same effect as `--slow-multiplier 3`.
Use only one of these flags. Explicit flags override the corresponding
environment variable. Defaults apply when a setting is absent. The live,
replay and calibration CLIs share these flags. The Dense coordinator reads
the environment at startup. Keep the same settings across processes and
recalibrate owner profiles after changes.

The completed-operation multiplier also filters observations eligible for
rolling baseline updates. It does not set PP or TP review ages, change hang
timeouts or promote an advisory into a primary root. Completed DP2 direction
still needs at least two consistent confirmations even with `--repeats 1`.
Check both healthy and injected traces before changing the defaults.

### DP input identity and freshness

With the Dense call observer, the input event and collective queue tracking
enabled, a single coalesced AllReduce can capture the native queue key
at dispatch. No extra device event is required. A key is a receipt for the
submission only. The observer checks the local member, communicator,
operation, bucket, data type, count and submission interval against the
independent native journal. A conflicting key cannot fall back to an interval match.

The default legacy mode retains the 250 ms readiness window and a bounded
16-bucket, three-second reconciliation history. The opt-in lifetime mode for
single coalesced DP AllReduce uses the matched HPDC handoff, local page
reader and Dense launcher. Set `DENSE_DP_LIFETIME=1`, `DENSE_DP_PAGE=1` and
`DENSE_DP_PREBIND=1` on the participating processes. A stand-alone RCCL
checkout does not install the HPDC handoff. Keep the legacy mode when these
components are unavailable. Multi-item and unkeyed legacy paths still have
time bounds. In lifetime mode a singleton that lacks a valid ticket is
counted as unavailable, even when less than 250 ms old.

The local worker may reserve a pending identity ahead of the native
journal. Never use this alone to alert. A live input fence requires both a
matching journal entry and a current operation status. A completed input
goes to `late_after_terminal`. Missing proof increments
`dp_identity_unavailable` or `dp_lifecycle_unknown`. Track capacity drops
and unverified reservations separately. `dp_prebound` overlaps
`bound_dp_inputs` and terminal counts. Do not add them. Compare local
binding, owner receipt before completion and the final decision separately.

### Interpreting missing participants

When multiple known members have yet to enter the same operation, the
passive classifier keeps `roots` empty in the published report. Read
`candidate_ranks` as communicator-local positions and
`candidate_global_ranks` as the corresponding job ranks. The Dense
operator view emits `absence_snapshot` with the global list, axis,
communicator and operation. It describes that observation only. A later
snapshot or a single-rank classification supersedes the earlier list.
A missing participant can be blocked elsewhere. Treat only the separate
`source_decision` as a primary fault in the Dense coordinator.
Missing telemetry or unknown admission cannot establish an absence.
The general hang analyzer reports local candidates for unresolved H1.

## Build

Use Linux, Git, GNU Make, a C++17 compiler, and Python 3.10 or later. Use a CUDA
toolkit for NCCL. For RCCL, activate the HIP or Hygon DTK environment, including
CMake and the SDK's `hipify-perl`. On the training nodes use a matching CUDA or
HIP build of PyTorch. Select the architecture exposed by the allocated devices.

```sh
git clone --branch hpdc https://github.com/GYDmedwin/CCL-D.git
cd CCL-D
```

### NCCL

```sh
python3 -m hpdc.build nccl --checkout "$PWD" --output build/nccl \
  --sdk "$CUDA_HOME" --arch sm_90 --jobs 16
```

### RCCL

```sh
python3 -m hpdc.build rccl --checkout "$PWD" --output build/rccl \
  --sdk "$ROCM_PATH" --arch gfx936 --jobs 16
```

Use a clean, unrestricted RCCL build for training with automatic algorithm
selection. All ranks should load the same library. The fusion settings
control completion tracking and do not select a collective algorithm.
Use `tools/tests/ccld_first_step_smoke.py` in the paired RCCL checkout to
check lazy TP, PP and cross-node DP startup under the job launcher.

The pinned RCCL backend now starts with 32 frames per communicator and
permits growth to 256, with 512 queue slots, unless explicit sizing or
budget settings apply. This uses more host memory initially. Rebuild
the backend and update the Python receiver together. A reported source
drop means incomplete evidence for that operation. The receiver preserves
the drop and continues processing subsequent operations.

Set `NCCL_CCLD_COUNT_MODE=1` on RCCL training ranks to buffer the native
progress counters in LDS for Ring/Simple or Tree/Simple AllReduce. The
setting applies to the collective library in the package.

The RCCL builder uses the pinned base in [backends/versions.json](backends/versions.json)
and the production HIP sidecar. Run the builder with the CPython interpreter
used for training so the native adapter has the matching ABI. The archived
16- and 64-accelerator results include the tested runtime hashes and an
offline replay of the paired measurements in
[experiments/dense-seal-20261212](experiments/dense-seal-20261212/RESULTS.md).

To reproduce the RCCL transparent training profile, add the packaged bootstrap
directory ahead of the package Python directory and set the following options
on the trainers. Set `CCLD_HANDOFF_DIR` to an existing private node-local
directory shared by that job's trainers and its local agent.

```sh
export PYTHONPATH="$PACKAGE/python/ccld/bootstrap:$PACKAGE/python:${PYTHONPATH:-}"
export LD_PRELOAD="$PACKAGE/lib/librccl.so.1.0:$PACKAGE/lib/libccld_passive_hip.so"
export RCCL_MSCCL_ENABLE=0 NCCL_CCLD_ENABLE=1 NCCL_CCLD_MODE=1 NCCL_CCLD_COUNT_MODE=1
export NCCL_CCLD_COMPLETION=event NCCL_CCLD_FUSED_END_EVENT=1 NCCL_CCLD_COMMON_PROBE=1
export NCCL_CCLD_REUSE_NCCL_COMPLETION_EVENT=0 NCCL_CCLD_WAIT_ENABLE=0
export NCCL_CCLD_DUMP_MS=100 NCCL_CCLD_POLL_US=750 TORCH_NCCL_BLOCKING_WAIT=0
export CCLD_PRIVATE_COMPLETION_BYPASS=1 CCLD_HANDOFF_WRAP_P2P=1
export CCLD_HANDOFF_ARMED_ONLY=1 CCLD_HANDOFF_ADAPTIVE=1 CCLD_HANDOFF_ASYNC_SCOPE=1
export CCLD_HANDOFF_PYTHON_ADAPTER=1 CCLD_HANDOFF_SHADOW_EVENTS=1
export CCLD_HANDOFF_MIXED_SHADOW_EVENTS=1 CCLD_HANDOFF_TRANSPARENT_WAITS=1
export CCLD_HANDOFF_FAST_PATH=1 CCLD_HANDOFF_NATIVE_PYTHON=1
export CCLD_HANDOFF_INLINE_WAIT=1 CCLD_HANDOFF_IMPLICIT_WAIT_FAST_PATH=1
```

The Dense RCCL library can also record native PP Send/Recv endpoints. Enable
it on the training ranks with `NCCL_CCLD_P2P_ENABLE=1` and
`CCLD_HANDOFF_WRAP_P2P=1`. Enable `CCLD_HANDOFF_TRANSPARENT_WAITS=1` on the
ranks and node agents to include observed downstream waits. Each PP endpoint
carries its communicator-local peer and a directional ordinal. Its completion
timestamp is the completion of the RCCL launch plan that contains it.

Use raw node pulls for this PP profile. Supply the registered mapping from
communicator positions to world ranks in the same `scope-layout.json` format
used by the node agents.

```sh
python3 -m ccld.analyzer.live --node "$NODE_A" --node "$NODE_B" \
  --pipeline-layout "$RUN/scope-layout.json" --poll-s 0.03
```

The analyzer names the missing endpoint of an unmatched PP pair. It links a
downstream collective through an observed wait on the exact endpoint. Set
`--pipeline-warmup-pairs` to the number of startup transfers per direction
when excluding initialization from steady-state alerts.

Each output directory is new and contains `build.json` with the backend
revision, runtime paths and file hashes. The builder can fetch the pinned
commit when `--checkout` is omitted. For an offline build, export the pinned
commit with `git archive --format=tar <commit> > base.tar` and use
`--archive base.tar`.

## Run a two-rank check

Allocate two idle accelerators on one node and expose both to PyTorch through
the scheduler or device visibility configuration. Run the matching command
from the checkout.

```sh
# CUDA PyTorch environment
python3 -m hpdc.smoke --package build/nccl --output runs/nccl-smoke

# HIP/DTK PyTorch environment
python3 -m hpdc.smoke --package build/rccl --output runs/rccl-smoke
```

If PyTorch lives in a separate environment, pass `--torch-python` with that
interpreter path. The check starts a node agent and a separate observer
process. Each rank verifies the library and sidecar it loads, checks the
numerical result of each AllReduce, and writes a receipt. Rank 1 delays entry
to one AllReduce. The shared scorer checks the first reported root, telemetry
coverage, and primary alerts during the healthy steps. See
`smoke-report.json`, `score.json`, and the per-process logs in the run directory.

## Offline traces on the node agent

Set `CCLD_TRACE_DIR` **on each agent** to a new, private directory for this run
and node. With this variable unset the existing live-only path is unchanged.
Use one Linux trainer process per rank. The agent groups all communicators of
the same peer PID and process start time into one local slot. Slot numbers are
local file indices. Use the communicator mapping to resolve a world rank.

| `CCLD_TRACE_STORAGE_MODE` | What survives | Disk budget |
| --- | --- | --- |
| `ring` (default when tracing) | Native records in four rotating segments, plus separate frozen snapshots | At most `CCLD_TRACE_RING_MB` MiB per active trainer, default 64. Snapshots require additional space. |
| `compact` | Every native record, including channel counters and wait observations, with lossless block compression | Grows with training length. Compressed by default. |
| `full` | Every 2,088-byte native record in order, including all channel counters | Grows with training length. Compressed by default. |

Use the node socket in the training instructions below. **Unset
`NCCL_CCLD_OUT_DIR` on trainers** to avoid a second, unbounded native file.
Before starting the agents and observer, choose a fresh marker path in the
private shared run directory. Keep the agent running until the launcher exits.

```sh
# On all participants, in addition to the socket and job settings below
unset NCCL_CCLD_OUT_DIR
export CCLD_TRACE_TRIGGER="$RUN/trace.trigger"

# On each node agent, before starting ccld.tools.live_transport
export CCLD_TRACE_DIR="$RUN/traces/node-${NODE_INDEX:?}"
export CCLD_TRACE_STORAGE_MODE=ring
export CCLD_TRACE_RING_MB=64
export CCLD_TRACE_TIMEOUT_MS=10000
export CCLD_TRACE_COMPRESSION=auto

# On the launch host, wrap the actual launcher command
python3 -m ccld.tools.trace_agent run -- torchrun --nproc-per-node=8 train.py
```

Live analyzer diagnoses and Path-Vector notices signal the shared marker.
The wrapper signals a nonzero launcher exit and preserves the exit code.
An agent also reacts locally to dropped telemetry, stream loss, outstanding
work at shutdown and an operation crossing the configured timeout, including
when no further messages arrive. The storage timeout is independent of the
online classifier. Nearby timeout notices can share a snapshot. On normal
shutdown send SIGTERM to the agent after all rank streams drain. A killed
agent cannot seal a snapshot. Only consume a snapshot with a `SEALED` marker.
Choose a snapshot retention policy for the deployment. A full archive requires
no extra snapshot copy.

Both `compact` and `full` preserve native events in order. The reader still
accepts older compact archives and flags records marked `trace_detail=summary`
when channel samples are unavailable. `CCLD_TRACE_SLOW_MS` is accepted for
compatibility. For compact and full, `auto` uses the Python `zstandard`
package when available and otherwise uses zlib. Select `zstd`, `zlib` or
`none` explicitly for a fixed profile. Reading zstd blocks requires a
compatible zstandard package. Each block carries a size and CRC.
The bounded writer queue applies backpressure if storage cannot keep up.

### Read local and global ranks

The replay CLI keeps one JSON object per line with the diagnosis first.
`roots`, `compute_roots`, `communication_roots`, candidate lists and the
keys of `rate_scores` use communicator ranks. `global_roots` and the matching
`global_*` lists use training-job ranks in the same order. Only confirmed
roots belong in a root list. A candidate is not a second confirmed fault.

With this RCCL build, each communicator registration records the launcher's
`RANK` and `WORLD_SIZE` when the pair is valid. The 2,088-byte record size
and per-collective data are unchanged. Use the matching decoder. For older
traces, other launchers or existing analysis files, supply a JSON map keyed
by the exact communicator hash. For example, `{"example":[8,12,5,0]}` maps
communicator rank 1 to global rank 12. Use the actual ordered process group
from one job, never a device index or a guessed stride. A complete one-to-one
map consistent with the available evidence is marked `verified`. An explicit
map is an operator assertion. Missing or conflicting mappings produce
`global_roots: null` with status `unresolved` or `conflict`.

```sh
# Preserve existing baseline and repetition settings when replaying raw data.
python3 -m ccld.analyzer.ccld_analyze "$TRACE_DIR" --baseline-ms 1 \
  --baseline-scope signature --summary-only > diagnoses.jsonl

# Reformat existing output without changing any diagnosis.
python3 -m ccld.analyzer.results analysis.jsonl --rank-map ranks.json --summary-only
python3 -m ccld.analyzer.results analysis.jsonl --group-summary
python3 -m ccld.analyzer.results analysis.jsonl --report > report.txt
```

Both commands support the same output flags. `--summary-only` omits
intermediate detections and retains unresolved outcomes and coverage gaps.
`--group-summary` counts distinct root sets by communicator, operation
profile and diagnosis on closed inputs. Separate observations of [1] and
[5] never become a simultaneous [1,5]. `--report` writes a readable first
line and supporting fields below it. The report is plain text.

For dynamic-baseline Ring AllReduce, AllGather and ReduceScatter, S1 can
identify multiple late entrants in one operation. Each host normally needs
an earlier waiting peer whose completion confirms release. For nonempty
Ring AllReduce with signature baselines, a host may have only late entrants.
In that case the analyzer bounds entry order using local elapsed times from
at least two prior complete, healthy operations of the same signature.
It widens these bounds for drift without subtracting timestamps on different
hosts. With `entry_check=verified_collective_bounds`, `entry_gap_ms` is a
lower bound. An unverified cohort without a local witness remains a candidate.
Unverified observations do not count toward a subsequent S1 confirmation.
With rolling signature baselines, an AllReduce entered after its predecessor
completed on every rank can have a different reference from queued calls.
The additional late-entry path requires a separated cohort and prior
collective bounds. It does not reduce the threshold for communication faults.
Repetition follows the entrant set even when the shortest member changes.
A `detected` row can carry provisional `global_compute_candidates` with
empty roots while waiting for repetition.
Use per-rank traces with `comm_init`, start and completion times.
The result identifies late entry at the collective boundary, not
the underlying cause in the training framework. A summary cannot recover
unrecorded timings. Summary filtering never changes the alert policy.

### Read a closed trace

```sh
# Stream JSONL into a separate directory, or analyze the archive directly
python3 -m ccld.tools.decode_ccld_binary "$RUN/traces" "$RUN/decoded"
python3 -m ccld.analyzer.ccld_analyze "$RUN/traces" --baseline-ms 1

# Optional conversion of an existing native stream from a single trainer
CCLD_TRACE_STORAGE_MODE=full python3 -m ccld.tools.trace_agent pack input.ccldbin new-trace
```

The readers select active segments by default. To inspect a frozen window,
point to one sealed snapshot directory per node. Keep the originals separate
from converted files. Use closed archives for these commands. Live follow
continues to use the original growing streams. A rolled window may be missing
registration, earlier admissions or the beginning of a fragmented event.
A partial window cannot establish whole-run coverage.

The collective analyzer excludes directional PP ordinals from its collective
frontier. The [R3 replay and storage report](experiments/dense-r3-20261212/STORAGE.md)
explains the independent PP pairing, DP phase samples and additional inputs
for the 96-rank diagnostic regression. The historical step-time measurements
precede this optional storage sink.

## Connect a training job

Run an agent on each training node and place the observer on a CPU host that
can reach the agents. The example uses one world communicator with a known
schedule. For FSDP or 3D schedules, write the communicator-to-rank mapping
and operation schedule to `$RUN/scope-layout.json`. Launch the observer with
`--layout "$RUN/scope-layout.json"`. If training publishes this file after
startup, pass `--world-size "$WORLD_SIZE"` as well so the observer sizes its
registration buffer for the allocation and checks the layout membership.

1. Set a common `CCLD_PULL_TOKEN` to a random 32-byte token encoded as hex
   and set `RUN` to a private directory shared by the training nodes and
   observer. Share the token through the job environment. Set `PACKAGE` to the
   selected build output on each host and export
   `PYTHONPATH="$PACKAGE/python${PYTHONPATH:+:$PYTHONPATH}"` where the agents and
   observer run. Run those modules outside the source checkout so Python
   loads the built native extensions.

2. On each training node, provision one private directory for the Unix
   sockets. Export these variables in the environment inherited by the local
   ranks and agent. Set `TRAIN_HOST` to the node address reachable from the
   observer and `WORLD_SIZE` to the number of training ranks.

   ```sh
   LOCAL=$(mktemp -d)
   export NCCL_CCLD_NODE_SOCKET="$LOCAL/ranks.sock"
   export CCLD_HANDOFF_DIR="$LOCAL/handoff"
   mkdir -m 700 "$CCLD_HANDOFF_DIR"
   export CCLD_PATHVECTOR_DIR="$RUN"
   export CCLD_PV_WORLD="$WORLD_SIZE" CCLD_PV_PERIOD=1 CCLD_PV_FIRST=1
   export CCLD_PV_WARMUP_STEPS=20
   export CCLD_PV_BOOTSTRAP_RECORDS=131072
   python3 -m ccld.tools.live_transport --socket "$NCCL_CCLD_NODE_SOCKET" \
     --bind "$TRAIN_HOST" --port 0 --scope --no-compress &
   AGENT_PID=$!
   ```

   Each `CCLD_NODE_READY` line gives the endpoint for the observer. Keep the
   agents running while the ranks and observer finish.
   The startup buffer stores full records until the communicator layout is
   published. It defaults to 65,536 records when the environment variable is
   unset. Agent summaries expose its capacity and the number evicted.

3. On the CPU host, launch the observer with one `--node host:port` per
   training node and the number of measured steps following warmup. With the
   flat schedule above, the first operation ordinal is 1 and each step has
   one collective.

   ```sh
   export CCLD_PV_PASSIVE_HANDOFF=1
   python3 -m ccld.analyzer.scope.compact_scope \
     --node "$NODE_A" --node "$NODE_B" --world-size "$WORLD_SIZE" \
     --period 1 --first-op 1 --warmup 20 --steps "$MEASURED_STEPS" \
     --backend native --pathvector-notices "$RUN" --report "$RUN/scope-report.json" &
   OBSERVER_PID=$!
   ```

4. After `CCLD_ANALYZER_READY`, export the settings below for the training
   ranks. Set the SDK's runtime library path through your CUDA or HIP
   environment.

   ```sh
   export NCCL_CCLD_ENABLE=1 NCCL_CCLD_MODE=1 NCCL_CCLD_WAIT_ENABLE=1
   export NCCL_CCLD_COMPLETION=event NCCL_CCLD_REUSE_NCCL_COMPLETION_EVENT=0
   export NCCL_CCLD_POLL_US=200 NCCL_CCLD_FRAME_BLOCKS=64 NCCL_CCLD_QUEUE_SLOTS=4096
   ```

   For NCCL, preload the CUDA handoff and the NCCL library.

   ```sh
   export LD_PRELOAD="$PACKAGE/lib/libccld_passive_cuda.so:$PACKAGE/lib/libnccl.so.2"
   ```

   For RCCL, preload the HIP handoff and the RCCL library.

   ```sh
   export LD_PRELOAD="$PACKAGE/lib/libccld_passive_hip.so:$PACKAGE/lib/librccl.so.1.0"
   ```

   Launch the distributed job with one `torchrun` per node.

   ```sh
   torchrun --nnodes "$NNODES" --nproc-per-node "$LOCAL_WORLD_SIZE" \
     --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" \
     --master-port "$MASTER_PORT" "$TRAIN_SCRIPT"
   ```

   Once the ranks have exited normally, send `SIGTERM` to the observer on
   its host. When `$RUN/pv-input-drained` appears, send `SIGTERM` to the agent
   on each training host. The observer writes `scope-report.json` and the
   subscriber notices. Telemetry flows over the live pull and inquiry
   connections. The shared directory holds registration and evaluation
   receipts.

## Independent clock calibration

The optional clock service runs on a separate CPU and TCP port on each
training node. It binds to the agent's verified network address and epoch.
The client runs beside the observer on a separate CPU and samples every
500 ms. Keep the calibration receipts with the observations for timestamp
alignment and replay. The observer's regular heartbeat also records node
agent scheduling.

Start one server per Linux training node after its agent is ready.

```sh
taskset -c "$CLOCK_SERVER_CPU" python3 -m ccld.tools.clock_sync.server \
  --upstream "$NODE_ENDPOINT" --agent-pid "$AGENT_PID" \
  --cpu "$CLOCK_SERVER_CPU" --job-id "$RUN_ID" --out-dir "$CLOCK_SERVER_DIR"
```

Supply the agent endpoint as `hostname:port` and use the same
`CCLD_PULL_TOKEN` and `RUN_ID` on all participating hosts. The client expects
a JSON array containing the `ready.json` object from each server. It also
reads the observer host's CPU plan. The plan contains `host`, `clock_cpu`,
`trainer` (a list of per-rank CPU lists), `receiver`, `worker`, and
`observer`. Use a spare physical core for `clock_cpu`.

```sh
taskset -c "$CLOCK_CLIENT_CPU" python3 -m ccld.tools.clock_sync.client \
  --peers "$CLOCK_PEERS_JSON" --cpu-layout "$OBSERVER_CPU_LAYOUT" \
  --coordinator-host "$(hostname)" --cpu "$CLOCK_CLIENT_CPU" \
  --job-id "$RUN_ID" --out-dir "$RUN/independent-clock"
```

After training and observer drain, stop the clock client first, then the
clock servers, then the node agents. The client seals the raw four timestamps
and normalized offsets on normal shutdown.

## Score a captured run

With an approved holdout plan and its recorded SHA-256, seal the capture
directory and score its observer receipts. The same scorer handles both
backends. For a normalized truth file and observer notice stream, use the
last command directly.

```sh
CAPTURE_SHA=$(python3 -m hpdc.scoring.holdout_run seal "$RUN" "$SEAL")
python3 -m hpdc.scoring.holdout_run score \
  "$RUN" "$SEAL" "$CAPTURE_SHA" "$PLAN" "$PLAN_SHA" pathvector "$SCORE_DIR"
python3 -m hpdc.scoring.holdout_score "$TRUTH" "$NOTICES"
```

## Validation

See [PROGRESS.md](PROGRESS.md) for the platform integration checks.
Run the CPU-side regression tests from the checkout.

```sh
python3 -m unittest discover -s tests
python3 -m unittest discover -s ccld/tests
make -C backends/handoff test OUT="$(mktemp -d)"
```

The CPU-only control-plane stress test builds the native C++ codec and scoring
extension and runs 64 local TCP endpoints with 512 simulated ranks.

```sh
scratch=$(mktemp -d)
python3 tools/control_plane_stress/build.py "$scratch/runtime"
python3 tools/control_plane_stress/run.py "$scratch/report" \
  --runtime "$scratch/runtime" --seconds 305
python3 tools/control_plane_stress/verify.py "$scratch/report"
```

See [LICENSE-CCLD.txt](LICENSE-CCLD.txt) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for licensing.
