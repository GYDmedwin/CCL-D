# CCL-D for RCCL

**Ring 慢通信**　每一票先核对该操作自身的输入等待，再判断方向是否持续。可在[根因记录](tools/ccld-deploy/DEPLOYMENT.md#如何读取根因与晚到记录)中查看实际支持操作与被排除操作。

**长时间训练使用 Watch**　已有上一版同分支 CCL-D 库可继续使用。请更新各节点的分析器与部署工具，并在分析环境重新执行 `python3 -B ccld/tools/build_snapshot.py` 启用新一版 CPU 批量解码。Dense 可对照测试 `NCCL_CCLD_COMMON_PROBE=1`。查看[大规模运行与积压排查](tools/ccld-deploy/DEPLOYMENT.md#dense-长跑与大规模-watch)了解进度、封存和覆盖检查。

> **自动滚动采集**　直接用 LD_PRELOAD 启动时，请一并更新库旁的 `ccld-offline/rolling.py`。

> **[连续弱 S1](tools/ccld-deploy/DEPLOYMENT.md#如何复核连续弱-s1)**　多次交换共同指向同一晚到 Rank 时，查看 `global_roots` 和 `attribution_status=inferred`。`admission_series` 列出支持这次推定的操作，不能把每一条都算作一次告警。回放返回 2 时，按[覆盖缺口排查步骤](tools/ccld-deploy/DEPLOYMENT.md#回放返回-2-时如何排查)检查 `coverage_issues` 和 `coverage_examples`。

> **异常退出后的回放**　节点缺少 `status.json` 时，先用标准回放检查已提交的 SQLite 数据。即使覆盖不完整，也可能得到推定根因。下一次训练前请同步更新节点采集器和分析器。仅用 LD_PRELOAD 自动滚动采集时还需更新库旁的 `ccld-offline/`。详见[异常退出恢复步骤](tools/ccld-deploy/DEPLOYMENT.md#训练异常退出后保留已提交的证据)。

> **[滚动 Watch 跨域追踪](tools/ccld-deploy/DEPLOYMENT.md#用滚动-watch-排查跨域等待)**　滚动 Watch 会分开保留入场晚到和通信服务阻塞的证据。使用原生 PP 收发记录时，按收发方向和对端序号核对。多域出现等待时，先看 `wait_chain` 的上游候选，再查各通信域的局部告警。

> **[如何读取根因与晚到记录](tools/ccld-deploy/DEPLOYMENT.md#如何读取根因与晚到记录)**　`global_roots` 给出全局根因，`root_kind` 补充异常类别，`inferred` 标记多数证据推定。Ring 可由多数通道的双侧等待或排除入场影响后的连续证据提前定位 S2。MoE 中前序已结束、入场偏差独立且获多数接收端支持时，单次晚到也可推定。Watch 异常退出后先查 `drain_complete` 和 `coverage_issues`。`attributed_ops` 列出后续证据能够追认的操作。

> **跨机专家并行**　老版本若缺少通信计划分片采集，需升级并重新编译相应 RCCL 分支。支持分片的库可以沿用 RCCL 默认通道设置。

> [连续慢通信的诊断与升级](tools/ccld-deploy/DEPLOYMENT.md#连续慢通信的诊断与升级)　Ring AllReduce 连续慢诊断会检查输入就绪后是否仍有独立通信等待。

> [64 卡验收范围与限制](tools/ccld-deploy/VALIDATION.md)涵盖健康训练步时、计划槽回收、Watch 恢复和两类交换的六类故障。

> **MoE 与滚动分析更新**　[计划槽自动扩缩与在线配置](tools/ccld-deploy/DEPLOYMENT.md#moe-高并发下的计划槽)已纳入本分支，启用逐对端采集后无需手调槽数。[常驻 Watch](tools/ccld-deploy/DEPLOYMENT.md#watch-遇到文件锁时如何处理) 在滚动库暂时锁定时保留游标并重试。从缺少计划槽自动扩缩的早期版本升级时，请重新编译 RCCL，并同步分析器和部署工具。

> 在线模式可在中央分析器所在主机启用[逐对端批量解码](ccld/ALLTOALL.md#逐对端批量解码)。全量保留收发声明、字节数和方向性等待，异常输入回到逐条核对。

> [Megatron 序列并行标注](tools/ccld-deploy/DEPLOYMENT.md#megatron-序列并行标注)为可选功能。可在 torchrun 的训练脚本前加入 `--module ccld.tools.megatron_sp`，为 TP 组内已核实的 SP 操作自动标注，无需手填序号。

> [完成事件、通信域标注和中断恢复](tools/ccld-deploy/DEPLOYMENT.md#完成事件通信域标注和中断恢复)。升级并重新编译后，兼容的事件路径默认请求融合。分析器支持按本次作业的并行布局标注通信域。未正常封存时请保留整个采集目录。

> [RCCL AlltoAll 和 AlltoAllv 逐对端进度与故障诊断](ccld/ALLTOALL.md)默认关闭。升级采集库、节点工具和分析器后，在所有训练进程设置 `NCCL_CCLD_ALLTOALL_ENABLE=1`。

> [训练进程亲和性](tools/ccld-deploy/DEPLOYMENT.md#训练进程亲和性)可按需启用。默认保留调度器配置。升级分析器后请重建可选的快照加速模块，并查阅[混合故障的分阶段证据](tools/ccld-deploy/DEPLOYMENT.md#混合故障的分阶段证据)。

CCL-D detects and locates slow or stalled collective operations in distributed
training. This branch instruments RCCL **2.22.3-1**. DCU kernels write
progress counters to mapped host memory. Communicators in one training
process share a probe thread, a writer thread, and a Unix connection to
the node agent. Node agents buffer the records in memory, and a separate
CPU analyzer pulls those records over the job network.

[Paper](https://doi.org/10.1145/3774934.3786429) · [NCCL version](https://github.com/GYDmedwin/CCL-D/tree/main) · [Validation results](RESULTS.md)

### 在线识别主机晚到与设备排队

RCCL 2.22.3-1 · DTK 26.04 · `rccl`。按[客户部署手册](tools/ccld-deploy/DEPLOYMENT.md)选择在线或滚动离线。也可下载[含接入示例的 PDF](tools/ccld-deploy/CCL-D-RCCL-Deployment.pdf)。

如需区分同一操作的提交前晚到和提交后排队，请按[单库接入说明](tools/ccld-deploy/NATIVE_INPUT.md)启用构建选项 `CCLD_HOST_INPUT`（默认关闭）。训练端只预加载该 RCCL，无需修改 Megatron。训练节点、Agent 与分析器使用同一版本。在线联合判断面向满足条件的跨机 Ring AllReduce。

- `global_confirmed_input_ranks` 表示已验证的输入受阻方。正式定责还要检查就绪后的通信服务。等待证据不足时保留候选。
- 单机 Tree 另用 `NCCL_CCLD_TREE_WAIT_ENABLE=1` 采集方向等待。保留训练原有算法选择。
- 分析器可用 `--incident-jsonl` 合并重复的待定 Hang 提示。保留 `analysis.jsonl` 供复核。参见[验证范围与已知限制](tools/ccld-deploy/VALIDATION.md)。

### 跨机 Ring 的单次慢故障确认

在线或滚动分析可显式开启 `--single-operation-proof`。该选项用同一次操作内不同位置的等待证据复核 S1、S2 和 S3，保留原有慢判据和连续确认逻辑。默认关闭。使用条件、参数和结果字段见[部署手册](tools/ccld-deploy/DEPLOYMENT.md#单次慢故障的独立确认)。

### Bounded offline recording with a continuous analyzer

Use [the deployment kit](tools/ccld-deploy/README.md) for a foreground
training launcher on each node. With the instrumented RCCL library built
and the environment set as described in the [deployment guide](tools/ccld-deploy/DEPLOYMENT.md),
run this single-node example from the checkout root:

```bash
export CCLD_HOME="$PWD"
export CCLD_RUN="$PWD/ccld-watch-$(date +%Y%m%d-%H%M%S)-$$"
unset CCLD_OFFLINE_KEEP_OPS
export CCLD_OFFLINE_KEEP_SECONDS=600 CCLD_OFFLINE_MAX_MIB=512
python3 tools/ccld-deploy/ccld_run.py offline --watch -- bash train_node.sh
```

Node 0 reads committed batches from each rolling store. It appends decisions
to `watch.jsonl` and reports progress in `watch-status.json`. Check
`finished.json` and the coverage flags before interpreting a quiet run.
Writers defer expiry of unread operations when space permits. Hard disk
pressure can still shorten history. Results and logs use separate space.
A restart relearns context from the retained suffix.

Multi-node jobs need a shared filesystem with reliable SQLite and file
locks. Use TCP agents for node-local storage. Omit `--watch` for manual
post-training replay. For [direct LD_PRELOAD capture](tools/ccld-deploy/DEPLOYMENT.md#保留现有-ld_preload-训练命令),
keep the bundled `ccld-offline/` directory next to the rebuilt library. Set
`NCCL_CCLD_OFFLINE_KEEP_SECONDS=600` and `NCCL_CCLD_OFFLINE_MAX_MIB=256`
alongside the enable flag and output directory. Without retention settings
the native output directory still selects unbounded raw files.

### Replay a sealed rolling job

From the same checkout, set `CCLD_HOME` and point `CCLD_RUN` at the original
private job directory. Keep the manifests and all node databases together.

```bash
out="${CCLD_RUN%/}-replay-$(date +%Y%m%d-%H%M%S)-$$"
python3 "$CCLD_HOME/tools/ccld-deploy/follow.py" "$CCLD_RUN" --replay-to "$out"
```

For concurrent domains, see the [online worker guide](tools/ccld-deploy/DEPLOYMENT.md#在线多通信域的并行分析).

See [optional batch decoding](tools/ccld-deploy/DEPLOYMENT.md#批量解码快照) for build instructions and the distinction between a candidate, a confirmed fault and a retrospective result.
Sealed replays may use a [private local copy](tools/ccld-deploy/DEPLOYMENT.md#共享存储上的封存库读取)
on a network filesystem. Set `CCLD_REPLAY_SCRATCH=off` for direct reads only.

The [parallel replay guide](tools/ccld-deploy/DEPLOYMENT.md#封存后并行回放)
explains the integrity checks, worker budget and fallback counters. Each
communicator keeps a single decision owner. Idle workers can decode blocks
from independent nodes. The fresh output directory contains `watch.jsonl`
and `watch-status.json`. The original job and its acknowledgments stay intact.
Check coverage before interpreting results. Replay cannot recover evicted data.

### Online Dense diagnostics on RCCL

The [opt-in GPT example](experiments/dense-online/README.md) tracks wait
dependencies through TP, PP and DP. It includes a bounded pool of shadow
events, adaptive progress reports and separate framework and RCCL fault
checks. See the example for the 64-device GPT-70B results and limits.

### Dense context parallelism

The shared analyzer includes CP endpoint matching, live host-call evidence,
and same-thread PP send dependencies. For the complete training driver,
node relay and distributed observer, use the
[HPDC Dense adapter](https://github.com/GYDmedwin/CCL-D/blob/hpdc/experiments/dense-hierarchy/README.md#context-parallel-training)
at a revision whose backend lock points to this RCCL commit.
Enabling RCCL telemetry alone does not install the training hooks.
The native planner now checks signed dispatch IDs before updating the
device index or appending a P2P batch. Rebuild RCCL to pick up this guard.

## Dense diagnosis with the shared RCCL backend

[DP batch matching and limits](HIERARCHY.md#first-dp-bucket-in-a-coalesced-submission)

Use the same revision of the decoder, node agent and analyzer on every node.
The `rccl` branch owns the native HIP implementation, including the
completion and PP hooks in `src/misc/ccld.cc` and `src/enqueue.cc`.
Build in a fresh directory after updating these files. Native endpoint
capture requires the matching library and Python tools.

The HPDC build exports an exact commit from this branch. When updating
shared diagnosis logic, run the HPDC parity check against this source tree
and refresh the HPDC pin before releasing a paired build. HPDC historical
measurements continue to identify the original binaries.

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

For Dense jobs using the paired HPDC coordinator, subscribe to
`source_decision` for primary alerts. Each source names a global rank.
A `ring_verdict` describes one communicator and uses local rank indices.
Look up each index in `members`. A downstream verdict preserves the original
classification and ranks in `local_kind` and `local_roots` and references
the upstream source in `upstream_links`. Apply revisions by `supersedes`.
The standalone Ring analyzer has no Dense dependency stream. The shared
[decision module](ccld/analyzer/joint.py) requires verified source and
wait evidence from a coordinator.

For a same-host two-member DP group using Simple Ring AllReduce,
the paired Dense observer can also emit `dp_phase_decision` after
completion. Its compute and communication roots use global ranks.
Discard a decision when `dp_phase_withdrawn` references the same
`parent_verdict_id`. These events do not indicate detection before
recovery. Keep `source_decision` as the primary alert stream.

For live DP2 evidence, use the matching HPDC Dense observer with the
same version of the node feed. The shared `ccld.analyzer.dp_prefix`
module supplies provisional `dp_live_decision` records for same-host
and cross-host Simple Ring AllReduce. The standalone RCCL library does
not emit these records. Within a run and communicator lifetime, update
the entry for `(comm_hash, op_count)` on each phase and remove it on
`dp_live_withdrawn`. An admission record identifies a late global rank.
A later direction record can identify a slow sender on either rank.
See [Dense observer requirements](https://github.com/GYDmedwin/CCL-D/blob/hpdc/HIERARCHY.md#live-dp2-evidence)
for the eight-ranks-per-node layout and clock requirements.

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

Load your HIP toolchain and use Python 3.10 or later. This example builds
for BW1000 (`gfx936`) and writes `build-ccld-gfx936/librccl.so.1.0`.

```bash
git clone --branch rccl https://github.com/GYDmedwin/CCL-D.git
cd CCL-D
cmake -S . -B build-ccld-gfx936 \
  -DCMAKE_BUILD_TYPE=Release \
  -DGPU_TARGETS=gfx936 -DCOMPILING_TARGETS=gfx936 \
  -DCOLLTRACE=ON -DCCLD_FAULT_INJECTION=OFF -DBUILD_TESTS=OFF
cmake --build build-ccld-gfx936 --parallel 12
python3 -m unittest discover -s ccld/tests
```

The BW1000 validation used DTK 26.04 with PyTorch 2.7.1 for the original
validation and PyTorch 2.9.0 for the Dense pipeline replay. Use the full build
for training that selects collectives and datatypes at runtime. The default
build above supports training-framework fault injection and Dense replay. A
separate fault-enabled build is required for the device-side H3 and S2 hooks.
See the [targeted-build examples](RESULTS.md).

The standalone node agent in this update keeps the raw drop record and
continues reading the same stream after a source drop. Update the Python
agent as well as the shared library. An older agent can report a missing
JSON import on this path even when the training process exits normally.
Treat drop records as incomplete diagnostic coverage for those operations.

## Run with your training job

Build RCCL and run the agents and analyzer from the same revision. Agents
from this revision can also read streams from older RCCL builds. Generate
one token with `openssl rand -hex 32` and export it as `CCLD_PULL_TOKEN`
wherever the agents or analyzer run.

1. **Start one agent per training node.** Set `TRAIN_NODE_ADDR` to the node
   address reachable from the analyzer. Keep the local socket path for
   that node's training ranks.

   ```bash
   socket_dir="$(mktemp -d)"
   export NCCL_CCLD_NODE_SOCKET="$socket_dir/ccld.sock"
   python3 -m ccld.tools.live_transport \
     --socket "$NCCL_CCLD_NODE_SOCKET" --bind "$TRAIN_NODE_ADDR" --port 0
   ```

2. **Start the analyzer on a CPU host.** Use the `HOST:PORT` shown in each
   agent's `CCLD_NODE_READY` line. The analyzer prints JSON decisions to
   standard output.

   ```bash
   python3 -m ccld.analyzer.live --node "$AGENT_A" --node "$AGENT_B" \
     --baseline-ms 1 --baseline-scope signature --poll-s 0.2
   ```

3. **Launch training with the instrumented library.** Export the agent
   socket for each node into that node's training ranks. Set
   `RCCL_BUILD_DIR` to the build directory and use the job's existing
   PyTorch or MPI launcher.

   ```bash
   export NCCL_CCLD_NODE_SOCKET=/path/to/local/ccld.sock
   export RCCL_BUILD_DIR=/path/to/CCL-D/build-ccld-gfx936
   export NCCL_CCLD_ENABLE=1 NCCL_CCLD_MODE=1
   export LD_LIBRARY_PATH="$RCCL_BUILD_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
   export LD_PRELOAD="$RCCL_BUILD_DIR/librccl.so.1.0${LD_PRELOAD:+:$LD_PRELOAD}"
   ```

Keep the agents running until the analyzer drains their buffers. The
analyzer's `--poll-s` controls how often it pulls records. Set
`--baseline-scope signature` to learn separate slow baselines by collective
and `--slow-warmup-ops` to exclude initial calls from slow analysis.

Reserve one physical CPU core for each node agent on busy training hosts.
Bind the agent to that core and exclude its logical CPUs from the
training ranks' affinity masks. Run the analyzer on a separate CPU
allocation.

### Buffered counts and mapped frames

When CCL-D is enabled, `NCCL_CCLD_COUNT_MODE` defaults to `1`. It buffers
progress counters in LDS for Ring/Simple collectives and Tree/Simple
AllReduce. The kernel publishes the first update, periodic updates, and
the final counts to mapped host memory. Set `NCCL_CCLD_COUNT_MODE=0` to
publish every update directly or `NCCL_CCLD_COUNT_MODE=2` to skip progress
counts on those Simple paths. Ring/LL continues to publish counts directly.

On HIP runtimes with a GPU-accessible fine-grained HSA host pool, the
following settings allocate 512 slots initially and grow up to 1024.
Growth adds a mapped segment while keeping live slot addresses valid.

```bash
export NCCL_CCLD_INIT_FRAMES=512 NCCL_CCLD_MAX_FRAMES=1024
export NCCL_CCLD_GROW_HSA_MAPPING=1 NCCL_CCLD_COMPLETION=event
```

The default maximum equals the configured initial capacity. Existing
`NCCL_CCLD_FRAME_BLOCKS` values set the initial capacity when
`NCCL_CCLD_INIT_FRAMES` is absent. With HSA growth enabled, a request for
stream memory-operation completion uses HIP events.

## Broadcast, Reduce, and mixed-plan completion coverage

For a single native Ring Broadcast or Reduce, CCL-D records the communicator
sequence, count, data type and root rank at entry. Reduce also records the
built-in reduction when present. The launch stream's completion fence supplies
the terminal record. A nonpersistent plan with one supported collective work
item and P2P uses a fence for the whole launch. These records supply no channel
samples to the slowdown baseline. The analyzer validates the entry and
completion evidence before advancing the collective sequence.

Use the library, decoder and analyzer from the same checkout for the
`completion_only` and `plan_completion` tags. The binary record size remains
2,088 bytes. Plans with multiple collectives, persistent launches and
alternate backends are outside this completion path.

An older Broadcast trace or a numbered `AllToAllPivot` can report
`unsupported_collective`. Matching entry and exclusion records from every rank
establish the sequence position while leaving completion unknown. A later
consistent all-rank completion on the same contiguous communicator trace can
restore subsequent attribution. Before that point, all-rank signature
differences can be reported as H2 candidates with no confirmed root.

## Dense pipeline dependencies

Instrument the pipeline scheduler with `ccld.tools.pipeline_trace.PipelineTrace`
on each global rank. Give both sides of a transfer the same `PipelineEdge`
with the training step, microbatch, forward/backward direction and source and
destination ranks. Call `ready` when the source can enqueue its payload,
`submitted` immediately before the native Send/Recv call, and `fenced` with the
event recorded after the framework's work wait. Record pending receive
dependencies around the actual TP or DP collective with `consumer`, passing
the stream that waits on the receive event. Drain completed fences with
`collect` and close the trace when the rank finishes.

For file-based replay, create a `pipeline` directory in the shared run output
and instantiate `PipelineTrace` there on each rank. Before creating the first
communicator, have each process set `NCCL_CCLD_OUT_DIR` to its own existing
`binary/rank-N` subdirectory using its **global** rank for `N`. This directs
native records to per-rank binary files. From the source checkout, decode each
rank separately and join the two traces.

```bash
for raw_rank in "$RUN"/binary/rank-*; do
  python3 -m ccld.tools.decode_async_wait "$raw_rank" "$RUN/decoded/${raw_rank##*/}"
done
python3 -m ccld.tools.pipeline_trace "$RUN/pipeline" "$RUN/decoded" \
  --threshold-ms 200 --include-waits > "$RUN/pp-analysis.jsonl"
```

This offline replay matches a pending receive to a unique native TP/DP entry
on the same host monotonic clock. `pp_peer_late` names the global sending rank
in `roots` when dispatch was delayed after that sender was ready.
`--include-waits` also shows `pp_receive_wait` evidence with an empty `roots`
field. The tested replay used both endpoints on one host. The standard node
agent and live analyzer above still handle native collective diagnostics.

## Diagnose collectives

H1 identifies a rank that has yet to enter a collective. H2 uses mismatched
signatures or partial completion. H3 uses stalled progress. A node agent
can also report a verified rank process exit. Slow diagnoses can identify
delayed entry, communication slowdown, or both. The analyzer reports the
evidence and any root ranks it can confirm.

### Directional waits

- **Ring/Simple or Ring/LL.** Set `NCCL_ALGO=Ring` and
  `NCCL_CCLD_WAIT_ENABLE=1` on the training ranks. For mixed slowdown across hosts,
  add `--ring-wait-phases` and `--baseline-scope signature` to the analyzer.
- **Tree/Simple AllReduce.** Set `NCCL_ALGO=Tree NCCL_PROTO=Simple` and
  `NCCL_CCLD_TREE_WAIT_ENABLE=1`. For mixed slowdown across hosts, set
  `NCCL_CCLD_DUMP_MS=1` and add `--tree-cross-host-phases` and
  `--baseline-scope signature` to the analyzer. The analyzer bounds the
  host clock offsets and compares Tree edge waits after the ranks enter.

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

### Replay and validate

For offline replay, set `NCCL_CCLD_OUT_DIR` to an existing directory on each
training node. Decode the collected traces and run the analyzer.

```bash
python3 -m ccld.tools.decode_async_wait "$TRACE_DIR" "$JSONL_DIR"
python3 -m ccld.analyzer.ccld_analyze "$JSONL_DIR" \
  --baseline-ms 1 --baseline-scope signature
```

For a controlled device-side injection, configure a separate build directory
with `-DCCLD_FAULT_INJECTION=ON`. The S2 smoke test below uses four BW1000
devices. Run it inside a test allocation with the HIP toolchain loaded.

```bash
cmake -S . -B build-ccld-gfx936-fault \
  -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx936 -DCOMPILING_TARGETS=gfx936 \
  -DCOLLTRACE=ON -DCCLD_FAULT_INJECTION=ON -DBUILD_TESTS=OFF
cmake --build build-ccld-gfx936-fault --parallel 12
RCCL_BUILD_DIR="$PWD/build-ccld-gfx936-fault" \
  RCCL_LIB="$PWD/build-ccld-gfx936-fault/librccl.so.1.0" \
  tools/tests/run_ccld_gfx936_fault_injection.sh
```

For injection at the PyTorch API boundary, the regular build can run
`tools/tests/ccld_torch_collectives_rccl.py` with `torchrun`. Its `--help`
lists pre-call delays, skipped calls, and collective signature mismatches.
See [validation results](RESULTS.md) for tested configurations.

## Licenses and attribution

The branch preserves the history of
[niheartent's RCCL port](https://github.com/niheartent/CCL-D-DCU/tree/486a4ced7fce37b41b6b60689d6c2143b34f0a28).
See the [RCCL license](LICENSE.txt) and the
[CCL-D license](ccld/LICENSE.txt).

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

## Experimental elastic HSA frame mappings

The opt-in pilot requires RCCL event completion, HSA segment growth, no
segment preallocation, and an upper bound larger than the starting capacity.
Use a separate launch with a known fallback. The minimum of eight below is
a stress setting. Production starting sizes need to cover routine bursts.

```bash
export NCCL_CCLD_COMPLETION=event NCCL_CCLD_GROW_HSA_MAPPING=1
export NCCL_CCLD_GROW_PREALLOCATE=0 NCCL_CCLD_ELASTIC=1
export NCCL_CCLD_INIT_FRAMES=8 NCCL_CCLD_MAX_FRAMES=1024
export NCCL_CCLD_QUEUE_SLOTS=1024 NCCL_CCLD_QUIET_WINDOWS=8
```

The poller estimates new arrivals during the next polling interval plus
recent segment preparation time. It reserves between a quarter and half
the current capacity. A submission crossing the resulting watermark can
also request background growth. A full allocator still makes the bounded
synchronous attempt. The configured maximum is never bypassed. A failed
allocation is retried with backoff, provided a partial mapping can safely
be removed. Accounting must preserve earlier losses after recovery.

After a cooldown, sustained demand at or below half the remaining capacity
permits an attempt to close the last extra segment. The sole poller must
claim all its free bits between scans. Any outstanding slot cancels that
attempt. The worker releases the detached HSA mappings. The first segment,
slot metadata, and reusable completion events remain until communicator
teardown. The per-communicator queue has its own fixed capacity. A reported
frame peak covers the full run and can exceed the current capacity after
a contraction. Check return codes and mapped bytes, holds, drops, and
shutdown counts separately. With RCCL INIT logging enabled the elastic
summary reports growth, reclamation and failures at teardown.

For a policy comparison use the same limits and set
`NCCL_CCLD_ELASTIC=0` in the control launch. Run the host ownership test
from the root of this source tree on a supported system.

```bash
c++ -std=c++17 -O2 -pthread -Isrc/include tools/tests/ccld_frame_reclaim_test.cpp -o /tmp/ccld-reclaim-$$
/tmp/ccld-reclaim-$$
```

### Interpreting multi-host Ring results

A verified communication component may coexist with uncertain admission.
A single new late arrival during established service stays visible in
`late_entry_ranks`. Only a confirmed S2 or S3 can extend the final set of
affected operations through `confirmed_prior_ops`. Count these separately
from immediate alerts. See the [deployment guide](tools/ccld-deploy/DEPLOYMENT.md#分开看通信阻塞晚到和最终定责).
