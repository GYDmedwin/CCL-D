# CCL-D 在线与离线部署手册
RCCL 2.27.7 · DTK 26.10 · `rccl-dtk2610` · 2026-12-29

[配套 PDF](CCL-D-RCCL-Deployment.pdf) · [在线输入证据接入](NATIVE_INPUT.md) · [验证范围](VALIDATION.md)

> 原有命令可继续使用。需要判断提交前晚到与设备排队时，请先按[在线输入证据接入](NATIVE_INPUT.md)构建，再按本文第 4 节配置节点。附录中使用独立构建目录，请保留对应的 `CCLD_LIB` 路径。

## Watch 收尾与故障复核

滚动采集和分析使用同一分支的 `ccld/` 与 `tools/ccld-deploy/`。从上一个同分支版本升级可以沿用原来的 RCCL。要启用新版快照解码，请按下文重新编译 CPU 扩展。使用库旁自动采集脚本的部署也要更新其中的 `rolling.py`。封存后请保留整个采集目录，包括每个节点的 `recent.sqlite`、`recent.txn` 和 `status.json`。锁文件可能是空文件，请一并保留。

先在 `finished.json` 核对训练进程的 `training_exit_codes` 与分析进程的 `watch_returncode`。两者彼此独立。只在使用 `offline --watch` 时检查 `watch_outcome`。

| 状态 | 如何判断 |
|---|---|
| `complete` | Watch 已排空且检查通过。还需核对训练退出情况。 |
| `drained_with_gaps` | 已读完可用记录，仍存在数据缺口。故障进程退出时可能出现。查看 `coverage_issues` 和相关操作的证据。 |
| `not_drained` | 无法确认所有数据库已封存并追到末尾。先保留各节点的滚动库和状态文件。 |
| `interrupted` | 查看 `watch.log` 与 `watch-exit-*.json` 中的退出码、信号及最后一次检查点。启动器自身被终止时可能没有收据。 |

- 在各节点 `status.json` 的 `stream_terminations` 中，`comm_end`、`owner_exit` 和 `unverified_eof` 按通信流统计。同一训练进程可以有多个流。`truncated_streams` 与 `lost_with_open_ops` 为交叉计数，不要重复加总。后一项仅统计尚有常规或 PP 操作未结束的流，交换计划仍需单独核查。
- `watch-status.json` 中 `h1_updates` 按通信组和操作序号匹配 `hang` 类 H1 与随后到来的 `resolved`。保留原始输出。待匹配项最多 4096 条，超出时计入 `untracked`。未看到解除证据不能直接断定进程仍然挂起。
- 读取遇锁时会保留同一批次的已读结果。新鲜度尚未核实时不会据此判定缺席。检查 `reader_load` 的 `lock_retries`、`reused_sources` 和 `transient_readers`，并对照 `backlog_this_process`、`cursor` 与 `committed`。封存后只要进度继续推进就可以继续等待，受 `--wait-s` 总预算约束。发生覆盖缺口仍需检查 `resyncs` 和 `unread_pressure_evictions`。
- MoE 的 `predecessor_local_end_verified=false` 表示没有证明前序本地完成。只有进程退出、唯一缺席、前序匹配声明、同流顺序和独立接收端持续等待共同支持时，才可用这类不完整前序推定 H1。跨机时不直接比较异机单调时钟。
- 单次晚到需要核对前序是否排空、同机入场分散程度、额外偏差增长及接收端多数佐证。前序空闲的判断仅使用已经形成的参照时间，不随目标成员后续晚到的时长增加。推定 S1 只能说明操作入场异常，不能据此确定设备故障。
- 在测试构建中，`TESTONLY_RCCL_INJECT` 标记描述主机为匹配的集合通信工作项设置了注入。必须核对通信组、操作号、组内 Rank 和类别。独立 AllReduce 的标记不能证明原生 AllToAll 或 AllToAllv 分拆后的 Send/Recv 执行过设备注入。

## 如何读取根因与晚到记录

Ring 方向诊断在三次观测中逐次核对输入等待。排队足以解释当次耗时，或就绪区间同时容许正常与异常两种解释时，该次方向不计入多数。它仍占本次观察位置，避免旧证据跨越长队列。后续操作也不能替它投票。若已有两次有效支持，仍会独立检查当前操作。此路径的输出中，`directional_support_ops` 列出实际支持通信归因的操作号，`input_excluded_ops` 列出因输入状态排除的操作号。操作号只在对应通信域内有意义。

**从本分支 `ba2e095` 升级。** 原有 `librccl.so.1` 和批量解码扩展可继续使用。复查历史作业只需更新回放端的 `ccld/` 与 `tools/ccld-deploy/`。下次训练前将这两个目录同步到分析主机和各训练节点，按原命令启动。作业运行期间请保留当前脚本。

**直接用 LD_PRELOAD 自动滚动采集时**，若运行包把采集脚本放在库旁，还请将同分支的 `tools/ccld-deploy/rolling.py` 更新到 `ccld-offline/rolling.py`。从 `296477d` 等未包含进程退出跟踪的版本升级时，还需同步 `ccld/tools/live_transport.py` 到 `ccld-offline/ccld/tools/live_transport.py`。重新分析无法补录过去缺失的事件。

保留 RCCL 自动选择通道的设置。更早的库若缺少所需的原生观测点，请按对应章节重新构建。若可选批量解码扩展的源码也发生变化，请同时重建扩展。

**先看结论，再决定是否告警。** 仅在 `rank_mapping_status=verified` 时采用全局编号。`roots` 是组内编号，`global_roots` 是作业全局编号。`kind` 表示当前事件或判定，`root_kind` 若存在则给出该根因对应的异常类别。`provisional=true` 表示仍待复核。表中前两项读取 `attribution_status`。

| 现场表现 | 如何处理 |
|---|---|
| `inferred` | 多数独立证据指向 `global_roots`。排查时先查它，参考 `inference`、`confirmation_basis` 或 `evidence_scope`。与正式确认分列统计。 |
| `observed_late_only` | `global_observed_late_ranks` 指出这次晚到的成员。只留证，暂不发故障告警。 |
| `kind=rank_exit` 且 `root_kind=H1` | 核查退出进程和第一处通信缺席。若为推定，检查上一轮完成边界和同机见证成员。另查覆盖告警，保留原始库。 |
| `kind=resolved` | 表示此前的等待已经解除。记录可带已验证的迟到成员，不要重复发起告警。 |
| `kind=S3` | 分别查看 `global_compute_roots` 和 `global_communication_roots`，两种原因可落在不同成员上。 |

**区分单次晚到与持续故障。** 对完成的 AllToAll 或 AllToAllv，若同机上一轮已经结束、其余成员入场集中、目标成员单独晚到，同时多数有实际接收需求的对端都在等待该成员，第一条即可给出 `root_kind=S1`、`global_roots` 和 `attribution_status=inferred`。查看 `receiver_ballots` 核对见证成员。单次推定不作为后续传播的已确认起点。后续若出现独立证据，按同一通信域、操作序号和全局编号合并，保留最早推定及最终确认时间。

**训练异常退出。** 先核对 `watch-status.json` 中的 `drain_complete`。该字段为真表示 Watch 已处理到每个已封存节点的末批，仍须检查 `coverage_ok`。例如退出故障可同时为 `drain_complete=true`、`coverage_ok=false`、`coverage_issues=["rank_liveness"]`。检查 `node_seals`，1 表示正常封存，0 表示尚未封存，−1 表示封存时存在不完整数据。若有 `watch_not_drained`，请保留原始目录和日志，先按下文检查封存及恢复条件，不要将空根因解释为训练健康。

若进程组清理早于下一张快照，分析器可以根据退出证据和中断边界推定 H1。Dense 检查最后全员完成的操作及下一次一致提交中唯一缺席者。原生专家交换检查已完成的上轮和多名接收方未完成的同一来源。查阅 `exit_witness_ranks`、`confirmation_basis` 及 `global_roots`。普通断流、没有数据需求的边、单纯的退出顺序都不足以独立定责。

**提前排查 S2。** 在 `inference.roles.communication` 中，`basis=bilateral_channels` 表示多数通道的双侧等待与同工作量对照指向同一成员，`post_admission_operations` 表示排除入场影响后，多个操作的通信证据一致。两者均保留原始 `kind`，用 `root_kind=S2` 和 `global_roots` 提示排查对象。不要据此直接认定网络或硬件故障。

**统计一段连续慢通信。** `op_count` 标识本条判定的操作。`attributed_ops` 只列同域内可逐个核实的操作，`attribution_at_op` 说明在哪次操作得到这些依据。例如在第 15 次操作看到 `[12,15]`，可以追认第 12 次，不能补入第 13、14 次。按通信域、操作序号、根因角色和全局编号去重，报告实时检出率时只计算本次定位，另列追认。

**接入告警系统。** 不要仅按 `global_roots` 非空触发报警。先排除临时、已恢复和仅晚到的记录，按 `kind` 与 `attribution_status` 将正式结果与推定分开。计算侧晚到可能来自正常调度，不能仅凭它判定硬件故障。缺少映射、冲突无多数或存在采集缺口时，检查候选、时序和覆盖记录。

**回查旧作业。** 对保留完整声明、时序与方向性等待的滚动库，可使用本文的“封存后并行回放”命令，指定全新的输出目录。仅重新格式化旧 JSONL 无法补齐原先没有写出的证据。

## 如何复核连续弱 S1

AllToAll 和 AllToAllv 中，同一个 Rank 多次略晚进入通信，单次证据可能不足。分析器会在同一通信组内比较前后负载相近的操作，扣除前一轮尚未完成的等待，再检查有实际数据需求的接收方是否也在等这个 Rank。重复快照和零字节收发不会增加票数。一直保持同样的时间差也不会反复算作新的晚到。

**先看推定，再查支持记录。** 在完整的 `watch.jsonl` 或 `analysis.jsonl` 中查找 `kind=S1`、`attribution_status=inferred` 且带有 `admission_series` 的结果。若 `rank_mapping_status=verified`，优先排查 `global_roots` 中的全局 Rank。晚到可能来自前序计算或主机调度，单凭晚到无法判定硬件故障。

例如第 9、12、15 次交换共同支持一次推定，结果在第 15 次出现。按连续故障统计可算命中一段，按操作统计只算第 15 次。不要把 `admission_series.operations` 中的三个序号都算作实时命中。

```bash
# 滚动 Watch 用 watch.jsonl，标准回放改用 analysis.jsonl
jq -c 'select(.kind == "S1" and .admission_series != null)
  | {comm_hash, op_count, global_roots, rank_mapping_status,
     attribution_status, admission_series}' "$CCLD_RUN/watch.jsonl"
```

`independent_ns` 是可独立计入的时间，`threshold_ns` 是本次判定门槛。若当前操作已经用于接收方投票，时间核对仅用此前的片段。不要手动累加所有 `residual_ns`。查看这些字段请使用完整输出，回查旧作业需保留原始滚动库。

## 回放返回 2 时如何排查

先看状态文件是否已生成。标准回放查看 `retention.json` 和 `replay.log`，滚动 Watch 查看 `watch-status.json` 和 Watch 日志。若没有生成状态文件，先核对命令和日志中的报错。

```bash
# 标准回放将 watch-status.json 换成 retention.json
jq '{coverage_ok, coverage_issues, coverage_examples,
     drain_complete, source_drops_by_node}' "$CCLD_RUN/watch-status.json"
```

- `coverage_ok=false` 表示证据覆盖不完整。即使已有根因，仍需检查缺口。Watch 的 `drain_complete=true` 只说明末批已经读完。
- `coverage_issues` 列出原因。`coverage_examples` 在有样例时给出通信组、操作号或节点计数。两种模式的字段略有不同，缺失字段在上述命令中显示为 `null`。
- 例如 `exchange_incomplete` 表示有交换记录不完整，可按样例里的 `comm_hash` 和 `op_count` 回查。日志中搜索 `CCLD_REPLAY_COVERAGE` 或 `CCLD_WATCH_COVERAGE`。请保留原目录，不要手工补写状态文件。

## 用滚动 Watch 排查跨域等待

**训练前。** 在需要记录 PP 的训练进程上统一设置 `NCCL_CCLD_P2P_ENABLE=1`，继续使用 `offline --watch`。分析端和重放端设置 `CCLD_DOMAIN_MAP` 指向本次作业的分组文件，使用全局编号。以下片段用 4 个进程说明文件格式，请替换为实际拓扑，并列出需要关联的所有组。

```json
{"world_size":4,"groups":[
  {"axis":"TP","ranks":[0,1]}, {"axis":"TP","ranks":[2,3]},
  {"axis":"PP","ranks":[0,2]}, {"axis":"PP","ranks":[1,3]}
]}
```

**先查最初的等待。** 只比较同一通信域、发送端、接收端和 `pair_ordinal` 都匹配的记录。双成员 Ring 在按签名分析时扣除前序操作尚未完成的时间，保留有独立证据的入场晚到。使用 `--repeats=2` 时，第一次可能只有候选。后续确认的 `attributed_ops` 或 `attributed_pair_ordinals` 列出曾提供佐证的序号。按序号去重，别把追认当成首次告警时间。缺少原生收发记录的历史文件不能补出 PP 端点。

**再查传播。** `watch.jsonl` 的 `root_scope=local_admission` 标明本域晚到。若有 `kind=wait_chain`，从 `upstream_candidates` 查上游通信域和全局 rank，沿 `impacts[].predecessors` 核对中间操作和共享进程。示例中，若 PP 接收方 2 的等待结束后才进入 TP，且 TP 对端 3 在此期间已经等待，PP 可成为 TP 晚到的解释。不要将两条局部记录直接计为两次独立故障。

- `overlap_ns` 是可比较的等待区间重叠并集长度。`uncovered_ns` 表示该区间内尚未覆盖的部分。必须另有证据才能确认独立故障。计划级完成时间只能证明整组计划已结束。
- 传播链是候选关系。跨机须有可用的时钟偏差上下界，`clock_unavailable` 表示已配对但无法安全比较。没有明确的域映射时不推断域名。若看到 `history_truncated=true`，需核对历史缺口。
- `peer_endpoint_observed=false` 表示仅观察到一端提交及另一进程退出，不代表退出者曾提交对应操作。`provisional=true` 的缺席提示仍需复核。进程异常退出后照常检查 `coverage_ok`，不要将不完整记录当成健康样本。


## 跨机专家并行

**旧版采集库缺少跨机分片能力时才需要重编。** 按第 2 节构建本分支的 `librccl.so.1`，替换每台训练节点上的库，成套更新 `ccld`、`tools/ccld-deploy` 和分析主机上的批量解码扩展。使用新的作业目录。单独升级分析器无法补回旧文件里未采集的分片。

保留原来的训练和 Watch 命令，在启动训练前启用原生交换观测。若此前只是为规避覆盖缺口指定了每对端通道数，可移除该设置。

```bash
export NCCL_CCLD_ENABLE=1
export NCCL_CCLD_ALLTOALL_ENABLE=1
unset NCCL_NCHANNELS_PER_PEER
```

采集库根据通信域可调度的通道宽度预留分片位置。无需固定为 2，也无需为诊断关闭 P2P 批处理。跨机时，Watch 按同一通信域的交换序号协调各节点的读取进度。节点写入的数据库批次数可以不同。

**如何阅读结果**

- **H1 退出**　确认只有一个成员缺席、该进程已退出、前序操作连续且退出后仍有同机接收方等它发送非空数据时，查看 `global_roots`。此时 `interrupted_by=rank_exit`。若退出后没有快照，按上文检查是否有接收方在清理前留下的选择性等待证据。进程退出会中断采集，局部根因可确认，全局覆盖仍可能不完整。仅采集连接中断不能确认 H1。
- **H2 长度冲突**　H2 声明冲突先看 `rank_conclusion` 和 `global_roots`。只要冲突的共同端点唯一，或过半不同对端的冲突唯一指向该成员，分析器可给出推定根因。只有一条冲突时，按同组其他成员的发送或接收总量作对照。仅在有可比多数且修正方向明确时推定。若路由允许自然不等总量，应对照路由表和双方计数。平票、两侧证据矛盾或映射缺失时保留候选。
- **S1 连续晚到**　核对前序释放、同机提交时序和实际接收等待。跨机交换按各主机独立取证，不直接相减不同主机的时间戳。重复观察同一段排队不会增加独立证据次数。证据不足时可能只有候选。

训练结束后核对 `finished.json` 和 `watch-status.json`。若发现覆盖缺口，保留各节点的 `recent.sqlite` 和日志。不能仅用告警数或退出码判断所有通信都已正确归因。

## 稀疏交换的晚到诊断

**适用范围**　使用 RCCL 原生 AllToAll 或 AllToAllv 时，在训练进程启动前设置 `NCCL_CCLD_ALLTOALL_ENABLE=1`。该选项默认关闭，仅经过 DeepEP 的通信不在采集范围内。

**批量解码**　先按第 2 节安装同一版本的库和分析工具。在线分析和滚动 Watch 都可以使用以下扩展。在分析主机的 Linux 环境中执行。

```bash
set -e
cd "$CCLD_HOME"
(
  cd ccld/analyzer
  c++ -O3 -std=c++14 -fPIC -shared exchange_batch.cc -o _exchange_batch.so.tmp
  mv _exchange_batch.so.tmp _exchange_batch.so
)
python3 - <<'PY'
from ccld.analyzer.exchange_batch import native
lib = native()
assert lib is not None and lib.vector_ingest
assert hasattr(lib, "ccld_receiver_controls_v1")
print("CCL-D receiver history ready")
PY
```

检查失败时先核对当前 Python 的模块目录以及扩展编译路径。没有安装扩展时自动走逐条解码。若沿用旧扩展，批量路径可能缺少历史佐证。

**如何核对结果**　分析器会先扣除同流前驱等待。某个接收端的当轮可比输入不足时，再查该接收端、同一通信域、同一操作类型和分片数下至少四次可比的历史操作。历史证据不能覆盖当轮反证。补查只为本次有实际接收量的成员计票，每人一票，至少两票且严格过半才确认。默认慢速倍率保持 4。

- 在 `analysis.jsonl` 中查看 `category=exchange` 的 `kind`、`op_count` 和 `global_roots`。`S1` 表示晚入场。全局编号须有 `rank_mapping_status=verified`。不能据此直接判断上游算子或硬件故障。
- 使用历史补查时，`matched_receivers` 下的 `contemporary_receivers` 和 `historical_receivers` 分别列出当轮、历史两类佐证，均为组内编号。`positive_receivers` 为本次实际接收方总数。证据不足时可能没有独立根因报告。
- 正常收尾后检查 `center.log` 的 `CCLD_PULL_STATS`。`native_ingest_records` 反映批量接收的记录数。`final_pending` 和 `current_buffered` 分别是节点未读和中央已读待处理的条数，均应为 0。再查 `summary` 中的通信域缺口和已完成操作数。

详见[逐对端诊断说明](../../ccld/ALLTOALL.md)和[64 卡复测记录](VALIDATION.md)。

## 连续慢通信的诊断与升级

1. 请按下文编译 RCCL，并确保所有节点加载同一版本的 `librccl.so.1`。新作业请使用独立采集目录。
2. 原有训练代码、启动命令与存储参数可沿用。保持 Ring 等待采集开启（`NCCL_CCLD_WAIT_ENABLE=1`）。沿用部署工具已有的阶段证据配置。跨机启用时钟界限时，请确保节点间校时服务可达。此更新无需新增环境变量。
3. 分析器比较每个 Rank 上一次完成至本次提交的间隔，排除由前序通信继承的晚到，再用输入就绪后的方向等待判断通信阻塞。S1 表示独立的输入晚到，S2 表示通信侧阻塞，S3 需要两类独立证据。同一 Rank 可以同时出现在两类根因中。
4. 优先查看 `kind` 和 `global_roots`，用 `global_compute_roots` 和 `global_communication_roots` 区分角色。全局编号以 `rank_mapping_status=verified` 为准。`detected`、`undetermined` 和候选集合仅供复核。当输入排队与通信耗时无法分开时，结果保留候选。`confirmed_prior_ops` 仅列出后续证据能明确追认的操作。

### 持续弱 S2 与慢速倍率

当部分 Rank 的耗时越过整次通信门槛时，分析器仍会核对全员输入就绪后新增的双侧等待。只有同一通信域、相同通信布局和发送方的相邻操作才能连续计入。前序排队、证据中断或发送方变化都会中断这条证据链。`confirmed_prior_ops` 是回查后明确确认的操作，请勿把整段通信全部计为异常。

慢速倍率默认 **4**，随健康基线换算，必须为大于 1 的有限数。需要调整时，以下方式任选其一。命令行优先于环境变量。示例使用 5，表示采用更严格的判据。

- 启动分析器前设置 `export CCLD_SLOW_MULTIPLIER=5`。
- 直接调用分析器时添加 `--slow-multiplier 5`。通过 `deploy.py replay` 回放时放在 `--` 之后。
- 用 `ccld_run.py` 启动在线模式或 `offline --watch` 时，在训练命令分隔符 `--` 之前添加 `--analyzer-arg=--slow-multiplier=5`。

旧参数 `--slow-threshold` 指超出基线的比例，`--slow-threshold 3` 等价于 `--slow-multiplier 4`，两者不能同时指定。倍率与连续确认次数分开配置。调整倍率不会减少持续弱 S2 至少三次独立确认的要求。


旧采集记录可供新版分析器复查。已经缺失的阶段计数无法事后补录。


使用 MoE 专家交换时，请同时阅读[AlltoAll 和 AlltoAllv 的配置与核对方法](../../ccld/ALLTOALL.md)。

## 01  谁在采集，谁在拉取？

在线模式下，每台训练节点启动一个 Node Agent。整个训练作业使用一个中央分析器，由它主动连接各节点并增量拉取记录。训练 Rank 只向本机 Agent 写入数据。

```text
训练节点 0   8 个 Rank  ──本机 Unix Socket──▶  Agent 0  ◀── TCP 拉取 ──┐
                                                                    中央分析器
训练节点 1   8 个 Rank  ──本机 Unix Socket──▶  Agent 1  ◀── TCP 拉取 ──┘
```
两条 TCP 箭头表示由谁发起请求。原始记录从各 Agent 返回中央分析器。

### 双机 16 卡需要多少个进程

| 角色 | 数量 | 在哪里运行 |
| --- | --- | --- |
| 训练 Rank | 16 | 通常每卡一个进程。CCL-D 采集线程运行在进程内。 |
| Node Agent | 2 | 每台训练节点一个 CPU 进程，汇集本机的 8 个 Rank。 |
| 中央分析器 | 1 | 每个作业一个。可放在节点 0，也可放在独立 CPU 主机。 |

### 从启动到首条记录

1. Agent 创建本机 Unix Socket，并监听本机的 TCP 地址。分析器按 IP 和端口连入，带着读取位置请求新记录，Agent 在同一连接上返回数据。
2. 训练进程通过 LD_PRELOAD 加载 RCCL。首次启用采集的通信组初始化后，进程内写线程连接本机 Socket。同进程内的不同通信组共用写线程和本机连接。
3. 分析器持续汇总各 Rank 的通信记录，满足诊断条件才输出相应结果。Agent 和分析器可在训练开始前完成连接。训练端无需填写分析器的地址。

### 三种地址如何区分

同一节点的 Rank 共用本机 Socket 路径。中央分析器只需要每个 Agent 对外公布的 IP 和端口。PyTorch 的 MASTER_ADDR 与 MASTER_PORT 单独用于训练组网。

> 需要边训练边读文件，请先看第 10–11 节。TCP 在线模式见第 3–4 节，普通离线回放见第 5 节，独立 CPU 部署见第 6 节，滚动保留设置见第 9 节。

## 02  准备同一版本的库与分析器

示例面向 BW1000（gfx936）、DTK 26.10、RCCL 2.27.7 和 HIP 版 PyTorch。先用原环境跑通未经插桩的训练。已有配套成品库和源码时，可跳过编译步骤。

### 1   获取与本手册匹配的版本

```bash
cd /shared/apps/CCL-D
test -f tools/ccld-deploy/build-dtk2610.sh
test -f tools/ccld-deploy/follow.py
export CCLD_HOME="$PWD"
```
无法访问仓库时，可使用交付方提供的同版源码目录。训练节点和分析主机使用同一版 Python 代码。只有训练节点需要加载新版 librccl.so。

若 HIP 转换时 `add_unroll.sh` 提示 `$'\r': command not found` 或在 `fi` 处报语法错误，先从源码根目录检查换行。新检出的 Shell 脚本会使用 LF。已有工作目录拉取更新后可能还保留 CRLF，请在 Linux 构建环境中执行以下命令，然后重试原构建命令。

```bash
git ls-files --eol -- 'cmake/scripts/*.sh'
sed -i 's/\r$//' cmake/scripts/*.sh
for script in cmake/scripts/*.sh; do bash -n "$script" || exit 1; done
```

`w/crlf` 或 `w/mixed` 表示工作区含回车。若使用源码压缩包，可以跳过第一条命令。

### 2   在目标平台的构建环境执行一次

```bash
python3 --version
command -v cmake hipcc hipify-perl
JOBS=12 bash tools/ccld-deploy/build-dtk2610.sh
```
请在包含目标 PyTorch 的训练镜像内构建，使用带 sqlite3 的 Python 3.10 或更新版本。脚本默认目标为 gfx936，启用全部由海光配置支持的算子，关闭两套故障注入选项。编译后自动对比镜像头文件和导出符号，并检查 PyTorch 实际加载的 RCCL 路径和版本。请保留镜像自带的通信库及原有 RDMA 环境。若更换 GPU 架构或 DTK 版本，需重新验证。

### 3   解压启动包，在每个启动终端设置路径

```bash
export CCLD_HOME=/shared/apps/CCL-D
export KIT="$CCLD_HOME/tools/ccld-deploy"
export CCLD_LIB="$CCLD_HOME/build-ccld-gfx936/librccl.so"
export PYTHONPATH="$CCLD_HOME${PYTHONPATH:+:$PYTHONPATH}"
test -f "$KIT/ccld_run.py" && test -r "$CCLD_LIB" && echo PATH_OK
ldd "$CCLD_LIB" | grep 'not found' || true
python3 -m ccld.analyzer.live --help
```
使用单独解压的启动包时，将 KIT 改为脚本目录的绝对路径。只用成品库时把 CCLD_LIB 指到该文件。应看到 PATH_OK，依赖均可解析且能打开帮助。专用 CPU 主机只需设置源码、工具包与 Python 路径。

> 请在原训练环境的新终端中启动。不要覆盖系统库，也不要把新版 RCCL 写入全局 LD_PRELOAD。启动器只为本次训练子进程及其后代设置预加载。

## 03  单机在线，一条命令接入训练

训练应在所有参与进程上正常关闭 PyTorch 分布式进程组。若原脚本已经执行该步骤，按原方式运行。若 PyTorch 提示 `destroy_process_group() was not called` 且进程退出时缺少通信组结束记录，可使用本工具目录中的可选入口。将下例 `train.py` 替换成原训练脚本并追加原参数。入口只在脚本正常返回且进程组仍存活时调用 PyTorch 的公开关闭函数。遇到训练异常直接向上抛出。训练仍在使用进程组或使用其他启动框架时，不要额外关闭进程组。

```bash
unset CCLD_RUN
python3 "$KIT/ccld_run.py" online -- torchrun --standalone --nproc-per-node=8 "$KIT/torch_entry.py" train.py
```

在已分配的训练节点执行。先完成第 2 节的路径设置，再进入原训练工作目录。每个示例都是一次独立运行，任选一种，使用全新的输出目录。

### 1   先做一次 8 卡通信自检

```bash
unset CCLD_RUN
python3 "$KIT/ccld_run.py" online --save-bin -- \
  torchrun --standalone --nproc-per-node=8 "$KIT/check_collective.py"
```
自检先核对实际加载的库，再检查 1 次 FP64 AllReduce MIN 和 128 次 FP32 AllReduce SUM 的结果。8 个 Rank 均应打印 CCLD_CHECK_OK。Run directory 给出本次结果目录。单机默认使用本地回环地址。

### 2   接入已有 Megatron 或 PyTorch 训练

```bash
export CCLD_RUN="$PWD/ccld-online-$(date +%Y%m%d-%H%M%S)"
python3 "$KIT/ccld_run.py" online --save-bin -- bash train_node.sh
```
把 bash train_node.sh 换成原本在本机执行的前台训练命令，保留模型、并行度、数据与训练参数。脚本内已有 torchrun 时只调用一次原脚本。如用容器，请把整个命令放在训练容器中执行。

### 3   启动器自动完成哪些操作

| 时点 | 自动动作 |
| --- | --- |
| 启动训练前 | 创建私有目录和作业令牌，启动 Agent，读取动态端口，连接分析器并等待就绪。 |
| 训练中 | 将本机 Socket 和库路径传给训练子进程。分析器持续输出 analysis.jsonl。 |
| 训练结束后 | 等待所有训练进程退出，分析器排空数据，结束可选留存，再停止本次 Agent。 |

### 4   在另一终端查看进度

```bash
# 将 CCLD_RUN 设为本次打印的目录，KIT 与第 2 节相同
python3 "$KIT/deploy.py" status
tail -f "$CCLD_RUN/analysis.jsonl"
```
status 显示已记录的就绪标记。Ctrl+C 退出 tail。训练结束后检查 finished.json 和末行汇总。共享盘可能延迟显示新文件，刷新目录并重试。

> 日常监控可去掉 --save-bin。需要复核时再开启，它会增加节点 CPU、网络栈和磁盘负载。自动启动功能由随附脚本提供。

## 04  多机在线，每节点只启动一次

自动模式要求各节点以同一用户访问同一新建作业目录。节点 0 负责中央分析器，其余节点只启动本机 Agent 和训练命令。无需手工抄写 Socket 路径或回填 Agent 端口。

### 方式 A   已有 Slurm 双机分配

下面的命令在分配内执行一次。示例假设每节点分配 8 卡，每个节点的 train_node.sh 会启动本机 8 个 Rank，沿用原有的训练主地址、端口与节点编号设置。
```bash
export CCLD_RUN="/shared/jobs/$USER/ccld-${SLURM_JOB_ID}-$(date +%s)"
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --export=ALL \
  bash -c 'exec python3 "$KIT/ccld_run.py" online \
    --nodes 2 --index "$SLURM_NODEID" --save-bin -- bash train_node.sh'
```
应把启动器放到原多机命令中每台机器实际执行的那一层。若原脚本已经负责 srun 调度，在它的 srun 内接入。每卡一个 Slurm 任务的作业请用第 6 节的分角色方式。

### 方式 B   在两台训练机分别执行

两端先设置完全相同的 CCLD_RUN，指向尚不存在的共享路径。下面以跨机通信自检为例，替换为实际内网地址和训练端口。两台机器在启动等待时间内先后运行。
```bash
# 两台机器都设置同一个目录。每轮测试更换末尾编号
export CCLD_RUN="/shared/jobs/$USER/ccld-demo-001"
# 节点 0 执行下一行。节点 1 改成 I=1 和本机内网 IP
I=0
IP=10.20.0.11
python3 "$KIT/ccld_run.py" online --nodes 2 --index "$I" \
  --bind "$IP" --save-bin -- \
  torchrun --nnodes=2 --node-rank="$I" --nproc-per-node=8 \
    --master-addr=10.20.0.11 --master-port=29500 "$KIT/check_collective.py"
```
两台机器的 --master-addr 和 --master-port 保持一致。它们服务于 PyTorch 训练组网。CCL-D 的 --bind 取本机地址，Agent 端口默认动态分配，受限网络可用 --port 指定获准的空闲端口。

### 另选部署位置   独立分析主机也能自动发现端口

若分析主机也能访问同一共享目录，设置一个全新的 CCLD_RUN。在不同终端分别执行下面的命令，双机的节点编号分别为 0 和 1。收尾顺序见第 6 节。
```bash
python3 "$KIT/deploy.py" init online 2
python3 "$KIT/deploy.py" agent "$I" "$IP"
python3 "$KIT/deploy.py" center
python3 "$KIT/deploy.py" train "$I" -- bash train_node.sh
```
第一行只执行一次。各训练机设置本机 I 和 IP 后执行第二行。Agent 都就绪后，在分析主机执行第三行。center.log 就绪后各训练机执行最后一行。此方式无二进制副本，收尾后安全移除 pull.token。

> 多网卡节点可在各节点设置 CCLD_BIND_IP 或传 --bind。节点 0 必须能访问每个 Agent 的 TCP 端口。默认 --wait-s 180 用于启动及收尾协调，不限制训练总时长。

### Dense 长跑与大规模 Watch

从上一版更新时，在每个节点更新同一提交的 `ccld/` 和 `tools/ccld-deploy/`。沿用相同分支已编好的 CCL-D RCCL 即可。若库旁有自动采集工具副本，记得一起更新。已有训练进程不会热加载更新。

在运行分析器的主机或容器内，切到仓库根目录，用实际启动 Watch 的 Python 执行以下两行。第一行只编译 CPU 解码模块，所有节点共用同一份代码和 Python 环境时只需执行一次。

```bash
python3 -B ccld/tools/build_snapshot.py
python3 -B -c 'from ccld.tools.decode_async_wait import _scan; assert _scan is not None; print(_scan.__name__)'
```

输出 `scan_v2` 表示新模块可用。旧模块或没有编译器时仍可用 Python 解码。批量路径只复用已经验过的静态布局。首次发送范围、前序等待、操作绑定和计数逐次核对。模块的加速比取决于记录类型和分块方式。

在 Dense 的各训练节点可先尝试 `export NCCL_CCLD_COMMON_PROBE=1`。它让同一进程中的通信域按共同节奏唤醒采集线程。默认关闭，取消设置即可还原。不必调整通道数、基线倍率或告警重复次数。比较训练步时时，两组使用同一模型、并行布局、输入和训练核配置。同步查看监控是否跑完全程。

若已使用 `ccld.tools.ep_launch rank` 和有效的 `CCLD_EP_CPU_PLAN`，可选用 `CCLD_OBSERVER_PLACEMENT=1` 把 Rank 内的采集线程放在各自的辅助核上。滚动采集器和常驻 Watch 会检查进程被分配的 CPU，在计划外仍有足够物理核时使用这些核。日志中的 `CCLD_AUX_PLACEMENT` 列出实际使用的 CPU。没有计划、掩码仅含训练核与辅助核或余量不足时，保留原有进程亲和性。仅设置这个开关不会为普通训练命令创建绑核方案。

采集器让解包与数据库提交并行。预处理队列最多缓存 48 个包，每包至多 128 帧。每帧都核对压缩省略的尾部字节，保留逐帧有效载荷。数据库仍由单个写入线程按序提交。收到记录、数据库提交和 Watch 确认消费是三个不同的进度。

共享存储写入变慢时，采集器会按已经收到、尚未处理的帧数合并提交，保留原有的分块顺序和容量限制。上一次提交完成后才开始下一批的计时。节点封存后可在 `status.json` 查看 `largest_commit_records`（单次提交最多处理的记录数）、`catchup_commits`（超过 16,384 条的提交次数）和 `receive_peak_bytes`（接收队列峰值）。若队列接近 128 MiB，先确认共享存储写入和节点 CPU 是否能跟上持续输入。在训练期间请通过 Watch 查看进度，避免持有读锁做整库扫描。

当窗口接近容量上限时，采集器会按未确认记录和在途操作保护证据。新建滚动库按容量选用 4 到 32 KiB 的 SQLite 页。出现排队时，在原有时间和条数上限内合并相邻提交，各分块仍保留各自的序号与时间。Watch 跟读大容量滚动库时，采集器将主动回收拆成较短的事务，缩短读写互斥时间。实际空间耗尽时仍会紧急回收。每个节点采集器按需使用最多约 128 MiB 的数据库页缓存，另外还需要接收队列、压缩块等内存。它们不计入落盘容量。原有封存库可直接回放。

遇到 `Node collector stopped unexpectedly` 时，先查看对应节点的采集日志和采集进程退出码。采集异常且数据库仍可写时，写入端会额外在未封存库中标记中断，使 Watch 能在目录更新延后时识别失败。请保留原库、运行目录与启动器日志，不要自行补写封存文件。进程被强制终止或存储不可写时可能没有库内标记。

结束后，可在每个节点的 `status.json` 查看 `page_bytes`、`cache_kib`、`grouped_parts` 和 `commit_max_ms`。用 `receive_peak_bytes` 查看接收队列峰值，该值不含数据库缓存和预处理队列。只看到 `pressure_evictions` 增加，表示回收过旧数据。使用 Watch 时，另查 `unread_pressure_evictions`、`source_drops`、`late_after_cut` 和 Watch 的重建记录，才能判断是否影响了证据。若采集或分析持续落后，有限磁盘无法无限留存未读记录，排查时需同时保留状态文件与 Watch 日志。

- **运行中**　跟踪 `watch-status.json` 的 `cursor`、`committed`、`records_this_process` 和 `backlog_this_process.last_batches` 的趋势。读取游标前移不代表已经完成判定。Watch 依据本轮各节点的压缩数据量调整后续批数。节点遇锁时保留其他节点已读的完整批次，所有相关操作完成判定后才确认消费。每个分析进程仅在处理了新数据时续期。进度通知不会确认已读，其他健康进程也不能代替卡死的进程续期。
- **收尾时**　核实 `drain_complete=true`、`cursor=committed`，再看 `coverage_ok`、`coverage_issues` 和各节点 `unread_pressure_evictions`。封存时有进程退出可同时具备完整的已提交数据和 `rank_liveness` 警告。健康训练从起点跟读、无重启、无重建、无截断时，可核对下式。左边求所有节点的和，右边来自最终的 `watch-status.json`。

  ```text
  Σ(received - received_heartbeats) = records_this_process - events_since_rebuild.heartbeat
  ```

  `status.json` 的 `received` 包含每次心跳。滚动库按通信流只保留最新心跳，读写总数可能不同。该式排除心跳，不排除通信快照。没有心跳时右侧心跳数取零。旧采集器未记录 `received_heartbeats` 时不能按零推算，也不能只凭总数差额断言正常。请同时核对操作序号、完成数、流的收尾和覆盖标记。

- **持续积压时**　先给分析器留足独立 CPU 核。在有多个独立通信域和空闲核的前提下，可对照测试 `CCLD_WATCH_WORKERS=16`。该选项不改变通信通道数，也不拆开同一通信域的归因状态。若写入长期快于消费，增大滚动容量只能延长保留时间。此时应重新测算所需分析资源。请勿让多个 Watch 同时写入一个作业目录。

### 批量解码快照

在线分析、滚动增量分析和封存回放使用同一套诊断逻辑。加速模块只在分析端运行。它不改变训练库、节点采集参数、网络协议、文件格式或保留时长。仅更新分析器时无需重编 RCCL。请为新作业使用同版本的分析器和部署工具。不要在运行中的作业目录里替换模块。

在分析主机使用**实际运行分析器的 CPython**。在该版本的可写工作副本中执行一次。需要系统 C 编译器和对应的 Python 开发头文件。

```bash
cd "$CCLD_HOME"
python3 -B ccld/tools/build_snapshot.py
python3 -B -c 'from ccld.tools.decode_async_wait import _scan; assert _scan; print("CCL-D batch ready")'
```

共享同一安装目录、CPU 架构和解释器的分析进程可共用模块。不同架构或解释器请分别构建。没有编译条件时可以直接运行，模块不可导入时自动走 Python 解码。回退测试可使用不含生成文件 `ccld/tools/_snapshot_batch*.so` 的独立工作副本。

加速模块检查一批 V1 Ring 等待与进度记录。每种布局从已验证的样本建立模板，逐通道核对编号、邻居和拓扑。每次观测的计数、开始时刻、采集时刻、首个进展、窗口以及等待方向分别保留。遇到 Tree、未闭合的配对、分片、跨过保留边界或其他不满足前提的批次，使用原解码路径。损坏的记录仍由校验逻辑拒绝。保留期间的采样缺口不能通过批量解码恢复。

上线前对同一份封存数据分别回放。核对记录总数、各事件数、按通信域与操作编号排列的候选及根因、退出状态、覆盖和游标。记录输出时刻和分析用时会随机器负载变化。训练开销请用同一模型、相同通信库、相同资源的健康训练配对测量。

### 在线多通信域的并行分析

多机仍然每个训练节点启动一个 Agent，中央分析器主动拉取数据。普通在线训练可以在每台机器的 `ccld_run.py online` 命令中，在分隔符 `--` 之前追加以下选项，其他训练参数保持一致。

```bash
--analyzer-arg=--domain-workers=4 --analyzer-arg=--poll-s=0.05
```

这里的 4 是中央主机上的归因进程数。先根据 CPU 余量和同时活跃的通信域数选择，再查看积压。0.05 是此次示例的正常轮询周期，积压时立即继续拉取。单个超宽通信域仍由一个进程处理。每个进程保留它负责的通信域的全部成员、方向等待、基线和未闭合的帧。只有各节点读到本轮可见末尾，中央才复核跨域证据的两端。观察记录仍按原始次序进入中央。默认沿用单进程。可单独用 `--analyzer-arg=--decode-workers=2` 仅并行解码。两者均接受 1 到 32，不能混用，也不能替代专用 PP 分层布局的启动选项。进程变多会增加内存与调度成本。

中央主机在 Linux 上可预留一块一次拉取共用的输入区，最多 96 MiB，且不超过当时可用共享内存的一半。共享内存不可用或该批装不下时，剩余输入经本地管道传送。进程全部处理完本轮后才复用输入区。有积压时可提前拉取下一轮，当前轮判定无法使用未来记录。节点 Agent 的 `--records` 是另一项预算，按节点计算，默认 65,536 条。容量只决定可承受的突发量，生产前应检查实际流量、丢失和最慢节点的积压。

普通在线分析按操作发生时刻查找有界的主机校时历史。增大校时记录数不改变单次样本有效期或漂移上界。样本冲突、缺失或过期时保留不确定性。只有成员全部结束且该域没有证据缺口时才结算末尾的慢操作窗口。

收尾检查分析目录中的 `finished.json`、`analysis.jsonl` 最后一行 `summary` 以及 `center.log`。

- `basic_checks_ok` 应为真，`incomplete_communicators` 与 `communicators_with_gaps` 应为零。训练进程成功退出仅代表训练结束。
- 正常结束后 `CCLD_PULL_STATS` 中的 `peak_node_pending` 为轮询所见单个节点拉取后尚未读出的记录数峰值。`peak_pending` 是同一轮各节点之和。`final_pending` 应为零。这些数值无法衡量已读入但尚未判定的记录数、真实瞬时峰值或故障定位延迟。
- `overlapping_pulls` 是前一轮处理期间开始拉取的轮数。`shared_bytes` 和 `pipe_bytes` 分别是域分析进程通过共享内存和管道收到的原始字节数。`fetch_wait_s` 是主循环未被其他处理掩盖的等待时间，`dispatch_s` 和 `decision_s` 分别统计分发和处理阶段的墙钟耗时。
- 报告 `coverage_gap`、游标已经越过保留区或进程提前退出时，该段证据不完整。不能把零告警理解为全部健康。优先核实中央 CPU 和链路余量，确认有多个活跃通信域后再分配并行进程。仅扩大节点缓冲可以容忍短时突发，持续生产速度超过消费速度仍会覆盖。

### MoE 高并发下的计划槽

开启 `NCCL_CCLD_ALLTOALL_ENABLE=1` 后，保留原来的启动命令即可使用自动扩容。一个计划槽跟踪一个尚未完成核对的 RCCL 执行计划。一次交换可能拆为多个计划，多个交换也可能共用一个计划。不能用模型层数或专家数直接换算槽数。

- 可用 HSA 主机内存池时，每个启用交换观测的通信域从 32 槽起步。占用达到一半后，后台线程尝试分配下一页。旧页地址保持不变，设备完成且最后一份证据复制完毕后才可复用该槽。
- 连续低负载时，后台逐页释放空闲尾页的映射内存，默认观察 8 个心跳窗口。保留槽的元数据与事件，以便再次扩容。仍在使用、完成状态不明或已隔离的槽均不能回收。
- 正常使用无需设置 `NCCL_CCLD_EP_PLAN_SLOTS`。该值是每个通信域的上限，范围 32 到 1024，默认 1024。已有启动脚本若写死 32，会限制自动扩容。可先取消这个设置。无可用 HSA 主机内存池时，仅在注册阶段按预算尝试固定分配。
- 计划页和帧池共用进程预算 `NCCL_CCLD_PROCESS_BUDGET_BYTES`。默认不另设进程总额，设置时请填写十进制字节数。该预算覆盖申请的存储，不代表进程 RSS。滚动文件上限与此独立。
- 验收时可临时打开 `NCCL_DEBUG=INFO` 和 `NCCL_DEBUG_SUBSYS=INIT`。在通信域退出日志中查找 `CCL-D EP plans`。用 `active_max` 对照 `capacity_max`，查看 `grows`、`trims` 与 `elastic`。分配失败会计入 `failed`，申请不到槽会计入 `misses`。若出现 `p2p_plan_capacity`、映射失败或覆盖缺口，保留日志并按证据不全处理。仅凭训练完成或无告警无法证明采集完整。

跨节点上报可能乱序。分析器按同一通信域内的交换序号保留前驱边界。在前驱仍未收齐时，后继的最终结论可能延后。出现证据缺口时，请先检查覆盖情况，不要按日志行顺序推断最初的异常成员。

**入场晚到的证据要求**　先扣除前序排队，再核对接收端的实际等待。同一通信域和交换类型下，统计判定需要至少 5 个有效参考值，才能在一条样本可能偏移的情况下计算稳定的四分位上界。原生交换为该项证明单独保留至少 5 个历史位置。`--baseline-rounds=4` 仍控制普通基线，不能把最低有效样本数改成 4。缺样本时仍需等候或依靠独立的同机入场与接收端互证。若前序已经清空，且入场偏差和多数接收端等待相互印证，可以先给单次推定。重复确认仍需至少两次独立证据。`--repeats=1` 不能把同一轮的重复快照变成多次异常。

**调整建议**　同时诊断 Dense 和 MoE 时，已有 8 轮基线、2 次重复确认的作业建议先保持原设置。比较参数时，只改变一项并回放同一份数据，同时核对健康告警与实际命中的操作号。缩短挂起时限不会补回缺失的收发声明。Watch 对疑似挂起的交换检查当时的进度，后续快照仍可批量处理。

**如何看未注入的晚到**　请在完整 JSONL 中一起看 `kind`、`candidate_kind`、`global_candidate_ranks`、`entry_excess_ms` 和 `reason`。出现 `kind=undetermined` 和 `candidate_kind=S1` 时，保留成员与晚到证据，根因数组为空。不能因为没有人工注入就排除真实抖动。也不能仅凭晚到把硬件判为故障。建议用同机成员的入场时刻作交叉检查，再核对主机调度、算子初始化和设备日志。不要直接相减不同节点的本地时间。

若前驱只知道提交和完成的边界，分析器还会比较扣除共同等待后的最小额外等待与当轮观测的不确定范围。当两者无法区分时，检查 `admission_bounds` 中的上下界信息。`entry_excess_ms` 为模型估计的额外等待，键为组内成员号，不能当作实测的同机入场时间差。以下命令从完整记录中找出保留的 S1 候选。

```bash
jq -c 'select(.category == "exchange" and .candidate_kind == "S1")
  | {comm_hash, op_count, kind, global_candidate_ranks, entry_excess_ms, reason}' analysis.jsonl
```

### 可选的在线性能配置

本轮 64 卡验收在原厂和在线两组都显式设置了 `RCCL_P2P_BATCH_ENABLE=0`。若需复现，可在两组启动训练前同时设置。该开关会改变 RCCL 小消息调度，请勿只改其中一组。已有作业可保留原有选型，另外复测收发覆盖和步时。

完成基础部署后，可在每台节点使用同一套设置。先为中央分析器构建[批量解码模块](../../ccld/ALLTOALL.md#逐对端批量解码)。线上训练和原厂对照要使用相同的训练核、模型、并行方式和输入。

```bash
export NCCL_CCLD_ALLTOALL_ENABLE=1
export NCCL_CCLD_WAIT_ENABLE=1
export NCCL_CCLD_COMMON_PROBE=1
export NCCL_CCLD_EP_DEMAND_PROBE=1
export CCLD_BACKGROUND_REPORTING=1
unset NCCL_CCLD_EP_PLAN_SLOTS
```

公共探测和按需唤醒默认关闭。按需路径需要支持复用完成事件、开启公共探测并且没有单独开启 PP 端点记录。条件不满足时沿用常规轮询。需要跟踪流水线收发的任务应保留 PP 采集。后台报告选项降低辅助进程的 CPU 调度优先级，需同时检查积压。

如需固定 CPU 布局，以下 Linux 示例适用于每节点 8 个进程、每卡至少 5 个可用本地物理核、各进程设备可见顺序相同的环境。每个进程使用 4 个训练核，另留 1 个核供观测线程使用。已由平台绑核的作业请勿叠加。使用前按第 4 节设置本机地址、节点序号、共享目录、训练主机和端口。各节点替换末行的训练入口及参数。

```bash
export PYTHONPATH="$CCLD_HOME${PYTHONPATH:+:$PYTHONPATH}"
export CCLD_EP_CORES_PER_RANK=5
python3 -m ccld.tools.ep_launch node --nproc 8 --online -- \
  python3 "$KIT/ccld_run.py" online --nodes "$NNODES" --index "$I" \
    --run "$CCLD_RUN" --bind "$IP" --records 524288 \
    --analyzer-arg=--poll-s=0.05 --analyzer-arg=--baseline-scope=signature -- \
  torchrun --nnodes="$NNODES" --node-rank="$I" --nproc-per-node=8 \
    --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    --module ccld.tools.ep_launch rank -- python3 train.py
```

请把 `NNODES` 设为训练节点总数。原厂配对时在干净环境中保留两层 `ep_launch` 和相同的训练命令，去掉 `--online` 及中间的 `ccld_run.py` 命令，不加载 CCL-D 库。核数不足或拓扑校验失败时，去掉两层绑定包装，按第 4 节的常规方式启动。上例的拉取周期和缓冲容量均为示例。请核对 `CCLD_PULL_STATS` 中最终积压，并检查 `analysis.jsonl` 的通信域缺口和各操作完成数。

## 05  离线训练，滚动保留最近的通信

随附启动器默认只留最近 4096 次通信，每节点为滚动存储预留 256 MiB。默认每节点只启动一个记录进程。若需训练时自动分析滚动文件，加 --watch，见第 10–11 节。手工预加载时可按本节配置自动滚动。

### 保留现有 LD_PRELOAD 训练命令

适用于新编译的 RCCL。构建目录中需同时保留 `librccl.so.1` 和旁边的 `ccld-offline/`，训练环境应提供带 sqlite3 的 Python 3.10 或更新版本。旧库无法识别这组参数，仍可能写出全量文件。

升级时请在下次训练前更新所有节点的部署副本。CMake 配置阶段会把采集器复制到构建目录。仅更新源码目录无法更新已经部署的副本。使用原构建参数重新运行 CMake 配置，随库一并部署生成的 `ccld-offline/`。同时更新分析主机的 `ccld/` 和 `tools/ccld-deploy/`，包括 `watch_workers.py`。不要在正在采集的任务中途替换文件。

如果原脚本已经设置 `LD_PRELOAD`、`NCCL_CCLD_ENABLE=1` 和 `NCCL_CCLD_OUT_DIR`，只需保留或增加下面两行，继续使用原来的 torchrun 命令。

```bash
export NCCL_CCLD_OFFLINE_KEEP_SECONDS=600
export NCCL_CCLD_OFFLINE_MAX_MIB=256
```

- 每次训练先创建一个全新的输出目录。多机训练在启动前统一指定同一个共享路径，每台机器的本地 rank 应共用同一份 `/tmp`。使用各节点进程数相同、rank 连续分配的 torchrun。保留其自动设置的 `RANK`、`WORLD_SIZE`、`LOCAL_RANK`、`LOCAL_WORLD_SIZE`。不要在各节点分别用当前时间拼出不同路径。
- 首次启用 CCL-D 的通信组初始化时，每节点自动启动一个本地记录进程。训练应用无需管理 socket、端口或启动器。最后一个本地训练进程退出后，记录进程会排空数据并写出 `status.json`。节点或容器被强制回收可能中断收尾。
- 每节点所有 rank 和通信域共用 256 MiB 的数据库与事务日志预算。最近 600 秒是目标，空间紧张时可提前淘汰已完成操作。分析结果、普通日志和以往作业目录需另计。已有的全量文件不会被自动删除。
- 首次通信后，逐节点确认日志有 `CCL-D rolling active`，并检查 `$NCCL_CCLD_OUT_DIR/ccld-recent/rolling/node-编号/recent.sqlite`。若出现 `CCL-D ERROR` 或缺少节点文件，应检查采集状态。新库在滚动启动失败时停用该进程的采集，禁止自动切回全量文件。
- 未配置任何保留参数时，单独指定输出目录仍会生成无上限的 `.ccldbin`。使用前请清理旧的次数限制和其他同名配置。直接预加载也接受 `CCLD_OFFLINE_*`，同名参数两种前缀的值必须一致。在线训练继续只使用节点 socket。

训练结束后在干净终端执行一次回放。将下列路径替换为本次实际路径。正常结束时检查每个节点的 `status.json`。缺失时请参阅[异常退出恢复步骤](#训练异常退出后保留已提交的证据)。重点关注 `source_drops`、`unfinished_streams`、`rank_stream_losses` 和 `pressure_evictions`。

```bash
export CCLD_HOME=/shared/apps/CCL-D
export CCLD_RUN=/shared/results/本次训练/bin/ccld-recent
python3 "$CCLD_HOME/tools/ccld-deploy/deploy.py" replay
```

结果位于 `$CCLD_RUN/analysis.jsonl`。直接预加载只负责滚动采集。需要在训练期间查看已提交的批次时，可另开终端运行 `python3 "$CCLD_HOME/tools/ccld-deploy/follow.py" "$CCLD_RUN"`。需要自动启动常驻分析和未读批次保护时，用下方的 `offline --watch` 方式。

### 1   使用启动器时选择保留范围

```bash
export CCLD_RUN="$PWD/ccld-recent-$(date +%Y%m%d-%H%M%S)"
export CCLD_OFFLINE_KEEP_OPS=4096
export CCLD_OFFLINE_KEEP_SECONDS=0
export CCLD_OFFLINE_MAX_MIB=256
python3 "$KIT/ccld_run.py" offline -- bash train_node.sh
```
双机使用第 4 节的节点参数，将 online 换成 offline 并移除 --save-bin 和 --bind。所有节点配置相同。若仅按时间保留，设置 KEEP_OPS 为 0、KEEP_SECONDS 为正数。实际变量需带完整前缀。

| 控制范围 | 规则 |
| --- | --- |
| 最近 N 次 | 按每个通信组内各 Rank 的操作编号保留最近 N 次。一次通信可以包含多条快照。N 不等于训练步数。 |
| 最近 T 秒 | 以节点收到一批记录的本地单调时间为准，分批回收。若同时限次数和时间，回放取两者交集。 |
| 每节点预算 | 全部 Rank 与通信组合用同一预算。为事务日志预留空间。接近容量上限时优先淘汰已结束的旧操作，实际窗口可能缩短。 |

### 2   训练结束后回放一次

```bash
python3 "$KIT/deploy.py" status
python3 "$KIT/deploy.py" replay
cat "$CCLD_RUN/retention.json"
```
输出 analysis.jsonl 和 replay.log。retention.json 按组列出首尾操作编号、保留次数、完成次数和组内 Rank 0 的实际跨度。rolling/node-编号/ 下是 recent.sqlite 与 status.json。不要用普通二进制解码器直接读取数据库。

**只有部分通信组完整时如何复核**

先执行默认回放。若所有成员均已提交一次集合通信，签名冲突可以在获得完成记录前确定。此时即便有 H2 结果，未收齐的完成记录仍会导致覆盖不完整，可从 `retention.json` 的 `first_incomplete` 查看该组首次未收齐完成记录的操作号。若已有的封存清单报告成员未结束或操作序号有歧义，默认回放会拒绝自动定责。保留本次作业目录和全部节点的原始文件。确认训练已经停止、各节点采集器已写出 `status.json` 后，可在原目录单独复核完整通信组。

```bash
python3 "$KIT/deploy.py" replay -- --complete-domains
```

此命令仅适用于具有批次和封存信息的滚动库。它检查节点清单、数据库完整性、成员注册和结束记录，再按通信组核对共同保留区间内的集合通信序号、逐成员入场和完成记录。缺失成员、记录流中断或记录不完整的组会被跳过。若节点文件缺失、库损坏或封存信息矛盾，无法可靠界定影响范围，会拒绝回放。训练仍在运行时请用第 10 节的常驻分析器。

- `analysis-complete-domains.jsonl` 保存可复核的结果和缺口提示，`replay-complete-domains.log` 保存回放日志。两者与默认回放的输出分开。
- 能完成分组检查时，`retention-complete-domains.json` 列出各通信组的范围及跳过原因。若有缺口，回放返回码为 2，即使另一个完整组已经定位到了异常。缺口记录的 `roots` 为空，不得用缺席成员补填。
- 回放只覆盖仍共同保留的历史。时间或空间限制已经淘汰的记录不会被恢复。复核请沿用原分析参数，避免把重新学习基线产生的差异当作新的故障。

### 3   确实需要全量原始文件时

```bash
export CCLD_RUN="$PWD/ccld-full-$(date +%Y%m%d-%H%M%S)"
python3 "$KIT/ccld_run.py" offline --full-trace -- bash train_node.sh
python3 "$KIT/deploy.py" replay
```
明确指定 --full-trace 后，各进程直接在 traces/node-编号/ 下写 .ccldbin，磁盘占用会随训练增长。此方式建议只用于短时复现。

> 使用启动器时设置 `CCLD_OFFLINE_*`。启动器会打印生效的策略。请勿在被启动的训练脚本中重设预加载库、输出目录或清除节点 socket。

## 06  分角色部署，独立 CPU 主机分析

需要把分析器放到独立主机，或没有共享目录时，可直接使用仓库命令。以下与自动启动二选一。各端先按第 2 节设置环境。示例为两台训练节点与一台分析主机。

### 1   每台训练节点启动一个 Agent

为本作业生成一次 32 字节随机令牌，例如在受控终端执行 openssl rand -hex 32。用作业的私密配置将同一值注入各 Agent 和分析器的 CCLD_PULL_TOKEN。不要将其写入公开脚本、日志或命令行。
```bash
# 在节点 A 执行，节点 B 替换为本机内网地址
export TRAIN_NODE_ADDR=10.20.0.11
SOCK_DIR="$(mktemp -d /tmp/ccld.XXXXXXXX)"
export NCCL_CCLD_NODE_SOCKET="$SOCK_DIR/ccld.sock"
printf '%s\n' "$NCCL_CCLD_NODE_SOCKET"
python3 -u -m ccld.tools.live_transport \
  --socket "$NCCL_CCLD_NODE_SOCKET" --bind "$TRAIN_NODE_ADDR" --port 0 --records 65536
```
保持这个终端运行。记下本机打印的路径供本机训练使用。把 CCLD_NODE_READY 后的 IP:端口交给分析器。每个 Agent 的端口可能不同。

### 2   分析主机启动一个中央分析器

```bash
# 替换成两个 Agent 实际打印的地址。单机只保留一个 --node
python3 -u -m ccld.analyzer.live \
  --node 10.20.0.11:41001 --node 10.20.0.12:41002 \
  --baseline-ms 1 --baseline-scope signature --poll-s 0.2 \
  > analysis.jsonl 2> center.log
```
在新目录运行，等待 center.log 出现 CCLD_ANALYZER_READY。在专用或受控作业内网中部署，只允许分析主机访问 Agent 端口。令牌用于认证，传输未启用 TLS。

### 3   各训练节点在另一终端启动原任务

```bash
(
  unset NCCL_CCLD_OUT_DIR CCLD_PULL_TOKEN
  export NCCL_CCLD_NODE_SOCKET=/tmp/ccld.XXXXXXXX/ccld.sock
  export NCCL_CCLD_ENABLE=1 NCCL_CCLD_MODE=1 NCCL_CCLD_COUNT_MODE=1
  export LD_LIBRARY_PATH="$(dirname "$CCLD_LIB")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export LD_PRELOAD="$CCLD_LIB${LD_PRELOAD:+:$LD_PRELOAD}"
  bash train_node.sh
)
```
替换为步骤 1 中本机实际路径。全部训练结束后，先在中央分析器终端按 Ctrl+C，等待输出 summary 并退出，再逐个停止本作业的 Agent。请勿提前关闭 Agent。

## 07  验收与阅读诊断结果

按“训练成功、采集完整、诊断有依据”的顺序检查。健康训练可能没有故障行，短任务也可能来不及完成基线学习。

### 1   先检查在线运行是否完整

```bash
cat "$CCLD_RUN/finished.json"
tail -n 1 "$CCLD_RUN/analysis.jsonl"
grep -E 'CCLD_SOURCE_DROP|CCLD_STREAM_LOST' "$CCLD_RUN"/agent-*.log
```
自动模式应看到所有 training_exit_codes 为 0 且 basic_checks_ok 为 true。在线末行需核对 summary 中的 nodes 和训练节点数。events 应有 comm_init 和 complete，incomplete_communicators 与 communicators_with_gaps 均应为 0。再核对预期 Rank 是否齐全。
全量离线只检查各节点有非空文件。滚动离线请再检查第 9 节的范围和缺口。不要只凭训练返回码或文件大小判断诊断是否完整。

### 2   一份完整结果，三种阅读方式

```bash
A="$CCLD_RUN/analysis.jsonl"
python3 -m ccld.analyzer.results "$A" --summary-only > "$CCLD_RUN/brief.jsonl"
python3 -m ccld.analyzer.results "$A" --group-summary > "$CCLD_RUN/groups.jsonl"
python3 -m ccld.analyzer.results "$A" --report > "$CCLD_RUN/report.txt"
```
brief 去掉中间判定，保留未决结果与覆盖缺口。groups 按通信组、操作特征与判定类型等汇总。report 首行给出结论，后续列出证据。使用不同的输出文件，保留原结果。

### 3   找到正确的训练 Rank

| 字段 | 怎么读 |
| --- | --- |
| comm_hash / op_count | 通信组标识与组内操作编号。先核实是否为目标操作。 |
| roots / global_roots | 前者是通信组内编号，后者是作业全局编号。组内 Rank 和本机卡号可能完全不同。 |
| rank_mapping_status | verified 表示组内映射完整且一致。unresolved 或 conflict 时勿猜测全局编号。 |
| kind / provisional | S1 晚入场，S2 通信变慢，S3 混合。H1 未入场，H2 通信参数签名不一致，H3 进度停滞。provisional 表示暂定。 |

> 假设组内顺序对应全局 [1, 3, 5, 7]，则 roots 为 [0, 2] 时 global_roots 为 [1, 5]。空列表表示无可发布的根因，null 表示映射不可用。推定另有 `inferred` 标记，`detected` 可含推定信息。

### 4   区分候选、确认和恢复

- 一次操作由 `comm_hash` 和 `op_count` 标识。先确认全局映射，再逐操作看集合。轮换晚到时每次命中的 Rank 可以不同，切勿把整段时间内出现过的人合并成一次多人故障。
- `detected` 和 `undetermined` 保留信号或候选。`provisional=true` 表示暂定，只看 `kind` 会把暂定 H1 当成确认。恢复时看 `resolved` 的 `verified_condition`、`confirmed_kind` 和 `global_late_entry_ranks`。多人未入场只能证明等待在发生，不能据此将每个人都定为独立故障源。
- S3 需分别核实 `global_compute_roots` 和 `global_communication_roots`。计算侧表示有额外入场延迟，不能直接推断硬件或算子故障。`confirmed_at_op` 表示在哪一次操作获得足够证据，根因仍对应原 `op_count`。`corroborates_op` 指向得到后续支持的早先操作，后续观察自身仍可能未定。若 `evidence_scope=ordered_subset`，候选仅供排查。另列的 `local_entry_outliers` 是同机观察到的额外入场间隔，不能据此认定它们在全组最迟入场。
- 单看训练退出码不能确认诊断完整。四机任务需检查四份 `rolling/node-*/status.json`。常驻模式下应核对 `finished.json` 的 `basic_checks_ok`、`watch.state=finished`、`watch.coverage_ok` 和各节点 `watch_head` 与 `watch.cursor`。若有未读淘汰、缺口或采集器退出，先保留现场并核查受影响的通信组。已确认读过的旧记录可能按预算回收，常驻结果和事后可回放范围因此可能不同。
- `rank_exit` 需要进程退出证据。仅有数据中断时，先查采集器状态和同机其他 Rank 的后续等待记录。进程异常终止的作业可以同时出现局部退出定位和作业覆盖不完整。

### 5   区分已确认的输入、通信根因与暂定提示

按作业、`comm_hash` 和 `op_count` 对齐同一操作。先核对 `rank_mapping_status=verified`，再读全局 Rank。下列字段可帮助分清结论范围。

| 证据 | 可以据此判断 |
| --- | --- |
| `global_confirmed_input_ranks` | 在输入阶段有独立证据的成员。通信服务仍未确认时，整次操作可以没有正式根因。 |
| `global_late_entry_ranks` 与 `global_communication_candidates` | Tree 里可能既有晚到者，又有其他分支的通信候选。保留两个集合等待核查。 |
| `global_roots` 及正式类型 | 核实暂定标记、恢复记录与最终确认，再统计故障。输入证据和流观察不另外计票。 |
| `state=pending` | 可选运维视图里首次出现的未定停滞。后续可能恢复。请勿据此隔离节点。 |

在 `online` 的命令分隔符 `--` 前增加 `--analyzer-arg=--incident-jsonl="$CCLD_RUN/incidents.jsonl"`，可另存合并重复待定提示的运维视图。文件须尚不存在。主文件 `analysis.jsonl` 保留原始决定。两份文件的磁盘空间均单独管理。

## 08  运行参数、排查与回退

首次使用保留原训练参数。先确认 Rank 数据进入了分析器，再判断诊断窗口和故障类型是否匹配。建议在相同训练配置下比较接入前后的稳定步时。

### 影响诊断的四项参数

| 参数 | 含义 |
| --- | --- |
| --poll-s 0.2 | 在线分析器正常追平后约隔 0.2 秒再拉取。积压时连续读取。它不决定设备采样频率。 |
| --baseline-ms 1 | 基线输入，单位为毫秒。示例按 signature 分别学习，不代表超过 1 毫秒就告警。 |
| --window-s 60 | 默认慢故障窗口为 60 秒，默认倍率为 4，通常需 2 次符合条件的检测及定位证据。 |
| --hang-s 300 | 默认 Hang 判定时间为 300 秒。短任务的测试时间需覆盖相应条件。 |

在线传参示例为在训练命令的分隔符 -- 之前加入 --analyzer-arg=--poll-s=0.1。离线传参示例为 python3 "$KIT/deploy.py" replay -- --baseline-skip 20。调整前记录配置并先做健康对照。

### 高频问题

| 现象 | 处理建议 |
| --- | --- |
| Agent 未就绪 | 检查绑定 IP 属于本机、端口可用、作业目录为当前用户私有。多机必须使用同一新目录且节点编号唯一。 |
| 分析器连不上 | 检查节点 0 至每个 Agent 的 TCP 路径、实际端口和令牌。容器需支持相应网络访问。 |
| 就绪后无事件 | 核实实际训练子进程加载的库与 Socket 路径。容器需共享该本地目录和用户身份。检查原脚本是否覆盖了环境变量。 |
| 有掉点或 .partial | 检查磁盘、CPU 和拉取积压。启动包默认缓存 65536 条，仓库原生 Agent 默认 16384 条。可用 --records 调整。 |
| 没有全局 Rank | 确保创建通信组前有正确的 RANK 与 WORLD_SIZE。torchrun 会在每个子进程中设置，勿在节点上统一写死。 |

### 核对进程加载和退出

```bash
# RANK_PID 取某个正在运行的训练子进程 PID
awk '/librccl[.]so/{print $NF}' "/proc/$RANK_PID/maps" | sort -u
```
应只看到期望的库。使用原生方式时，在线只设 NCCL_CCLD_NODE_SOCKET，离线只设 NCCL_CCLD_OUT_DIR。两种模式均为 NCCL_CCLD_MODE=1。若两项同时设置，非空输出目录优先。

> 回退时让本次作业有序结束，在干净终端恢复原训练命令即可。提交排障材料时保留版本、节点数、最后一条汇总和脱敏日志，移除令牌及业务数据。

## 09  怎样选择保留范围和复核证据

先明确需要追溯哪些异常，再看实际能留多久。次数适合复核特定操作，时间适合排查近期异常。实际能看到多久还受写入速率和磁盘预算限制。

### 1   按排障目标设置时间或次数

```bash
# 仅按时间，示例为最近 10 分钟。预算不足时会缩短
unset CCLD_OFFLINE_KEEP_OPS
export CCLD_OFFLINE_KEEP_SECONDS=600
export CCLD_OFFLINE_MAX_MIB=512
```
按第 5 节启动一次新的短任务并回放。用 retention.json 的 operations 除以 rank0_span_s 估算每秒通信次数。实测某组每步 21 次通信，640 次仅覆盖约 0.76 秒。若要保留 10 分钟，应优先用时间限制，在代表性负载下复核空间是否足够。

### 2   核对窗口是否真的覆盖了目标

| 检查项 | 含义与下一步 |
| --- | --- |
| expired_through | 回放时先将同组各 Rank 已淘汰的前缀对齐。该编号之前及本次操作已排除，不能据此认定有人未入场。 |
| pressure_evictions | 大于 0 表示预算压缩了历史范围。按需加大每节点预算，或缩短目标时间。文件可能维持高水位并复用空页。 |
| baseline_warning | 可用历史较短，动态基线或重复检测可能不足。保留更长历史并核对同类操作样本数。 |
| source_drops | 源端发生跳采。检查采集负载和数据覆盖，缺失记录无法通过压缩或扩大回放窗口补回。 |

### 3   对比在线诊断与离线原始记录

第一行用于回放 --save-bin 在线副本，生成 replayed.jsonl 并保留在线结果。第二行用于滚动离线库，导出二进制到全新目录。按模式二选一。
```bash
python3 "$KIT/deploy.py" replay
python3 "$KIT/rolling.py" export "$CCLD_RUN/export-01" > "$CCLD_RUN/export-01.jsonl"
```
在线副本按节点合并，默认上限为每节点 1024 MiB，--bin-mib 可调整。达到上限会保留 .partial 并停止复制。仅用于短期核验。导出文件和外部日志单独占用空间。

> 滚动模式保留注册与映射、入场、进度、方向性等待、结束状态和最新心跳。在途操作会暂缓回收。预算无法容纳关键记录、发生中断或缺少成员时，先检查完整性。窗口外历史会淘汰，回放会重新学习基线。

## 10  边训练边分析滚动文件

### Watch 遇到文件锁时如何处理

常驻 Watch 读取滚动库时，若遇到短时事务锁或 SQLite 读锁冲突，会退避重试。持续竞争超过 5 秒也可继续等待。保留同一进程即可，不要重启训练，也不要删除锁文件。

1. 若日志显示 `CCLD_WATCH_WAITING`，查看运行目录的 `watch-status.json`。在运行中，`state=waiting_for_lock` 表示仍在等待，`reader_load.waiting_on` 给出受阻来源。此时不能把旧结果视为已追上训练。
2. 受阻批次不会提前推进分析游标和回收确认。锁释放后检查 `CCLD_WATCH_RESUMED`、游标推进、`last_caught_up` 和 `coverage_ok`。结束时检查 `state=finished`、各来源的 `cursor` 与 `committed` 一致，并核对 `watch.jsonl`。
3. Watch 仍为单实例。第二个 Watch 争用作业锁、数据库损坏、I/O 错误和一次性回放失败仍会报告错误。若等待超出滚动保留能力且记录已被淘汰，会报告覆盖缺口。等待重试不能恢复已经删除的证据。

### 常驻模式的使用

在原离线命令上加 `--watch`。每台训练机写入一个滚动库，节点 0 启动一个常驻分析器，从共享目录读取已提交的新批次。训练进程无需配置 CCL-D 的 TCP 地址。直接预加载时，也可以另开终端启动 `follow.py`。同一作业只运行一个常驻分析器。

**分析 CPU 的使用。** 默认单节点串行处理。多节点按通信组分配 CPU 工作进程，自动数量取节点数的两倍、分析器可用 CPU 数的四分之一向下取整和 8 中的最小值，至少为 1。需要限制 CPU 使用时，可在启动常驻分析器之前设置环境变量，例如 `export CCLD_WATCH_WORKERS=2`。可设为 1 至 32 的整数，1 表示由主进程串行分析。恢复默认值用 `unset CCLD_WATCH_WORKERS`。此选项适用于滚动常驻分析和下文的独立并行回放。`deploy.py replay` 和 TCP 在线分析不受影响。

每个通信组的全部成员由同一个进程按原顺序处理。不同组的输出行先后可能改变，请用 `comm_hash` 和 `op_count` 对照。若主要负载集中在一个通信组，增加工作进程的收益有限。工作进程共享同一个分析入口和一份结果文件。任一工作进程未成功处理，本批次不会被确认为已完成。

### 1   单机直接启动

```bash
# 先按第 2 节设置 KIT、CCLD_HOME、CCLD_LIB 和 PYTHONPATH
export CCLD_RUN="$PWD/ccld-watch-$(date +%Y%m%d-%H%M%S)-$$"
unset CCLD_OFFLINE_KEEP_OPS
export CCLD_OFFLINE_KEEP_SECONDS=600
export CCLD_OFFLINE_MAX_MIB=512
python3 "$KIT/ccld_run.py" offline --watch -- bash train_node.sh
```
此示例希望保留最近 10 分钟，按每节点 512 MiB 规划滚动存储。容量紧张时历史会缩短。未读批次可在预算内暂时超过目标时间，追平后再回收。结果文件和日志另占空间。

### 2   多机使用同一目录

保留上面的保留策略，在已有 Slurm 分配中按每节点一个启动器执行。下面是双机示例。Slurm 可能重排节点。请核对 MASTER_ADDR 对应 node-ready-0.json 中的主机。
```bash
export CCLD_RUN="/shared/jobs/$USER/ccld-${SLURM_JOB_ID}-$(date +%s)"
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --export=ALL \
  bash -c 'exec python3 "$KIT/ccld_run.py" offline --watch \
    --nodes 2 --index "$SLURM_NODEID" -- bash train_node.sh'
```
多机要求共享目录支持跨节点 SQLite 文件锁、独占锁、缓存一致性和原子重命名。若只有节点本地盘，或文件锁未经确认，请使用第 4 节的 TCP 在线模式。切勿关闭数据库锁。

### 3   查看结果

```bash
# 在另一终端设置相同的 KIT、CCLD_HOME、PYTHONPATH 和 CCLD_RUN
python3 "$KIT/deploy.py" status
tail -f "$CCLD_RUN/watch.jsonl"
```
按 Ctrl+C 退出查看。仅在映射 verified 时采用 global_roots。S1 指通信晚入场。若 entry_gap_is_lower_bound 为真，入场差为下界。

> 每次训练使用新的作业目录。请使用同一分支配套的分析器和完整工具目录，包括 `watch_workers.py`。常驻分析要求具有事务锁及批次信息的滚动库，无法直接分析原生 .ccldbin。请勿与 online 或 --full-trace 同开。

## 11  判断是否追平与处理中断

训练成功和证据完整要分别核对。空结果可能表示尚在学习基线、未达到重复确认次数、采集不完整，或尚未发现异常。

### 1   看进度和覆盖

```bash
cat "$CCLD_RUN/watch-status.json"
cat "$CCLD_RUN/finished.json"
```

| 检查项 | 含义与操作 |
| --- | --- |
| state | watching 表示运行中。rebuilding 或 resyncing 表示重建。结束后应为 finished。 |
| committed / read_cursor | 按节点排列的批次号。前者是最近看到的数据库提交位置，后者是读取位置。差值持续扩大时检查共享盘性能和分析 CPU。 |
| evaluated_cursor | 已完成本轮分析的批次位置。部分操作仍可能在等待其他成员，暂时没有可定责结果。 |
| cursor | 检查点已确认的位置。只有批次完成分析且新增输出写入磁盘后才推进。重建期间保留上次确认位置。这也是自动常驻模式下采集器回收数据所依据的游标。 |
| gapped_domains | 已知存在覆盖问题的通信组。无法归到具体组的缺口另见 watch.jsonl，因此还须检查 coverage_ok。 |
| coverage_ok | 出现 false 或 coverage_gap 时存在证据风险。缺口不构成任何 Rank 的定责证据。 |
| updated_ns | 运行期间应持续更新。长时间无变化时检查 watch.log、各节点采集日志和进程状态。 |
| reader_ack | 各节点的 status.json 显示已确认批次。delayed_trims 记录为保护未读数据而暂缓清理的次数。 |

出现 `pressure_evictions` 表示为满足节点容量预算，部分旧操作被提前回收。自动常驻模式优先回收已确认的历史。若硬容量限制迫使回收尚未确认的数据，`unread_pressure_evictions` 会增加，请检查覆盖缺口和实际保留范围。普通滚动采集没有读者确认机制，即便该计数为零，也需检查保留区间。

### 2   中断后恢复

训练期间，自动启动器若发现常驻分析器被 SIGKILL 终止，会尝试重启一次。手动停止或遇到损坏数据时请检查日志，确认旧进程已退出后，用原目录恢复。
```bash
python3 "$KIT/follow.py" "$CCLD_RUN"
```
手动接入普通滚动任务时，未读数据没有自动保护。恢复时，使用仍保留的历史重新建立基线和未完成操作状态。已确认的旧结果不会重新推送。若未读记录被回收，输出覆盖缺口，从仍共同可见的范围重建。旧历史丢失后无法保证与连续运行完全一致。

跨节点写入速度不一致时，常驻分析器根据最早未收齐的通信操作，优先读取仍缺成员的节点。领先节点的未读批次暂留在它的滚动数据库里，不会提前确认已读。训练无需等待分析器。排查延迟时，可逐节点比较 `watch-status.json` 的 `cursor` 与 `committed`，并检查 `rolling/node-*/status.json` 中的 `source_drops` 和 `pressure_evictions`。游标短时落后并不代表数据丢失。若未读记录因硬容量限制被回收，或来源本身丢失数据，仍按覆盖缺口处理。收尾时还须核对 `coverage_ok`，仅凭游标追平不能证明每次操作都已完成成员匹配。

在独立终端按 Ctrl+C 主动停止 `follow.py` 时，分析器保存检查点，状态为 `stopped`，退出码为 130。此时训练可以继续，未读历史仍受容量限制。请勿在训练所在终端按 Ctrl+C 来停止分析器。停止查看 `tail -f` 只影响显示。

### 3   训练后复核

自动启动器会尽量保留训练程序的退出码。训练成功后，请单独确认 `finished.json` 中各项 `training_exit_codes` 为 0、`basic_checks_ok` 为 true。常驻分析还需确认 `watch-status.json` 的 `state=finished`、`coverage_ok=true` 且各节点 `cursor` 追平 `committed`。直接预加载时没有启动器的 `finished.json`，请查看各节点 `status.json` 和实际使用的分析器结果。

- **正常结束或有意退出**。正常训练请让所有进程关闭通信组。进程有意提前退出、框架清理不完全和意外中断都可能导致记录流提前结束。单凭断开连接或缺失记录无法认定进程故障。核对作业退出原因、`rank_stream_losses`、`unfinished_streams` 和 `source_drops`。只有具备进程退出证据及仍有对端在等待等佐证时，才可能报告 `rank_exit`。报告无法判断退出是否出于人为安排。
- **有结果但覆盖不完整**。若只能确认某通信组存在缺口，常驻分析会保留其他组的有效结果，已出具的早期结果需结合缺口位置复核。`finished` 表示处理已结束。若 `coverage_ok=false`，独立运行的 `follow.py` 仍返回 2。若为 `error`，先查看 `watch.log` 或终端错误，保留原库和输出，检查损坏或缺失的记录。
- **复核结果**。按第 5 节使用相同参数回放。`analysis.jsonl` 仅反映当前共同保留区间，`watch.jsonl` 可以包含更早的诊断。常驻分析已确认的 Hang 在恢复后仍可保留。

> 默认约每 0.2 秒检查新增批次。它不决定故障阈值或端到端延迟。保留时间需覆盖现场排查需求。请勿在作业运行中截断 watch.jsonl、复制活动数据库或清理作业目录。

## 跨机 AllReduce 的慢故障复核

如果需要区分 Ring 的通信停顿与混合延迟，在每个训练节点开启方向性计数，并把分析选项放到训练命令前。沿用多机示例中同一个作业目录、节点序号和训练启动脚本。

```bash
export NCCL_CCLD_WAIT_ENABLE=1
python3 "$KIT/ccld_run.py" online --nodes "$N" --index "$I" --run "$CCLD_RUN" \
  --analyzer-arg=--baseline-scope=signature --analyzer-arg=--ring-wait-phases \
  -- bash train_node.sh
```

其中 `N` 为训练节点总数，`I` 从 0 开始。启动前按第 4 节设置本机网络地址。滚动离线常驻分析可将 `online` 换成 `offline --watch`，并按第 5 节设置保留范围。按操作签名分别学习基线，保留原有的预热、窗口和重复确认设置。方向性计数需要训练进程在采集时打开。已有日志缺少这类证据时，回放无法补采。

- **S1**。Tree 多成员晚入场先在同一次操作中检查。每个晚到者都要能找到同机已等待的成员，还要排除前一操作的排队影响。证据不足时不能将候选当作根因。Ring 中连续排队的操作若没有足够的新增入场延迟，也不会重复计票。
- **S2 / S3**。跨机 Ring 的一条补充路径要求全组耗时显著变长，并在至少三个不同分析窗口看到一致的等待方向。用户配置的确认次数更高时采用更高值。若另一个成员还反复出现独立的入场延迟，会分开输出计算侧和通信侧的编号。通信侧可能受设备流前置工作影响，不能凭此认定网卡损坏。
- **核对结果**。先看 `finished.json` 和覆盖状态，再按 `comm_hash`、`op_count` 核对同一次操作。仅在 `rank_mapping_status=verified` 时使用 `global_roots`。完整结果中的 `supporting_ops` 最多列出最近 16 个支持判断的操作号。持续告警每个窗口至多选一个代表操作。另有 `group=ring-operation` 的单次证据记录，分别核验入场、进度和两侧邻居的等待。同一窗口可以保留多次有足够证据的操作。这类记录的 `kind=detected`，用候选字段给出全局编号，不增加持续告警的票数。快照不足时可能没有单次证据记录。
- **Hang**。多人缺席后只剩一人时，要等后入场的成员也观测到完整的超时等待，才把剩余成员报告为 H1。带轮询信息或已有心跳的成员若有同机等待者，在线及常驻滚动分析会核对缺席者的心跳。心跳要覆盖同机等待者的超时点且仍未进入这次操作，才报告暂定 H1。等待证据期间输出候选，可能多等一个心跳周期及传输时间。心跳中断时可能一直停留在候选状态，明确的进程退出由独立路径处理。无同机见证者或不带轮询信息和心跳的旧记录沿用暂定语义。部分成员先完成不足以判为 H2，还要核对调用参数。常驻分析器已报出的 Hang 恢复后会保留恢复记录，同一次操作不再计入慢故障的重复确认。

## 12  无损 Compact 归档与核验

日常长训使用 offline 或 offline --watch。需要长期保留完整原始证据时，可将已经写完的 .ccldbin 压缩成 .ccldt，再逐文件核验。

### 1   先看文件名，选择对应操作

- recent.sqlite 是滚动窗口。写入时只去掉定长记录尾部的零字节，保存长度后压缩，读回补零。保留范围内的 Ring 和 Tree 通道字段不受影响。时间、次数和节点预算仍会淘汰旧记录。按第 5 或第 10 节直接分析，勿交给 pack。
- .ccldbin 是原始记录。offline --full-trace 和 online --save-bin 可生成这种文件。转存前先确认写入结束。压缩归档会持续占用磁盘，长期运行请优先使用滚动窗口。
- .ccldt 是独立归档。新版 Compact 逐块压缩完整记录，保留每个通道的编号、树父节点、原有计数和方向等待等已采集证据。CCLD_TRACE_SLOW_MS 不再决定丢弃哪些字段。

### 2   逐文件归档并比对原始记录

更新归档端及回放端的同分支 Python 代码，重启旧归档进程。同一原生版本无需为这项修改重新编译 RCCL。先设置第 2 节的环境，替换 SRC。DST 必须是原始目录之外的新目录。以下示例适用于 Bash。

```bash
set -euo pipefail
export CCLD_TRACE_STORAGE_MODE=compact CCLD_TRACE_COMPRESSION=zlib
SRC=/data/job-01/traces
DST=/data/job-01/archive
mkdir "$DST"
find "$SRC" -type f -name '*.ccldbin' -print0 > "$DST/inputs.list"
test -s "$DST/inputs.list"
i=0
while IFS= read -r -d '' f; do
  i=$((i+1))
  python3 -m ccld.tools.trace_agent pack "$f" "$DST/$i"
  python3 -m ccld.tools.trace_agent verify "$f" "$DST/$i"
done < "$DST/inputs.list"
python3 -m ccld.analyzer.ccld_analyze "$DST" \
  --baseline-ms 1 --baseline-scope signature --flush-last-window > "$DST/analysis.jsonl"
```

示例的 1 ms 为初始基线。正式对比要沿用原分析参数。每个文件应打印 CCLD_TRACE_VERIFIED 及记录数。任何文件失败都应保留原件并排查。zlib 无需额外依赖。改用 zstd 时，读写两端都需安装 zstandard。回放应包含同次训练全部相关节点的文件，勿混入原件或其他运行的归档。

### 3   如何处理旧归档

出现 Legacy Compact summary 表示旧文件部分操作只存了摘要。可读出已有信息，无法据此恢复缺失的通道或树结构。若有原始文件，请重新归档。只有旧摘要时，应注明证据不完整。

> 逐字节校验通过只说明归档与原件一致。判断故障是否命中还要对齐通信组、操作序号、全局 Rank 和注入轮次。候选与确认结果应分开统计。

### 滚动常驻模式的回收与异常退出

- `watch-status.json` 是恢复与验收依据。只有结果已同步且进度已发布，分析器才更新同目录的 `watch.ack`。该文件按节点保存定长确认信息，由采集器在后台读取，禁止手动编辑。读不到、校验失败、来自其他运行、越界或回退的确认都不会推进回收。旧版与新版部署工具请成套更新。
- 持续存储压力超过预算时，检查 `unread_pressure_evictions`、`source_drops`、`coverage_ok` 和 `gapped_domains`。已确认回收不代表原始证据可无限期回放。数据库本身的写入或共享文件系统不可用仍会影响采集。
- `rank_exit` 表示经证实的进程退出影响了集合通信。退出前有未写出的尾部记录时，只有其余成员在同一通信域连续完成、随后出现同机成员在退出后的等待快照，才可跨过这段记录。此时 `first_unconfirmed_op` 标明最早未获完整记录的操作，`completed_by_survivors_through` 是其余成员完成的末次操作，`op_count` 是实际观察到受阻的操作。缺失记录仍然计入覆盖风险，不能用作健康基线或 H1 定责。
- 当 `evidence_scope=repeated_directional_wait` 时，连续独立调用中有同方向等待，扣除前驱重叠后的最短服务时间也偏离健康历史，但未越过整次通信告警门槛。可通过 `global_communication_candidates` 和 `supporting_ops` 排查。该记录不参与正式定责或其他告警投票。
- Ring AllReduce 开启 `--ring-wait-phases` 和动态基线后，`evidence_scope=post_ready_service` 表示全员输入就绪后，前驱仍在等额度、后继仍在等数据。同一发送方至少连续三次通过同一种复核，才独立确认持续弱 S2。时长复核用就绪后服务时间的下界，对照健康时从最后提交到最早完成的时长上界。开启 `--single-operation-proof` 时还可用就绪后的双侧等待增量，对照同拓扑历史峰值与本次其他发送方的整次等待上界。两种复核分别使用原慢速倍率，票数不混用。`supporting_ops` 列出依据，`confirmed_prior_ops` 列出本次追认的操作，请勿重复计数。
- `input_origin=stream_backlog` 表示对端已在等待时，本地提交流还未就绪。若只掌握本地边界，`common_service_upper_ms` 给出共同通信阶段的时长上界。上界在健康范围内时，该次排队不参与通信故障确认。仅凭排队不能认定某个计算核故障。
- 当 `evidence_scope=local_admission_skew` 时，重复出现的入场偏差仍在整次通信告警门槛内。若 `rank_mapping_status=verified`，请用 `global_compute_candidates` 和 `supporting_ops` 核对对应的训练进程和调用。当多次独立证据支持同一参与者时，输出推定根因并保留候选依据。
- 混合异常下，某个 Rank 在本机上一操作结束后长时间未提交，仍有可能早于其他节点入场。`local_entry_outliers` 仅供排查。仅当确有晚到和独立通信停滞的证据时，才可确认相应调用的混合异常。若出现 `confirmed_at_op`，它是补足证据的调用号，`op_count` 才是发生故障的调用号。

## Ring 混合故障的证据范围

同一次集合通信可能有两处延迟。一个 Rank 在提供输入前出现独立的空闲间隔，另一个 Rank 的发送方向在全员入场后仍有持续等待。仅看全组里谁最后入场，会漏掉已经让直连后继等待、但自己并非最后入场的成员。

- 重新编译并加载同一版本的 RCCL，配套使用仓库内的分析器。保留 Ring 等待采集和分析器的 `--ring-wait-phases` 选项。无需增加环境变量或缩短快照周期。
- 在 `kind=S3` 的正式结果中，`global_compute_roots` 给出提供输入前产生延迟的成员，`global_communication_roots` 给出发送侧证据指向的成员。使用全局编号前请核对 `rank_mapping_status=verified`。输入延迟可能发生在框架调度或计算阶段，仅凭这条记录无法区分具体算子。
- `evidence_scope=direct_ring_dependency` 表示同机直连后继已在对应通道等待输入，且等待早于该成员提交当前通信。分析器还要求前序操作已完成、双方工作量和拓扑匹配，并在不同调用上重复观察到相同角色。它不表示该成员在全组最后入场。`global_data_wait_observers` 是提供证据的后继，不能当成故障成员。
- 冷启动可能放大整体服务耗时。仅当长期基准下没有独立入场候选时，才用近期连续三次、同域同操作规格、全员完整的参考耗时中位数复核独立空闲。该路径标记为 `entry_nomination=independent_idle_recent`。缺样、顺序冲突或同向健康提交差已能解释等待时，不能通过这条路径增加根因。整体慢速门槛保持不变。
- 输入端按同机供给方到后继的同向提交差估计健康范围。其他成员的抖动、反向的等待不会抬高这条边的界限。全组入场的判定仍使用原有时钟上下界。即使通信侧已定位，也会检查是否有独立的输入等待。两类证据尚未共同重复出现时，保留候选。`min_edge_excess_ms` 为各条支持边扣除各自健康界限后最小的观测提前量，不等同于训练步时损失。
- `service_scope=after_admission` 表示在全员入场时间上界之后仍观测到相符的双侧方向增量。主机观察时间包含采样和计数写回延迟，不能直接据此计算设备的实际等待时长或训练步时损失。
- 未满足重复证据要求的操作保留候选。旧版记录仍能读取，但无法补造当时没有记录的等待时间。此机制不改变 Tree 的数据格式，也不将不同机器的单调时钟直接相减。

### 跨机 Ring 的入场与通信服务如何判读

适用于开启方向等待采集、按通信签名学习滚动基线的 Ring AllReduce。无需增加采集参数。完整模式保留用于核对前驱、等待方向、时钟界限和支持次数的字段。若只看精简结果，请同时查看 `kind`、`global_roots`、`service_confirmed`、`global_communication_roots` 和 `admission_status`。

- 对同一通信域、同一规格的调用，分别跟踪历史最短和最长耗时。当前最短与历史最短比较，当前最长与历史最长比较。触发复核不等于确认根因。健康参考只使用已经到达的历史，不从当前可疑调用反推正常值。
- 单独晚到的补充判据要求同机后继在供给者提交前已发生方向匹配的数据等待。扣除双方前一操作的未完成区间，核对已知同向抖动和全组入场范围，再确认入场后的通信时长仍在健康范围内。字段 `method=ring_direct_admission` 标明这条证据路径。
- 若已证实在全员可入场后仍持续出现同向的慢发证据，并且可证明提交跨度有界、无独立晚到证据，才可通过新路径给出 `S2`。字段 `evidence_scope=bounded_joint_admission` 标明这条路径。若共同等待前已经发生框架延迟，而该延迟在当前通信前已被同步吸收，则当前操作不应据此追加一个计算根因。
- `kind=undetermined`、`roots=[]`、`service_confirmed=true`、`admission_status=unresolved` 表示慢发端有独立证据，但无法排除额外的输入延迟。此时 `communication_roots` 和映射通过后的 `global_communication_roots` 可供排障。不能将它统计为完整的 S2 或 S3，也不应把它解读为健康。
- 当最短、最长耗时的配对比较触发复核，独立混合根因还需要核对两端在入场后的剩余服务时长、等待方向及不同调用上的重复证据。`matched_min_base_ms` 是最短耗时的历史参考，`min_role_residual_ms` 是两个角色扣除全组最迟可能入场后的最短观测时长。它包含主机观察延迟，不能直接当作硬件故障持续时间。
- 跨主机只使用有界的时钟投影，不直接比较各自的单调时钟读数。长时间没有新参考、覆盖丢失、拓扑或工作量矛盾会降低可确认范围。首次候选和未决记录不计为正式告警。上述慢发与混合的新复核路径至少需要三次相邻调用支持，且服从更高的重复要求。

当同机后继的实际等待已经证实独立晚到，分析器会先将该操作排除在正常学习之外。晚到成员的耗时和本机其他成员相对于它的释放尾差分别核对，后者只采用同组同一供给者的历史参考。若无法排除独立通信异常，会保留候选并输出 `service_in_envelope=false`，不计作纯 S1，不跨越这次未决操作连续投票。后续合格的健康操作仍可正常更新参考。

### 选配多机滚动校时

适用于通过启动器采集、多节点共享作业目录的慢故障复核。所有节点使用同一版本和选项。在各节点设置训练网中可达的本机 IPv4 地址，确保允许本作业节点访问节点 0 的临时 TCP 端口。若隔离策略禁止该连接，可以保持默认配置。

```bash
export NCCL_CCLD_WAIT_ENABLE=1
export CCLD_OFFLINE_KEEP_OPS=0 CCLD_OFFLINE_KEEP_SECONDS=600 CCLD_OFFLINE_MAX_MIB=256
# N 是节点数，I 是从零开始的节点编号。CCLD_RUN 为本次作业的新目录。
export CCLD_BIND_IP="$TRAIN_NODE_ADDR"
python3 "$KIT/ccld_run.py" offline --watch --clock-bounds \
  --nodes "$N" --index "$I" --run "$CCLD_RUN" \
  --analyzer-arg=--baseline-scope=signature --analyzer-arg=--ring-wait-phases \
  -- bash train_node.sh
```

- `--clock-bounds` 默认关闭，仅适用于多机滚动离线模式。可去掉 `--watch`，保留采时并在训练后回放。直接 `LD_PRELOAD` 滚动、单机、在线以及 `--full-trace` 仍沿用各自原有方式。不要在离线环境中假定各主机的单调时间可以直接比较。
- 每节点采集进程在后台约每 200 ms 观测一次往返时间。节点 0 提供参考，按作业进行身份校验。采时不修改系统时钟，不在训练进程内发起网络交互。该周期与通信异常的判断阈值独立。校时采样只给出时间差的可行区间，不假定往返路径对称。
- 校时与通信数据一并提交到原有 `recent.sqlite`，共享原来的容量限制。每节点最多保留 8,192 个观测，实际条数随空间和保留窗口缩减。只采用在本次通信开始前采集并划入已有批次、覆盖到本次结束仍新鲜的观测。时间漂移按经过时间向两侧扩大边界。超出参考范围、缺少节点、会话不符时，只使用其余可独立验证的证据。相互矛盾的时间关系不能确认新的跨机根因。
- 检查各节点 `status.json` 的 `clock_samples`，以及 `watch-status.json` 中的 `clock_evidence`。逐项核对 `reporting` 是否覆盖预期节点、`invalid` 是否为 false、有效查询和过期缺失是否合理。`hits`、`misses` 和 `conflicts` 是校时查询次数，一次操作可能查询多次。这些数值不能当作诊断命中率。仍需检查 `coverage_ok`、`gapped_domains` 和正式结果里的全局编号。
- 事后回放完整的滚动目录时使用 `python3 "$KIT/deploy.py" replay -- --ring-wait-phases`，其余分析参数与采集时保持一致。旧库和从未采时的记录可正常回放。导出的原始二进制文件不含这些校时表。窗口过短或通信记录已被淘汰时，无法补回历史证据。

### 读懂跨机 Ring 的入场与服务证据

在多机滚动模式开启 `--clock-bounds` 且分析器启用 `--baseline-scope=signature` 和 `--ring-wait-phases` 时，对完整 Ring AllReduce 的混合慢故障增加分阶段复核。无需另设毫秒数。本次更新保留原有单独入场、纯通信及整次通信的筛查和确认逻辑，既有正式结论优先。只对相同通信域和操作号的兼容候选进行升级。

当 `method=ring_split_phases` 时，可按以下顺序核查。

- `anchor_ops` 是同一通信域、可比签名、相同通道拓扑和传输工作量的三次历史参考。历史缺口、断环、先后顺序冲突或时间证据不完整时，此项复核不确认新根因。
- `admission_spread_ms` 记录历史同机入场偏差上界。`entry_gap_lower_ms` 是扣除前驱占用和校时不确定性后能证明的入场差。后者要超过 `admission_limit_ms`，还需同机后继在供应者入场前的真实等待。
- `service_reference_upper_ms` 与 `service_lower_ms` 分别为健康样本共同服务时间的参考上界、本次全员就绪后共同服务时间的保守下界。仅有时间差不能定位慢发者。
- `paired_tail_spins` 汇总每一通道同一候选两侧的新增可见等待。比较本次竞争者的 `competing_spins_bound` 和历史 `historical_paired_peak`，同时核对原始计数、切点和未完成工作。计数是可见增量，不能当成精确的 GPU 执行时间。
- `supporting_ops` 是连续独立操作的编号。只将正式的 `S3` 行计入混合故障确认。核对 `rank_mapping_status` 后读取 `global_compute_roots` 和 `global_communication_roots`。未决候选不等于正式根因。直接预加载产生的无校时档案仍可按原逻辑分析。

该机制只为判定附加可核查证据。请勿依据本轮短测更改生产预热轮次、系统时钟、CPU 绑定或默认亲和设置。

在完整 Ring 多成员 AllReduce 上，窗口回退判定还会复核每个成员从前驱完成到本次完成的剩余时间。只有所有成员均可证明存在排队重叠、各自的剩余时间都为正且不超过现有慢故障判据时，才排除仅由总时长和方向产生的重复投票。已建立的入场证据与独立服务证据仍优先处理。

当常驻分析已读取的历史块因容量压力被淘汰，原始滚动库不能保证复现所有历史结果。请保留该次运行的 watch.jsonl、watch-status.json 和 finished.json，核对未读淘汰、缺口和退出状态。常驻分析完整与事后原始记录完整是两个条件。

### 常驻分析的负载与积压

按原方式启动常驻分析，无需为此更改训练参数。新出现的通信域会按已见成员分布、当前批次字节量和近期处理耗时分配给分析进程。每个通信域的未配齐操作及分片由同一进程保管。正在处理的域不搬迁，单个特别繁忙的域仍可能限制吞吐量。

多进程常驻模式下，每个进程在大批次中预解码后续块，按原顺序归并与判定。重复快照只复用已验证相同的结构或计数计算结果，新时间点、进度变化和等待状态仍保留。所有进程处理完当前批次、结果和游标写入成功后，才发布相应确认。

排障时读取 `watch-status.json` 中以下字段。这些累计量按本次分析器进程启动计数，重启后重新统计。

- `backlog_this_process` 记录判定后，各节点已提交批次与已评估批次的差额。`last_batches` 是最近一次合计，`peak_batches` 是历史最大合计，`peak_node_batches` 是任一节点的最大值。`caught_up / samples` 表示在多少次检查中追平了当时读取的写入位置。检查间隔不固定，批次数不能换算成秒数，也不等同于操作数。
- `analysis_load` 在多进程下包含各进程累计处理记录数、接收处理耗时 `ingest_ms` 和本轮判定阶段的累计耗时 `evaluate_ms`。接收处理包括预解码、归并和状态更新，不等于纯解压时间。查看两个时刻的差量可发现负载集中。累计时间不能当成训练步时。
- 关注差额是否持续扩大。最终检查仍以 `state=finished`、`coverage_ok=true`、各节点 `cursor=committed` 和各写入端无源端丢失、无未确认批次被迫回收为准。游标追平后仍需复核预期操作数和实际结束数。硬容量不足时，分析器会明确记录证据缺口。

当多节点使用滚动数据库时，常驻分析器会对不同节点并发读取，每个数据库同一时刻只发起一次读取。所有节点完成后按节点原序合并，同一轮若有读库错误不会提交部分进度。`reader_load` 给出当前读取周期的统计，重建时清零。`read_ms` 为等待全组读取的累计墙钟时间，`sum_node_ms` 为各节点读取耗时之和，并行时会重复计算重叠部分。`process_ms` 包括分发、解析与归因等工作。`checkpoint_ms` 为先前各轮发布进度的耗时，不含最后写出本身。持续落后时请先看哪个阶段消耗时间。

### 如何判断常驻分析是否跟得上

- 作业开始时同步启用 `offline --watch`。中途启动或恢复时，分析器会先读取仍保留的历史记录，直到各节点的游标追平。单次存档全部读完的耗时与某次异常出现到告警的耗时要分别测量。
- 如果 `last_batches` 连续增长，先检查 `coverage_ok`、`gapped_domains` 与每个节点的 `unread_pressure_evictions`。出现覆盖缺口时，应按缺口处理，不能用后续游标追平推断历史证据仍在。
- 多进程模式在积压时可为下一次读取预取一批数据。分析器会在各通信域的操作顺序和缓冲区余量允许时并行处理多个批次。读取或提交分析任务都不会提前确认位置。若读取到还在写入的数据库末尾，判定部分成员缺席前会重新读取。`reader_load.prefetched` 和 `discarded` 分别统计采用和放弃的预读次数。读取与计算可以重叠，`read_ms` 只统计分析线程实际等待本轮读取的时间。
- `analysis_load.critical_ms` 累加每轮最忙进程处理和判定的墙钟用时。`imbalance_ms` 累加每轮最忙进程与当轮平均用时的差。两者可能包含调度等待，不能视作纯 CPU 时间或承诺可节省的时长。一个通信组的所有成员由同一个进程归因。如果热点集中在同一个通信组，增加进程帮助有限。
- 多个通信组同时繁忙、分析机还有空闲 CPU 时，可在独立回放中对比不同的 `CCLD_WATCH_WORKERS` 数值，再用于下一次常驻分析。若分析器和训练共用一台节点，请同时比较稳态训练步时。滚动保留策略、诊断阈值和训练进程数都无需随工作进程数改变。

### 积压时的并发与恢复

常驻分析按通信域保持操作顺序。若所有在途操作都能放进现有重排缓冲，分析进程可以在处理完自己的批次后继续下一批。出现新通信域、成员退出、输入缺口、即将触发读端限流，或准备按成员缺席判定 Hang 时，先等待整组工作完成。接近仍在写入的末尾时，分析器重新读取最新提交位置。用户无需调整轮询频率。

- `analysis_load.peak_inflight` 为一轮内最多并行处理的批次数，`overlapped_cuts` 为前一批尚未统一提交就已排入的后续批次数。正常追平时两者可以分别为 1 和 0。若收到工作进程传输或处理超时，检查分析器日志及 CPU 和磁盘负载。异常发生时该轮不会向采集器确认。
- `replay_frontiers` 按通信域记录恢复时仍需要的最早操作。某次操作可能只有部分成员到齐，也可能尚未通过完成时间检查。若重启时发现这些证据已经被回收，会报告该域的 `coverage_gap` 并保留其他域的判定。此时即使 `cursor` 已追平，也不能宣称完整覆盖。旧检查点缺少该字段，恢复后若看到跨越回收边界的晚到记录也会提示缺口。没有后续记录时，旧检查点本身无法证明过去的操作都已闭合。
- 固定磁盘预算下，`KEEP_SECONDS` 只表示期望保留的时长。常驻结果与可从原始记录重新分析的时间范围可能不同。换模型或并行配置后，按最繁忙节点的实际写入量重新评估预算。

### 复核跨机 Ring 的混合故障

建议使用上文多节点滚动采时示例，所有节点使用同一版本和启动选项。使用 `--clock-bounds`、`--baseline-scope=signature` 和 `--ring-wait-phases` 时，可对完整 Ring AllReduce 分别复核以下两类证据。

1. **输入何时就绪**。比较同一主机上实际入场和等待的先后，扣除前一次操作尚未完成的时间。前一次提前结束带来的空档不能重复证明本次晚到。需要用历史参照时，按可比的启动跨度和服务时间复核。
2. **通信是否独立变慢**。在所有成员都可能入场之后，再检查对应通道的数据等待和发送额度等待。共同等待抬高背景时，必须有完整的双侧证据，并能排除当前竞争者和相同拓扑、相同工作量的健康波动。候选角色相互矛盾或计数无法覆盖该时段时，保留不确定性。

同一次操作的入场和服务证据先共同核对，再决定是否交给常规窗口筛查。窗口选中的另一轮不能替代本轮的独立证据。即使总耗时还在历史范围内，若当前入场后仍有明确的服务阻塞，也需要完成分阶段复核。若两个阶段指向的角色与同操作独立证据相互矛盾，分析器保留未决结果。

解读结果时，以 `comm_hash` 和 `op_count` 一起标识操作，仅在 `rank_mapping_status=verified` 时使用全局编号。

- `service_confirmed=true` 表示通信分量已获支持。若入场仍未确定，保留候选或晚到观测。此时不能据此宣布整次操作是纯 S2 或混合 S3。
- `ring_phase_candidate` 且 `kind=undetermined` 表示同一操作已观察到晚到和通信阻塞，尚待连续确认。此时 `roots` 为空。分别查看 `global_compute_candidates` 与 `global_communication_candidates`。请勿将候选计为正式告警。
- 出现 `predecessor_overlap_ns` 时，上一操作的完成观测晚于下一操作的提交。该值是各成员中最大的重叠时间。分析器逐成员从提交和前序完成两者中取较晚的时刻，再检查剩余等待。原始提交时间、设备计数和观察标记仍保留。前序身份、成员、时钟或独立方向证据不足时，不据此确认根因。
- `admission_reference=direct_data_wait` 表示本轮全组基线没有提名晚到成员，直接等数据的一侧提供了额外证据。只有入场次序清楚、校时有效、前驱扣除后仍支持同一成员，并且入场后的通信也异常时，才继续复核。有相互矛盾的提名时保留未决状态。
- `pressure_reference=same_owner` 表示按相同拓扑和工作量，对照同一成员历史上的双侧等待峰值 `historical_paired_peak`。该成员在大家入场后的等待下界，还要超过全组历史峰值 `historical_group_peak`，并与当前所有竞争者拉开差距。这里的峰值是计数，不能当毫秒读。
- 同一次操作可以同时提供全组入场证据和直接等待边证据。每条路径各自核对相邻操作、工作量、角色与拓扑。两条路径不会相加凑次数。
- 正式 S3 的 `confirmed_prior_ops` 只列出先前已有独立入场和服务证据、随后通过连续性复核的操作。它们没有因此新增一条当时的正式告警。统计时按域和操作去重，分开计算正式结果与后续补充确认。不要把 `supporting_ops` 整体当作已确认的故障。
- 单个操作的多个通道只贡献一次观测。角色、工作量、布局或相邻操作的证据连续性发生变化时，重新累计。证据不足时不要据此隔离节点。

### H3 的停滞证据

操作在队列中的时间也会计入总等待。对仍未完成且签名一致的集合操作，单张快照中的最小进度只支持候选位置。要升级为 H3，需观察同一操作连续的通道进度，且在各自入场、前序操作完成之后，当前无进度的区间仍达到设定时长。同一主机取各成员的共同区间，不同主机按操作身份匹配并取各主机持续时间的最小值。进度恢复后不沿用旧的停滞区间。只有单帧、缺前驱或缺关键成员证据时，可输出 `candidate_kind=H3` 并保留候选，不能据此隔离设备。该判定不要求把不同主机的绝对时钟直接相减。

### 封存后并行回放

需要在训练结束后重新分析一份完整的滚动目录时，可用 `follow.py --replay-to`。这个入口从头读取仍保留的记录，按常驻分析器的批次顺序重新计算，无需导出 `.ccldbin`。只处理已经正常封存的离线作业。运行中的作业继续用 `offline --watch` 或原有的单实例 `follow.py`。保留原本的 `deploy.py replay` 入口用于常规离线分析。

1. 在能读到全部节点目录的 CPU 主机上，进入与采集版本配套的仓库根目录。保留原作业的 `job.json`、`auto.json`，以及各 `rolling/node-编号/` 下的 `status.json`、`recent.sqlite` 和 `recent.txn`。作业目录需归当前用户所有，权限为 0700。
2. 将 `CCLD_RUN` 改成实际作业目录。下例在它旁边创建独立结果目录。每次复算都要使用尚不存在的新目录。原目录的结果、游标和写端确认文件均保持不变。

```bash
export CCLD_HOME="$PWD"
export CCLD_RUN=/absolute/path/to/closed-job
KIT="$CCLD_HOME/tools/ccld-deploy"
out="${CCLD_RUN%/}-replay-$(date +%Y%m%d-%H%M%S)-$$"
python3 "$KIT/follow.py" "$CCLD_RUN" --replay-to "$out"
rc=$?
printf 'exit=%s  results=%s\n' "$rc" "$out"
```

3. 查看 `$out/watch.jsonl` 的诊断和 `$out/watch-status.json` 的覆盖情况。只有退出码为 0、`state=finished`、`coverage_ok=true` 且 `cursor` 与 `committed` 逐节点相等时，才按完整回放解读。若检查失败，先查看标准错误。输出目录可能尚未创建。若发生淘汰、丢帧或缺少成员，应核对 `gapped_domains`、`baseline_rebuilt_after_trim` 和各节点报告。完整读取现存记录无法恢复已被清理的证据。不要把空结果当作训练全程健康。
4. 默认继承 `auto.json` 的分析参数。首次启动常驻分析器时手工追加的选项，需要在回放时同样传入。跨机 Ring 的入场和服务分离仍需采集时已有相应证据。复算时可按原配置追加 `--baseline-scope=signature --ring-wait-phases`，无法事后补采校时数据。比较两次回放时，按通信域和操作序号核对全局根因、候选和确认依据。不同域的行顺序和实际处理耗时可以不同。

#### 如何选择分析 CPU

默认自动选择。可在执行回放前运行 `export CCLD_WATCH_WORKERS=4`，或设置为 1 做串行对照。允许 1 至 32。多机自动上限为 8。大量节点时，分析主机需要能同时打开各节点数据库和工作进程管道，部署前检查打开文件数限制。共享存储的读延迟、消息密度和可分配 CPU 都会影响耗时。

- 读取大量数据库时，分析器按实际读请求的等待占比调整分片并发度，读取顺序不决定因果顺序。检查 `reader_load.lanes`、`reader_load.read_ms` 和 `backlog_this_process.last_batches`。
- 多进程分析时，每个通信域始终由同一个进程保存状态和判定。已封存且有空闲进程时，一个繁忙域可将不同节点的解码分给辅助进程。负责该域的进程按原有顺序合并，跨块等待对和未完成分片交回原解码器复核。所有相关进程完成当前批次后才提交进度。
- `analysis_load.assisted_records` 为辅助解码的原始记录数，`assisted_cuts` 为实际使用辅助结果的批次数，`local_replay_chunks` 为回到原进程重新解析的块数。单进程时无这些统计。输入仍在写入、分片太小或各进程均繁忙时，不启用域内协助。辅助解码可能增加内存和进程间传输，请结合整次墙钟时间选取并发度。
- 独立回放会先检查各库的 SQLite 完整性、分块数量、保留边界、成员和封存状态。最多同时检查 8 份库。预检和解码分开进行，`CCLD_WATCH_WORKERS` 控制分析进程数。测量整次回放时，从命令启动计到退出，包含预检、分析和落盘时间。
- 在 `--replay-to` 的多进程模式下，`analysis_load.sealed_slides` 统计已先行释放的输入批次。分析器按顺序接收已完成的批次，等待后续批次通过校验后再统一提交对应结果。遇到成员变化、证据缺口或容量不足时，先处理前面的批次。每轮参与判定的操作范围保持不变。

#### 共享存储上的封存库读取

独立回放 `follow.py --replay-to` 在 Linux 上识别到受支持的网络文件系统和本地磁盘临时目录时，会在私有目录顺序读取每个封存库一次，核对临时副本的 SHA-256，再对副本执行同一套 SQLite `PRAGMA quick_check`、分块数、成员、保留边界和封存状态校验。工作进程从本地副本解码。源库及其状态文件在复制前后和发布完成状态前均复核。快检不等同于 `integrity_check`。运行中的常驻分析器始终读取源库，继续使用原有游标和恢复机制。

默认 `CCLD_REPLAY_SCRATCH=auto`。允许写入的文件系统必须符合本地数据管理要求。若节点不允许缓存训练记录，执行回放前设置 `export CCLD_REPLAY_SCRATCH=off`。也可指定可信的、已存在的本地目录绝对路径，必须在作业目录之外。临时副本总量最多 16 GiB，且不超过扣除 1 GiB 后可用空间的一半。超预算或临时盘无法写入时改为直接校验和读取原库。退出后清理本次私有目录。强制终止或掉电时可能残留，清理前先核实归属并确认回放已结束。

`watch-status.json` 中的 `replay_io` 报告实际路径。使用本地副本时 `mode=local_verified`，`staged_bytes` 为数据库字节总量，`stage_s` 包括复制和副本校验，`validate_s` 包括 SQLite 快检和清单检查。使用源库时 `mode=direct`。回放完成还需核对 `state=finished`、`coverage_ok=true` 和 `cursor` 等于 `committed`。

#### 训练进程亲和性

默认沿用调度器和训练框架的设置。若跨机训练使用主机缓冲，通信进度线程在不同 NUMA 节点间迁移可能增加访存成本。可先比较相同节点、相同训练参数和相同库的关闭与在线步时，同时核对启动成功率。

只对以下场景启用可选的 CPU 绑定。每个工作进程对应一张卡，节点内所有工作进程具有相同的调度器 CPU 掩码和相同顺序的可见 HIP 设备，设备序号等于 LOCAL_RANK。需要标准的 LOCAL_RANK 和 LOCAL_WORLD_SIZE。已由调度器逐进程绑核、多个任务共享一组 CPU、单进程多卡、每个进程只看得到一张卡或显式改变设备顺序时，保留原设置。

将仓库根目录加入训练环境的 PYTHONPATH。在每个训练工作进程中、创建通信组和通信线程之前，显式调用一次。无需在 torchrun 父进程、节点 Agent 或中央分析器中调用。

```python
from ccld.tools.affinity import bind_worker
placement = bind_worker()
print("CCL-D worker placement", placement, flush=True)
```

工具从进程获准使用的 CPU、物理核同胞关系和 HIP 设备 PCI 地址获取 NUMA 拓扑。先最大化各进程在单个 NUMA 节点内能独占的相同物理核数，再尽可能优先分给同节点的设备。其余进程按可用容量分配。每个物理核只选一个允许使用的逻辑 CPU。作用范围是调用线程及继承其掩码的新线程。既有线程及自行重设掩码的库可能不遵循该设置。工具在每个进程独立运行，无法自动确认其他进程的掩码与设备顺序。

检查各进程的 `applied` 和 `selected`。同一节点上不同进程的选择应互不重叠，`node` 与 `device_node` 不同表示该进程未分到设备本地 CPU。设备拓扑不全、可见设备数不符或无法为每个进程分到至少两个物理核时，跳过设置并报告原因。移除调用并重启训练即可恢复默认方式。对 CPU 密集的数据加载、多线程计算和已优化绑核的作业，需另行验证步时。

#### 混合故障的分阶段证据

在开启 Ring 等待证据和分阶段分析、且跨主机时钟证据充分时，分析器区分成员入场前和全员具备入场条件后的阻塞。若整次操作没有显著方向性，只有完整的后段双向观测、同一批成员对应的全程原始双向峰值严格领先、后段下界超过历史及竞争者上界，且存在独立的晚到证据时，才保留联合候选。冲突、缺采和重复观测不会增加有效票数。

`pressure_support=complete_tail_and_raw_peak` 标识上述证据。部分候选行含 `phase_witness`，它沿用所在行的通信域和候选成员，保留另一条观测路径的独立证明。该字段不构成额外告警。只有同一路径对连续操作独立取证并满足原确认条件后，才可能在 `confirmed_prior_ops` 中列出先前操作。按通信域和操作序号去重，不能将后续确认计算为当次实时命中。单次弱信号可能仍是候选。

筛查区分相同签名下的最长耗时与最短耗时。当最短耗时相对其自身历史基线也异常，且成员间耗时差超过正常服务参考时，即使整组最大值未触发原筛查，也可以进入相同的分阶段复核。此时 `phase_screen=fastest_and_spread` 标明复核入口。沿用原来的慢速倍数，单凭这个入口不增加定责票数。

当组级提名和同一有向边的直接等待证据指向同一位晚到成员时，分析器采用该边独立校准的入场依据。该证据必须排除前驱排队、超出同一条边的健康等待范围，并由跨机入场下界再次验证。其他成员的启动抖动不能单独否定已经成立的直接证据。`admission_reference=direct_data_wait` 标记此路径。出现不同提名时停止这条联合判断。

当最早全局完成的时间下界不足以区分历史波动，且时钟界能证明最后入场者所属的候选集合时，分析器可改用同主机对照。对每台可能最后入场的主机，计算该机最早完成与本机最晚释放的间隔。只有所有可能主机的当前间隔下界都超过这些主机的全部参考上界，并且独立的入场证据、全成员通道观测、双向等待和竞争者比较均成立时，才允许用于混合归因。成员、快照或时钟证据不完整时仍可保持未决。

此时 `service_endpoint=last_admitting_host`，`service_lower_ms` 与 `service_reference_upper_ms` 比较同一主机上的服务区间。`global_first_lower_ms` 和 `global_first_reference_ms` 单列全局最早完成的区间，不能将两种终点的数值混合比较。按作业、通信域、操作序号及操作签名核对结果。独立的 `category=observation` 行只记录观测，不能与同操作的候选相加计算票数，也不能视为主告警。

当已经有直接入场候选、服务仍未排除且未形成独立双角色证明时，原候选行可以带有 `service_review`。`incomplete_at` 指出最后尝试的检查，包括筛查、输入与参考、入场次序、共同释放、服务区间、方向覆盖、方向分离和有向依赖。只写已有的标量界，不保存通道数组。它解释尚缺哪类证据，不能用于给新成员定责或给同一操作多投一票。

#### 回放和升级核对

更新后在分析主机使用目标 Python 重新执行 `python3 ccld/tools/build_snapshot.py`。加速器只在逐字节验证后复用不可变的通道内容。每次观察都保留时间、窗口和等待证据。跨越 Hang 超时边界、计数变化或操作身份不符时执行常规检查。封存库回放和常驻分析均保留解码与判定的重叠。每个通信域按接收顺序更新，空输入跳过线程调度。有证据缺口时，仍执行清理。滚动库格式及采集参数不变。

回放结束后核对 `state=finished`、`coverage_ok=true`、`gapped_domains` 为空，以及 `read_cursor`、`evaluated_cursor`、`committed`、`cursor` 一致。输入已被轮转或源端丢失时，回放无法还原不存在的证据。

#### 分开看通信阻塞、晚到和最终定责

以下字段适用于具备时间与方向证据的多成员跨机 Ring AllReduce。无需新增环境变量。部署后先确认实际运行的分析器版本、时钟证据、参与成员和通道数据完整。仅有单次记录，或缺少校时、前驱完成记录和等待快照时，系统可能保留候选。

- 先检查服务阶段。分析器保守估算全员入场及前驱释放的最晚时刻，再检查这个时刻之后双方的等待增量、发送和接收是否匹配。只发生在共同等待期间的累计计数不能单独证明独立通信阻塞。
- 如果前驱完成记录晚于本次提交，排队时间也要计入就绪上界。原始结果中的 `readiness_upper_ms` 是从最早提交到全员可推进的保守上界。`readiness_limit_ms` 由本域的健康通信样本约束。只有上界足够小、没有独立晚到且就绪后仍有异常服务证据，此次操作才可能参与连续确认。
- `service_confirmed=true` 可与空 `roots` 同时出现。这表示已经定位到通信分量，但整次故障的类型还没确定。已确认的同一通信阻塞持续期间，新出现的孤立晚到可标记为 `admission_status=observed_once`，在 `late_entry_ranks` 留证。若入场差异的下界仍在健康范围内，且没有独立的直接等待证据，标记为 `unproved_excess`。全局映射核实后可查看 `global_late_entry_ranks`。这类记录本身不证明计算故障，不能直接升级为 S3。
- `admission_proof=fresh_drained_cut` 表示保守计入跨机时差后，所有前驱都已在最早新提交前完成，且本次提交差距回到健康范围。`detection_scope=post_admission_service` 时，`detections` 与 `supporting_ops` 表示连续的通信证据，`admission_supporting_ops` 只适用于本次入场。先前存在入场歧义的操作不会因此改判。
- 统计实时告警时只计当次正式结论。统计最终覆盖时，可另外合并正式 S2、S3 行中明确列出的 `confirmed_prior_ops`。按同一作业、通信域和操作编号去重。每个被追认的操作须有自己的证据和一致的角色。普通 `supporting_ops`、未确认的候选及晚到记录不能加入最终根因数。
- 设备已直接记录等待某个晚到成员，且通信服务阶段仍有疑点时，分析器可以在整次通信耗时未越过筛查线时复核，标记为 `phase_screen=direct_data_wait`。只有入场和就绪后的阻塞均具备独立证据，并通过原有的持续性检查，才确认混合故障。
- 滚动分析只在私有解码记录、计数不变且未越过超时边界时复用进度向量。每次快照的时间、等待数据和容量账目仍逐条处理。计数改变、历史暴露、错序或到达超时边界时回到常规路径。

## 单次慢故障的独立确认

以下是已有通信记录的复核选项，在线和具备校时记录的滚动模式都可使用。还需区分主机与设备的等待来源时，请另按[在线接入步骤](NATIVE_INPUT.md)构建并重新采集。

在多个节点使用同一版采集库和分析器，并保留 Ring 方向等待采集。此功能可选，默认关闭。它适用于跨机、超过两个成员的完整 Ring AllReduce，要求每台参与主机至少有两个成员。其他操作沿用原有诊断。此功能不修改设备代码、采集频率或数据格式。

### 开启方式

使用上文的多节点在线启动命令，或带 `--watch` 的滚动分析命令，在训练命令分隔符 `--` 前追加下列参数。滚动模式还需在**采集时**按上文启用 `--clock-bounds`，各节点配置相同。直接启动中央分析器时，传入等号右侧的分析器参数。

```bash
--analyzer-arg=--baseline-scope=signature \
--analyzer-arg=--ring-wait-phases \
--analyzer-arg=--single-operation-proof
```

封存后需要用同一配置复核时，保留原节点库和校时记录。已设置 `CCLD_HOME`、`CCLD_RUN` 的部署环境可以执行下列命令。若采集时调整过基线、跳过轮次或慢判据，请一并传入。

```bash
python3 "$CCLD_HOME/tools/ccld-deploy/deploy.py" replay -- \
  --baseline-scope=signature --ring-wait-phases --single-operation-proof
```

请保留滚动基线。该选项不能与 `--freeze-baseline` 一起使用。裸二进制文件、缺失主机对应关系的导出或没有有效校时区间的数据，无法补出所需的跨机证据。已有的连续确认路径继续按原配置运行。去掉 `--single-operation-proof` 即可恢复默认策略。

### 如何读结果

- 仅依靠同次通信证据形成的单次确认会标记 `method=ring_single_operation` 和 `confirmation_basis=independent_observations`。完整 JSON 中 `detections=1`，`supporting_ops` 只列当前操作，`anchor_ops` 是用于比较的历史操作。没有把多个通道算作多次异常。需要严格执行多次确认策略的作业请保持默认关闭。
- 在动态基线准备好后，还要求紧邻的三次可比操作具有相同的通道拓扑和收发工作量。当前操作的最长耗时必须超过这三次最长耗时的中位数乘以配置的慢倍数，并低于 Hang 边界。默认慢倍数仍为 4。缺失、冲突、排队或校时不确定性无法排除时，可能只保留候选。
- S1 表示有直接下游在供给方入场前等待数据，且入场后的服务时间在健康范围内。若同机成员在两轮之间都有一段未被观测的空档，其中可能发生了外部同步，单次晚到证据不足以确认计算侧根因。
- S2 要求入场和前序排队的时间上界可控。扣除共同等待后，前驱等待额度、后继等待数据的增量都指向同一成员，且与历史和其他成员的压力有明确区分。只有共同变慢、单侧等待或全程累计值高均不足以定责。S3 还需在同次操作内证明另一个成员的直接晚到依赖。
- `global_compute_roots` 表示该通信边界的晚到者，`global_communication_roots` 表示通信受阻的位置。读取全局编号前核对 `rank_mapping_status=verified`。这些证据不能单独判定具体的上游框架操作、物理链路或硬件故障。请分别统计正式根因、候选和待定记录。后续连续确认时按通信域和操作编号去重。

### 主机输入与设备排队的联合裁决

同一次 Ring AllReduce 中，晚到和设备队列可以同时存在。分析器只在同次操作、相同供给者、直接下游确实等待并且其他成员就绪时间有界时，才从通信服务阶段扣除已证明的队列等待。不会把同一段等待再次从入场时差扣除。`method=ring_input_phases` 说明主机侧证据，`method=consumer_stream_interval` 记录流状态。忙轮询也会消耗 CPU 时间，单条记录无法识别具体算子。

单机 Tree 要在训练开始前设置 `export NCCL_CCLD_TREE_WAIT_ENABLE=1`。只在剔除晚到路径后有独立方向等待和进展证据的分支上判断附加通信故障。证据冲突时保留输入和通信候选。不要为了抓取证据强制指定算法。详见[接入说明与回退](NATIVE_INPUT.md)。

## AlltoAll 和 AlltoAllv

需要核对 MoE 专家交换的收发长度、等待方向和异常来源时，先更新所有节点的库、配套采集器和分析主机的代码。所有训练进程在首次创建通信域前统一设置以下两个开关。第二项默认关闭。

```bash
export NCCL_CCLD_ENABLE=1
export NCCL_CCLD_ALLTOALL_ENABLE=1
```

- **在线**　沿用第 4 节的启动命令和全记录传输。查看 `analysis.jsonl` 末行的 `completed_operations`。在 64 个成员的通信域内完成一次原生 AlltoAllv，`AllToAllv` 应增加 64。`events.exchange` 按记录片计数，不能当作调用次数。
- **滚动离线**　沿用第 5 节的预加载或启动器。封存后执行 `python3 "$KIT/deploy.py" replay`。在 `retention.json` 的对应通信域中核对 `exchange_operations` 和 `exchange_coverage_ok`。操作数只统计保留窗口内出现的原生交换。缺少计划或声明时需检查证据缺口。
- **解读冲突**　默认不打印健康交换。发现 H2 时查看 `mismatch_count` 和 `mismatch_edges` 中的双方声明。样例最多显示 16 条，`candidate_ranks` 涵盖所有冲突端点。有可靠的全局编号时，优先查看 `global_candidate_ranks`。单个公共端点也只代表可疑成员。

- **判断晚到与慢发**　在原生分组 Send/Recv 路径上，先检查 `peer_coverage`。值为 `complete` 表示预期的非自身收发方向齐全、推进字节与声明一致。S1 表示入场延迟得到其他接收者等待的支持。S2 需要同一条边上慢发与接收等待相互印证。S3 同时具备两类证据，分别看 `global_compute_roots` 和 `global_communication_roots`。只凭等待无法判定硬件或网络故障。
- **检查持续停滞**　H1 检查持续缺席和多端等数据，H3 核对同一方向上发送未推进和对端等数据。阈值沿用分析器的 `--hang-s`。在途记录含 `provisional=true`。训练仍在运行时请保留这些记录，与最终结果按通信域和序号核对，不能重复统计。
- **区分后续影响**　`kind=propagation` 表示同一流中可能受前序阻塞影响的后续交换。通过 `upstream_op_count`、`global_upstream_roots` 和 `chain` 回看源头。这行没有新增根因。计数器不连续、记录不完整或拓扑映射冲突时，不要自行把缺失信息补成零。

该功能覆盖原生接口中可跟踪的分组收发。自定义通信核可能绕开这两个接口。完整的审计命令、字段解释和覆盖边界见[交换通信部署说明](../../ccld/ALLTOALL.md)。

### 读数示例

以下为一次 64 卡变长交换的字段节选。两条记录来自同一个通信域。序号 73 有独立的晚到和慢发证据。序号 75 的记录保留对源操作的引用，不增加根因。

```text
{"op_count":73,"kind":"S3","global_compute_roots":[21],
 "global_communication_roots":[37],"stalled_edges":[{"global_src":37,"global_dst":45}]}
{"op_count":75,"kind":"propagation","upstream_op_count":73,
 "global_upstream_roots":[21,37],"chain":[73,74,75],"roots":[],"provisional":true}
```

先检查 `rank_mapping_status=verified` 和 `peer_coverage=complete`。这里 Rank 45 在等 Rank 37 的数据。排查时先找 Rank 21 的入场延迟和 Rank 37 的发送路径。仅凭 Rank 45 等待时间长，无法将它列为故障源。

## 完成事件、通信域标注和中断恢复

### 训练端完成事件

请同时更新所有节点的库和分析工具，重编 RCCL 并重启训练 Rank。使用事件完成模式时，兼容的单流、非持久计划默认请求复用启动完成事件，减少单独调用 `hipEventRecord` 的机会。用旧二进制时，仍需显式设置 `NCCL_CCLD_FUSED_END_EVENT=1` 才会请求融合。新候选版可省略，显式设置 `0` 可做对照。脚本若已有 `0`，它会覆盖默认设置。

保留原有算法选择。流内存标记、MSCCL、事件资源不可用或不支持的计划可能回退，PP 事件另有开关。短时启用 `NCCL_DEBUG=INFO` 并让日志包含 INIT，检查 `CCL-D completion`。其中 `requested_fusion` 是请求值，`eligible` 表示通信组是否具备条件，具体操作还要看退出时 `CCL-D fused launch` 的 `fused` 和 `extra` 计数。卡住时可能没有退出统计，请同时保留各节点最后提交和完成的操作及所有 Rank 的线程栈。

### 在分析结果中显示并行域

输出保留原有的 `comm_hash`、组内 `roots` 与全局 `global_roots`。新增的 `parallel_domain` 对应这条记录中的操作。一个 Rank 可以分属多个组，告警所在组与最终上游源所在组也可能不同。请按各自操作的通信组分别解释。此标注在分析器格式化结果时完成，无需修改训练代码，不影响定责。

在分析器、常驻分析进程或启动它们的脚本中设置 `CCLD_DOMAIN_MAP`。容器内要能读取该路径。每个新作业使用独立文件并在启动前生成。下面的示例只适用于 32 卡、TP8、PP1、CP1、DP4，且 Rank 排列从快到慢为 tp-cp-ep-pp-dp 的规则布局。

```bash
umask 077
kit="$CCLD_HOME/tools/ccld-deploy"
map_dir="$(mktemp -d)"
python3 "$kit/group_layout.py" --world 32 --tp 8 --pp 1 --cp 1 --ep 1 \
    --order tp-cp-ep-pp-dp > "$map_dir/groups.json" || exit 1
export CCLD_DOMAIN_MAP="$map_dir/groups.json"
# 再按原命令启动分析器或离线回放。分布式部署请把上述文件放在分析器可读的位置。
```

- 规则布局的 `member_layout` 仅表示已验证的全局成员集合和作业规模唯一匹配。支持 TP、PP、DP、CP、EP，以及在对应配置下的 DP_CP、ETP 和 EDP。EP 使用独立的专家并行网格。专家 TP 不同时加 `--expert-tp`。不规则分组应使用下述显式映射。
- 本次运行已登记的轴显示为 `registered_axis`。如有准确的组表，可把本次运行中的 `comm_hash`、轴和按组内序排列的全局成员写入 JSON，匹配结果标为 `communicator_map`。下例数值仅展示格式。不要跨作业复用哈希或操作序号。
- 在 Megatron 里，SP 常复用 TP 组。可以手动登记序列并行操作的组和操作序号，也可以使用下文的可选启动模块自动标记。对有证据的 AllGather 或 ReduceScatter 额外标注 `parallel_operation=SP`。普通 TP 操作保留 TP 标注。
- 缺少证据显示 `unknown`，多个轴均符合时会列出 `domain_candidates`。查看 `domain_source` 区分未登记、布局冲突和映射文件错误。不要根据 Rank 编号、Ring/Tree 算法或通信操作类型推测并行域。

```json
{"world_size":8,"groups":[{"axis":"TP","comm_hash":"0123456789abcdef","ranks":[4,5,6,7],"sp_ops":[152,160]}]}
```

### Megatron 序列并行标注

Megatron 的序列并行（SP）通常复用张量并行（TP）进程组。结果保留 `parallel_domain=TP`，再用 `parallel_operation=SP` 标识具体的序列并行操作。仅凭组成员、消息尺寸和 AllGather 或 ReduceScatter 的名称无法区分调用用途。

1. 使用同一版本的 CCL-D RCCL 和 Python 分析器。请重新编译 RCCL，并确认训练进程已通过 `LD_PRELOAD` 加载。继续使用原有的在线或滚动离线采集配置。
2. 在每台机器上把仓库根目录加入 `PYTHONPATH`。保留原本的 torchrun 参数和训练参数，在训练脚本路径之前插入 `--module ccld.tools.megatron_sp`。若外面有 `ccld_run.py`，只替换它的 `--` 之后的训练命令。不要在启动器或单独的分析器上单独执行该模块。

```bash
export PYTHONPATH="$CCLD_HOME${PYTHONPATH:+:$PYTHONPATH}"
torchrun --nproc-per-node=8 --module ccld.tools.megatron_sp \
  /path/to/pretrain_gpt.py --sequence-parallel --tensor-model-parallel-size 8 "$@"
```

3. 训练脚本和 `--sequence-parallel` 等选项由训练方按原有配置提供。上例只展示插入位置。封装器不会替模型开启 SP，其他通信域的标注继续按本次作业的 `CCLD_DOMAIN_MAP` 配置。
4. 当所有成员在同一操作上都留下已验证的 SP 调用标记，且全局 rank 映射有效时，查看 `operation_source=megatron_scope` 和 `sequence_members`。例如八成员 TP 域的完整证据是 `sequence_members=8`。H1 缺席时可能只显示 `sequence_status=partial`、`observed_operation=SP` 和已入场成员数，此时尚无法确认缺席者执行了该调用。结果只在原有诊断行上补充字段，不为每个健康操作另写一条告警。

自动标注覆盖适配器识别的 Megatron-Core eager 序列并行映射及线性层入口。已在 0.15.0 与 0.19.2 上检查常用路径。模块按调用位置和有序成员校验，仅作用于当前线程的单次提交，退出或异常时恢复原状态。未知调用、自定义融合算子、其他框架、图重放或无法核实的映射均不能保证自动标注。若仅替换动态库，或使用旧库、旧记录，仍可按上文提供准确的 `sp_ops`。没有语义证据时保留普通通信信息。

### 训练异常退出后保留已提交的证据

保留整个作业目录，包括各节点 SQLite 文件及其日志、`finished.json`、Watch 结果和采集器日志。不要手工补写 `status.json`。下列操作适用于训练与采集均已停止的作业。先将作业目录复制到私有位置，将 `CCLD_RUN` 指向副本，保留原始结果。

1. **只缺节点的 `status.json`**。先执行标准回放。数据库自身已封存且完整性、成员及保留边界检查通过时，可以继续诊断。并行回放 `follow.py --replay-to` 也支持这类已封存数据。
2. **数据库未封存**。若 `finished.json` 记录了全部节点的训练退出码，标准回放会尝试分析已提交的数据。缺少该记录时，只有确认所有写入者已停止，才可对私有副本使用第二条命令。可在 `--` 后追加原作业的分析参数。

```bash
python3 "$KIT/deploy.py" replay
# 仅用于已停写、缺少节点清单、无法自动确认结束的副本
python3 "$KIT/deploy.py" replay -- --recover-stopped
```

**如何读结果**　查看 `analysis.jsonl` 的 `global_roots` 和 `attribution_status`，再查 `retention.json` 的 `missing_status_nodes`、`unsealed_nodes`。缺少清单时仍返回 2，`coverage_ok=false` 表示无法证明覆盖完整。即使有根因也应保留这一警告。

**没有退出记录时**　AllToAll 和 AllToAllv 会核对上一轮完成情况和缺席成员自己的通信序号。若仅一个成员缺席，至少两个、且过半需要其数据的接收端持续单独等待它，分析器可推定 H1。此时 `process_exit_verified=false` 表示无法确认进程是否退出。只有文件中断、等待时间不足或出现反证时，不据此指定根因。

**无法正常回放时**　若有未处理的数据库日志、清单矛盾或数据损坏，可在私有副本运行下列取证命令。临时盘至少留出最大单节点数据库及其日志的复制空间。

```bash
umask 077
incident="$(mktemp -d)"
rc=0
python3 "$CCLD_HOME/tools/ccld-deploy/recover.py" "$CCLD_RUN" \
    > "$incident/evidence.jsonl" || rc=$?
echo "exit=$rc  evidence=$incident/evidence.jsonl"
```

`CCLD_RUN` 指向含 `job.json` 的采集目录副本。工具只检查已提交的数据，在独立临时目录执行 SQLite 校验。返回码 **2** 表示覆盖不完整，即使部分证据可读也保持这一状态。逐节点查看 `coverage_gap`、`recovered_prefix` 和 `recovered_evidence`。未提交的数据无法恢复。`historical_watch.original` 是先前的判断，不要再次报警。`process_exit` 和 `stream_loss` 分开显示，连接中断本身不能证明进程退出。`same_host_waits` 给出同机仍在等待的操作序号和组内成员，空集合表示缺少佐证。

### 如何理解 S2 和 S3

同机 Ring AllGather 和 ReduceScatter 的混合故障判定需要按签名分组并开启方向性等待分析（`--baseline-scope signature --ring-wait-phases`）。遇到 `method=rank_local_admission_and_ring_suffix` 时，`compute_roots` 表示多个操作中相对各自上一轮完成时刻反复延迟提交的成员，`communication_roots` 表示所有输入就绪后仍有独立方向性等待证据的成员。前者不能直接证明某个计算核或某张卡损坏。若短阻塞在全员就绪前解除，没有足够的独立证据时，输出可能只包含可以确认的一侧。SP 标签只描述调用语义，不参与投票。

跨机 Ring AllReduce 的同一批 Rank 可能带着上一轮的完成时差进入下一轮。分析器在每个 Rank 的本地单调时钟上计算“本次提交减上次完成”，再与同类健康间隔对照。入场晚需要接收方的直接等待证据，通信慢还要有所有成员可入场后的双侧方向等待证据。证据缺失、操作不连续、拓扑或责任主体改变时，独立确认重新计数。采样重复不增加独立操作票数。短突发的开头可能先报候选，请把当次确认、后续追认和待定分开统计。

## 逐对端批量解码和首段服务观测

使用 RCCL 原生 AllToAll 或 AllToAllv 的训练，可按[对端观测说明](../../ccld/ALLTOALL.md#逐对端批量解码)在分析机器上单独编译可选的批量解码器。启动接口和原始记录格式保持不变。请保持两个软件组件来自同一次构建，升级后重启分析器。`CCLD_PULL_STATS` 中的 `dispatch_s` 是整次运行在本地分发和解码上累计花费的秒数。训练开销请单独用相同模型与资源的训练步时衡量。

启用方向等待、按签名建立动态基线并指定 `--ring-wait-phases` 后，同机 Ring/Simple 的 AllGather 和 ReduceScatter 还可以核实独立的首次发送延迟。首段只覆盖非空、无发送信用等待、有双端拓扑和方向响应的路径。跨通道缺证、设备时钟倒退、入场证据不足或等待可由输入排队解释时，不据此新增通信根因。每个设备仅与自身健康样本比较。只有重复观测满足要求时，才会在 `first_send_proof` 中输出证据。此项不要求手工标注 SP，SP 语义标注另见 Megatron 小节。它不适用于 AllToAllv 或跨机 GPU 时间比较。

多名成员的进度都为零时，若已启用方向性观测且其中有人缺少实际执行证据，报告 `candidate_ranks` 待核实。请保留 `undetermined` 和后续恢复记录，勿把候选解释成已确认故障。
