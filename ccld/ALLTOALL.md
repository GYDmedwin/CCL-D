# RCCL AlltoAll 和 AlltoAllv 的逐对端观测和诊断

这是面向 BW1000 的可选功能。发送方与接收方各自声明长度，CCL-D 在同一通信域、同一原生调用序号内对账。每个进程使用相同版本的库、节点代理、离线工具和分析器。尚未升级的读者可能拒绝类型 15 的记录。

## 使用

按对应 RCCL 分支的说明编译和加载库。在各训练进程首次创建通信域前增加以下环境变量。保留已有在线或离线设置。

```bash
export NCCL_CCLD_ENABLE=1
export NCCL_CCLD_ALLTOALL_ENABLE=1
```

`NCCL_CCLD_ALLTOALL_ENABLE` 默认为 0。开启后为变长和等长交换启用对端进度和等待记录，直接提交的成组收发会留下本地候选。要单独记录 PP 端点，还需配置已有的 `NCCL_CCLD_P2P_ENABLE=1`。不要把 DeepEP、自定义通信核、图回放次数或 Token 路由等同于这些 API 的调用次数。

普通在线分析、原始二进制文件、滚动数据库使用原来的启动方式。保留完整输出检查 `category=exchange`。在仓库根目录可直接检查二进制目录。

```bash
python3 -m ccld.analyzer.ccld_analyze --baseline-ms 1 "$TRACE_DIR" > analysis.jsonl
```

示例中的 1 ms 是原有 Dense 分析器需要的基线参数。收发字节对账不使用该阈值。健康交换默认静默。要审查全部声明和覆盖，可从相同采集运行的完整二进制目录读取。

```bash
python3 -m ccld.analyzer.alltoall "$TRACE_DIR" > exchanges.jsonl
```

一次只读取一个作业世代，避免合并不同运行的通信域。同一通信域内，所有成员须以同一顺序调用原生交换接口。原生调用序号独立于 Dense 序号和 PP 端点序号。缺席、重启导致的调用错位需要外部对齐证据。只支持常规 CCL-D 全记录传输，勿搭配仅传 Dense 统计摘要的实验模式。

## 如何验收

首次接入请按本分支的部署手册重新配置 CMake 并编译。所有节点一起更新 `librccl.so.1` 和配套工具，分析机使用同一提交的 Python 代码。旧库无法通过设置新开关补出记录。`hpdc` 提供配套分析器，RCCL 的构建和部署请使用对应的 `rccl` 或 `rccl-dtk2610` 分支。

**在线。** 在原有 `ccld_run.py online` 命令之前导出上面的开关，沿用每个训练节点一个 Agent、全作业一个中央分析器的部署。只给训练进程加载 RCCL。检查 `analysis.jsonl` 末行 `category=summary`，正常结束时 `incomplete_communicators` 和 `communicators_with_gaps` 都应为 0，同时核查前文有没有交换证据缺口。

`completed_operations.AllToAll` 和 `completed_operations.AllToAllv` 按参与的 rank 计数。只有一致声明和完整远端计划证据同时具备才计入。以 64 个成员各运行 144 次变长交换为例，预期值为 9,216。`events.exchange` 是记录片数，会随计划拆分变化。只看到 Dense 操作完成时，先核实程序是否调用了原生交换接口。作业启动器的 `basic_checks_ok` 不能单独证明模型走了某条特定路径。

**滚动离线。** 继续使用已有的 `LD_PRELOAD` 训练脚本。训练前确保库旁有本次构建的 `ccld-offline/`，为本次作业统一指定一个全新的共享输出目录。已有开关之外可按下面的例子配置。

```bash
# 训练进程环境。CCLD_LIB 指向新编译的 librccl.so.1，RUN_DIR 为本次作业专用目录。
unset NCCL_CCLD_NODE_SOCKET
export LD_PRELOAD="$CCLD_LIB"
export NCCL_CCLD_OUT_DIR="$RUN_DIR"
export NCCL_CCLD_OFFLINE_KEEP_SECONDS=600
export NCCL_CCLD_OFFLINE_MAX_MIB=256
# 接下来执行原训练命令。
```

保留时间受每节点总空间预算约束。训练结束、所有节点封存后，在分析主机执行以下命令。`CCLD_HOME` 指向对应 RCCL 分支的仓库根目录，`RUN_DIR` 与训练使用的共享路径相同。

```bash
unset LD_PRELOAD
export CCLD_RUN="$RUN_DIR/ccld-recent"
export PYTHONPATH="$CCLD_HOME${PYTHONPATH:+:$PYTHONPATH}"
python3 "$CCLD_HOME/tools/ccld-deploy/deploy.py" replay
```

查看 `$CCLD_RUN/retention.json` 中相应的 `communicators` 项。`exchange_records` 是记录片数，`exchange_operations` 是保留的原生交换序号数，`exchange_coverage_ok` 描述保留证据的完整性。该字段为真也需独立检查 `analysis.jsonl` 中的 H2。窗口外已淘汰的数据无法复原。若要复核所有保留的健康声明，可从已封存的完整窗口导出到一个不存在的新目录，在仓库根目录执行以下命令。

```bash
TRACE_DIR="$RUN_DIR/exchange-audit"
python3 "$CCLD_HOME/tools/ccld-deploy/rolling.py" export "$TRACE_DIR"
python3 -m ccld.analyzer.alltoall "$TRACE_DIR" > "$RUN_DIR/exchanges.jsonl"
```

原始二进制审计会使用自动清理的 SQLite 临时文件，按通信域和原生序号归并不同 rank 的记录。请为临时目录和导出的二进制预留空间。勿把 `recent.sqlite` 直接交给二进制解码器。

## 如何读结果

- `exchange_status=consistent` 表示完整声明中所有的 `send[i,j]` 均等于 `recv[j,i]`，按字节比较，包含自发自收。零字节是有效声明。它不证明收发缓冲区地址、位移、数据类型或数据内容正确。
- `byte_mismatch` 归入一致性异常 H2。即使通信未完成，只要所有原生声明已齐，就可报告矛盾边。每条边展示两边的字节数。有可靠注册时附全局 rank。按源、目标编号稳定展示最多 16 条边，`mismatch_count` 为总数，`mismatch_edges_omitted` 为省略的样例数。`candidate_ranks` 包含全部冲突涉及的成员。双方均为核对对象，`roots` 留空。
- 在全部字节均可核对时，`single_rank_cover` 给出出现在每一条冲突边上的成员。如果假定只有一名成员填错声明，它必须在这个集合内。空集表示一名成员解释不了全部冲突。即使只剩一个成员，也不能排除多端同时填错。已验证映射时同步输出 `global_candidate_ranks` 和 `global_single_rank_cover`。
- `plan_coverage=remote_plans_observed` 表示每个非自身方向均有已完成的 RCCL 执行计划作为证据。同一计划可能包含多个端点。不能把它解释为逐条网络传输完成时间，不能仅凭这一项诊断 RDMA 拥塞。相同声明重复回放、相同计划位重复出现都只计一次。
- 缺行、身份冲突、遥测溢出和未观测到完成时，输出不完整或未确定。MSCCL、Pivot、图捕获等路径若没有可追踪的 P2P 子任务，仅可获得声明。混合组、单对 PP 和重复方向不会被当作可配对的原生交换。
- `GroupedP2P` 是本地组形态候选。未知收发方向保留为未知，不会补零，也不跨 rank 强配。没有原生边界时不据此裁决 H2。

## 如何区分晚到、通信阻塞和后续传播

在支持的分组 Send/Recv 路径上，采集器按原生交换序号、通信域、对端、方向和分片记录设备原语推进。每个方向保留已推进的字节数、等待计数及扣除该等待后的本地执行计数。接收侧观察数据就绪，发送侧观察缓冲区可用空间。设备计数以同一设备上的单调计数器刻度为单位，不能用来比较两台机器上的绝对时刻。推进到某个字节数不代表远端专家已消费这些 Token。

- `peer_coverage=complete` 表示所有非自身方向均留有完成证据，累计字节数逐向匹配声明。旧格式只有执行计划位图，无法从中恢复方向性等待。缺少必要证据时请检查缺口记录。
- S1 表示入场异常。分析器将每个成员相对上一次交换完成至本次提交之间的本地间隔与同组其他成员对照，并核实其他成员确实在等该成员。它定位到迟到的参与者，无法仅凭这些记录确定具体的上游计算算子。
- 如果部分成员的前次完成记录晚于本次提交，又缺少同一执行流的依赖证明，分析器把它们的入场间隔视为未知。只有在所有可能取值下都显著晚到，且有接收方等待印证，才据此确认异常。此时 `entry_excess_is_lower_bound=true`，`entry_excess_ms` 为保守下界。`admission_unknown_ranks` 和映射成功时的 `global_admission_unknown_ranks` 列出无法测出间隔的成员。缺口成员不参与晚到定责，这一轮也不更新入场基线。
- S2 要求同一条有向边上的两端证据相互支持。发送端扣除等待后的异常执行时间与接收端数据等待相符时，输出 `stalled_edges`。它表示阻塞位置，不能直接认定为网卡故障。两类独立证据同时成立时报告 S3。
- 持续缺席 H1 和持续停止推进 H3 沿用分析器的 `--hang-s`。运行中读取的多次快照须能证明等待还在增长。在途报告带 `provisional=true`，与事后最终判定分开。若需要恢复前观察，快照间隔应足以在目标故障持续时间内留出至少两次观测并覆盖判定窗口。
- `kind=propagation` 表示后续交换仍受已发现的上游异常影响的候选证据。用 `upstream_op_count`、`global_upstream_roots` 和 `chain` 复核源头。该行的 `roots` 为空，不能把后续所有等待成员计为新增故障。只有同通信域、同一提交线程和流的连续交换可建立这一关系。只有同一成员在每一跳都保留了对应关系，传播链才会延伸。`observed_overlap_ranks` 记录对端在途或排队快照支持的重叠成员。仅有完成轮询重叠时证据较弱。超过 32 个序号只保留源和最近 31 个序号并标记 `chain_truncated=true`。跨通信域、跨流与自定义通信核需要单独的依赖证据。

等待计数取同方向各分片的最大值，执行计数先在各分片内扣除等待再取最大值。两项可能来自不同分片，不能相加推导总耗时。`counter_discontinuity` 标记不可用于定责的计数器回退。启动阶段没有本通信域历史、样本丢失或前序关系不明时，不保证能识别全部异常。

跟踪使用原有类型 15 的扩展阶段，升级时须同步更新所有读者。采集和分析均无需读取模型张量内容。请分别检查健康训练、有效载荷、零字节方向、持续等待和异常后的完成情况。

## 资源和边界

Dense 的 16 B 帧保持不变。交换另用进程预算内的 32 B 映射单元，每个方向的每个分片独占一格，日志仍为 2,088 B 步长。类型 15 的每条声明片可容纳 112 个对端，计划完成见证按每 32 个对端一个方向位图聚合。在 8 卡的常规单计划中每个 rank 每次交换通常增加两条记录。每进程使用既有的有界执行计划队列，队列不足时显式报告缺口。中央分析默认最多保留 4,096 个在途条目和约 104.9 万个对端、方向或位图单元。在线拉取会将同批次的大块交换记录按节点轮流处理，维持每个节点的原顺序。若节点长时间失联或超出上限，仍会报告证据缺口。精确对账的总工作量随通信域成员数呈平方增长。已实测到 8 节点、64 卡。尚未测量长时间负载下的步时增量。
