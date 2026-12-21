# RCCL AlltoAll 和 AlltoAllv 的采集与核对

这是面向 BW1000 的可选功能。发送方与接收方各自声明长度，CCL-D 在同一通信域、同一原生调用序号内对账。每个进程使用相同版本的库、节点代理、离线工具和分析器。尚未升级的读者可能拒绝类型 15 的记录。

## 使用

按对应 RCCL 分支的说明编译和加载库。在各训练进程首次创建通信域前增加以下环境变量。保留已有在线或离线设置。

```bash
export NCCL_CCLD_ENABLE=1
export NCCL_CCLD_ALLTOALL_ENABLE=1
```

`NCCL_CCLD_ALLTOALL_ENABLE` 默认为 0。开启后只为变长和等长交换启用计划记录，直接提交的成组收发会留下本地候选。要单独记录 PP 端点，还需配置已有的 `NCCL_CCLD_P2P_ENABLE=1`。不要把 DeepEP、自定义通信核、图回放次数或 Token 路由等同于这些 API 的调用次数。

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

## 资源和边界

沿用原有 16 B 进度帧和 2,088 B 记录步长。新类型 15 每条声明片可容纳 112 个对端，计划完成见证按每 32 个对端一个方向位图聚合。在 8 卡的常规单计划中每个 rank 每次交换通常增加两条记录。每进程使用既有的有界执行计划队列，队列不足时显式报告缺口。中央分析默认最多保留 4,096 个在途条目和约 104.9 万个对端或位图单元，超限降级。精确对账的总工作量随通信域成员数呈平方增长。已实测到 8 节点、64 卡。尚未测量长时间负载下的步时增量。
