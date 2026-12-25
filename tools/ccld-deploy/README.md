# CCL-D 在线诊断与滚动离线分析

> **本次升级**　从本分支 `ba2e095` 升级，只需同步 `ccld/` 和 `tools/ccld-deploy/`，无需重编 RCCL。直接用 LD_PRELOAD 自动滚动采集时，请一并更新库旁的 `ccld-offline/rolling.py`。详见[连续弱 S1](DEPLOYMENT.md#如何复核连续弱-s1)与[覆盖缺口排查](DEPLOYMENT.md#回放返回-2-时如何排查)。

> **跨机专家并行**　较早版本若缺少[原生交换分片采集](DEPLOYMENT.md#跨机专家并行)，需重新编译本分支 RCCL。逐对端观测可沿用 RCCL 自动选择的通道数。

> [RCCL AlltoAll 和 AlltoAllv 逐对端诊断](../../ccld/ALLTOALL.md)默认关闭。升级采集库、节点工具和分析器后，在所有训练进程设置 `NCCL_CCLD_ALLTOALL_ENABLE=1`。

[训练结束后并行回放](DEPLOYMENT.md#封存后并行回放)可在独立目录重新分析所有仍保留的记录。使用 `python3 "$CCLD_HOME/tools/ccld-deploy/follow.py" "$CCLD_RUN" --replay-to "$out"`，要求作业已正常封存，`$out` 为作业目录以外的新路径。不会更新原作业的读取进度。

本目录对应海光 DTK 26.10 上的 RCCL 2.27.7 原生移植。请将同版源码、库与启动器成套使用。需要带 sqlite3 的 Python 3.10 或更新版本。

[部署手册](DEPLOYMENT.md) · [PDF 含在线接入附录](CCL-D-RCCL-Deployment.pdf) · [验证范围](VALIDATION.md)

### 何时需要重新编译

现有启动器仍然每台节点运行一次。需要额外区分主机晚到、前序同步和设备排队时，请按[在线输入证据接入](NATIVE_INPUT.md)构建带 `CCLD_HOST_INPUT` 的 RCCL，使用同一提交的 Agent 和分析器。已有旧库或离线记录不能补出这类输入证据。Tree 分支等待采集通过 `NCCL_CCLD_TREE_WAIT_ENABLE=1` 单独开启。

### 原有 LD_PRELOAD 训练脚本

新编译的库支持[直接滚动采集](DEPLOYMENT.md#保留现有-ld_preload-训练命令)。保留原来的采集开关和输出目录，在训练脚本中设置 `NCCL_CCLD_OFFLINE_KEEP_SECONDS=600` 与 `NCCL_CCLD_OFFLINE_MAX_MIB=256` 即可。每个节点共享预算，部署时将 `ccld-offline/` 与新库放在一起。下文的启动器仍可用于自动开启常驻分析。

**无损 Compact 与滚动窗口**  日常长训用 `offline` 或 `offline --watch` 生成 `recent.sqlite`，无需转换。已有原始 `.ccldbin` 时，可用 `trace_agent pack` 生成保留全部通道的 `.ccldt`，再用 `trace_agent verify` 逐条比对。旧摘要缺失的字段只能从原件重建。[部署手册第 12 节](DEPLOYMENT.md#12--无损-compact-归档与核验) 提供批量操作步骤。

## 先做在线验收

请在已配好驱动、设备和 PyTorch 的训练容器内执行。先按[构建说明](../../CCLD-DTK2610.md)准备库和同版脚本，并确认镜像原库路径。如果原训练命令本身使用了 RCCL 预加载，先移除旧库的设置。以下例子使用一个已分配的 8 卡训练节点。

```bash
export CCLD_HOME=/shared/apps/CCL-D
export KIT="$CCLD_HOME/tools/ccld-deploy"
export CCLD_LIB="$CCLD_HOME/build-ccld-gfx936/librccl.so"
export PYTHONPATH="$CCLD_HOME${PYTHONPATH:+:$PYTHONPATH}"
python3 "$KIT/check-native.py" "$CCLD_LIB" /opt/dtk/lib/librccl.so
unset CCLD_RUN
python3 "$KIT/ccld_run.py" online -- torchrun --standalone --nproc-per-node=8 "$KIT/check_collective.py"
```

每个进程都应输出 `CCLD_CHECK_OK`。在启动器显示的结果目录中核查 `finished.json` 和 `analysis.jsonl` 末行的汇总。训练返回码应为零，8 卡自检应有 1,032 条 AllReduce 完成记录，通信组缺口和未完成组均为零。FP64 时间归约也需要对应内核，即使模型权重使用 BF16。

自检通过后，使用相同环境将原前台训练命令交给启动器。默认不保存原始二进制副本，无需手填 socket。若需要短期留证，在 `online` 后追加 `--save-bin`。多机请先看[部署手册](DEPLOYMENT.md)。

```bash
python3 "$KIT/ccld_run.py" online -- bash train_node.sh
```

## 从已有的离线命令升级

在新版启动器的 `offline` 后加 **`--watch`**。每台机器运行一次启动器，保留原训练参数和组网方式。每次训练使用新目录。节点 0 自动启动一个 CPU 分析进程，在所有节点结束后读完已提交的批次并退出。单机无需填写套接字、IP 或端口。

```bash
export CCLD_HOME=/shared/apps/CCL-D
export KIT="$CCLD_HOME/tools/ccld-deploy"  # 独立安装时指向解压后的脚本目录
export CCLD_LIB="$CCLD_HOME/build-ccld-gfx936/librccl.so"
export PYTHONPATH="$CCLD_HOME${PYTHONPATH:+:$PYTHONPATH}"
export CCLD_RUN="$PWD/ccld-$(date +%Y%m%d-%H%M%S)-$$"

# 以下两项为示例。按时间保留时不需要填写每个通信组的次数。
unset CCLD_OFFLINE_KEEP_OPS
export CCLD_OFFLINE_KEEP_SECONDS=600
export CCLD_OFFLINE_MAX_MIB=512

python3 "$KIT/ccld_run.py" offline --watch -- bash train_node.sh
```

替换路径和最后的原训练命令。脚本应在前台运行至本机所有训练进程退出。若不需要常驻分析，移除 `--watch` 即可。默认未设置保留策略时，按每个通信组每个 Rank 最近 4096 次通信保留，每节点预算为 256 MiB。

### 双机 Slurm 示例

在已有分配内执行，沿用上面的路径和保留配置，统一设置一次新的共享目录。脚本原本若含 srun，请将包装命令放到每节点实际执行训练的那一层，避免重复启动。

```bash
export CCLD_RUN="/shared/jobs/$USER/ccld-${SLURM_JOB_ID}-$(date +%s)"
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --export=ALL \
  bash -c 'exec python3 "$KIT/ccld_run.py" offline --watch \
    --nodes 2 --index "$SLURM_NODEID" -- bash train_node.sh'
```

请核对训练端 `MASTER_ADDR` 是实际运行 torchrun 节点编号 0 的主机。Slurm 可能重排节点，分配内可先用 `scontrol show hostnames "$SLURM_STEP_NODELIST"` 核对作业步骤的顺序，或查看 `node-ready-0.json`。训练的 `MASTER_PORT` 由原训练脚本配置，同一任务各机保持一致。

多机要求所有节点看到同一个专用目录，支持可靠的跨主机 SQLite 文件锁、独占锁、缓存一致性和原子重命名。上线前确认站点文件系统满足要求。若各机只写本地盘或文件锁不可靠，请选原有 `online` 模式。不要关闭数据库锁。请保留每个滚动库旁的 `recent.txn` 文件。采集器和分析器通过它错开短事务，运行期间不能删除或替换。

## 训练中查看结果

运行中查看，或在任务结束后检查。请在同一环境的另一个终端把 `CCLD_RUN` 设为启动器打印的目录。无需指定每个 Rank 的文件。

```bash
python3 "$KIT/deploy.py" status
tail -f "$CCLD_RUN/watch.jsonl"
```

按 Ctrl+C 结束查看。若只读摘要，可随时对当前结果运行下面的命令。

```bash
python3 -m ccld.analyzer.results "$CCLD_RUN/watch.jsonl" --summary-only
```

| 文件 | 应核对的内容 |
| --- | --- |
| `watch.jsonl` | 常驻分析结果，按行追加。看 `kind`、`comm_hash`、`op_count`、`roots` 和 `global_roots`。仅在 `rank_mapping_status=verified` 时采用全局编号。空文件可能表示正在学习基线。 |
| `watch-status.json` | `state` 为 watching、rebuilding、resyncing、finished、stopped 或 error。逐节点比较 `cursor` 与 `committed`。记录的是最近一次检查的进度，运行中还需确认 `updated_ns` 在刷新。 |
| `watch.log` | 自动启动、结束标记和异常原因。 |
| `rolling/node-编号/recent.sqlite` | 按节点保留的压缩原始记录。不要在训练时拷贝、清空、手工改写或替换数据库。 |
| `finished.json` | 自动模式收尾报告。核对所有 `training_exit_codes`、`basic_checks_ok`，以及 `watch.state=finished`、`watch.coverage_ok=true`。 |

`detected` 等中间结论和 `provisional` 暂定结果需要更多证据。出现 `coverage_gap` 或 `coverage_ok=false` 时，不能依据缺失数据确认根因或宣布健康。训练进程返回 0 只说明训练本身正常退出。

### 解释多 Rank 的 S1

当 `kind=detected` 且 `roots=[]` 时，即使有 `global_compute_candidates`，也仅表示候选。达到重复要求后才可能输出正式根因。

同一次通信有多名晚入场成员时，先核对同机其他成员的入场和结束记录。同一台机器上若全组成员都晚入场，动态签名基线下的 Ring AllReduce 还可用此前至少两次同签名、完整且耗时正常的操作估计时间差的上下界。仅比较各自机器的经过时间，并对时钟漂移留余量。若 `entry_check=verified_collective_bounds`，`entry_gap_ms` 是入场差的保守下界。无本机参照且跨机证据不足时，候选集合不应当作定责结果。

跨机时，同一组、同一签名的 Ring AllReduce 也可能处于不同排队状态。当每个成员都已完成前一笔操作才提交本次通信时，可单独学习这类操作的正常耗时。只有晚入场间隔与历史证据同时成立，才启用补充判定。结果中的 `baseline_scope=signature_without_pending_predecessor` 标识这条路径，普通通信慢的阈值保持原值。

`S1` 表示在通信边界观察到晚入场，具体原因需结合更早的通信、计算和主机调度记录。不同通信组分别输出。相同训练步内多个组的结果不能直接合并成同一条通信故障。

## 读取节奏与保留策略

- 每节点一个记录进程接收本机 Rank 的数据，按批量或约半秒的定时条件提交。分析器用只读短事务取得新增压缩块，释放读锁后再解码。追平时默认约隔 0.2 秒查询，积压时连续读取。汇总不使用 CCL-D 的 TCP 端口。训练和共享文件系统仍会使用各自的网络。
- 记录进程将本机接收与落盘分开。积压时合并并无损压缩完整记录，待处理队列每节点限制在 128 MiB 有效载荷、最多 4096 块。它占主机内存，与磁盘预算分开。可在各节点的 `status.json` 查看 `receive_peak_bytes` 和 `receive_compressed_blocks`。持续积压、断流或重连会导致覆盖检查失败，需查看 `collector-编号.log`、检查 CPU 和共享存储性能。切勿将失败当作无异常。
- 原分析器持续维护动态基线、慢故障窗口和未结束操作。仅当各节点都已追到所读的提交位置，才允许依据暂缺成员判断 Hang。提交间隔、读取间隔与诊断阈值各自独立。默认慢故障窗口 60 秒，Hang 阈值 300 秒。文件可见性及分析处理时间会增加延迟。可在 `--` 前添加 `--analyzer-arg=--poll-s=0.5` 调整查询间隔。
- 600 秒是保留目标。每节点 512 MiB 的示例预算包含滚动库的事务空间，**自动 --watch 模式会保护还没读到的数据**。分析器按节点确认批次，记录进程根据确认位置暂缓清理，因此实际保留范围可能临时超过时间或次数目标。分析器追平后恢复清理。仍在执行的操作也会占用空间。容量紧张时以空间预算为先，可能回收未读的已完成记录并报告缺口。复核 `rolling/node-编号/status.json` 的 `pressure_evictions`、`source_drops`。如盘满或未完成操作挤占预算，检查采集日志和覆盖状态。
- 原始记录滚动回收后，已经写出的诊断结果仍能查看。结果文件、日志和人工导出另占空间，未纳入滚动库预算。运行中请勿截断或轮换 `watch.jsonl`，分析器恢复时会校验它的长度。长期训练需监测剩余空间。

节点结束时会在数据库中提交结束标志，分析器确认所有库均结束且追平才正常退出。检查各节点 `rolling/node-编号/status.json` 的 `reader_ack` 与 `watch_head`。前者是记录进程封存前看到的最近一次确认位置，`delayed_trims` 表示为保护未读数据推迟清理的次数。结束前等待确认有时限，是否最终读完以 `watch-status.json` 的进度、状态和覆盖为准。

**需要复算时请留足基线历史。** 即使目标操作仍在，较早的基线和重复证据也可能已过期。训练期间保存的 `watch.jsonl` 用于核对当时的结论。只回放剩余记录会重新学习，可能漏掉当时已确认的异常。参见[实机复验](VALIDATION.md)。

## 中断与恢复

1. 自动模式下，节点 0 的启动器在训练期间检测到分析进程被 SIGKILL 后，会尝试重启一次。手工停止、损坏数据等情况不会反复重启。监测进程异常退出会提示检查，已在运行的训练继续执行。
2. 已使用**本包**启动普通滚动离线训练时，也可在节点就绪后手动启动一个分析进程。停掉的分析器用同一命令恢复。自动启动时使用的诊断参数会从作业目录读取。手工接入未启用 --watch 的已有作业时，记录进程仍按原保留策略清理，无法追溯保护已过期的数据。若首次手工追加了诊断参数或环境设置，恢复时请保持相同。只允许一个实例写同一作业的结果。

```bash
python3 "$KIT/follow.py" "$CCLD_RUN"
```

3. 正常轮询仅取增量。进程首次接入、重启或发生覆盖缺口时，使用仍保留的历史重建内存状态，重建已处理区间时抑制重复告警。若旧历史已回收，`baseline_rebuilt_after_trim=true` 提醒重新检查基线样本是否充足。无法承诺与未中断运行完全等价。
4. 若清理越过未读批次，记录 `coverage_gap`，丢弃旧的未决状态，从各成员仍能共同覆盖的范围重建。已有缺口标记保持到作业结束。30 秒内持续超过 3 次重新同步尝试将停止分析并提示扩容。数据库损坏或作业身份改变也会停止。已被回收的证据无法还原。

## 训练后独立复核

```bash
python3 "$KIT/deploy.py" replay
cat "$CCLD_RUN/retention.json"
```

回放从仍保留的记录重新学习基线，输出 `analysis.jsonl`，与 `watch.jsonl` 分开。若曾调整诊断参数，回放时也需在 `replay --` 后传入相同的诊断选项。若共同窗口过短，回放可能无法重现旧告警，甚至只返回覆盖缺口。需要事后核验原始证据时，请预留足够的时间范围和容量。回放入口保护已有输出，重复试验请使用独立输出路径。

本功能只适用于本包生成的滚动库。旧滚动库继续用配套的回放入口。原生 `.ccldbin`、`--full-trace` 与 `online` 不使用 `--watch`。此版本未提供在线模式的跨主机时钟校准。

## 无卡自检

```bash
cd "$KIT"
python3 -m unittest -v test_rolling test_follow
```

实测范围见 [验证记录](VALIDATION.md)。升级请整体替换启动包，并使用新的作业目录。
