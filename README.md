# CCL-D · 分布式训练通信异常诊断

**DTK 26.10 · RCCL 2.27.7 · 海光 BW1000（gfx936）**　|　当前分支 `rccl-dtk2610`

**Ring 慢通信**　每一票先核对该操作自身的输入等待，再判断方向是否持续。可在[根因记录](tools/ccld-deploy/DEPLOYMENT.md#如何读取根因与晚到记录)中查看实际支持操作与被排除操作。

**长时间训练使用 Watch**　已有上一版同分支 CCL-D 库可继续使用。请更新各节点的分析器与部署工具，并在分析环境重新执行 `python3 -B ccld/tools/build_snapshot.py` 启用新一版 CPU 批量解码。Dense 可对照测试 `NCCL_CCLD_COMMON_PROBE=1`。查看[大规模运行与积压排查](tools/ccld-deploy/DEPLOYMENT.md#dense-长跑与大规模-watch)了解进度、封存和覆盖检查。

CCL-D 用于定位 Dense 和 MoE 训练中的慢通信与挂起。一次 AllReduce 变慢，可能是某个 Rank 迟迟没有入场，也可能是所有成员到齐后数据仍然传不过去。CCL-D 对照各 Rank 的入场顺序、收发进度和等待方向，给出**受阻的通信操作、优先排查的全局 Rank 和判断依据**。

本分支包含带采集能力的 RCCL、节点采集工具和中央分析器，可接入现有 PyTorch / Megatron 训练。使用 DTK 26.04 的环境请切换到 [`rccl` 分支](https://github.com/GYDmedwin/CCL-D/tree/rccl)。

[部署手册](tools/ccld-deploy/DEPLOYMENT.md) · [PDF 版](tools/ccld-deploy/CCL-D-RCCL-Deployment.pdf) · [构建与移植说明](CCLD-DTK2610.md) · [验证记录与限制](tools/ccld-deploy/VALIDATION.md)

## 选择运行方式

| 需求 | 启动模式 | 在作业目录中查看 |
| --- | --- | --- |
| 训练中看诊断，并保留近期原始证据供复查 | `offline --watch` | `watch.jsonl`、`watch-status.json` 和每节点的 `recent.sqlite` |
| 训练中看诊断，无需滚动数据库 | `online` | `analysis.jsonl` 和 `finished.json` |
| 只采集，训练结束后再分析 | `offline` | `rolling/node-*/recent.sqlite`，封存后回放 |

**首次接入建议先做在线通信自检。** 长时间训练若需要事后复核，可选滚动 Watch。两种模式都由启动器管理进程和本机 Socket，训练脚本无需手工回填端口。

- **TCP 在线**　每台训练节点运行一个 Agent，本机所有 Rank 写入该 Agent。整个作业由一个中央分析器主动向各 Agent 拉取增量记录。
- **滚动 Watch**　每台训练节点运行一个采集器，写入本节点的滚动数据库。节点 0 上的 Watch 增量读取各节点已提交的批次。多机需要支持跨节点文件锁和缓存一致性的共享存储。

## 快速接入

### 1. 在目标训练环境中构建

先用原版 RCCL 跑通训练。在同一 DTK 镜像内打开未预加载其他 RCCL 的终端，准备 HIP 版 PyTorch、带 `sqlite3` 的 Python 3.10+、CMake、Ninja、`hipcc` 和 `hipify-perl`。源码路径请避开空格和冒号。

```bash
git clone --single-branch --branch rccl-dtk2610 https://github.com/GYDmedwin/CCL-D.git
cd CCL-D
export CCLD_HOME="$PWD"
export KIT="$CCLD_HOME/tools/ccld-deploy"
export CCLD_LIB="$CCLD_HOME/build-ccld-gfx936/librccl.so"
export PYTHONPATH="$CCLD_HOME${PYTHONPATH:+:$PYTHONPATH}"
JOBS=12 bash "$KIT/build-dtk2610.sh"
```

脚本默认构建 gfx936 完整训练库，关闭故障注入，完成后核对头文件、导出接口和 PyTorch 加载路径。保留镜像原库和站点 RDMA 配置。后续每个启动终端都要设置上面的四个路径变量。

### 2. 在一台已分配的 8 卡节点上自检

```bash
unset CCLD_RUN
python3 "$KIT/ccld_run.py" online -- \
  torchrun --standalone --nproc-per-node=8 "$KIT/check_collective.py"
```

确认 8 个 Rank 都打印 `CCLD_CHECK_OK`，并核对 `libraries` 中的实际库路径。自检会执行 FP64 和 FP32 AllReduce。终端的 `Run directory` 指向本次作业目录。

### 3. 接入现有训练

进入原训练工作目录。MoE 若需诊断 AllToAll / AllToAllv，先在所有节点设置 `export NCCL_CCLD_ALLTOALL_ENABLE=1`。其他[可选采集项](#按训练场景补充观测)也在启动前设置。

把下方 `--` 后的 `bash train_node.sh` 换成原来在**单个节点**前台执行的训练命令。脚本内已有 `torchrun` 时保留原命令即可。启动器会为训练子进程加载 `CCLD_LIB`，不要在脚本里再次覆盖 `LD_PRELOAD`。

**滚动 Watch 示例，目标保留最近 20 分钟**

```bash
export CCLD_RUN="$PWD/ccld-watch-$(date +%Y%m%d-%H%M%S)-$$"
unset CCLD_OFFLINE_KEEP_OPS
export CCLD_OFFLINE_KEEP_SECONDS=1200
export CCLD_OFFLINE_MAX_MIB=1024

python3 "$KIT/ccld_run.py" offline --watch -- bash train_node.sh
```

示例给每节点滚动存储分配 1024 MiB 预算。空间不足时可回放的历史会缩短，结果和日志另占空间。只需采集时去掉 `--watch`。需要全量原始文件时可单独选择 `offline --full-trace`，此时 `.ccldbin` 会随训练时长持续增长。

**只需 TCP 在线分析**

```bash
export CCLD_RUN="$PWD/ccld-online-$(date +%Y%m%d-%H%M%S)-$$"
python3 "$KIT/ccld_run.py" online -- bash train_node.sh
```

**多机训练**时，每个节点只运行一次启动器。下面以已有的 Slurm 双机分配为例，先在共享目录生成一次作业路径，再分发给两台机器。`train_node.sh` 仍负责原训练的主地址、节点编号和每机进程数。

```bash
export CCLD_RUN="$PWD/ccld-online-${SLURM_JOB_ID}-$(date +%s)-$$"
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --export=ALL \
  bash -c 'exec python3 "$KIT/ccld_run.py" online \
    --nodes 2 --index "$SLURM_NODEID" -- bash train_node.sh'
```

多机滚动分析沿用同一启动方式，将 `online` 换成 `offline --watch`，并在 `srun` 前统一设置保留策略。每次训练都使用全新的 `CCLD_RUN`，各节点共享同一个路径。

> **已有 `LD_PRELOAD` 脚本？** 可以[保留原启动命令](tools/ccld-deploy/DEPLOYMENT.md#保留现有-ld_preload-训练命令)。直接预加载需随库部署 `ccld-offline/`，设置 `NCCL_CCLD_ENABLE=1` 和新的 `NCCL_CCLD_OUT_DIR`。**只设输出目录会写出全量文件**。要启用滚动采集，再设置 `NCCL_CCLD_OFFLINE_KEEP_SECONDS` 和 `NCCL_CCLD_OFFLINE_MAX_MIB`，首次通信后检查 `$NCCL_CCLD_OUT_DIR/ccld-recent/rolling/`。上述启动器示例使用不带 `NCCL_` 前缀的保留参数。

## 按训练场景补充观测

首次创建通信组前，在所有训练节点统一设置所需采集项。保留 RCCL 原有算法和通道选择。

| 排查场景 | 需要的证据与配置 |
| --- | --- |
| Dense 集合通信 | `NCCL_CCLD_WAIT_ENABLE=1` 采集方向性等待。细分 Ring 的入场与通信阶段时，在 `online` 或 `offline --watch` 命令中追加 `--analyzer-arg=--baseline-scope=signature` 和 `--analyzer-arg=--ring-wait-phases`，放在 `--` 前。单机 Tree 分支等待另开 `NCCL_CCLD_TREE_WAIT_ENABLE=1`。 |
| MoE 专家交换 | [原生 AllToAll / AllToAllv](ccld/ALLTOALL.md) 的逐对端采集默认关闭。设置 `NCCL_CCLD_ALLTOALL_ENABLE=1`，核对非空收发、字节进度和对端等待。无需把每对端通道数固定为 2。自定义通信核绕过 RCCL 时无法从这些调用还原 Token 路由。 |
| 流水线与跨域等待 | 设置 `NCCL_CCLD_P2P_ENABLE=1` 记录 PP Send/Recv。给分析器提供本次作业的 `CCLD_DOMAIN_MAP`，用 [Watch 追踪跨域等待](tools/ccld-deploy/DEPLOYMENT.md#用滚动-watch-排查跨域等待)。[Megatron SP 标注](tools/ccld-deploy/DEPLOYMENT.md#megatron-序列并行标注)可按需启用。 |
| 提交前同步与设备排队 | 需要区分两者时，按[输入依赖观测说明](tools/ccld-deploy/NATIVE_INPUT.md)以 `CCLD_HOST_INPUT=ON` 构建并启用相应采集。常规构建默认关闭。 |

## 如何读诊断结果

在线模式查看 `analysis.jsonl`，滚动 Watch 查看 `watch.jsonl`。先按 `comm_hash` 和 `op_count` 找到同一次通信，再核对异常类型、全局编号和判定依据。

| 现象 | 诊断类别 |
| --- | --- |
| 通信变慢 | **S1** 输入晚到，**S2** 通信侧阻塞，**S3** 两类独立证据同时存在 |
| 通信卡住 | **H1** 成员未入场，**H2** 通信参数签名不一致，**H3** 通信进度停滞 |

1. **先查谁**　`kind` 是当前事件，存在 `root_kind` 时查看它指向的根因类别。`roots` 是通信组内编号，只有 `rank_mapping_status=verified` 时才按 `global_roots` 查训练进程。S3 分别看 `global_compute_roots` 和 `global_communication_roots`。
2. **结论有多确定**　`attribution_status=inferred` 表示多数证据支持的推定。`provisional=true` 仍待复核。`attribution_status=observed_late_only` 仅记录晚到，`kind=resolved` 表示等待解除。两者都不应作为新故障计数。
3. **是否由上游传播**　例如 PP 接收迟迟没有完成，同一 Rank 随后晚进 TP。若出现 `kind=wait_chain`，先从 `upstream_candidates` 查上游通信，再沿 `impacts[].predecessors` 复核依赖。两个通信组出现等待，可能只对应一个故障。

**训练进程退出后**，若看到 `kind=rank_exit`、`root_kind=H1`，先核对退出进程与首次缺席的通信。使用滚动 Watch 时，检查 `watch-status.json` 中的 `drain_complete` 和 `coverage_ok`，前者说明是否读到末批，后者说明证据覆盖是否完整。即使已读完，进程退出仍可能造成证据缺口。请保留整个作业目录，按[异常退出恢复步骤](tools/ccld-deploy/DEPLOYMENT.md#训练异常退出后保留已提交的证据)处理。

**[连续弱 S1](tools/ccld-deploy/DEPLOYMENT.md#如何复核连续弱-s1)**　多次交换共同指向同一晚到 Rank 时，查看 `global_roots` 和 `attribution_status=inferred`。`admission_series` 列出支持这次推定的操作，不能把每一条都算作一次告警。回放返回 2 时，按[覆盖缺口排查步骤](tools/ccld-deploy/DEPLOYMENT.md#回放返回-2-时如何排查)检查 `coverage_issues` 和 `coverage_examples`。

## 训练结束后复查

**异常退出后的回放**　节点缺少 `status.json` 时，先用标准回放检查已提交的 SQLite 数据。即使覆盖不完整，也可能得到推定根因。下一次训练前请同步更新节点采集器和分析器。仅用 LD_PRELOAD 自动滚动采集时还需更新库旁的 `ccld-offline/`。详见[异常退出恢复步骤](tools/ccld-deploy/DEPLOYMENT.md#训练异常退出后保留已提交的证据)。

正常封存的滚动作业可直接回放，传入包含所有节点数据的作业目录，无需把 `recent.sqlite` 转为 `.ccldbin`。`CCLD_RUN` 指向原作业，输出写到旁边尚不存在的新目录。

```bash
out="${CCLD_RUN%/}-replay-$(date +%Y%m%d-%H%M%S)-$$"
python3 "$KIT/follow.py" "$CCLD_RUN" --replay-to "$out"
```

查看 `$out/watch.jsonl` 和 `$out/watch-status.json`。回放只能覆盖仍保留的记录，原 Watch 结果可能包含更早的故障。排查积压或缺口可查阅[常驻分析进度](tools/ccld-deploy/DEPLOYMENT.md#如何判断常驻分析是否跟得上)与[封存后并行回放](tools/ccld-deploy/DEPLOYMENT.md#封存后并行回放)。

## 升级与版本来源

- 从本分支 `ba2e095` 升级，只需同步 `ccld/` 和 `tools/ccld-deploy/`，无需重编 RCCL。直接用 LD_PRELOAD 自动滚动采集时，请一并更新库旁的 `ccld-offline/rolling.py`。历史作业只需更新回放端。参见[升级说明](tools/ccld-deploy/DEPLOYMENT.md#如何读取根因与晚到记录)。
- 更早的库若缺少所需的原生采集能力，例如[跨机专家交换分片](tools/ccld-deploy/DEPLOYMENT.md#跨机专家并行)，需重编并在所有训练节点同步部署。更新分析器无法补回未采集的记录。

更多诊断选项见[单次慢故障确认](tools/ccld-deploy/DEPLOYMENT.md#单次慢故障的独立确认)、[批量解码](tools/ccld-deploy/DEPLOYMENT.md#批量解码快照)和[多通信域并行分析](tools/ccld-deploy/DEPLOYMENT.md#在线多通信域的并行分析)。

本分支在海光 [RCCL `dtk-26.10`](https://github.com/HYGON-AI/rccl-dtk/tree/26e138bea1664b9bdae80e3d5b87a857ff675ea0) 上集成 CCL-D。其上游基线为 [ROCm RCCL `rocm-7.2.0`](https://github.com/ROCm/rccl/commit/0d2c4fd4c5ea8aa96b4ac4eb468fb4146ab2c921)。RCCL 上游及海光 Hygon Information Technology Co., Ltd. 的 HCU 适配采用 BSD-3-Clause 许可。原始版权与第三方声明见 [LICENSE.txt](LICENSE.txt) 和 [NOTICES.txt](NOTICES.txt)。RCCL API 文档见 [docs](docs/)。
