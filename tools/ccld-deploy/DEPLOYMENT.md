# CCL-D 在线与离线部署手册
RCCL 版 · Linux / HIP · PyTorch 与 Megatron · 2026.12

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

> 需要边训练边读文件，请先看第 10–11 页。TCP 在线模式见第 3–4 页，普通离线回放见第 5 页，独立 CPU 部署见第 6 页，滚动保留设置见第 9 页。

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

在已分配的训练节点执行。先完成第 2 页的路径设置，再进入原训练工作目录。每个示例都是一次独立运行，任选一种，使用全新的输出目录。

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
# 将 CCLD_RUN 设为本次打印的目录，KIT 与第 2 页相同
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
应把启动器放到原多机命令中每台机器实际执行的那一层。若原脚本已经负责 srun 调度，在它的 srun 内接入。每卡一个 Slurm 任务的作业请用第 6 页的分角色方式。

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

若分析主机也能访问同一共享目录，设置一个全新的 CCLD_RUN。在不同终端分别执行下面的命令，双机的节点编号分别为 0 和 1。收尾顺序见第 6 页。
```bash
python3 "$KIT/deploy.py" init online 2
python3 "$KIT/deploy.py" agent "$I" "$IP"
python3 "$KIT/deploy.py" center
python3 "$KIT/deploy.py" train "$I" -- bash train_node.sh
```
第一行只执行一次。各训练机设置本机 I 和 IP 后执行第二行。Agent 都就绪后，在分析主机执行第三行。center.log 就绪后各训练机执行最后一行。此方式无二进制副本，收尾后安全移除 pull.token。

> 多网卡节点可在各节点设置 CCLD_BIND_IP 或传 --bind。节点 0 必须能访问每个 Agent 的 TCP 端口。默认 --wait-s 180 用于启动及收尾协调，不限制训练总时长。

## 05  离线训练，滚动保留最近的通信

随附启动器默认只留最近 4096 次通信，每节点为滚动存储预留 256 MiB。默认每节点只启动一个记录进程。若需训练时自动分析滚动文件，加 --watch，见第 10–11 页。手工预加载时可按本节配置自动滚动。

### 保留现有 LD_PRELOAD 训练命令

适用于新编译的 RCCL。构建目录中需同时保留 `librccl.so.1` 和旁边的 `ccld-offline/`，训练环境应提供带 sqlite3 的 Python 3.10 或更新版本。旧库无法识别这组参数，仍可能写出全量文件。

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

训练结束后在干净终端执行一次回放。将下列路径替换为本次实际路径。执行前确认每个节点的 `status.json` 已写完，关注 `source_drops`、`unfinished_streams`、`rank_stream_losses` 和 `pressure_evictions`。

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
双机使用第 4 页的节点参数，将 online 换成 offline 并移除 --save-bin 和 --bind。所有节点配置相同。若仅按时间保留，设置 KEEP_OPS 为 0、KEEP_SECONDS 为正数。实际变量需带完整前缀。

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

### 3   确实需要全量原始文件时

```bash
export CCLD_RUN="$PWD/ccld-full-$(date +%Y%m%d-%H%M%S)"
python3 "$KIT/ccld_run.py" offline --full-trace -- bash train_node.sh
python3 "$KIT/deploy.py" replay
```
明确指定 --full-trace 后，各进程直接在 traces/node-编号/ 下写 .ccldbin，磁盘占用会随训练增长。此方式建议只用于短时复现。

> 使用启动器时设置 `CCLD_OFFLINE_*`。启动器会打印生效的策略。请勿在被启动的训练脚本中重设预加载库、输出目录或清除节点 socket。

## 06  分角色部署，独立 CPU 主机分析

需要把分析器放到独立主机，或没有共享目录时，可直接使用仓库命令。以下与自动启动二选一。各端先按第 2 页设置环境。示例为两台训练节点与一台分析主机。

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
全量离线只检查各节点有非空文件。滚动离线请再检查第 9 页的范围和缺口。不要只凭训练返回码或文件大小判断诊断是否完整。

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

> 假设组内顺序对应全局 [1, 3, 5, 7]，则 roots 为 [0, 2] 时 global_roots 为 [1, 5]。空列表表示没有列出已确认根因，null 表示映射不可用。候选和 detected 不等于最终定责。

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
按第 5 页启动一次新的短任务并回放。用 retention.json 的 operations 除以 rank0_span_s 估算每秒通信次数。实测某组每步 21 次通信，640 次仅覆盖约 0.76 秒。若要保留 10 分钟，应优先用时间限制，在代表性负载下复核空间是否足够。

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

在原离线命令上加 --watch。每台训练机负责写入本机的滚动库，节点 0 启动一个常驻分析器，从共享目录读取已提交的新批次。训练进程不需要配置 CCL-D 的 TCP 地址。

### 1   单机直接启动

```bash
# 先按第 2 页设置 KIT、CCLD_HOME、CCLD_LIB 和 PYTHONPATH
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
多机要求共享目录支持跨节点 SQLite 文件锁、独占锁、缓存一致性和原子重命名。若只有节点本地盘，或文件锁未经确认，请使用第 4 页的 TCP 在线模式。切勿关闭数据库锁。

### 3   查看结果

```bash
# 在另一终端设置相同的 KIT、CCLD_HOME、PYTHONPATH 和 CCLD_RUN
python3 "$KIT/deploy.py" status
tail -f "$CCLD_RUN/watch.jsonl"
```
按 Ctrl+C 退出查看。仅在映射 verified 时采用 global_roots。S1 指通信晚入场。若 entry_gap_is_lower_bound 为真，入场差为下界。

> 每次训练使用新的作业目录。该功能需完整使用新版启动包，不能接管原生 .ccldbin 或旧版滚动库。请勿与 online 或 --full-trace 同开。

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
| cursor / committed | 两个数组按节点一一对应。前者为处理位置，后者为最近看到的提交位置。差值持续扩大时检查分析 CPU 和共享盘延迟。 |
| coverage_ok | 出现 false 或 coverage_gap 时存在证据风险。缺口不构成任何 Rank 的定责证据。 |
| updated_ns | 运行期间应持续更新。长时间无变化时检查 watch.log、各节点采集日志和进程状态。 |
| reader_ack | 各节点的 status.json 显示已确认批次。delayed_trims 记录为保护未读数据而暂缓清理的次数。 |

### 2   中断后恢复

训练期间，自动启动器若发现常驻分析器被 SIGKILL 终止，会尝试重启一次。手动停止或遇到损坏数据时请检查日志，确认旧进程已退出后，用原目录恢复。
```bash
python3 "$KIT/follow.py" "$CCLD_RUN"
```
手动接入普通滚动任务时，未读数据没有自动保护。恢复时，使用仍保留的历史重新建立基线和未完成操作状态。已确认的旧结果不会重新推送。若未读记录被回收，输出覆盖缺口，从仍共同可见的范围重建。旧历史丢失后无法保证与连续运行完全一致。

跨节点写入速度不一致时，常驻分析器根据最早未收齐的通信操作，优先读取仍缺成员的节点。领先节点的未读批次暂留在它的滚动数据库里，不会提前确认已读。训练无需等待分析器。排查延迟时，可逐节点比较 `watch-status.json` 的 `cursor` 与 `committed`，并检查 `rolling/node-*/status.json` 中的 `source_drops` 和 `pressure_evictions`。游标短时落后并不代表数据丢失。若未读记录因硬容量限制被回收，或来源本身丢失数据，仍按覆盖缺口处理。收尾时还须核对 `coverage_ok`，仅凭游标追平不能证明每次操作都已完成成员匹配。

### 3   训练后复核

自动模式检查 finished.json 中各训练退出码为 0、basic_checks_ok 为 true，并查看 watch 的 state 和 coverage_ok。需要原始数据对照时，按第 5 页回放，使用相同的诊断参数。analysis.jsonl 只反映共同保留区间，watch.jsonl 可包含更早的结论。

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
