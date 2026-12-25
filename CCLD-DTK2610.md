# CCL-D 与海光 RCCL 2.27.7

> **跨机专家并行**　[升级与结果解读](tools/ccld-deploy/DEPLOYMENT.md#跨机专家并行)。从本分支 `ba2e095` 升级，只需同步 `ccld/` 和 `tools/ccld-deploy/`，无需重编 RCCL。直接用 LD_PRELOAD 自动滚动采集时，请一并更新库旁的 `ccld-offline/rolling.py`。早期库若缺少原生交换分片采集，则需要重新编译。使用逐对端采集时，保留 RCCL 默认通道设置即可。H2 结果行会直接给出优先核查的 Rank 和冲突字节数。

> [RCCL AlltoAll 和 AlltoAllv 对账](ccld/ALLTOALL.md)默认关闭。升级采集库、节点工具和分析器后，在所有训练进程设置 `NCCL_CCLD_ALLTOALL_ENABLE=1`。

## 基座与使用范围

本目录基于海光 [rccl-dtk 的 dtk-26.10 源码](https://github.com/HYGON-AI/rccl-dtk/tree/26e138bea1664b9bdae80e3d5b87a857ff675ea0)，在 DTK 26.10、Python 3.12 的 Megatron Core 0.19.2 训练容器内完成验证。CCL-D 采集与启动脚本最初移植自 `rccl` 的 `d75b461`。当前分支包含滚动读取、Tree 分支证据和同一次 Ring 操作的主机与设备联合裁决。请从本分支运行分析器和部署工具。实际验证范围见[验证记录](tools/ccld-deploy/VALIDATION.md)。

镜像原库的构建标识为 `3b793e3`。公开分支和镜像同属 2.27.7，公开头文件逐字节相同。仅有这些证据无法断言内部分支与公开分支逐行相同。需要精确复现厂商构建的场合，请使用与该标识对应的完整源码和编译参数，重新应用增量并验收。

## 构建与核验

下方为常规构建。要观察提交前的主机同步和提交后的设备排队，请改用[在线输入证据构建示例](tools/ccld-deploy/NATIVE_INPUT.md)。每次调用构建脚本都需显式传入 `CCLD_HOST_INPUT=ON`，否则默认关闭。用独立的构建目录并将 `CCLD_LIB` 指向新库。

若需[直接滚动采集](tools/ccld-deploy/DEPLOYMENT.md#保留现有-ld_preload-训练命令)，请重新构建并随库一起部署同目录生成的 `ccld-offline/`。旧成品包只支持用启动器滚动采集。

成品包已含 `build-ccld-gfx936/librccl.so`。解压后进入 `CCL-D`，可先运行 `sha256sum -c LIBRARY.sha256`，再直接用下方的路径变量和接口检查命令。从 Git 检出本分支后，可在目标环境中按下方步骤构建。默认构建不需要初始化上游单元测试和可选 SHCA 插件子模块。在目标镜像内打开新终端，确保没有旧版 RCCL 预加载。站点的 HIP 运行库、驱动设备和 RDMA 插件沿用原有训练环境。示例使用 gfx936。

```bash
cd /shared/apps/CCL-D
export CCLD_HOME="$PWD"
export KIT="$CCLD_HOME/tools/ccld-deploy"
export CCLD_LIB="$CCLD_HOME/build-ccld-gfx936/librccl.so"
export PYTHONPATH="$CCLD_HOME${PYTHONPATH:+:$PYTHONPATH}"
JOBS=12 bash "$KIT/build-dtk2610.sh"
```

如使用同环境下已编译的候选库，可跳过编译并单独执行核对。若库在别处，先将 `CCLD_LIB` 指向其实际路径。同一作业所有节点使用相同的文件和构建配置。

```bash
python3 "$KIT/check-native.py" "$CCLD_LIB" /opt/dtk/lib/librccl.so
```

此步骤检查镜像原库导出的 nccl/rccl 接口、PyTorch 动态引用、共享库依赖，以及实际加载路径和运行时版本。接口齐全只能说明链接检查通过。通信正确性、遥测和性能分别验收。

## 日常开发如何缩短构建时间

- 只改 Python 分析器或启动脚本时直接用同一原生库，重新启动相应的分析或部署进程。若改动二进制协议、原生插件或库接口，需要重建受影响的组件并核对版本。
- 修改原生代码后，在同一镜像、源目录和构建目录中重复运行构建脚本。构建配置没有变化时跳过主动的 CMake 重新生成，由 Ninja 判断受影响的目标。保留整个构建目录和源码的原时间戳。迁移镜像、编译工具链或架构时使用新的构建目录。
- 如需多轮修改主机端代码，可从首次构建起使用下方可选设备链接缓存。它只处理已经验证的 gfx936 设备链接命令。首次仍需完整链接。仅在私有本地构建目录内保存上一组设备产物和摘要。不要在不同用户间共享缓存。基础构建默认不开启缓存。

```bash
export CCLD_USE_LINK_CACHE=1
JOBS=12 bash "$KIT/build-dtk2610.sh"
```

缓存对设备输入文件逐字节求摘要，考虑顺序、代码生成参数、链接器文件及运行库。输入变化、摘要不符或遇到无法识别的命令会重新调用工具链。主机侧始终重新链接发生变化的原生对象。首次开启或变更缓存方式会更改构建参数，建议在独立目录操作。默认设备代码生成使用 `CCLD_GPU_CODEGEN=1`，可用 `2` 选择较高优化级别。它与 CCL-D 运行时的计数模式独立。两种构建的训练性能需要分别测量。

## 接入训练

[部署手册](tools/ccld-deploy/DEPLOYMENT.md) 包含多机命令和故障排查。单机训练在原有分布式启动命令外加一层启动器即可。以下两种模式任选一种，每次使用全新输出目录。请将命令中的训练入口和参数替换成已经通过原版训练验证的内容。

```bash
export CCLD_RUN="/shared/jobs/$USER/ccld-${SLURM_JOB_ID:-local}-$(date +%s)-$$"
python3 "$KIT/ccld_run.py" online -- torchrun --standalone --nproc-per-node=8 train.py
```

```bash
export CCLD_RUN="/shared/jobs/$USER/ccld-${SLURM_JOB_ID:-local}-$(date +%s)-$$"
export CCLD_OFFLINE_KEEP_SECONDS=600
export CCLD_OFFLINE_MAX_MIB=512
python3 "$KIT/ccld_run.py" offline --watch -- torchrun --standalone --nproc-per-node=8 train.py
```

若日志提示 `destroy_process_group() was not called`，请让每个训练进程在脚本正常结束时显式销毁进程组。对于不便改源码的普通 Python 脚本，可把入口放在 torchrun 与训练脚本之间。已有正确清理逻辑时无需使用。仅用于脚本返回后不再使用进程组的独立训练。它不会为异常退出补写结束事件。

```bash
unset CCLD_RUN
python3 "$KIT/ccld_run.py" online -- torchrun --standalone --nproc-per-node=8 "$KIT/torch_entry.py" train.py
```

启动器将库加载范围限定在本次训练命令。无需覆盖镜像中的系统库，原始训练命令仍可独立运行。使用 `--watch` 时查验 `finished.json`、`watch-status.json`，再看 `watch.jsonl`。对于已关闭的滚动目录或在线模式使用 `--save-bin` 时，可以额外核查实际留存的原始记录。

```bash
python3 "$KIT/check-capture.py" "$CCLD_RUN"
```

`complete_by_profile` 统计各类通信完成记录，单位为单个 rank 的操作记录。滚动模式只统计所有成员共同可读的最近区间。正常淘汰和数据丢失需分开解释。映射完整性检查只验证每个组的成员是否给出唯一的全局编号，实际映射还应和训练分组对照。请勿根据原始记录条数直接推断根因精度。

## 移植边界

- RCCL 自身提供扩展初始化、通信组缩减、内存窗口、流水线及累加接口。CCL-D 沿用海光的实现和内核派发键，查找失败在写入无符号索引之前返回错误。构建脚本默认关闭厂商与 CCL-D 两套故障注入开关。
- 内核采集和节点采集器无需修改 PyTorch。PyTorch 的进程组是调用方，需核实其实际引用及加载的 RCCL。全局编号取自训练进程的 `RANK` 与 `WORLD_SIZE`。选用跨层交接适配器时，还需单独验证该 PyTorch 版本的异步 Work、合并提交和流依赖语义。
- 计数和方向性等待依赖实际的算法、协议、操作和开关。Ring 与 Tree 使用不同的邻居关系。广播、规约、符合条件的混合执行计划以及单操作对称内核、PAT 按完成边界留证。不能从这些记录推断通道级方向等待。发送和接收可用 `NCCL_CCLD_P2P_ENABLE=1` 开启。图捕获等缺乏可靠证据的路径保留覆盖缺口。
- 新版 P2P 任务池按实际任务大小分配元信息。纯代理路径的完成事件排在数据复制和代理同步之后。多进程、跨节点及具体组网下需分别实测。
- 仅为额外的 Dense 分析器单测构建本机扩展时，可运行 `c++ -std=c++17 -O2 -shared -fPIC ccld/analyzer/dense_batch.cc -o ccld/analyzer/_dense_batch.so`。不同系统之间请使用源代码重建这个文件。
