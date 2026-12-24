# CCL-D for RCCL 2.27.7 · DTK 26.10

> **[滚动 Watch 跨域追踪](tools/ccld-deploy/DEPLOYMENT.md#用滚动-watch-排查跨域等待)**　滚动 Watch 会分开保留入场晚到和通信服务阻塞的证据。使用原生 PP 收发记录时，按收发方向和对端序号核对。多域出现等待时，先看 `wait_chain` 的上游候选，再查各通信域的局部告警。

> **[如何读取根因与晚到记录](tools/ccld-deploy/DEPLOYMENT.md#如何读取根因与晚到记录)**　从 `f2a18af` 升级时同步更新 `ccld/` 和 `tools/ccld-deploy/` 即可，训练库无需重编。 `global_roots` 给出全局根因，`root_kind` 补充异常类别，`inferred` 标记多数证据推定。Ring 可由多数通道的双侧等待或排除入场影响后的连续证据提前定位 S2。MoE 中前序已结束、入场偏差独立且获多数接收端支持时，单次晚到也可推定。Watch 异常退出后先查 `drain_complete` 和 `coverage_issues`。`attributed_ops` 列出后续证据能够追认的操作。

> **跨机专家并行**　老版本若缺少通信计划分片采集，需升级并重新编译相应 RCCL 分支。支持分片的库可以沿用 RCCL 默认通道设置。

> [连续慢通信的诊断与升级](tools/ccld-deploy/DEPLOYMENT.md#连续慢通信的诊断与升级)　Ring AllReduce 连续慢诊断会检查输入就绪后是否仍有独立通信等待。

> [64 卡验收范围与限制](tools/ccld-deploy/VALIDATION.md)涵盖健康训练步时、计划槽回收、Watch 恢复和两类交换的六类故障。

> **MoE 与滚动分析更新**　[计划槽自动扩缩与在线配置](tools/ccld-deploy/DEPLOYMENT.md#moe-高并发下的计划槽)已纳入本分支，启用逐对端采集后无需手调槽数。[常驻 Watch](tools/ccld-deploy/DEPLOYMENT.md#watch-遇到文件锁时如何处理) 在滚动库暂时锁定时保留游标并重试。从缺少计划槽自动扩缩的早期版本升级时，请重新编译 RCCL，并同步分析器和部署工具。

> 在线模式可在中央分析器所在主机启用[逐对端批量解码](ccld/ALLTOALL.md#逐对端批量解码)。全量保留收发声明、字节数和方向性等待，异常输入回到逐条核对。

> [Megatron 序列并行标注](tools/ccld-deploy/DEPLOYMENT.md#megatron-序列并行标注)为可选功能。可在 torchrun 的训练脚本前加入 `--module ccld.tools.megatron_sp`，为 TP 组内已核实的 SP 操作自动标注，无需手填序号。

> [完成事件、通信域标注和中断恢复](tools/ccld-deploy/DEPLOYMENT.md#完成事件通信域标注和中断恢复)。升级并重新编译后，兼容的事件路径默认请求融合。分析器支持按本次作业的并行布局标注通信域。未正常封存时请保留整个采集目录。

> [RCCL AlltoAll 和 AlltoAllv 逐对端进度与故障诊断](ccld/ALLTOALL.md)默认关闭。升级采集库、节点工具和分析器后，在所有训练进程设置 `NCCL_CCLD_ALLTOALL_ENABLE=1`。

> 本目录为 CCL-D 的 DTK 26.10 原生移植候选。请先阅读 [CCL-D 构建与接入](CCLD-DTK2610.md) 及[实测范围](tools/ccld-deploy/VALIDATION.md)。下方保留海光原始说明。

> [训练进程亲和性](tools/ccld-deploy/DEPLOYMENT.md#训练进程亲和性)可按需启用。默认保留调度器配置。升级分析器后请重建可选的快照加速模块，并查阅[混合故障的分阶段证据](tools/ccld-deploy/DEPLOYMENT.md#混合故障的分阶段证据)。

> [滚动离线部署与并行回放](tools/ccld-deploy/DEPLOYMENT.md#封存后并行回放)支持对已经封存的作业单独复算。运行 `python3 "$CCLD_HOME/tools/ccld-deploy/follow.py" "$CCLD_RUN" --replay-to "$out"`，将 `$out` 指向作业目录外尚未创建的新目录。

> [在线分域分析](tools/ccld-deploy/DEPLOYMENT.md#在线多通信域的并行分析)支持在中央主机并行处理多个通信域。[封存库读取](tools/ccld-deploy/DEPLOYMENT.md#共享存储上的封存库读取)说明了本地缓存预算和禁用方式。

> [批量解码快照](tools/ccld-deploy/DEPLOYMENT.md#批量解码快照)是分析主机上的可选加速。混合故障的候选、当次确认和后续追认分开记录，详见同一手册。

### 在线识别主机晚到与设备排队

RCCL 2.27.7 · DTK 26.10 · `rccl-dtk2610`。按[客户部署手册](tools/ccld-deploy/DEPLOYMENT.md)选择在线或滚动离线。也可下载[含接入示例的 PDF](tools/ccld-deploy/CCL-D-RCCL-Deployment.pdf)。

如需区分同一操作的提交前晚到和提交后排队，请按[单库接入说明](tools/ccld-deploy/NATIVE_INPUT.md)启用构建选项 `CCLD_HOST_INPUT`（默认关闭）。训练端只预加载该 RCCL，无需修改 Megatron。训练节点、Agent 与分析器使用同一版本。在线联合判断面向满足条件的跨机 Ring AllReduce。

- `global_confirmed_input_ranks` 表示已验证的输入受阻方。正式定责还要检查就绪后的通信服务。等待证据不足时保留候选。
- 单机 Tree 另用 `NCCL_CCLD_TREE_WAIT_ENABLE=1` 采集方向等待。保留训练原有算法选择。
- 分析器可用 `--incident-jsonl` 合并重复的待定 Hang 提示。保留 `analysis.jsonl` 供复核。参见[验证范围与已知限制](tools/ccld-deploy/VALIDATION.md)。

### 跨机 Ring 的单次慢故障确认

在线或滚动分析可显式开启 `--single-operation-proof`。该选项用同一次操作内不同位置的等待证据复核 S1、S2 和 S3，保留原有慢判据和连续确认逻辑。默认关闭。使用条件、参数和结果字段见[部署手册](tools/ccld-deploy/DEPLOYMENT.md#单次慢故障的独立确认)。

# RCCL

ROCm Communication Collectives Library

This repository provides HCU adaptations of RCCL maintained by Hygon Information Technology Co., Ltd.
This README describes the **`dtk-26.10`** branch, with RCCL API version **2.27.7**.

> **Documentation:** Sources for this branch are in [docs](docs). The [upstream RCCL documentation](https://rocm.docs.amd.com/projects/rccl/en/latest/index.html) describes upstream releases; use the fixed upstream baseline below when comparing versions.

## Introduction

RCCL (pronounced "Rickle") is a stand-alone library of standard collective communication routines for GPUs, implementing all-reduce, all-gather, reduce, broadcast, reduce-scatter, gather, scatter, and all-to-all. There is also initial support for direct GPU-to-GPU send and receive operations.  It has been optimized to achieve high bandwidth on platforms using PCIe, HSL as well as networking using InfiniBand Verbs or TCP/IP sockets. RCCL supports an arbitrary number of GPUs installed in a single node or multiple nodes, and can be used in either single- or multi-process (e.g., MPI) applications.

The collective operations are implemented using ring and tree algorithms and have been optimized for throughput and latency. For best performance, small operations can be either batched into larger operations or aggregated through the API.

## Requirements

1. Hygon HCUs supported by the DTK release for this branch.
2. A compatible DTK installation providing the HIP runtime and HIP compiler.

## Quickstart RCCL Build

RCCL directly depends on the HIP runtime and HIP compiler supplied by DTK.
Before building, load your DTK environment, replacing the example path with your installation:

```shell
source /path/to/dtk/env.sh
```

The root of this repository has a helper script `install.sh` to build and install RCCL with a single command. It hard-codes configurations that can be specified through invoking cmake directly, but it's a great way to get started quickly and can serve as an example of how to build/install RCCL.

### To build the library using the install script:

```shell
./install.sh
```

For the options supported by this branch, run:

```shell
./install.sh --help
```

By default, RCCL builds for all GPU targets defined in `DEFAULT_GPUS` in `CMakeLists.txt`. To target specific GPU(s), and potentially reduce build time, use `--gpu-targets` as a `;` separated string listing GPU(s) to target.

## Manual build

### To build the library using CMake:

```shell
$ git clone --recursive --branch dtk-26.10 https://github.com/HYGON-AI/rccl-dtk.git
$ cd rccl-dtk
$ mkdir build
$ cd build
$ cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$ROCM_PATH/bin/hipcc" \
    -DCMAKE_CXX_COMPILER="$ROCM_PATH/bin/hipcc" \
    -DCMAKE_PREFIX_PATH="$ROCM_PATH;/opt/hyhal"
$ make -j 16      # Or some other suitable number of parallel jobs
```
If you have already cloned, you can checkout the external submodules manually.
```shell
$ git submodule update --init --recursive --depth=1
```
You may substitute an installation path of your own choosing by passing `CMAKE_INSTALL_PREFIX`. For example:
```shell
$ cmake -DCMAKE_INSTALL_PREFIX=$PWD/rccl-install -DCMAKE_BUILD_TYPE=Release ..
```
Ensure `rocm-cmake` is available from your DTK installation or build environment. When CMake cannot locate DTK packages automatically, pass `-DCMAKE_PREFIX_PATH="$ROCM_PATH;/opt/hyhal"`.

### To build the RCCL package and install package :

After building the library, run the following commands from the parent directory of the checkout:

```shell
$ cd rccl-dtk/build
$ make package
$ sudo dpkg -i *.deb
```

Installing a system-wide package requires sudo/root access. You can also use RCCL directly by including the path containing `librccl.so`, or select an installation location with `CMAKE_INSTALL_PREFIX`.

## Docker build

The [docker](docker) directory contains inherited upstream ROCm container examples.
The native build instructions above target this HCU/DTK branch.

## Tests

There are rccl unit tests implemented with the Googletest framework in RCCL.  The rccl unit tests require Googletest 1.10 or higher to build and execute properly (installed with the -d option to install.sh).
To invoke the rccl unit tests, go to the build folder, then the test subfolder, and execute the appropriate rccl unit test executable(s).

rccl unit test names are now of the format:

    CollectiveCall.[Type of test]

Filtering of rccl unit tests should be done with environment variable and by passing the `--gtest_filter` command line flag, for example:

```shell
UT_DATATYPES=ncclBfloat16 UT_REDOPS=prod ./rccl-UnitTests --gtest_filter="AllReduce.C*"
```

will run only AllReduce correctness tests with bfloat16 datatype. A list of available filtering environment variables appears at the top of every run. See "Running a Subset of the Tests" at https://google.github.io/googletest/advanced.html#running-a-subset-of-the-tests for more information on how to form more advanced filters.

There are also other performance and error-checking tests for RCCL.  These are maintained separately at https://github.com/ROCm/rccl-tests.
See the rccl-tests README for more information on how to build and run those tests.

## Library and API Documentation

See [docs](docs) for the documentation in this branch and the [fixed upstream documentation](https://github.com/ROCm/rccl/tree/0d2c4fd4c5ea8aa96b4ac4eb468fb4146ab2c921/docs) for its upstream baseline.

### How to build documentation

Run the steps below to build documentation locally.

```shell
cd docs
pip3 install -r sphinx/requirements.txt
python3 -m sphinx -T -E -b html -d _build/doctrees -D language=en . _build/html
```

## Upstream Attribution

This DTK branch is based on the following fixed upstream baseline:

- **Upstream project**: RCCL (ROCm Communication Collectives Library)
- **Upstream repository**: [https://github.com/ROCm/rccl](https://github.com/ROCm/rccl)
- **Upstream branch**: [`release/rocm-rel-7.2`](https://github.com/ROCm/rccl/tree/release/rocm-rel-7.2)
- **Upstream tag**: [`rocm-7.2.0`](https://github.com/ROCm/rccl/tree/rocm-7.2.0)
- **Upstream commit**: [`0d2c4fd4c5ea8aa96b4ac4eb468fb4146ab2c921`](https://github.com/ROCm/rccl/commit/0d2c4fd4c5ea8aa96b4ac4eb468fb4146ab2c921)
- **Upstream license**: BSD-3-Clause; additional third-party notices and license terms are retained in [LICENSE.txt](LICENSE.txt) and [NOTICES.txt](NOTICES.txt).

The commit above is the immutable upstream baseline for this branch; later HCU/DTK changes build on it.

HCU adaptations, modifications, and original contributions by Hygon Information Technology Co., Ltd. are licensed under the BSD-3-Clause License.

**Modified by Hygon Information Technology Co., Ltd.** Original copyright notices and license terms from the upstream RCCL project are retained.

See [LICENSE.txt](LICENSE.txt) and [NOTICES.txt](NOTICES.txt) for details.

### Interpreting multi-host Ring results

A verified communication component may coexist with uncertain admission.
A single new late arrival during established service stays visible in
`late_entry_ranks`. Only a confirmed S2 or S3 can extend the final set of
affected operations through `confirmed_prior_ops`. Count these separately
from immediate alerts. See the [deployment guide](tools/ccld-deploy/DEPLOYMENT.md#分开看通信阻塞晚到和最终定责).
