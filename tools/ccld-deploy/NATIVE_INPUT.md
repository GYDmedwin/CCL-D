# 在线诊断中的主机晚到与设备排队

RCCL 2.22.3-1 · DTK 26.04 · `rccl` · Linux / HIP

同一个 Rank 可以在提交前晚到，提交后又在设备流中排队。分析器分别检查这两个阶段，避免用后一次排队解释先前的晚到。训练进程只需预加载一份 RCCL。无需改动训练代码，也无需在模型中插入额外同步。

## 先选接入方式

- **保持现有采集。** 不需要主机与流证据时，按[部署手册](DEPLOYMENT.md)原方式运行。`CCLD_HOST_INPUT` 在编译时默认关闭。旧库、旧记录和已有离线窗口无法补采同步边界。
- **增加在线输入证据。** 训练节点装载下文构建的库，节点 Agent 和中央分析器使用同一提交的代码。仅设置同名运行时环境变量无法改变成品库。本文的单次联合确认适用于多机 Ring AllReduce，需至少三个成员、每台参与主机至少两名成员、动态基线和有效校时区间。
- **复核 Tree。** Tree 使用逐通道方向等待。相关配置见本文末尾。单机 Tree 的分支判断和滚动回放不依赖下文新增的主机和流证据。

## 1. 在目标训练环境中构建

在 `rccl` 分支的源码根目录执行。准备好与部署手册第 2 节相同的站点环境，下面以 gfx936 为例。使用独立构建目录，保留原厂库。节点间分发成品库时请核对版本和文件摘要。

```bash
export CCLD_HOME="$PWD"
export KIT="$CCLD_HOME/tools/ccld-deploy"
export CCLD_BUILD_DIR="$CCLD_HOME/build-native-input"
cmake -S . -B "$CCLD_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
  -DGPU_TARGETS=gfx936 -DCOMPILING_TARGETS=gfx936 -DCOLLTRACE=ON \
  -DCCLD_HOST_INPUT=ON -DCCLD_FAULT_INJECTION=OFF -DBUILD_TESTS=OFF
cmake --build "$CCLD_BUILD_DIR" --target rccl --parallel 12
export CCLD_LIB="$CCLD_BUILD_DIR/librccl.so.1.0"
test -r "$CCLD_LIB" || exit 1
grep -x 'CCLD_HOST_INPUT:BOOL=ON' "$CCLD_BUILD_DIR/CMakeCache.txt" || exit 1
symbols=$(nm -D --defined-only "$CCLD_LIB") || exit 1
for api in hipDeviceSynchronize hipStreamSynchronize hipEventSynchronize \
           hipStreamWaitEvent hipEventRecord hipEventDestroy; do
    printf '%s\n' "$symbols" | grep -E " $api(@|$)" || exit 1
done
sha256sum "$CCLD_LIB"
```

## 2. 每台训练节点启动一次

多机时，`CCLD_RUN` 必须是所有节点可访问的同一个全新作业目录。`NNODES` 是节点数，`NODE_RANK` 从 0 开始。各节点按实际安装路径设置上面的 `CCLD_HOME`、`KIT`、`CCLD_LIB`。启动器自动预加载指定库并把本机 Socket 传给训练进程。先移除旧 RCCL 预加载和额外的观察库，保留站点需要的环境变量。请在原训练工作目录执行，`train_node.sh` 替换为该节点的前台训练脚本。

```bash
: "${CCLD_HOME:?}" "${CCLD_LIB:?}" "${CCLD_RUN:?}" "${NNODES:?}" "${NODE_RANK:?}"
export PYTHONPATH="$CCLD_HOME${PYTHONPATH:+:$PYTHONPATH}"
export NCCL_CCLD_WAIT_ENABLE=1
export NCCL_CCLD_COMPLETION=event
python3 "$CCLD_HOME/tools/ccld-deploy/ccld_run.py" online \
  --nodes "$NNODES" --index "$NODE_RANK" --run "$CCLD_RUN" \
  --analyzer-arg=--baseline-scope=signature \
  --analyzer-arg=--ring-wait-phases \
  --analyzer-arg=--single-operation-proof \
  --analyzer-arg=--incident-jsonl="$CCLD_RUN/incidents.jsonl" \
  -- bash train_node.sh
```

启动器会在训练子进程中配置 LD_PRELOAD 和节点 socket。请勿再在 train_node.sh 里覆盖这些变量。已有手动在线部署也可继续使用，只需让原训练命令的 LD_PRELOAD 指向新库，保留本节点 socket、CCL-D 开关以及方向等待采集，在分析器端直接传入 `--baseline-scope=signature --ring-wait-phases --single-operation-proof`。请勿额外加载旧观察器或第二份 RCCL。没有新训练端守护进程。不要为了提高覆盖率而插入同步或强制改变算法。

`--incident-jsonl` 为可选的运维视图。目标文件须尚未创建。无需该视图时删除对应行即可。多网卡主机应按部署手册第 4 节选择可达地址。保持滚动基线，不能与 `--freeze-baseline` 并用。

## 3. 收尾核对

```bash
cat "$CCLD_RUN/finished.json"
tail -n 1 "$CCLD_RUN/analysis.jsonl"
grep -E 'CCLD_(HOST|STREAM)_BOUNDARIES|CCLD_(SOURCE_DROP|STREAM_LOST)' \
    "$CCLD_RUN"/agent-*.log
```

核对所有训练退出码、参与节点数、覆盖缺口和结束摘要。完整入场和完成计数只说明采集覆盖。只有观察到匹配同步时才有输入证据。超时、标记遗失、跨线程传递或流捕获均可能令单次复核无法完成。

## 4. 如何判断结果

* 节点 Agent 正常退出时输出 CCLD_HOST_BOUNDARIES。rank_entries 为 AllReduce 入场记录数，tagged 为带原生同步标记的记录数，device、stream、event 为分项。计数按 rank 统计，同一次集合通信有多条记录。即使 tagged 很高，证据校验、同组对照和直接等待仍可能不通过。
* analysis.jsonl 中优先查看 global_late_entry_ranks、global_roots、input_origin 和 input_boundary。active_thread 表示在迟到区间内已观测到足够的提交线程 CPU 执行时间。它无法区分有效计算与忙轮询。只有通信阶段的独立证据也完整时才确认单次 S1。
* predecessor_wait 表示观察到的阻塞式 HIP 同步足以解释迟到。sync_overlap 表示只解释了一部分。两者都不能确定是哪项 GPU 工作或哪个上游通信域造成阻塞。
* unresolved 表示证据不够区分原因。unobserved 表示常规入场逻辑识别了晚到，但缺乏独立的输入来源证明。这种记录中的旧版 S1 和 compute_roots 只表示通信视角的晚到方。缺少标志的旧格式也不能据此推断计算故障。

## 异步流输入

启用条件是在线 socket、方向等待和配套分析器。建议使用 event 完成方式。结论限于多机、三个或更多成员、动态基线就绪且时钟误差有界的 Ring AllReduce 完成记录。Tree、点对点、图捕获、其他集合操作、进行中的 Hang 与离线滚动库均不在本次新增归因的验证范围内。

1. 对同一提交线程上已识别的通信流，库在实际的 hipStreamWaitEvent 两侧记录私有事件。每个事件关闭计时，由既有后台线程非阻塞查询。库不保存或重新查询应用事件，不添加设备同步。流句柄和代次无法配对时，尝试只记录提交位置。捕获状态不可用、资源不足或标记失效时，可能没有可用的流证据。
2. Agent 结束时打印 CCLD_STREAM_BOUNDARIES。rank_completions 是收到的 Ring AllReduce 完成记录数，paired 为双标记数，prefix 为单标记数，ready 为带就绪观测的记录数。均为按 rank 统计的传输计数，不能解读成定位准确率。
3. 在 analysis.jsonl 中按 category=observation、method=consumer_stream_interval 查看。global_confirmed_input_ranks 给出已验证映射的输入受阻方，global_data_wait_observers 是通信组内直接等待数据的邻居的全局编号。exposed_wait_lower_ms 表示排除其他成员未就绪、前一轮未完成和时钟误差后，仍能确认输入未就绪的时间下界。它不代表邻居持续空转的时长。
4. async_wait_interval 表示前标记已通过、后标记仍未通过。queue_before_wait 表示等待指令前的工作就已拖慢提交。stream_backlog 表示只能确认提交前的流未就绪。三者都不能单独证明具体上游工作、框架算子、通信域或故障原因。调度和资源争用也可能阻碍标记执行。producer_verified 为 false，roots 为空，均不得单独作为 S1 告警、作业重启或隔离节点的依据。
5. service_status 为 unresolved 时另查输入可用后的通信异常。如果没有这些观测行，请先核对第 1 节中的全部导出符号、实际加载路径、节点计数、证据缺口和分析器参数。没有观测行可能意味着没有异常，也可能是没有足够证据。

每个通信域只保留有限的同类基线。主机和异步标记分别写入现有入场、完成记录的保留字节，单条仍为 2,088 字节。内部队列增加元数据，私有事件池按帧上限加一限制槽位，每槽最多两个 HIP 事件。池的主机元数据计入进程预算，驱动内部资源不在该计数内。未启用构建时不导出上述拦截器。

## 双端核对和运维视图

无需改训练代码或额外预加载观察器。库会观测 HIP 事件记录和销毁。采集器在实际记录前非阻塞检查源流状态，保留句柄的数值用于判等，不持有也不查询训练侧事件对象。只关联同线程相邻、记录成功且代次匹配的事件，跨线程、槽位冲突和无法关联时放弃生产侧证明。

在 observation 中同时看 source_stream_at_record 和 input_dependency_support。

* pending 表示记录前生产流仍有工作。与 async_wait_interval 同时出现时，支持该输入路径上存在尚未完成的工作。与 queue_before_wait 同时出现时，只能确认通信流之前也在排队，不能把排队时间都记到生产者。
* ready 表示记录前生产流已经空闲。即便随后通信流发生排队，也不将其归于上游计算。unknown 表示未建立可信配对。直接提交场景没有对应生产事件，仍按提交前流状态处理。
* 检查 CCLD_STREAM_BOUNDARIES 的 source_pending 和 source_ready。它们是获得同代匹配的次数。每次完成时若流标记仍显示未就绪，后台会再查询一次，仍然没有观测到就绪时保留缺失。

若直接运行分析器，可使用 `--incident-jsonl /path/to/new/incidents.jsonl`。主输出 analysis.jsonl 保留所有原始决策。运维视图只合并同一通信域、同一操作在未定状态下重复出现的无根 Hang，第一条标为 pending，后续恢复行标注 pending_updates。正式定责、覆盖缺口及输入证据均单独输出。不要把 pending 当作已确认的 Hang。查询中间候选如何变化仍需查看 analysis.jsonl。维护最多 4,096 个未定键，达到上限后淘汰最旧键，后续可能再次出现该键的提示。额外视图占用额外磁盘，可省略参数。

## 同一次通信有多段等待时如何读结果

用 comm_hash 与 op_count 确定同一通信操作，再用 method 区分证据来源。只有完整、连续的历史参照和相互匹配的方向等待证据才能支持单次确认。

* ring_input_phases 描述主机提交之前的行为。active_thread_lower_ms 是在可证明的晚到区间内，扣除区间外可能发生的活动后，仍然能归于该线程实际执行的时间下界。它不能指认具体算子。predecessor_wait 或 unresolved 只说明前序同步或来源尚不确定。
* consumer_stream_interval 描述提交之后消费者所在流的状态。即使较晚这段等待已解释了剩余的通信时长，分析器也会独立核对更早的主机晚到。该条 observation 单独不能确认生产者故障，也不会增加 S1 的确认次数。
* 同一个操作可以同时有一条主告警和一条观察，或者两条不同来源的观察。统计故障时用已确认的类型和已验证的全局根因，同一操作只计一次。保留 observation 便于诊断，不要按操作号只保留最后一条记录。若通信服务本身缺乏独立证据，不能将其判定为第二个根因。

## 联合裁决与 Tree 分支证据

查看 `analysis.jsonl` 时先核对 `rank_mapping_status=verified`。`global_confirmed_input_ranks` 只确认输入侧的成员。`global_roots` 表示相应结论中的全局根因。出现 `provisional=true`、`category=observation` 或 `state=pending` 时，等待后续确认或恢复。不能将待定记录直接用于隔离节点。

同一次提交可以同时带有主机端供给延迟和设备端排队。分析器分别记录两个区间。只有同一次操作、同一供给者、其他成员已经准备好且有下游实际等数据时，才从通信服务判断中抵扣可证明的排队下界。主机晚到仍须独立通过同类历史、直接下游等待、线程活动下界和服务区间检查。服务残余不明确、成员缺失、睡眠或共同等待时，单次证据可以只进入观察记录。复盘请按通信域、操作及证据阶段分组，避免把一次操作中的两个阶段算作两次投票。service_credit_lower_ms 只用于服务阶段，不能再次从入场延迟中扣减。

### Tree 方向采集

需要 Tree 方向证据时在训练前设置 NCCL_CCLD_TREE_WAIT_ENABLE=1 并核实有逐通道的邻居记录。

单节点 Tree 的连续服务异常要求同构操作的方向一致，用最后入场及前一次完成之后到最早完成的区间与历史最短耗时比较。混合异常只从没有被晚到路径影响的归约分支寻找额外通信证据。每条边和同一位置的历史方向等待对照，对同一候选成员，再从其所在对照组中扣掉最后入场、前一操作尚未完成及直接子节点尚无进展的重叠区间，与历史首次进展、正常公共服务时长联合核对。缺少首次进展的健康参照按完成时刻取上界，当前操作缺失则放弃该额外通信根因。首次进展是观测时刻，单靠它无法判断设备停滞。方向等待异常但进展证据仍未确定时，保留已证实的入场方和待核对的通信候选，停止累积本次的混合定责票。若没有第二条路径的证据，可能只报告已证实的入场迟延。停滞时仅在已确认无进展、候选并列、两个不重叠区间的方向一致时缩小集合。

每个成员每次操作仍最多留 32 张阶段快照。Tree 按实际时间间隔保留首、尾和中间见证。若一部分成员在首个成员完成后又出现另一段停滞，整库回放仅复核首次完成前的共同区间，要求全程计数单调、各成员在该区间内均无进展、已排除前驱和入场影响且不跨时钟域。此时输出 before_first_completion。没有共同时间段、成员缺失或历史已覆盖时可能无法确认。需要在故障期间收到结果，请使用在线或滚动常驻分析器。


若单机 Tree 已识别晚到成员，但另一分支的通信阻塞仍待核实，结果可为 `kind=undetermined`，同时列出 `global_late_entry_ranks` 与 `global_communication_candidates`。保留两个集合，等待独立证据。不要据此断言只有 S1 或已发生 S3。无需强制训练改用 Tree。

## 回退

下次作业切回配套的原库、启动器和分析器，使用新的作业输出目录。不要在运行中的进程内热换库。故障试验库仅用于验证，交付构建请保持故障注入关闭。
