# CCL-D · HPDC research prototype

This branch implements online diagnosis and holdout evaluation for NCCL and RCCL.
The training ranks publish telemetry to a node-local agent. A separate CPU
observer pulls compact summaries, follows suspected stalls through the agents,
and requests raw evidence when it needs to distinguish causes. Both accelerator
backends use the same agent, observer, notice protocol, and scorer.

| Accelerator | Collective library | Source branch | Example target |
| --- | --- | --- | --- |
| NVIDIA H100 | NCCL 2.24.3 | `main` | `sm_90` |
| Hygon BW1000 | RCCL 2.22.3-1 | `rccl` | `gfx936` |

The builder exports one pinned base into a private directory, adds the
optional host hook, and produces the collective library and its CUDA or HIP
handoff sidecar. [Backend revisions](backends/versions.json)

The original holdout implementation and evaluation contract are preserved in
the [RC1 frozen branch](https://github.com/GYDmedwin/CCL-D/tree/hpdc-rc1-freeze-20261201).

## Build

Use Linux, Git, GNU Make, a C++17 compiler, and Python 3.10 or later. Use a CUDA
toolkit for NCCL. For RCCL, activate the HIP or Hygon DTK environment, including
CMake and the SDK's `hipify-perl`. On the training nodes use a matching CUDA or
HIP build of PyTorch. Select the architecture exposed by the allocated devices.

```sh
git clone --branch hpdc https://github.com/GYDmedwin/CCL-D.git
cd CCL-D
```

### NCCL

```sh
python3 -m hpdc.build nccl --checkout "$PWD" --output build/nccl \
  --sdk "$CUDA_HOME" --arch sm_90 --jobs 16
```

### RCCL

```sh
python3 -m hpdc.build rccl --checkout "$PWD" --output build/rccl \
  --sdk "$ROCM_PATH" --arch gfx936 --jobs 16
```

Each output directory is new and contains `build.json` with the backend
revision, runtime paths and file hashes. The builder can fetch the pinned
commit when `--checkout` is omitted. For an offline build, export the pinned
commit with `git archive --format=tar <commit> > base.tar` and use
`--archive base.tar`.

## Run a two-rank check

Allocate two idle accelerators on one node and expose both to PyTorch through
the scheduler or device visibility configuration. Run the matching command
from the checkout.

```sh
# CUDA PyTorch environment
python3 -m hpdc.smoke --package build/nccl --output runs/nccl-smoke

# HIP/DTK PyTorch environment
python3 -m hpdc.smoke --package build/rccl --output runs/rccl-smoke
```

If PyTorch lives in a separate environment, pass `--torch-python` with that
interpreter path. The check starts a node agent and a separate observer
process. Each rank verifies the library and sidecar it loads, checks the
numerical result of each AllReduce, and writes a receipt. Rank 1 delays entry
to one AllReduce. The shared scorer checks the first reported root, telemetry
coverage, and primary alerts during the healthy steps. See
`smoke-report.json`, `score.json`, and the per-process logs in the run directory.

## Connect a training job

Run an agent on each training node and place the observer on a CPU host that
can reach the agents. The example uses one world communicator with a known
schedule. For FSDP or 3D schedules, write the communicator-to-rank mapping
and operation schedule to `$RUN/scope-layout.json` before training. Give
the observer `--layout "$RUN/scope-layout.json"` in place of the flat
schedule arguments `--world-size`, `--period`, and `--first-op`.
[Registered-schedule examples](https://github.com/GYDmedwin/CCL-D/tree/hpdc-rc1-freeze-20261201/experiments/pathvector)

1. Set a common `CCLD_PULL_TOKEN` to a random 32-byte token encoded as hex
   and set `RUN` to a private directory shared by the training nodes and
   observer. Share the token through the job environment. Set `PACKAGE` to the
   selected build output on each host and export
   `PYTHONPATH="$PACKAGE/python${PYTHONPATH:+:$PYTHONPATH}"` where the agents and
   observer run. Run those modules outside the source checkout so Python
   loads the built native extensions.

2. On each training node, provision one private directory for the Unix
   sockets. Export these variables in the environment inherited by the local
   ranks and agent. Set `TRAIN_HOST` to the node address reachable from the
   observer and `WORLD_SIZE` to the number of training ranks.

   ```sh
   LOCAL=$(mktemp -d)
   export NCCL_CCLD_NODE_SOCKET="$LOCAL/ranks.sock"
   export CCLD_HANDOFF_DIR="$LOCAL/handoff"
   mkdir -m 700 "$CCLD_HANDOFF_DIR"
   export CCLD_PATHVECTOR_DIR="$RUN"
   export CCLD_PV_WORLD="$WORLD_SIZE" CCLD_PV_PERIOD=1 CCLD_PV_FIRST=1
   export CCLD_PV_WARMUP_STEPS=20
   python3 -m ccld.tools.live_transport --socket "$NCCL_CCLD_NODE_SOCKET" \
     --bind "$TRAIN_HOST" --port 0 --scope --no-compress &
   AGENT_PID=$!
   ```

   Each `CCLD_NODE_READY` line gives the endpoint for the observer. Keep the
   agents running while the ranks and observer finish.

3. On the CPU host, launch the observer with one `--node host:port` per
   training node and the number of measured steps following warmup. With the
   flat schedule above, the first operation ordinal is 1 and each step has
   one collective.

   ```sh
   export CCLD_PV_PASSIVE_HANDOFF=1
   python3 -m ccld.analyzer.scope.compact_scope \
     --node "$NODE_A" --node "$NODE_B" --world-size "$WORLD_SIZE" \
     --period 1 --first-op 1 --warmup 20 --steps "$MEASURED_STEPS" \
     --backend native --pathvector-notices "$RUN" --report "$RUN/scope-report.json" &
   OBSERVER_PID=$!
   ```

4. After `CCLD_ANALYZER_READY`, export the settings below for the training
   ranks. Set the SDK's runtime library path through your CUDA or HIP
   environment.

   ```sh
   export NCCL_CCLD_ENABLE=1 NCCL_CCLD_MODE=1 NCCL_CCLD_WAIT_ENABLE=1
   export NCCL_CCLD_COMPLETION=event NCCL_CCLD_REUSE_NCCL_COMPLETION_EVENT=0
   export NCCL_CCLD_POLL_US=200 NCCL_CCLD_FRAME_BLOCKS=64 NCCL_CCLD_QUEUE_SLOTS=4096
   ```

   For NCCL, preload the CUDA handoff and the NCCL library.

   ```sh
   export LD_PRELOAD="$PACKAGE/lib/libccld_passive_cuda.so:$PACKAGE/lib/libnccl.so.2"
   ```

   For RCCL, preload the HIP handoff and the RCCL library.

   ```sh
   export LD_PRELOAD="$PACKAGE/lib/libccld_passive_hip.so:$PACKAGE/lib/librccl.so.1.0"
   ```

   Launch the distributed job with one `torchrun` per node.

   ```sh
   torchrun --nnodes "$NNODES" --nproc-per-node "$LOCAL_WORLD_SIZE" \
     --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" \
     --master-port "$MASTER_PORT" "$TRAIN_SCRIPT"
   ```

   Once the ranks have exited normally, send `SIGTERM` to the observer on
   its host. When `$RUN/pv-input-drained` appears, send `SIGTERM` to the agent
   on each training host. The observer writes `scope-report.json` and the
   subscriber notices. Telemetry flows over the live pull and inquiry
   connections. The shared directory holds registration and evaluation
   receipts.

## Score a captured run

With an approved holdout plan and its recorded SHA-256, seal the capture
directory and score its observer receipts. The same scorer handles both
backends. For a normalized truth file and observer notice stream, use the
last command directly.

```sh
CAPTURE_SHA=$(python3 -m hpdc.scoring.holdout_run seal "$RUN" "$SEAL")
python3 -m hpdc.scoring.holdout_run score \
  "$RUN" "$SEAL" "$CAPTURE_SHA" "$PLAN" "$PLAN_SHA" pathvector "$SCORE_DIR"
python3 -m hpdc.scoring.holdout_score "$TRUTH" "$NOTICES"
```

## Validation

See [PROGRESS.md](PROGRESS.md) for the platform integration checks.
Run the CPU-side regression tests from the checkout.

```sh
python3 -m unittest discover -s tests
python3 -m unittest discover -s ccld/tests
make -C backends/handoff test OUT="$(mktemp -d)"
```

See [LICENSE-CCLD.txt](LICENSE-CCLD.txt) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for licensing.
