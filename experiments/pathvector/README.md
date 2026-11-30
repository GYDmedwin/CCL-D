# HPDC RC1 diagnostic holdout

This branch contains the frozen observation and scoring pipeline, two training arena launchers, and the transport and model source needed for staging. Holdout schedules are issued by an independent custodian after the freeze. [Protocol](FROZEN-HOLDOUT.md) · [Arena and input contract](HOLDOUT-ARENAS.md) · [Qualification fingerprints](HOLDOUT-FINGERPRINTS.json)

## Prepare a reference installation

Use Linux, Python 3.10 or later, and a C++17 compiler. Select `reference/h100` or `reference/qwen`. Copy the reference to a writable working directory before generating its native codec, scorer, and source manifest.

```bash
experiment="$PWD/experiments/pathvector"
reference=/path/to/writable/reference
python3 "$reference/ccld/analyzer/scope/build.py"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$experiment" python3 -c \
  'import sys; from pathlib import Path; from holdout_stage import write_inputs; write_inputs(Path(sys.argv[1]))' \
  "$reference"
```

Use a matching instrumented collective library, supported PyTorch environment and Slurm installation. The H100 runner uses NCCL. The Hygon arena uses an instrumented RCCL v2.22.3 source with the phase-control hooks, the HIP fixture and the passive interposer. `scnet_qwen/build_rc1.sbatch` builds those components from a compatible RCCL source and Hygon toolchain. The fingerprint file records the binaries and script bytes used for qualification. Compare local digests before combining experimental runs.

The arena staging and evaluation commands are in the [input contract](HOLDOUT-ARENAS.md).

## Synthetic checks

```bash
python3 -m unittest discover -s experiments/pathvector -p 'test_holdout*.py'
python3 -m unittest discover -s experiments/pathvector/flight_baseline -p 'test*.py'
```
