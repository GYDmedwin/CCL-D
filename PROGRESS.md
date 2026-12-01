# HPDC integration progress

## 2026-12-01

- Pinned the NCCL and RCCL bases to the `main` and `rccl` commits in
  [backends/versions.json](backends/versions.json). The platform builder
  exports the selected source and applies the passive host hook inside the
  build output directory.
- Consolidated node transport, Path-Vector diagnosis, the observer, and
  holdout scoring. The [RC1 branch](https://github.com/GYDmedwin/CCL-D/tree/hpdc-rc1-freeze-20261201)
  remains the reference for the original experiment harness and scoring contract.
- Added a single two-rank integration entry point that checks collective
  results, loaded binaries, record coverage, and rank attribution using the
  shared scorer. The observer associates each transport address with the
  hostname reported by that agent's heartbeat.

### Platform integration

| Platform | Full build | Entered / completed records | Lost records | Injected rank found | First correct localization |
| --- | --- | ---: | ---: | --- | ---: |
| H100, NCCL 2.24.3 | CUDA 12.8.2, `sm_90` | 124 / 124 | 0 | rank 1 | 40.15 ms |
| BW1000, RCCL 2.22.3-1 | Hygon DTK 26.04, `gfx936` | 124 / 124 | 0 | rank 1 | 43.16 ms |

Each test used two devices on one node with a separate observer process.
Both ranks verified 62 Ring/Simple AllReduce results and checked the loaded
library version and handoff bindings. The injected rank paused for 1.5 s
before entering AllReduce 37. The shared scorer counted zero primary
alerts across the 41 healthy measured steps on each platform. These are
single-node deployment and host-delay localization checks.

All 37 Python regression tests passed with the native codec and scorer
available. The C++ passive handoff tracker test passed.
