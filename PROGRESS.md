# HPDC integration progress

## 2026-12-01

- Pinned the NCCL and RCCL bases to the `main` and `rccl` commits in
  [backends/versions.json](backends/versions.json). The platform builder
  exports the selected source and applies the passive host hook inside the
  build output directory.
- Consolidated node transport, Path-Vector diagnosis, the observer, and
  holdout scoring. The [RC1 branch](https://github.com/hpdss-group/CCL-D/tree/hpdc-rc1-freeze-20261201)
  remains the reference for the original experiment harness and scoring contract.
- Added a single two-rank integration entry point that checks collective
  results, loaded binaries, record coverage, and rank attribution using the
  shared scorer. The observer associates each transport address with the
  hostname reported by that agent's heartbeat.
