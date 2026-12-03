# Implementation ledger

Last updated: 2026-12-03. This file is the persistent checkpoint.

## Current checkpoint

- Branch: `feat/v0.1.0-distributed-core`
- Base: `b75129abc8dca97999e39469257dbf752256e330` (remote `main`, initial commit)
- Previous green implementation commit: `0b36e25af13ee8841bf2b2c9107641eb9d63a973`
- Current checkpoint: the commit containing this ledger update; see the final
  completion report for the exact SHA and CI run
- Backend: llama.cpp `03813c56e47f6cd7a9b9bc2ad8edcebed88ce342` (tag `b12658`),
  MIT. Upgraded from `b12249`, which is inside the CVE-2026-137567 affected
  range. The fixed tag builds with the existing executor unchanged.
- Rust toolchain: 1.90.0; Cargo.lock committed; native manifest records both
  binary SHA-256 values
- Skills applied: repository `.agents/skills/distributed-inference`,
  `rust-ffi`, `network-security`, `android-arm64`, `verification`; enabled
  Freebuff `verification-before-completion`, `test-driven-development`,
  `requesting-code-review` (code-review agent unavailable; direct diff review
  performed), and `cmake`

## Gate status

| Gate | Status | Evidence |
|---|---|---|
| P0 real host distributed inference | PASS | F16 and F32: 2 workers with nonzero allocations and 2 `GRAPH_COMPUTE` each; outputs equal their baselines; 3-worker runs and 3x benchmarks also pass (`docs/verification.md`) |
| P1 CLI/planner/failure handling | PASS | 19 core tests including 2/3/4-node planning, shortages, overflow and context; cancellation and worker-exit abort tests; unreachable-worker failure path; explicit pin/schema checks |
| P2 ARM64 artifact + Termux guide | PASS (build/inspection) | NDK r27c, API 28, AArch64 PIE, Android linker, Bionic-only NEEDED; package SHA-256 `7450a9f68b4f80b563c433cb17e87812bad1388720dab9484ab073b9e76989d6`; includes manifest, phone helper and default package-root discovery |
| P2 Termux/device runtime | NOT RUN | No phone; no runtime claim |
| P3 CI green on implementation SHA | PASS on `0b36e25`; current checkpoint pending | Run `46939388063` (run #2) passed Rust, host inference and Android jobs and uploaded both artifacts. The current commit needs its own run. |
| P4 physical multi-phone + F16 capacity | NOT RUN | No phones; no result claimed |

## Completed work

1. Extracted the starter kit and installed its instructions, skills, MIT
   template, README and ledger; adapted LICENSE with the verified repository
   owner identity (`Anuj`, github.com/aj5649169-svg).
2. Audited upstream sources and recorded exact revisions in ADR 0001.
3. Implemented the Rust workspace: strict GGUF parser, endpoint validation,
   checked memory planner, llama.cpp log evidence parser, process adapter,
   executor runner, CLI (`worker`, `status`, `plan`, `baseline`, `run`,
   `benchmark`).
4. Implemented the native executor using unmodified upstream `llama`/`ggml-rpc`,
   with static linking, no OpenMP dependency, Android rpath and machine-readable
   metrics.
5. Implemented the deterministic F16 and F32 synthetic GGUF fixtures.
6. Implemented reproducible scripts: fetch, backend build/manifest, fixtures,
   F16/F32 distributed tests, worker-loss failure check, Android build/package,
   phone controller helper.
7. Implemented CI workflows for Rust quality, real F16/F32 host inference and
   Android ARM64 build/inspection.
8. Wrote architecture, ADR, security, Termux and verification documents.
9. Fixed Android package discovery: default backend roots now prefer the
   package root containing the manifest, and the package bundles the manifest.
10. Upgraded llama.cpp from vulnerable `b12249` to fixed `b12658`; verified
    byte-identical distributed output and rebuilt the Android package.
11. Added Ctrl+C cancellation, spawned-worker PID monitoring, bounded 16 MiB
    executor pipe capture, executor metric schema/pin validation and explicit
    failure on worker loss.
12. Added repeated 3x benchmark checks for both precisions and an
    unreachable-worker negative test.

## Verified findings

- llama.cpp `b12658` RPC server exposes CPU devices; two servers can hold one
  model with contiguous layer split and compute graph work.
- Distributed output equals single-device output byte-for-byte for both F16 and
  F32 fixtures.
- `b12658` contains the CVE-2026-137567 `copy_tensor()` region check and the
  CVE-2026-34159 `graph_compute()` `buffer=0` rejection. The RPC channel remains
  unauthenticated and unencrypted.
- The prior pin `b12249` was within CVE-2026-137567's affected range
  (`b11450`..`b12657`, fixed `b12658`). Upgrading was necessary, not optional.
- OpenMP caused a host `libgomp` abort under gVisor; `GGML_OPENMP=OFF` is used
  and ggml's own thread pool is used instead.
- Upstream device labels are both `RPC0`, one per server; per-endpoint
  allocation lines are the reliable worker identity, not layer-label counts.
- F16 norm tensors caused an unsupported F32xF16 binary op; F32 norm tensors
  match the upstream F16 GGUF convention and fixed the fixture.
- The Android CLI initially looked for `native/build` inside the package; default
  discovery now prefers the executable's package root and requires the manifest.
- A fake-executor cancellation test exposed that killing a shell without `exec`
  leaves its child holding the pipes; the test script uses `exec`, matching the
  real single-binary executor.

## Known limitations

- No physical Android/Termux run; no multi-phone capacity or performance data.
- RPC is unauthenticated and unencrypted. The fixed pin removes known
  memory-corruption bugs, not the trust requirement. SSH tunneling is documented
  but not exercised on phone hardware.
- No fault tolerance, replay, discovery, encryption, GPU offload or transparent
  shared RAM. Worker loss aborts; it does not retry.
- Host tests are multiprocess on one kernel and share physical RAM.
- RPC protocol version is checked by upstream HELLO during executor startup, not
  by `pocketstation status`; remote pin identity is not cryptographically proven.
- The synthetic fixtures are not language models; their output is arbitrary bytes.
- The final checkpoint's CI run is pending until after push.

## Next commands

```bash
./scripts/fetch-llama.sh
./scripts/build-backend.sh
cargo build --release --locked --workspace
./scripts/gen-fixture.sh --precision f16
./scripts/gen-fixture.sh --precision f32
./scripts/test-distributed.sh
ANDROID_NDK=/path/to/ndk ./scripts/build-android.sh
```

After pushing, check the `ci` workflow on the branch and record the run ID and
artifact results. Do not mark the current checkpoint green until all three jobs
pass on its commit.

For phones, follow `docs/termux.md` and `docs/security.md`. Mark P4 only after
actual hardware evidence; do not infer it from host results.
