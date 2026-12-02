# Implementation ledger

Last updated: 2026-12-02. This file is the persistent checkpoint.

## Current checkpoint

- Branch: `feat/v0.1.0-distributed-core`
- Base: `b75129abc8dca97999e39469257dbf752256e330` (remote `main`, initial commit)
- Implementation commit: `de867dcc28647405d4cf57e0a8de6910ff55cc07` (three commits on the branch)
- Checkpoint head: this ledger commit; see the final completion report
- Backend: llama.cpp `6122b566b0a93aac37d1c25f107333c39dd96b8a` (tag `b12249`), MIT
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
| P0 real host distributed inference | PASS | 2 workers: 220,201 B and 104,858 B allocated, 2 `GRAPH_COMPUTE` each, output SHA-256 equal to baseline (`docs/verification.md`) |
| P1 CLI/planner/failure handling | PASS | 19 core tests including 2/3/4-node planning, shortages, overflow, context; `plan`/`status`/manual-mode refusal exercised |
| P2 ARM64 artifact + Termux guide | PASS (build/inspection) | NDK r27c, API 28, AArch64 PIE, Android linker, Bionic-only NEEDED; package SHA-256 `67f7bd88…` |
| P2 Termux/device runtime | NOT RUN | No phone; no runtime claim |
| P3 CI green on implementation SHA | BLOCKED | Workflow committed at `.github/workflows/ci.yml` and passes `actionlint` v1.7.7, but GitHub reports `total_count: 0` workflows and 0 runs for `de867dc…`; Actions is not registered/enabled for this repository. No `gh` client or token exists in this environment to change the setting. |
| P4 physical multi-phone + F16 capacity | NOT RUN | No phones; no result claimed |

## Completed work

1. Extracted the supplied starter kit and installed its instructions, skills,
   MIT template, README and ledger; adapted LICENSE with the verified repository
   owner identity (`Anuj`, github.com/aj5649169-svg).
2. Audited upstream sources and recorded exact revisions in ADR 0001.
3. Implemented Rust workspace: strict GGUF parser, endpoint validation,
   checked memory planner, llama.cpp log evidence parser, process adapter,
   executor runner, CLI (`worker`, `status`, `plan`, `baseline`, `run`,
   `benchmark`).
4. Implemented native executor using unmodified upstream `llama`/`ggml-rpc`,
   with static linking, no OpenMP dependency, Android rpath, and machine-readable
   metrics.
5. Implemented synthetic deterministic GGUF fixture (no third-party weights).
6. Implemented reproducible scripts: fetch, backend build/manifest, fixture,
   distributed test, Android build/package.
7. Implemented CI workflows for Rust quality, real host distributed inference,
   and Android ARM64 build/inspection.
8. Wrote architecture, ADR, security, Termux and verification documents.

## Verified findings

- llama.cpp `b12249` RPC server exposes CPU devices; two servers can hold one
  model with contiguous layer split and compute graph work.
- Distributed output equals single-device output byte-for-byte on the fixture.
- The upstream RPC deserializer still assigns `result->data` when `buffer == 0`;
  the downstream advisory must be treated as active. Loopback default and
  explicit `--allow-trusted-lan` are mandatory.
- OpenMP caused a host `libgomp` abort under gVisor; `GGML_OPENMP=OFF` is used
  and ggml's own thread pool is used instead.
- Upstream device labels are both `RPC0`, one per server; per-endpoint
  allocation lines are the reliable worker identity, not layer-label counts.
- F16 norm tensors caused an unsupported F32×F16 binary op; F32 norm tensors
  match upstream F16 GGUF convention and fixed the fixture.

## Known limitations

- CI cannot run until Actions is enabled for the repository (Settings → Actions →
  General → Allow all actions). The workflow is valid (`actionlint` exit 0) and
  was pushed, but no workflow was ever registered.
- No physical Android/Termux run; no multi-phone capacity or performance data.
- RPC is unauthenticated, unencrypted and has a memory-safety advisory.
- No fault tolerance, discovery, encryption, GPU offload or transparent shared
  RAM.
- Host tests are multiprocess on one kernel and share physical RAM.
- CI status must be checked after push; it cannot be marked green from local
  commands.

## Next commands

```bash
./scripts/fetch-llama.sh
./scripts/build-backend.sh
cargo build --release --locked --workspace
./scripts/gen-fixture.sh
./scripts/test-distributed.sh
ANDROID_NDK=/path/to/ndk ./scripts/build-android.sh
```

After enabling GitHub Actions, push any commit (or re-run the workflow) and
check the `ci` workflow on the branch. Do not mark P3 green until the three jobs
pass on the implementation commit.

For phones, follow `docs/termux.md` and record the P4 evidence separately. Do
not mark P4 complete from host results.
