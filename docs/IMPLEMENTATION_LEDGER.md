# Implementation ledger

Last updated: 2026-12-03. This file is the persistent checkpoint.

## Current checkpoint

- Branch: `feat/v0.1.0-distributed-core`
- Base: `b75129abc8dca97999e39469257dbf752256e330` (remote `main`, initial commit)
- Phase I green commit: `7a89ae20fad5df823be8c8511dce1651d6faa57b`
- Phase I CI: run
  [#4](https://github.com/aj5649169-svg/poKet-station/actions/runs/47185751886),
  all three jobs passed on `7a89ae2`.
- Phase II code checkpoint: `b0dcdfce7aeb8159ff1ec147bfe211cf06fa2da3`.
- Phase II CI: run
  [#6](https://github.com/aj5649169-svg/poKet-station/actions/runs/47190210114),
  all three jobs passed on `b0dcdfc`. This ledger-only update sits on top of that
  tested code commit.
- Backend: llama.cpp `03813c56e47f6cd7a9b9bc2ad8edcebed88ce342` (tag `b12658`),
  MIT. The pin is outside the CVE-2026-137567 affected range.
- Rust toolchain: 1.90.0; `Cargo.lock` committed; native manifest records both
  binary SHA-256 values.
- Skills applied: repository `.agents/skills/distributed-inference`,
  `rust-ffi`, `network-security`, `android-arm64`, `verification`; enabled
  Freebuff `verification-before-completion`, `test-driven-development`,
  `requesting-code-review` (code-review agent unavailable; direct diff review
  performed), `cmake`, and `systematic-debugging` for the CI failure.

## Gate status

| Gate | Status | Evidence |
|---|---|---|
| P0 real host distributed inference | PASS | F16 and F32: 2/3/4 workers with nonzero allocations and >=2 `GRAPH_COMPUTE` each; output equals baseline; see `docs/verification.md` |
| P1 CLI/planner/failure handling | PASS | 23 core tests (2/3/4-node planning, shortages, overflow, context, duplicate/unaligned GGUF), 4 CLI tests (metric and worker-limit regressions) and 12 backend tests (cancellation, timeout, worker loss, PID reuse, bounded pipes) |
| P2 ARM64 artifact + Termux guide | PASS (build/inspection) | NDK r27c, API 28, AArch64 PIE, Bionic-only NEEDED; rebuilt after native hardening, package SHA-256 `4fe9f99...` |
| P2 Termux/device runtime | NOT RUN | No phone; no runtime claim |
| P3 CI green on implementation SHA | PASS on Phase II `b0dcdfc` | Run #6, Rust + Android + real-host jobs all green; run #5 also green on `bfe4ec5`. |
| P4 physical multi-phone + F16 capacity | NOT RUN | No phones; no result claimed |

## Phase I completion fix

The Phase I commit initially failed CI run #3 in the backend job's "Build
controller" step. The log showed rustup, not Cargo, failing:

```
error: failed to install component: 'rustfmt-preview-x86_64-unknown-linux-gnu',
detected conflict: 'bin/cargo-fmt'
```

Root cause: the backend and Android jobs installed the pinned toolchain with
`--profile minimal` and no components, while `rust-toolchain.toml` requests
`rustfmt` and `clippy`. The first `cargo` invocation made the rustup proxy try
to add the missing components on a runner where `cargo-fmt` already existed.
Fix: install `--component rustfmt,clippy` in every job. Run #4 passed all three
jobs.

## Phase II work completed

1. Re-audited the Rust control plane, native executor, scripts and CI against
   the actual source rather than the previous summary.
2. Corrected `decode_tokens_per_second`: TTFT already covers the first token, so
   the decode interval now uses `output_tokens - 1`. Recomputing the earlier F16
   raw runs gives 107.7 tok/s instead of the previously reported 123.1 tok/s.
3. Hardened executor lifecycle: timeout and `try_wait` errors now stop the child
   and join both reader threads; missing pipe handles stop the child instead of
   leaking it. Added a timeout regression test.
4. Added worker identity `{pid, /proc/<pid>/stat starttime}`. Liveness rejects a
   recycled PID. Added a regression test.
5. Hardened GGUF parsing: reject duplicate metadata keys, duplicate tensor
   names, unaligned tensor offsets and non-integer `general.alignment`; avoid
   preallocating a declared array's entire capacity before reading. Added four
   regression tests.
6. Hardened the native executor: check `llama_batch_ext_init`, every
   `llama_batch_ext_add_token` index and output-logits call, reject zero
   `--tensor-split` values, and return `EXIT_EVAL` on token conversion or output
   write failure instead of emitting a partial success metric.
7. Enforced the planner's 16-worker bound in `run` for both spawned and manual
   endpoints, so an operator cannot bypass planning limits by naming workers
   directly.
8. Extended reports with `requested_tensor_split`, controller RSS and per-worker
   RSS, while keeping backend allocation as the placement evidence. Worker RSS
   is captured before termination.
9. Extended the real-host integration script to 2/3/4 workers for F16 and F32,
   requiring allocation, `GRAPH_COMPUTE`, RSS, controller RSS, identical output
   and requested-split length. Added malformed-GGUF and insufficient-memory
   integration checks.
10. Researched and recorded exact upstream revisions, licenses, source paths and
   tradeoffs in `docs/research.md`. No alternative engine was adopted or copied.

## Verified findings

- llama.cpp `b12658` exposes a remote CPU device through `ggml-rpc-server`,
  splits contiguous layers by device free memory, and performs a mandatory
  HELLO protocol/transport handshake. It has no authentication or encryption.
- Effective placement differs from the requested equal split. On this host, two
  F16 workers received 220,201 and 104,858 bytes (2:1 layers); four received
  146,801 / 73,400 / 73,400 / 31,457 bytes. Reports now show both the request
  and the observed allocation.
- More workers did not improve latency on the 2-vCPU host: F16 TTFT was 4.80 ms
  with 2 workers, 6.58 ms with 3 and 9.33 ms with 4. F32 was 4.15 / 7.44 /
  25.71 ms. Distribution is a capacity mechanism here, not a speedup.
- Observed controller RSS was 6.4-8.9 MiB; worker RSS was about 9.6-11.7 MiB.
  These are process observations, not phone or pooled-memory measurements.
- F16 and F32 distributed outputs remain byte-identical to their single-device
  baselines and across 3 repeated runs.
- The prior `b12249` pin was inside CVE-2026-137567's affected range
  (`b11450`..`b12657`, fixed `b12658`); the upgrade remains required.
- OpenMP caused a host `libgomp` abort under gVisor; `GGML_OPENMP=OFF` remains
  in use.
- Upstream device labels are both `RPC0`, one per server; per-endpoint
  allocation lines are the reliable worker identity, not layer-label counts.
- F16 norm tensors caused an unsupported F32xF16 binary op; F32 norm tensors
  match the upstream F16 GGUF convention.

## Upstream research record

Exact revisions and license findings are in `docs/research.md`:

- llama.cpp `03813c56e` (MIT, selected)
- Distributed Llama `56b665c9b` (MIT, custom tensor-parallel engine, not adopted)
- Prima.cpp `288df6a2c` (MIT, pipelined-ring/mmap scheduler, not adopted)
- DistAI `b1c171094` (MIT, Android RPC + mDNS/weighted planner, not adopted)
- LlamaNode `1f763b55b` (no license file, not reused)
- Cakess `qheisenberg4/cakess` is a stale fork of `evilsocket/cake` with
  `NOASSERTION` license, not independent research code and not reused.

## Known limitations

- No physical Android/Termux run; no multi-phone capacity or performance data.
- RPC is unauthenticated and unencrypted. The fixed pin removes known
  memory-corruption bugs, not the trust requirement. SSH tunneling is documented
  but not exercised on phone hardware.
- No fault tolerance or replay: worker loss aborts the request. Manual remote
  workers still require `--allow-unverified-compute` because their logs are not
  available to the controller.
- The planner still uses a uniform per-layer weight estimate and is explicitly a
  request, not proof of placement. It does not model embedding/output tensors
  separately.
- Host tests are multiprocess on one kernel and share physical RAM.
- RPC protocol version is checked by upstream HELLO during executor startup, not
  by `pocketstation status`; remote pin identity is not cryptographically proven.
- The synthetic fixtures are not language models; their output is arbitrary bytes.
- The Android package was rebuilt locally and ELF-inspected; it has not been
  run on a phone.

## Next commands

```bash
./scripts/fetch-llama.sh
./scripts/build-backend.sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo build --release --locked --workspace
./scripts/gen-fixture.sh --precision f16
./scripts/gen-fixture.sh --precision f32
./scripts/test-distributed.sh
ANDROID_NDK=/path/to/ndk ./scripts/build-android.sh
```

After pushing, check the `ci` workflow on the Phase II commit and record the run
ID, artifact results and Android package hash. Do not mark the checkpoint green
until all three jobs pass on that commit.

For phones, follow `docs/termux.md` and `docs/security.md`. Mark P4 only after
actual hardware evidence; do not infer it from host results.
