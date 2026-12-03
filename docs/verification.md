# Verification

Date: 2026-12-03. Every result below comes from this repository at the stated
commands. Nothing here is a physical-phone result.

## Environment

- Host: Linux x86_64, 2 vCPU, 4 GiB visible RAM, gVisor kernel `4.19.0-gvisor`.
- Rust: `rustc 1.90.0` (pinned in `rust-toolchain.toml`).
- CMake 3.31.6, Ninja 1.12.1, GCC 13.3.0.
- Android NDK r27c (`27.2.12479018`), Android API 28, ABI `arm64-v8a`.
- llama.cpp: `03813c56e47f6cd7a9b9bc2ad8edcebed88ce342` (tag `b12658`),
  upgraded from `b12249` because `b12249` is in the CVE-2026-137567 affected
  range. The fixed tag compiles with the existing executor unchanged.

The host is a sandbox, not a phone or a benchmark machine. Timings below are
functional evidence, not performance claims.

## Fixtures

`fixtures/generate_tiny_model.py` creates deterministic synthetic GGUFs:

| File | Precision | Bytes | SHA-256 |
|---|---|---|---|
| `tiny-pocket-f16.gguf` | F16 projections/embeddings + F32 norms | 372,544 | `a7184763e02569def1fb2e38d571335c472b4fd15906b32f9a133aa01e270183` |
| `tiny-pocket-f32.gguf` | F32 throughout | 733,760 | `8dd00a4cfae87c31e48391809eb0a648fd5698b492305a3e933aedb56c7d9c6e` |

Both use Llama architecture, 4 blocks, embedding 64, 4 heads, 2 KV heads,
context 128 and 181,184 parameters. Weights are seeded random values and the
vocabulary is byte-fallback; output is arbitrary bytes, not language. The
fixtures test planning, transport, placement, precision handling and
determinism without third-party weights.

Prompt: `hello` (9 tokens including BOS), context 64, 8 generated tokens,
greedy sampling.

## Commands and results

| Command | Result |
|---|---|
| `cargo fmt --all -- --check` | PASS, no diff |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | PASS, no warnings |
| `cargo test --workspace --locked` | PASS: 8 backend + 19 core = 27 passed, 0 failed |
| `cargo build --release --locked --workspace` | PASS |
| `./scripts/build-backend.sh` | PASS: llama.cpp `b12658`, executor + `ggml-rpc-server`, manifest written |
| `./scripts/test-distributed.sh` | PASS: F16 and F32, 2/3 workers, 3× benchmark, unreachable-worker failure |
| `./scripts/build-android.sh` | PASS: `b12658` cross-build, ELF inspection, package + SHA-256 |
| `actionlint .github/workflows/ci.yml` | PASS (re-run after workflow edits) |
| GitHub Actions run [#2](https://github.com/aj5649169-svg/poKet-station/actions/runs/46939388063) | PASS on `0b36e25`: all three jobs; host evidence and ARM64 artifacts uploaded |

### F16 host results

`pocketstation baseline` and `pocketstation run --spawn-workers 2/3`

- Baseline output SHA-256:
  `c709af075bf7ac9ef12122c0b8a943f296797b67cdf93705503f5aee9f2558f8`.
- Two-worker output identical; allocations 220,201 B and 104,858 B; each worker
  logged 2 `GRAPH_COMPUTE`; verification `allocation_and_compute_verified`.
- Three-worker output identical; allocations 146,801 / 146,801 / 31,457 B;
  every worker logged 2 `GRAPH_COMPUTE`.
- `benchmark --runs 3`: outputs identical; median TTFT 7.63 ms, median decode
  258.94 tok/s (tiny random model; not meaningful for phones).

### F32 host results

`pocketstation baseline` and `pocketstation run --spawn-workers 2/3`

- F32 baseline output SHA-256 equals the F16 baseline on this fixture (the
  greedy argmax path happens to agree for these random weights; this is not a
  general precision-equivalence claim).
- Two-worker output identical; allocations 440,402 B and 209,715 B; each worker
  logged 2 `GRAPH_COMPUTE`; verification `allocation_and_compute_verified`.
- Three-worker output identical; allocations 293,601 / 293,601 / 62,915 B;
  every worker logged 2 `GRAPH_COMPUTE`.
- `benchmark --runs 3`: outputs identical; median TTFT 10.37 ms, median decode
  256.00 tok/s.

The model report identifies the files as `Mixed` (F16 fixture with F32 norm
tensors) and `F32`, derived from GGUF tensor types rather than a CLI flag.

### Lifecycle and failure tests

| Scenario | Observed behaviour |
|---|---|
| Ctrl+C cancellation | Unit test starts a fake executor, sets the cancellation flag, and asserts `Cancelled` in under 3 s; the child is killed and pipes drained |
| Spawned worker loss | Unit test supplies a nonexistent worker PID; executor aborts with `WorkerLost` in under 3 s |
| Worker exits mid-run | Spawned PIDs are checked during the executor poll loop; a zombie/exited worker aborts the request before a report is emitted |
| Unreachable manual workers | `scripts/test-distributed.sh` invokes two closed ports; command exits non-zero and emits no success report |
| Context 512 on a 128-context fixture | exit 3, `context 512 is outside 1..=128 for this model` |
| Manual workers without `--allow-unverified-compute` | exit 2, refuses rather than claiming remote compute |
| Non-loopback bind without `--allow-trusted-lan` | exit 2, refuses |
| Backend manifest missing/hash mismatch | exit 4 with rebuild instructions |
| Executor pin mismatch | `POCKETSTATION_METRIC` pin is compared with the controller constant; mismatch is an evidence error |
| Plan with too little memory / too many workers | `PlanError` unit tests cover aggregate shortage, zero eligible memory, overflow, context overflow, 2/3/4 nodes |

### Android ARM64 artifact

- `scripts/build-android.sh` with NDK r27c, API 28, `arm64-v8a`, llama.cpp
  `b12658`.
- All executables: ELF64, `AArch64`, PIE, interpreter `/system/bin/linker64`.
- Dynamic dependencies: only `libm.so`, `libdl.so`, `libc.so` (Bionic system
  libraries). No `libc.so.6`, `libpthread.so.0`, `libgcc_s` or glibc linkage.
- `libc++_shared.so` is not needed and is not packaged.
- Package: `dist/pocketstation-android-arm64.tar.gz`, 18 MiB, SHA-256
  `7450a9f68b4f80b563c433cb17e87812bad1388720dab9484ab073b9e76989d6`.
  It contains `bin/pocketstation`, `bin/pocketstation-exec`,
  `bin/ggml-rpc-server`, `backend-manifest.json`, `share/phone-demo.sh`,
  licenses and the Termux guide. The CLI verifies both bundled binaries and
  finds them by default after extraction.
- **Not run on a phone.** No Termux runtime or physical-device result is claimed.

### Security verification

- `b12658` contains the CVE-2026-137567 `copy_tensor()` region check and the
  CVE-2026-34159 `buffer=0` rejection in `graph_compute()`.
- The RPC channel remains unauthenticated and unencrypted. Loopback remains the
  default; non-loopback use needs `--allow-trusted-lan`.
- `docs/security.md` documents an SSH tunnel that keeps the RPC listener on the
  phone's loopback interface. It was not exercised on physical phones here.

## Acceptance gates

| Gate | Status | Evidence |
|---|---|---|
| P0 real host distributed inference | **PASS** | One model, 2 workers, nonzero allocations, `GRAPH_COMPUTE` on both, F16 and F32 output equal to their baselines (`scripts/test-distributed.sh`) |
| P1 CLI, planner, failure handling | **PASS** | `plan` 2/3/4-node tests, checked arithmetic, context/worker/manual-mode refusals, cancellation/worker-loss tests, actionable errors and exit codes |
| P2 Android ARM64 build + inspection | **PASS (build/inspection)** | NDK r27c cross-build, ELF checks, checksummed package, Termux guide and phone helper |
| P2 Termux/phone runtime | **NOT RUN** | No physical device or working Android runtime in this environment |
| P3 configured CI green on implementation SHA | **PASS on `0b36e25`; current checkpoint run pending** | Run #2 passed all three jobs and uploaded both artifacts on the pre-upgrade implementation commit. A new run must pass for the final checkpoint commit. |
| P4 physical multi-phone, F16 capacity demonstration | **NOT RUN** | No phones available; scripts and guide are ready, no result is claimed |

## What these results do and do not prove

They prove that the pinned `b12658` llama.cpp RPC path executes one model across
two and three real worker processes for F16 and F32, that each worker allocates
model data and receives compute commands, that repeated runs are deterministic,
and that cancellation and worker loss abort rather than fabricate output.

They do not prove pooled phone memory, phone performance, thermal behaviour,
Wi-Fi reliability, Android process survival, a model whose capacity exceeds one
phone, SSH tunnel behaviour on Termux hardware, or that the final checkpoint is
green in CI.
