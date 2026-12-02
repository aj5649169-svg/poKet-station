# Verification

Date: 2026-12-02. Every result below comes from this repository at the stated
commands. Nothing here is a physical-phone result.

## Environment

- Host: Linux x86_64, 2 vCPU, 4 GiB visible RAM, gVisor kernel `4.19.0-gvisor`.
- Rust: `rustc 1.90.0` (pinned in `rust-toolchain.toml`).
- CMake 3.31.6, Ninja 1.12.1, GCC 13.3.0.
- Android NDK r27c (`27.2.12479018`), Android API 28, ABI `arm64-v8a`.
- llama.cpp: `6122b566b0a93aac37d1c25f107333c39dd96b8a` (tag `b12249`).

The host is a sandbox, not a phone or a benchmark machine. Timings below are
functional evidence, not performance claims.

## Fixture

`fixtures/generate_tiny_model.py` creates a deterministic synthetic GGUF:

- 372,544 bytes, SHA-256
  `a7184763e02569def1fb2e38d571335c472b4fd15906b32f9a133aa01e270183`
- Llama architecture, 4 blocks, embedding 64, 4 heads, 2 KV heads,
  context 128, 181,184 parameters.
- F16 projection/embedding tensors with F32 normalization tensors (matching
  upstream F16 GGUF convention).
- Random seeded weights and a byte-fallback vocabulary; output is arbitrary
  bytes, not language. It exists to test planning, transport, placement and
  determinism without third-party weights.

Prompt: `hello` (9 tokens including BOS), context 64, 8 generated tokens,
greedy sampling.

## Commands and results

| Command | Result |
|---|---|
| `cargo fmt --all -- --check` | PASS, no diff |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | PASS, no warnings |
| `cargo test --workspace --locked` | PASS: 3 backend tests + 19 core tests = 22 passed, 0 failed, 0 ignored; CLI has no separate test target |
| `cargo build --release --locked --workspace` | PASS |
| `./scripts/build-backend.sh` | PASS: `ggml 0.29.0`, commit `6122b566b`, executor + `ggml-rpc-server` built, manifest written |
| `./scripts/test-distributed.sh` | PASS (details below) |
| `./scripts/build-android.sh` | PASS: cross-build, ELF inspection, package + SHA-256 |
| `actionlint .github/workflows/ci.yml` | PASS: exit 0, no findings; CI registration is a separate repository setting |

### Single-device baseline

`pocketstation baseline --model … --prompt hello --ctx 64 --max-tokens 8 --json`

- Output SHA-256:
  `c709af075bf7ac9ef12122c0b8a943f296797b67cdf93705503f5aee9f2558f8`
- TTFT 2.66 ms; 8 output tokens; decode 4,889.98 tok/s (tiny random model on
  host; not meaningful for phones).
- Verification status: `baseline_only`.

### Two-worker host run

`pocketstation run --spawn-workers 2 --base-port 50052 --ctx 64 --max-tokens 8 --json`

- Mode: `multiprocess_host` (both workers share the host's physical RAM).
- Output SHA-256:
  `c709af075bf7ac9ef12122c0b8a943f296797b67cdf93705503f5aee9f2558f8`
  — **byte-identical to the baseline**.
- Loader: `offloaded 5/5 layers to GPU`; layers 0–2 to the first RPC device,
  3–4 to the second.
- Worker 1 `127.0.0.1:50052`: 220,201 model-buffer bytes, 2 `GRAPH_COMPUTE`
  traces, 10 ms CPU time.
- Worker 2 `127.0.0.1:50053`: 104,858 model-buffer bytes, 2 `GRAPH_COMPUTE`
  traces, 20 ms CPU time.
- Verification: `allocation_and_compute_verified`, both booleans true.
- TTFT 6.36 ms; decode 365.46 tok/s (functional, not a benchmark).

### Three-worker host run

`pocketstation run --spawn-workers 3 --base-port 50060 --ctx 64 --max-tokens 8 --json`

- Output SHA-256 identical to the baseline.
- Allocations: 146,801 / 146,801 / 31,457 bytes.
- Every worker logged 2 `GRAPH_COMPUTE` traces.
- Verification: `allocation_and_compute_verified`.

### Failure-path checks

| Scenario | Observed behaviour |
|---|---|
| Context 512 on a 128-context fixture | exit 3, `context 512 is outside 1..=128 for this model` |
| Unreachable worker probe | exit 0, `unreachable`, protocol explicitly unverified |
| Manual workers without `--allow-unverified-compute` | exit 2, refuses rather than claiming remote compute |
| Non-loopback worker bind without `--allow-trusted-lan` | exit 2, refuses |
| Backend manifest missing/hash mismatch | exit 4 with rebuild instructions (covered by discovery code) |
| Plan with too little memory / too many workers | `PlanError` unit tests cover aggregate shortage, zero eligible memory, overflow, context overflow, 2/3/4 nodes |

### Android ARM64 artifact

- `scripts/build-android.sh` with NDK r27c, API 28, `arm64-v8a`.
- All executables: ELF64, `AArch64`, PIE, interpreter `/system/bin/linker64`.
- Dynamic dependencies: only `libc.so`, `libm.so`, `libdl.so` (Bionic system
  libraries). No `libc.so.6`, `libpthread.so.0`, `libgcc_s` or glibc linkage.
- `libc++_shared.so` is not needed and is not packaged.
- Package: `dist/pocketstation-android-arm64.tar.gz`, 18 MiB, SHA-256
  `67f7bd884229b52cc5b5ae2bf990d853c142ef619a80d5ca40248ed7f32c4797`.
- **Not run on a phone.** No Termux runtime or physical-device result is claimed.

## Acceptance gates

| Gate | Status | Evidence |
|---|---|---|
| P0 real host distributed inference | **PASS** | One model, 2 workers, nonzero allocations, `GRAPH_COMPUTE` on both, output equal to baseline (`scripts/test-distributed.sh`) |
| P1 CLI, planner, failure handling | **PASS** | `plan` 2/3/4-node tests, checked arithmetic, context/worker/manual-mode refusals, actionable errors, exit codes |
| P2 Android ARM64 build + inspection | **PASS (build/inspection)** | NDK r27c cross-build, ELF checks, checksummed package, Termux guide |
| P2 Termux/phone runtime | **NOT RUN** | No physical device or working Android runtime in this environment |
| P3 configured CI green on implementation SHA | **BLOCKED** | `.github/workflows/ci.yml` is committed and passes `actionlint` v1.7.7, but GitHub reports 0 registered workflows and 0 runs for the SHA: Actions is not enabled for the repository, and this environment has no `gh`/token to enable it |
| P4 physical multi-phone, F16 capacity demonstration | **NOT RUN** | No phones available; scripts and guide are ready, no result is claimed |

## What these results do and do not prove

They prove that the pinned llama.cpp RPC path executes one model across two and
three real worker processes, that each worker allocates model data and receives
compute commands, and that the distributed output matches the single-device
baseline byte-for-byte on this fixture.

They do not prove pooled phone memory, phone performance, thermal behaviour,
Wi-Fi reliability, Android process survival, a model whose capacity exceeds one
phone, or that CI is green. At the time of writing, GitHub reports no registered
workflow for the repository, so P3 is blocked rather than passed.
