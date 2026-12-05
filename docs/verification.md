# Verification

Date: 2026-12-05. Every result below comes from this repository at the stated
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
functional and comparative observations, not performance claims.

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
| `cargo test --workspace --locked` | PASS: 41 backend + 11 CLI + 25 core = 77 passed, 0 failed |
| `cargo build --release --locked --workspace` | PASS |
| `./scripts/build-backend.sh` | PASS: llama.cpp `b12658`, executor + `ggml-rpc-server`, manifest written |
| `./scripts/test-distributed.sh` | PASS: F16 and F32, 2/3/4 workers with exact network measurement, direct/instrumented comparison, capability/session assertions, 3× benchmark, worker-status, unreachable-worker, malformed-GGUF and insufficient-memory failures |
| `./scripts/test-real-model.sh` | PASS: 19,077,344-byte TinyStories Q4_0 GGUF, baseline plus 2/3/4 workers, byte-identical output, capability/network evidence and 3× measured benchmark |
| `./scripts/build-android.sh` | PASS (Phase II native source): `b12658` cross-build, ELF inspection, package + SHA-256 |
| `actionlint .github/workflows/ci.yml` | PASS |
| GitHub Actions run [#2](https://github.com/aj5649169-svg/poKet-station/actions/runs/46939388063) | PASS on `0b36e25`: all three jobs |
| GitHub Actions run [#4](https://github.com/aj5649169-svg/poKet-station/actions/runs/47185751886) | PASS on Phase I `7a89ae2`: Rust, Android and real-host jobs; fixed the backend toolchain-component failure |
| GitHub Actions run [#5](https://github.com/aj5649169-svg/poKet-station/actions/runs/47189513716) | PASS on `bfe4ec5`: all three Phase II jobs, including the 4-worker integration |
| GitHub Actions run [#6](https://github.com/aj5649169-svg/poKet-station/actions/runs/47190210114) | PASS on Phase II `b0dcdfc`: all three jobs after the worker-bound change |
| GitHub Actions run [#7](https://github.com/aj5649169-svg/poKet-station/actions/runs/47190994062) | PASS on `6f82cf4`: Phase II documentation checkpoint |
| GitHub Actions run [#8](https://github.com/aj5649169-svg/poKet-station/actions/runs/47289403907) | PASS on `84fc1ef`: network measurement and tensor-aware planning |
| GitHub Actions run [#9](https://github.com/aj5649169-svg/poKet-station/actions/runs/47289762239) | PASS on `6edfc23`: proxy startup cleanup, all three jobs |

### Host distributed results

Each row is one `pocketstation run --spawn-workers N` against the fixture.
`alloc` is the backend's per-endpoint model-buffer allocation; `RSS` is the
worker process resident set observed before termination. The requested split
is `[1.0, ...]`; effective allocation is chosen by llama.cpp from free memory,
so the two are not equal.

| Precision | Workers | TTFT ms | Decode tok/s | Per-worker alloc bytes | Per-worker RSS bytes |
|---|---:|---:|---:|---|---|
| F16 | 2 | 4.80 | 519.25 | 220201, 104858 | 9,842,688; 11,739,136 |
| F16 | 3 | 6.58 | 338.33 | 146801, 146801, 31457 | 10,133,504; 10,661,888; 11,423,744 |
| F16 | 4 | 9.33 | 299.50 | 146801, 73400, 73400, 31457 | 10,416,128; 10,252,288; 9,883,648; 9,592,832 |
| F32 | 2 | 4.15 | 606.43 | 440402, 209715 | 10,649,600; 10,641,408 |
| F32 | 3 | 7.44 | 386.42 | 293601, 293601, 62915 | 11,419,648; 10,297,344; 10,866,688 |
| F32 | 4 | 25.71 | 161.25 | 293601, 146801, 146801, 62915 | 10,493,952; 10,932,224; 10,735,616; 10,731,520 |

Controller RSS observed in the same runs was 6.4-8.9 MiB. These RSS values
include the RPC server runtime, not just weights; the backend allocation column
is the model-buffer evidence. Four workers were slower than two on this 2-vCPU
host. That is expected for a capacity-oriented design and is not evidence of
scaling speedup. It also shows why distribution must not be marketed as faster
inference.

All 2/3/4-worker rows produced output identical to the single-device baseline
(`c709af075bf7ac9ef12122c0b8a943f296797b67cdf93705503f5aee9f2558f8`), and
every worker logged at least two `GRAPH_COMPUTE` commands.

### Repeated-run benchmarks

`pocketstation benchmark --runs 3 --spawn-workers 2`, same prompt/context:

| Precision | Median TTFT ms | Median decode tok/s | Outputs identical |
|---|---:|---:|---|
| F16 | 4.62 | 546.06 | yes |
| F32 | 14.90 | 107.53 | yes |

These are tiny-random-model observations. They vary substantially with host
load and are not phone or model-quality benchmarks.

### Metric correction

`decode_tokens_per_second` previously divided all generated tokens by the
post-TTFT interval, counting the first token a second time. It now divides
`output_tokens - 1` by that interval. Recomputing the earlier raw F16 runs with
the corrected formula gives a median of 107.7 tok/s instead of the recorded
123.1 tok/s (about 12.5% lower). This is a reporting correction, not a
regression in inference.

### Lifecycle and failure tests

| Scenario | Observed behaviour |
|---|---|
| Ctrl+C cancellation | Unit test starts a fake executor, sets the cancellation flag, and asserts `Cancelled` in under 3 s; the child is killed and both pipes are drained |
| Executor timeout | Unit test with a 200 ms timeout returns `Timeout` in under 3 s, kills the child and joins both reader threads |
| Spawned worker loss | Unit test kills a live worker process; executor aborts with `WorkerLost` in under 3 s |
| Recycled PID | Unit test gives a live PID a wrong `/proc/<pid>/stat` start time; liveness rejects it |
| Unreachable manual workers | `scripts/test-distributed.sh` invokes two closed ports; command exits non-zero and emits no success report |
| Malformed GGUF | Truncated 128-byte fixture is rejected before backend launch; no output report |
| Insufficient worker memory | `plan` with two 1 MiB workers exits non-zero |
| Context 512 on a 128-context fixture | exit 3, `context 512 is outside 1..=128 for this model` |
| Manual workers without `--allow-unverified-compute` | exit 2, refuses rather than claiming remote compute |
| Non-loopback bind without `--allow-trusted-lan` | exit 2, refuses |
| Backend manifest missing/hash mismatch | exit 4 with rebuild instructions |
| Executor pin mismatch | `POCKETSTATION_METRIC` pin is compared with the controller constant; mismatch is an evidence error |
| Duplicate GGUF metadata key / tensor name | parser rejects; no silent last-write-wins |
| Unaligned tensor offset | parser rejects with the tensor name, offset and alignment |
| Plan with too little memory / too many workers | `PlanError` tests cover aggregate shortage, zero eligible memory, overflow, context overflow, 2/3/4 nodes |

### GGUF validation changes

The parser now rejects duplicate metadata keys, duplicate tensor names,
unaligned tensor data offsets and a non-integer `general.alignment`. It no
longer preallocates a declared array's full capacity before reading, so a
malformed count cannot force a large allocation by itself. Tensor payload
lengths remain derived from the next aligned descriptor offset, which is
conservative (it includes padding).

### Android ARM64 artifact

- `scripts/build-android.sh` with NDK r27c, API 28, `arm64-v8a`, llama.cpp
  `b12658`.
- All executables: ELF64, `AArch64`, PIE, interpreter `/system/bin/linker64`.
- Dynamic dependencies: only `libm.so`, `libdl.so`, `libc.so` (Bionic system
  libraries). No `libc.so.6`, `libpthread.so.0`, `libgcc_s` or glibc linkage.
- `libc++_shared.so` is not needed and is not packaged.
- Package rebuilt after the Phase III phase-marker executor change:
  `dist/pocketstation-android-arm64.tar.gz`, SHA-256
  `8f60934f7b88d00f62d15a7f18213d5d7ad44747806bcf787b564bad5373e19b`.
  It contains `bin/pocketstation`, `bin/pocketstation-exec`,
  `bin/ggml-rpc-server`, `backend-manifest.json`, `share/phone-demo.sh`,
  licenses and the Termux guide. The CLI verifies both bundled binaries and
  finds them by default after extraction.
- The artifact was rebuilt and ELF-inspected after the Phase III native
  executor changes (network phase markers and the session-bearing metric). No
  phone runtime claim is made.

## Phase III Batch F: real-model integration (2026-12-04)

`scripts/test-real-model.sh` downloads
`ggml-org/tiny-llamas/stories15M-q4_0.gguf` (not redistributed), verifies SHA-256
`66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739`, and runs
one real GGUF across one CPU and two, three and four RPC workers. The model has
6 blocks and 19,077,344 bytes. Prompt `Once upon a time`, context 128, greedy,
16 output tokens. Output SHA-256 was
`66da57bf915525a3ce8cfa906bddb7613f9fd1c15cbacaae593ad2b35b4fcf82` for every
configuration, and the decoded text was:

```
, there was a little girl named Lily. She loved to play outside and
```

| Workers | TTFT ms | Decode tok/s | Per-worker allocation bytes | Per-worker tx bytes |
|---|---:|---:|---|---|
| 1 (baseline) | 2.66 | 1011.53 | local CPU | n/a |
| 2 | 8.97 | 282.65 | 2243953, 10915676 | 2480018, 11105861 |
| 3 | 17.35 | 199.13 | 1688207, 1121976, 10359931 | 1887521, 1292032, 10510095 |
| 4 | 19.43 | 154.33 | 1121976, 1121976, 1121976, 9793700 | 1295024, 1292032, 1299536, 9836268 |

All distributed workers reported nonzero allocation, two `GRAPH_COMPUTE`
messages, protocol `10.0.2` and nonzero tx/rx. The final worker holds the
output tensor, so its allocation dominates: moving from two to four workers
only reduced the maximum worker allocation from 10.9 MB to 9.8 MB. On this
2-vCPU host, more workers were slower. This is capacity behaviour, not a
speedup claim.

A measured two-worker 3× benchmark gave median TTFT 10.61 ms and 197.96 tok/s
with identical output on all three runs. The direct two-worker run was
7.35 ms / 329.87 tok/s in the earlier sample; timing is single-run and noisy.

`scripts/test-real-model.sh` also starts two manual workers, waits until one
has received `GRAPH_COMPUTE`, then kills it during decode. The controller exits
6 with no success report. The native log shows `recv returned 0 (peer closed?)`
and `Remote RPC server crashed or returned malformed response`; the JSON output
file is empty. This verifies explicit failure on a real mid-decode disconnect,
not automatic recovery or replay.
The model weights are not committed. Provenance is the public
`ggml-org/tiny-llamas` GGUF, derived from the TinyStories/llama2.c model family;
review the upstream model license before redistribution. This remains a
multiprocess host result, not a phone result.

## Phase III Batch C: capability and session identity (2026-12-04)

`status` and `run` now perform a read-only probe before model loading. It sends
the pinned `RPC_CMD_HELLO` (14), then `RPC_CMD_DEVICE_COUNT` (15) and
`RPC_CMD_GET_DEVICE_MEMORY` (11), with exact response-size checks, a 64 KiB
response cap and one bounded deadline. Source evidence in the pinned checkout:
`vendor/llama.cpp/ggml/src/ggml-rpc/ggml-rpc.cpp` lines 64-86 (command IDs),
125-140 (HELLO structs), 1636-1641 (server version/flags) and 2707-2727
(read-only command handlers); protocol constants are in
`vendor/llama.cpp/ggml/include/ggml-rpc.h`.

Observed against a real local `ggml-rpc-server`:

```
endpoint: 127.0.0.1:59995
protocol: 10.0.2
device_count: 1
free_bytes: 4294967296  total_bytes: 4294967296
protocol_verified: true  inference_checked: false
```

The values are what the pinned worker reports in this gVisor sandbox. The probe
does not authenticate the worker, load a model or submit graph work, so this is
capability/compatibility evidence, not inference evidence. A closed port makes
`status` exit non-zero instead of printing a successful capability.

Every run now has a 128-bit session ID. In a measured two-worker F16 run the
report session and executor metric session were both
`5344aa3e6c3406960b95bd989ad2f8f9`, and both workers reported protocol `10.0.2`,
nonzero allocation and two `GRAPH_COMPUTE` messages. A metric from a different
session, or the previous schema, is rejected by a unit test. The session ID is
an evidence-correlation label, not a secret or authentication credential.

The probe speaks the protocol's native-endian framing. The supported host and
Android ARM64 targets are little-endian; cross-endian operation is not claimed.

## Phase III Batch A: cache correction and host baselines (2026-12-05)

### Confirmed root cause

The Phase III checkpoint passed the cache directory as a value to `-c`:
`command.arg("-c").arg(cache)`. In the pinned `tools/rpc/rpc-server.cpp`,
`-c` / `--cache` is a Boolean switch (lines 48-66). It sets
`params.use_cache = true`; any following path is parsed as an unknown
positional argument and the server exits with a usage message. Upstream reads
the root from `LLAMA_CACHE` (line 141) and appends `rpc` (lines 224-235).

### Correction

`build_worker_command` now emits exactly `-c` with no value and sets
`LLAMA_CACHE=DIR`. `--cache-dir` is documented as a root, not the final
`rpc` directory. The command validates the path: it creates missing parents,
rejects a regular file, performs a create/remove write probe and keeps model
weights private. A newly created root gets mode `0700`; an existing root with
group/other permission bits is rejected with a `chmod 700` instruction. Unit
tests assert the exact argv, the environment value, the absence of the path in
argv, the private mode and the rejection of a regular file.

`test-distributed.sh` starts a real `pocketstation worker` with a `0700`
`--cache-dir target/evidence/cache-root --cache-max-bytes 1KiB`. It seeds a
4 KiB recognized cache file and a `notes.txt` file, then asserts from
`/proc/<pid>/environ` that `LLAMA_CACHE` is set, from `/proc/<pid>/cmdline`
that the root is not a positional argument, that `cache-root/rpc` exists, that
the oversized cache file was pruned and that the unrecognized file was kept.

### Real cold/warm hit

A public F32 `stories15M.gguf` model was used only in ignored `.tools` storage:

- bytes: 98,357,920; SHA-256
  `61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a`;
  6 blocks, 128-token context in the test.
- Two manual workers, one thread each, each with its own cache root.
- Prompt `Once upon a time`, 8 output tokens, `--measure-network`.
- Output SHA-256 on both runs:
  `b6a73596905e09047d5e42f90a6fb08cf3c1693ff5f77140857bc683d7b32b51`.

| Run | Worker | Allocated B | `model_loaded` tx B | Total tx B |
|---|---:|---:|---:|---:|
| cold | 51752 | 15,938,355 | 15,946,082 | 16,118,564 |
| cold | 51753 | 44,837,110 | 42,103,651 | 44,971,967 |
| warm | 51752 | 15,938,355 | 15,946,082 | 16,118,564 |
| warm | 51753 | 44,837,110 | 4,165,104 | 8,107,653 |

After the cold run, worker 51753 had one 36,864,000-byte cache file; worker
51752 had none. After the warm run the second worker still had one file and
the first still had none. This matches the upstream rule: only weights larger
than `HASH_THRESHOLD` (10 MiB) take the hash-cache path, and only tensors in an
assigned weight bucket are cached. The 36.8 MB tensor was loaded from the
cache, avoiding 36,864,000 bytes of repeated weight transfer while producing
identical output. The smaller worker's tensors were not all above the
threshold, so no hit is claimed for them.

`pocketstation cache status --dir /tmp/ps-cache2 --json` reported one file and
36,864,000 bytes. `cache prune --dir /tmp/ps-cache2 --max-bytes 1MiB --json`
removed that file and reported zero remaining bytes. The same tools ignore
non-16-hex names and never follow symlinks. `--cache-max-bytes` on `worker` is
a preflight prune only, not a live quota.

### Upstream cache guarantees and limits

- File name: 16 lowercase hex digits from a 64-bit FNV hash of tensor bytes.
  This is not a cryptographic checksum or authentication.
- No eviction, disk budget, atomic temp-write/rename, fsync or completion
  marker. An interrupted write can leave a partial file; a later hash lookup
  may treat it as a hit based on the file size. Operators must clear the cache
  after an interrupted run.
- The cache is keyed only by tensor bytes, not by model file name, quantization
  metadata or backend revision. Changing models does not invalidate old files.
- The pinned server does not cache tensors at or below 10 MiB, and only weights
  use this path; activations and KV data are not cached.

The adapter therefore exposes inspection, explicit clear and bounded preflight
pruning, and documents these residual risks instead of presenting the cache as
crash-safe or authenticated. No upstream source was modified.

Proposed upstream correction, for an audited change rather than a local patch:
write each tensor to a unique temporary file, `fsync` it, verify the byte count,
then `rename` it to the hash name; store and verify the tensor byte length in
the lookup; and add an explicit size budget/LRU eviction. Until such a change
is reviewed upstream, the local cache remains opt-in and operator-cleared.

### Host baseline

Environment: Linux x86_64 gVisor, 2 vCPUs, 4 GiB visible RAM, load average
0.00 before the run, llama.cpp `03813c56`, Rust 1.90.0. All workers ran on this
one host and shared its RAM; this is `multiprocess_host`, not phone capacity.
Model: 19,077,344-byte TinyStories Q4_0, SHA-256
`66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739`; prompt
`Once upon a time`, context 128, 16 output tokens, one thread per worker, all
outputs byte-identical.

| Configuration | Controller RSS B | TTFT ms | Decode tok/s | Total ms | Allocations B |
|---|---:|---:|---:|---:|---|
| local baseline | 8,658,944 | 5.36 | 429.50 | 40.29 | n/a |
| direct 2 workers | 9,105,408 | 21.11 | 131.54 | 135.14 | 2,243,953 / 10,915,676 |
| measured 2 workers | 14,462,976 | 32.37 | 90.83 | 197.51 | 2,243,953 / 10,915,676 |
| measured 3 workers | 12,865,536 | 23.74 | 37.81 | 420.47 | 1,688,207 / 1,121,976 / 10,359,931 |
| measured 4 workers | 17,186,816 | 18.96 | 108.89 | 156.71 | 1,121,976 / 1,121,976 / 1,121,976 / 9,793,700 |
| 3x median, 2 workers | n/a | 32.03 | 73.37 | n/a | 2,243,953 / 10,915,676 |

All distributed runs spawn fresh worker processes (`cold` process start); the
host OS page cache is not dropped, so this is not a storage-cold measurement.
The measured runs add the loopback relay and phase synchronization, which is
why their RSS and TTFT exceed the direct run. More workers were slower on this
2-vCPU host. These are single-host comparative observations, not speedup or
phone claims.

### Verification commands

`cargo test --workspace --locked` passed 60 tests: 26 backend, 9 CLI and 25
core. `cargo clippy --workspace --all-targets --locked -- -D warnings` and
`cargo fmt --all --check` passed. `scripts/test-distributed.sh` passed F16/F32,
2/3/4 workers, repeated network runs, capability/session assertions, cache
argv/env and preflight checks, and all failure paths. `scripts/test-real-model.sh`
passed the 2/3/4-worker real-model run, 3x benchmark and mid-decode disconnect
failure. CI run
[#14](https://github.com/aj5649169-svg/poKet-station/actions/runs/47522352108)
passed all three jobs on `4e0f9c3`: Rust format/lint/tests, Android ARM64
cross-build/ELF inspection, and the real-host distributed suite. The local
Android package was not rebuilt for these Rust-only cache changes; the last
package hash remains that recorded in the ledger.

### Security verification

- `b12658` contains the CVE-2026-137567 `copy_tensor()` region check and the
  CVE-2026-34159 `buffer=0` rejection in `graph_compute()`.
- `b12658` performs a mandatory `RPC_CMD_HELLO` protocol/transport handshake
  before other commands; this checks compatibility, not identity.
- The RPC channel remains unauthenticated and unencrypted. Loopback remains the
  default; non-loopback use needs `--allow-trusted-lan`.
- `docs/security.md` documents an SSH tunnel that keeps the RPC listener on the
  phone's loopback interface. It was not exercised on physical phones here.

## Phase III network measurement (Batch A)

`run --measure-network` uses a loopback TCP relay per worker and native phase
synchronization. The counts below are exact RPC payload bytes observed at the
relay (controller to worker `tx`, worker to controller `rx`). They do not include
TCP/IP, SSH or link-layer overhead. The fixture and settings are the same as the
earlier rows (`hello`, ctx 64, 8 tokens, greedy).

| Precision | Workers | TTFT ms | Decode tok/s | Total tx bytes | Total rx bytes | Per-worker tx bytes | Model-load tx bytes | Prefill tx bytes | Decode tx bytes |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| F16 | 2 | 7.08 | 410.41 | 598503 | 13984 | 380841; 217662 | 231512; 111416 | 63121; 18804 | 59924; 54620 |
| F16 | 3 | 8.11 | 218.01 | 610083 | 16608 | 278415; 280383; 51285 | 154446; 154446; 34350 | 50441; 50471; 587 | 47244; 49182; 9734 |
| F16 | 4 | 9.90 | 177.68 | 677385 | 21480 | 278415; 172997; 174688; 51285 | 154446; 77380; 77380; 34350 | 50441; 36265; 34522; 587 | 47244; 33068; 36502; 9734 |
| F32 | 2 | 6.34 | 456.29 | 926567 | 13984 | 602025; 324542 | 452696; 218296 | 63121; 18804 | 59924; 54620 |
| F32 | 3 | 7.51 | 331.96 | 938147 | 16608 | 425871; 427839; 84437 | 301902; 301902; 67502 | 50441; 50471; 587 | 47244; 49182; 9734 |
| F32 | 4 | 11.09 | 248.36 | 1005449 | 21480 | 425871; 246725; 248416; 84437 | 301902; 151108; 151108; 50350 | 50441; 36265; 34522; 587 | 47244; 33068; 36502; 9734 |

Every measured worker reported five phase deltas (`rpc_ready`, `model_loaded`,
`context_ready`, `prefill_done`, `decode_done`), nonzero tx/rx, a successful
relay connection and a native RPC setup time. Model-load transmit bytes track
the effective allocation (for example F16 2 workers: 231512 B and 111416 B
against 220201 B and 104858 B allocated), which is the expected one-time weight
transfer plus protocol framing. Prefill and decode traffic are small for this
four-block fixture but nonzero on every worker.

### Instrumentation overhead

Two-worker direct versus measured runs, same model, prompt and token limit:

| Precision | Direct TTFT ms | Measured TTFT ms | Direct decode tok/s | Measured decode tok/s |
|---|---:|---:|---:|---:|
| F16 | 4.83 | 7.08 | 510.32 | 410.41 |
| F32 | 5.18 | 6.34 | 468.45 | 456.29 |

The measured path adds two loopback hops and five phase barriers. Single-run
numbers on this 2-vCPU host are noisy and include the deliberate pause at each
marker; treat this as instrumentation cost, not an inference optimization. The
F16 fixture is tiny, so fixed overhead is proportionally large. Byte counts are
unaffected by that timing noise.

### Network measurement limitations

- The relay measures application payload at the controller, not NIC counters.
- It requires `--measure-network`; normal direct runs intentionally avoid the
  extra relay and synchronization cost.
- Phase attribution ends at `decode_done`; bytes used for teardown after that are
  included in the total but not in a phase row.
- Relay connections are independent TCP connections to the worker. The observed
  connection count is reported, but the pinned RPC implementation decides how
  many connections it opens.
- No impairment, bandwidth limit or multi-device network test was performed.

## Acceptance gates

| Gate | Status | Evidence |
|---|---|---|
| P0 real host distributed inference | **PASS** | One model, 2/3/4 workers, nonzero allocations, `GRAPH_COMPUTE` on every worker, F16 and F32 output equal to their baselines |
| P1 CLI, planner, failure handling | **PASS** | 51 unit tests, including exact block/input/output accounting, controller-input rejection, cancellation/timeout/worker-loss/PID-reuse, RPC probe framing/bounds and session mismatch; integration covers malformed GGUF, insufficient memory and worker status failures |
| P2 Android ARM64 build + inspection | **PASS (build/inspection)** | NDK r27c cross-build after the Phase III executor changes, ELF checks, checksummed package, Termux guide and phone helper |
| P2 Termux/phone runtime | **NOT RUN** | No physical device or working Android runtime in this environment |
| P3 configured CI green on implementation SHA | **PASS on Phase III checkpoint `6edfc23`** | Run #9 passed Rust, Android and real-host jobs; runs #8 and #7 also passed on their commits. Batch C needs its own green run on the new commit. |
| Phase III-C capability/session identity | HOST-VERIFIED | Read-only HELLO/device-memory probe, bounded response checks, protocol rejection, closed-port failure, 51 unit tests, session echoed by executor and checked in the real integration suite |
| Phase III-F real-model integration | HOST-VERIFIED | 19,077,344-byte TinyStories Q4_0 GGUF, byte-identical output on 1/2/3/4 workers, 2/3/4 measured traffic, 3× benchmark and real mid-decode disconnect failure |
| P4 physical multi-phone, F16 capacity demonstration | **NOT RUN** | No phones available; scripts and guide are ready, no result is claimed |

## What these results do and do not prove

They prove that the pinned `b12658` llama.cpp RPC path executes one model across
two, three and four real worker processes for F16 and F32 synthetic fixtures,
and separately for a real 15M-parameter TinyStories Q4_0 GGUF, that each worker
allocates model data and receives compute commands, that repeated runs are
deterministic, and that cancellation, timeout, worker loss and malformed input
abort rather than fabricate output.

They do not prove pooled phone memory, phone performance, thermal behaviour,
Wi-Fi reliability, Android process survival, a model whose capacity exceeds one
phone, SSH tunnel behaviour on Termux hardware, or that the Phase II checkpoint
is green in CI. No alternative backend was benchmarked here.

## Phase III Gates B-D: pinned transport, admission, persistent cache (2026-12-05)

### What was implemented

- **Gate B, transport.** `pocketstation tunnel` starts the OpenSSH client with
  `-F /dev/null`, `StrictHostKeyChecking=yes`, a caller-supplied
  `UserKnownHostsFile`, `GlobalKnownHostsFile=/dev/null`, batch mode, no agent,
  X11 or local-command forwarding, and a
  `127.0.0.1:<local>:127.0.0.1:<remote>` forward. A target is rejected unless
  the SHA-256 fingerprint OpenSSH derives from that file equals the required
  `--ssh-host-key`. There is no trust-on-first-use, and SSH targets are parsed
  as `USER@HOST[:PORT]` and passed as one argv element.
- **Gate C, admission and effective placement.** `run` bounds each worker's
  shard from the split it will execute (ceiling share of per-block weights,
  proportional KV, 32 MiB scratch and a 128 MiB reserve), compares it with the
  worker's probe-reported free memory, and checks the controller's input-tensor
  budget. `planned_bytes` is reported next to the loader's `allocated_bytes`;
  a run whose effective allocation exceeds probed free memory is refused.
- **Gate D, persistent cache and sessions.** Spawned workers can enable the
  upstream cache with one private `DIR/worker-<i>` root each. `--session-dir`
  writes a `0600` JSON record into a `0700` directory with model identity,
  endpoints, output hash, status and before/after cache snapshots.
  `sessions clean-cache` removes cache files that appeared during a session that
  never completed, and refuses a completed session.

### Host results

| Check | Result |
|---|---|
| `cargo test --workspace --locked` | PASS: 41 backend, 11 CLI, 25 core (77 total) |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | PASS |
| `cargo fmt --all -- --check` | PASS |
| `./scripts/test-distributed.sh` | PASS including new admission, cache/journal and host-key-pin assertions |
| Tunnel pin mismatch | Refused before connecting; error listed the actual `SHA256:` fingerprint |
| Tunnel without `--ssh-host-key` | Rejected with exit 2 |
| Tunnel to a closed port with the correct pin | `StartupFailed` with `ssh: connect ... Connection refused`; bounded, no listener left |
| Admission, 2 spawned workers, F32 15M | enforced; controller free 4,224,368,640 B / required 305,299,456 B; workers free 4,294,967,296 B, required 179,944,192 B and 216,809,344 B; allocated 15,938,355 B and 44,837,110 B |
| Cache roots | `cache`, `cache/worker-0`, `cache/worker-1` all mode `0700` |
| Cold/warm cache, F32, measured | worker 2 total tx 44,966,915 B cold vs 8,102,601 B warm; `model_loaded` 43,152,202 B vs 7,974,985 B; one 36,864,000-byte cache file; output SHA-256 identical |
| Session journal | mode `0700`; record mode `0600`; `sessions list` showed the runs; `clean-cache` on a completed session was refused |
| Interrupted session cleanup | A record forced to `started` with a seeded partial file removed 3 suspect files (36,864,042 B) and kept the unrelated `notes.txt` |

### CI

Run [#16](https://github.com/aj5649169-svg/poKet-station/actions/runs/47526855323) passed all three jobs on `13a2ef4`: Rust format/lint/tests,
real host distributed inference (including the new admission, cache/journal and
host-key assertions) and the Android ARM64 cross-build.

### Not verified

- A **successful** SSH tunnel and RPC through it: this host has no `sshd`, and
  the project is not root. Only enforcement and failure paths ran.
- Tunnel behaviour on Termux/Android and against a real phone host key.
- Admission rejection with a genuinely oversized model shard: the available
  public test models are far smaller than host free memory. The ceiling
  arithmetic and controller check have unit coverage; the positive path ran
  end to end.
- Cache reuse for manual remote workers: the controller cannot inspect a remote
  worker's local cache, so the journal covers spawned worker caches only.

## Phase III Workstream A: resident runtime (2026-12-05)

### What was implemented

- Native `Engine` owning the model, vocabulary, context, sampler and batch;
  `--resident` adds a bounded line protocol while the one-shot path keeps its
  previous stdout, markers and exit codes.
- `GEN <id> <max_tokens> <base64>` clears KV memory (`llama_memory_clear`) and
  resets the sampler before tokenizing, then answers `OK <id> prompt_tokens=..
  output_tokens=.. ttft_us=.. total_us=.. bytes=.. output=<base64>`. `RESET`,
  `PING` and `CLOSE` are supported; malformed frames get `ERR <id> <code>
  <base64>` and are bounded.
- Rust `ResidentSession` validates `READY 1 <session>`, enforces deadlines,
  cancellation and worker identity, drains stderr with a 16 MiB cap and reaps
  the child on drop.
- CLI `resident` with admission, journal, per-worker cache roots and optional
  relay measurement; prompts from `--prompt` or stdin.

### Host results

| Check | Result |
|---|---|
| `cargo test --workspace --locked` | PASS: 46 backend, 11 CLI, 25 core (82 total) |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | PASS |
| `cargo fmt --all` | PASS |
| `scripts/test-resident.sh` | PASS (fixture f32): 3 requests, one load window, repeated-prompt identity, one-shot parity, worker-loss rejection (exit 5), same-port reuse |
| Resident load, TinyStories 15M F32, 2 workers | 543.4 ms, model_bytes 97,630,848, params 24,407,712, relay load tx 15,965,828 B + 44,865,583 B |
| Per-request relay traffic | 210,290/169,026 B; 208,589/167,325 B; 200,466/159,202 B — each below the model size, so no reload |
| Allocation and compute | 15,938,355 B and 44,837,110 B allocated; 6 `GRAPH_COMPUTE` per worker |
| KV independence | prompts [A, B, A]: request 0 and request 2 output SHA-256 identical, request 1 different |
| One-shot parity | identical escaped output after removing the one-shot CLI's single trailing newline |
| Worker loss | killed a spawned worker mid-session: non-zero exit with worker diagnostic, then the same ports served a new session |
| Journal | `status: completed`, `mode: resident`, output hash recorded |

### Not verified

- No CI run exists for this batch yet; the local results above are
  HOST-VERIFIED only.
- Multi-turn prefix reuse and KV reuse across requests: not implemented in
  this batch; implemented later in "Workstream A2" below.
- Physical phones, a successful SSH tunnel and Android runtime: still NOT RUN.
- Workstreams B (authenticated remote worker evidence), C (auto-placement from
  probed capacity), D (latency/jitter lab) and E (live hard quota) are not
  implemented in this batch.

## Phase III Workstreams B-E (2026-12-05)

### B: authenticated remote probe

`pocketstation remote` requires `--ssh-host-key SHA256:...` and a caller-supplied
`--known-hosts`; it parses the target without a shell, starts the existing pinned
tunnel, and only then probes RPC. `probe_over_tunnel` re-checks the pin flags and
fingerprint shape before any connection, and labels the result
`authenticated_ssh_transport_unauthenticated_rpc`.

| Check | Result |
|---|---|
| `cargo test -p pocketstation-backend remote` | PASS: 3 tests, including refusal with an unreachable endpoint (authentication wins over connection error) |
| `scripts/test-remote.sh` | PASS: missing pin, malformed pin and missing known_hosts all refuse with exit 2 before SSH starts |
| Successful remote probe | NOT RUN: no sshd and no phone |

### C: adaptive placement

`--auto-plan` derives relative weights from probed usable capacity, normalised to
the same scale as `--tensor-split`, then runs the existing admission and
allocation checks. `--assume-free-bytes` is a documented testing seam.

| Check | Result |
|---|---|
| Core auto-split tests | PASS: equal capacity, proportional capacity, reserve floor, worker-count bounds |
| `scripts/test-placement.sh` | PASS: run and resident splits `[1.0, 1.0]`, constrained budget rejected (exit 5 through admission, exit 2 through auto placement), `--auto-plan --tensor-split` refused (exit 2) |

### D: link lab

`link-probe` summarises repeated read-only RPC round trips with nearest-rank
percentiles. The relay accepts a bounded `LinkProfile` (per-chunk delay,
deterministic jitter, bandwidth throttle).

| Check | Result |
|---|---|
| Core latency tests | PASS: nearest-rank percentiles, small samples, empty input refused |
| Relay impairment test | PASS: delayed relay preserves bytes and pays the delay in both directions |
| `scripts/test-link-lab.sh` | PASS: 15-sample probe p50 0.56 ms / p99 1.64 ms; measured TTFT 26.90 ms clean vs 4848.39 ms with 100 ms impairment; impairment without `--measure-network` refused (exit 2) |

### E: resource control

Cleanup now takes an exclusive per-root lock (`create_new`, PID plus start ticks,
stale-lock recovery), and `run --cache-live-quota` prunes spawned-worker caches
while inference runs plus one final pass.

| Check | Result |
|---|---|
| Cache lock tests | PASS: only one owner, stale lock recovered, live quota removes files that appear during the run and holds the bound |
| `scripts/test-quota.sh` (stories15M F32) | PASS: removed 1 file / 36,864,000 B during the run; cache empty afterwards; flag without a cache root refused (exit 2) |
| `cargo test --workspace --locked` | PASS: 96 tests (53 backend, 11 CLI, 32 core) |
| Clippy/fmt | PASS (`-D warnings`) |

### Not verified

- Physical phones, Wi-Fi/carrier latency, Android runtime and a successful SSH
  tunnel: NOT RUN. All measurements above are host loopback results.
- The live quota is best effort: a cache file written between passes can exceed
  the bound briefly, and upstream has no write-side quota.

## Phase III Workstream A2: resident prefix reuse (2026-12-05)

### What was implemented

- Native `--reuse-prefix` in `native/pocketstation-exec.cpp` plus the pure
  planner in `native/prefix-reuse.h`: longest common token-ID prefix, replay of
  the final prompt token on a full match, suffix removal through
  `llama_memory_seq_rm`, clear-and-full-prefill when removal fails, and
  `--reuse-fault-rollback` as a testing seam. Encoder-decoder models take the
  independent path with `reuse_fallback=encoder_decoder`.
- Resident line protocol v2, deliberately incompatible with v1: `READY` carries
  `pin` and `reuse`, and `OK` carries `prefill_us`, `matched_prefix`,
  `reused_prefix`, `evaluated_prompt` and `reuse_reason`. The one-shot metric is
  schema 3 with `prompt_eval_us`; schema 2 remains readable.
- Rust `ResidentSession` rejects other protocol versions and enforces the
  bookkeeping invariants; the CLI adds `resident --reuse-prefix` and report
  schema 2 with per-request reuse metrics and a session reuse block.
- `--reuse-fault-rollback` is not a feature: it forces the fallback so the
  recovery path is tested deterministically.

### Unit and regression evidence

| Check | Result |
|---|---|
| `native/tests/prefix_reuse_test.cpp` | PASS: 11 planner cases (empty history, exact repeat, single token, extension, shorter prompt, divergence, unrelated prompt, cleared history) |
| Resident protocol tests | PASS: READY v2 identity/negotiation; version 1, malformed fields, unknown fields and free-text reasons rejected; token accounting invariants enforced |
| `cargo test --workspace --locked` | PASS: 101 tests (57 backend, 12 CLI, 32 core) |
| Clippy / fmt / release build | PASS (`-D warnings`) |
| `scripts/test-resident.sh` | PASS: protocol 2, three independent requests, one load window, one-shot parity, worker-loss exit 6, port reuse |
| `scripts/test-prefix-reuse.sh` (F32 fixture, 2 trials) | PASS: 273 prompt tokens, 138 reused, 135 evaluated; exact repeat 25/26 reused; extensions reuse the previous prompt; strict prefix replays one token; forced rollback re-evaluates the full prompt with identical output; context bounds exit 6; worker loss exit 6 |
| `scripts/test-prefix-reuse.sh` (TinyStories 15M F32, 5 trials) | PASS: same request shapes; 48 correctness prompt tokens, 24 reused, 24 evaluated |
| `scripts/test-distributed.sh` | PASS (unchanged gates) |
| `scripts/test-real-model.sh` | PASS: 2/3/4 workers, deterministic output, 3x benchmark, mid-decode disconnect exit 6 |

### Recorded benchmark

Command: `MODEL=$PWD/.tools/models/stories15M.gguf TRIALS=5 ./scripts/test-prefix-reuse.sh`.
Model: `stories15M.gguf`, SHA-256 `61b50d45…`, 98,357,920 bytes, Llama
architecture, context 512, 2 threads, two spawned RPC workers, 8 generated
tokens, greedy. Host `multiprocess_host`; timings are process wall time, not
phone performance.

| Path | Requests | Median prefill | Median TTFT | Median total | Reused tokens | Evaluated tokens |
|---|---|---|---|---|---|---|
| Cold one-shot | 20 | 13.49 ms | 22.68 ms | 60.96 ms | 0 | 1,070 |
| Resident, per-request reset | 20 | 11.00 ms | 17.73 ms | 57.50 ms | 0 | 1,070 |
| Resident, prefix reuse | 20 | 5.13 ms | 8.40 ms | 52.36 ms | 640 | 430 |

Eligible requests (prompts 1-2, which extend the transcript): prefill median
11.00 ms with reset vs 4.75 ms with reuse. Unrelated control (prompt 3): 5.28 ms
vs 4.66 ms, i.e. no gain claimed. Prefill spread: reuse 4.31-16.81 ms, reset
4.79-17.75 ms. Relay payload from a separate `--measure-network` pass per
request: reset `[447,764, 464,570, 491,514, 286,066]` B, reuse
`[447,728, 259,086, 269,190, 282,662]` B (44% fewer bytes on the first
extension, 45% on the second, no meaningful change on the control).

Every path produced identical output bytes for the same prompt (the one-shot
report's trailing newline removed first). Success is the token accounting
above; the latency numbers are host observations, not a target.

### Not verified

- CI for this batch is reported in the handover: the evidence above is
  HOST-VERIFIED until the run passes on the pushed SHA.
- The fixture's byte-fallback vocabulary collapses unknown bytes onto one token,
  so text-unrelated prompts can still share token IDs there; the integration
  test asserts only that reuse never exceeds the compared history, and the real
  model is the semantic control.
- EOG was not reproduced on either model in this batch, so that branch is
  covered by the shared decode loop rather than by a dedicated case.
- The encoder-decoder fallback is implemented but not exercised: no such GGUF
  is available offline. The controller-side rejection of a malformed
  `reuse_fallback` negotiation is unit-tested.
- No physical phone, Wi-Fi, SSH tunnel or Android runtime: NOT RUN.
- Reuse is not free: freeing a long KV suffix can leave a fragmented cache, and
  a subsequently unrelated long prompt can prefill slower than in a fresh
  context. It is opt-in and measured, not a default.
