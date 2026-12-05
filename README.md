# Pocket Station

**Experimental distributed llama.cpp inference across a few local ARM64 devices.**

Pocket Station runs **one GGUF language model across two to four participating
devices** on a trusted local network. A controller displays the output while
separate worker processes hold and compute assigned parts of the model. It
distributes model storage and computation; it does **not** merge physical RAM
into one address space and does **not** promise that Wi-Fi makes inference
faster.

The first interface is a Termux/Linux CLI. There is no APK, Android GUI, cloud
service or LittleBit Chat integration.

## Status (verified 2026-12-04)

| Gate | Status |
|---|---|
| P0: real host distributed inference, one model, ≥2 useful workers | **PASS** (multiprocess host) |
| P1: Rust CLI, checked planner, explicit failure handling | **PASS** |
| P2: Android ARM64 cross-build, ELF inspection, checksummed package | **PASS (build/inspection)** |
| P2: Termux/physical-phone runtime | **NOT RUN** |
| P3: CI green on the implementation commit | **PASS** — [run #9](https://github.com/aj5649169-svg/poKet-station/actions/runs/47289762239), all three jobs and both artifacts |
| P4: physical multi-phone, F16 capacity demonstration | **NOT RUN** |

Headline host result: a 4-block synthetic fixture produced **byte-identical
output** on one CPU and on two RPC workers, for both **F16 and F32**. Each
worker reported nonzero model allocation and logged `GRAPH_COMPUTE`; three- and
four-worker runs and 3× repeated runs also passed. More workers were slower on
the 2-vCPU host; distribution is a capacity mechanism here, not a speedup. These
are functional results on a sandbox host, not phone benchmarks.

A separate real-model check uses the public 19 MB TinyStories Q4_0 GGUF and
produces byte-identical output on one CPU and two, three and four workers:
`./scripts/test-real-model.sh`. The weights are downloaded into an ignored
directory and are not redistributed. Details, exact hashes and commands:
[`docs/verification.md`](docs/verification.md).

## Architecture

```
Controller: Rust CLI + pocketstation-exec (llama.cpp)
   |-- raw TCP RPC --> ggml-rpc-server #1 --> CPU backend (AArch64/phone)
   |-- raw TCP RPC --> ggml-rpc-server #2 --> CPU backend
   `-- optional -----> ggml-rpc-server #N
```

- **Rust** owns the CLI, GGUF metadata, memory planning, worker lifecycle,
  deadlines, metrics and evidence validation.
- **llama.cpp at `b12658` (`03813c56e…`)** owns GGUF loading, layer/KV placement,
  graph scheduling and kernels. The native executor is a narrow process
  boundary over upstream `llama` and `ggml-rpc` libraries.
- The topology is a **star**, not peer-to-peer pipelining. The controller reads
  the GGUF and streams weights to remote buffers; workers do not need the model
  file. KV cache lives with the layers that use it.
- A plan is a **request**, not proof. Effective placement comes from the loader;
  a run must show allocation and compute evidence.

See [`docs/architecture.md`](docs/architecture.md) and
[`docs/adr/0001-backend-selection.md`](docs/adr/0001-backend-selection.md).

## Build on Linux

Requirements: Rust 1.90 (pinned in `rust-toolchain.toml`), CMake ≥ 3.20, Ninja,
a C++17 compiler, Git, Python 3 with NumPy and PyYAML for the fixture.

```bash
./scripts/fetch-llama.sh          # exact llama.cpp pin, not committed
./scripts/build-backend.sh        # executables + backend-manifest.json
cargo build --release --locked --workspace
```

For the synthetic fixture:

```bash
python3 -m pip install --target .tools/pylibs numpy pyyaml
./scripts/gen-fixture.sh
```

`-DGGML_OPENMP=OFF` is intentional: this project uses ggml's own thread pool so
the same build does not depend on a host OpenMP runtime. It is not a claim that
OpenMP is unavailable everywhere.

## Quick start (host, no phones)

Terminal 1 and 2:

```bash
pocketstation worker --bind 127.0.0.1 --port 50052 --backend-dir native/build
pocketstation worker --bind 127.0.0.1 --port 50053 --backend-dir native/build
```

Terminal 3:

```bash
pocketstation status --worker 127.0.0.1:50052 --worker 127.0.0.1:50053

pocketstation plan --model fixtures/generated/tiny-pocket-f16.gguf --ctx 64 \
  --worker 127.0.0.1:50052=4MiB --worker 127.0.0.1:50053=4MiB \
  --scratch 256KiB --worker-reserve 0 --controller-reserve 0

pocketstation baseline --model fixtures/generated/tiny-pocket-f16.gguf \
  --prompt "hello" --ctx 64 --max-tokens 8

pocketstation run --model fixtures/generated/tiny-pocket-f16.gguf \
  --prompt "hello" --ctx 64 --max-tokens 8 \
  --worker 127.0.0.1:50052 --worker 127.0.0.1:50053 \
  --allow-unverified-compute
```

For a fully self-verifying host run, let the CLI spawn and observe the workers:

```bash
pocketstation run --spawn-workers 2 --base-port 50052 \
  --model fixtures/generated/tiny-pocket-f16.gguf \
  --prompt "hello" --ctx 64 --max-tokens 8 --json

pocketstation benchmark --spawn-workers 2 --runs 3 \
  --model fixtures/generated/tiny-pocket-f16.gguf \
  --prompt "hello" --ctx 64 --max-tokens 8

# Exact RPC payload bytes and phase deltas through a loopback relay.
pocketstation run --spawn-workers 2 --base-port 50052 \
  --model fixtures/generated/tiny-pocket-f16.gguf \
  --prompt "hello" --ctx 64 --max-tokens 8 --measure-network --json
```

Run the integration test:

```bash
./scripts/test-distributed.sh
```

For a real 6-block, 15M-parameter Q4_0 model (downloads 19 MB, verifies its
SHA-256 and is not committed):

```bash
./scripts/test-real-model.sh
```

`test-distributed.sh` fails unless every spawned worker reports allocation and
`GRAPH_COMPUTE`, and distributed output equals the baseline byte-for-byte. It reads the pinned
RPC protocol version and device memory from each worker before inference,
checks that the controller session matches the native metric, runs two-, three-
and four-worker sessions with exact per-worker RPC byte counts plus a 3×
repeated benchmark for both the F16 and F32 fixtures, then checks that
unreachable workers, a truncated GGUF and an insufficient-memory plan fail
instead of producing a report. Host workers share physical RAM; this is labelled
`multiprocess_host`, not pooled phone memory.

## Commands

```
pocketstation worker     --bind 127.0.0.1 --port 50052 [--threads N] [--allow-trusted-lan]
                         [--cache-dir DIR [--cache-max-bytes SIZE]]
pocketstation status     --worker HOST:PORT [--worker ...] [--timeout-ms N]
pocketstation tunnel     --ssh USER@HOST[:PORT] --ssh-host-key SHA256:... \
                         --known-hosts FILE [--identity FILE] [--remote-port N] [--probe-only]
pocketstation plan       --model FILE --ctx N --worker HOST:PORT=SIZE [--json]
pocketstation baseline   --model FILE --prompt TEXT [--ctx N] [--max-tokens N]
pocketstation run        --model FILE --prompt TEXT (--worker HOST:PORT ... | --spawn-workers N)
                         [--cache-dir DIR [--cache-max-bytes SIZE]] [--session-dir DIR]
                         [--skip-admission] [--measure-network]
pocketstation resident   --model FILE (--prompt TEXT ... | stdin lines) (--worker ... | --spawn-workers N)
                         [--max-turns N] [--reuse-prefix] [--cache-dir DIR] [--session-dir DIR]
                         [--skip-admission] [--measure-network] [--json]
pocketstation benchmark  --model FILE --prompt TEXT --spawn-workers N [--runs N]
pocketstation cache      status|clear|prune --dir DIR [--max-bytes SIZE] [--json]
pocketstation sessions   list|inspect|clean-cache --dir DIR [ID]
pocketstation remote     --ssh USER@HOST[:PORT] --ssh-host-key SHA256:... --known-hosts FILE
pocketstation link-probe --worker HOST:PORT [--samples N] [--json]
```

`status` performs the pinned RPC HELLO handshake and read-only `DEVICE_COUNT` /
`GET_DEVICE_MEMORY` queries. It therefore verifies protocol compatibility and
reports coarse device capacity without loading a model. It still does **not**
authenticate the peer or prove inference capability. `run` performs the same
probe before allocating model buffers. `plan` reads real GGUF metadata and
treats worker memory as an operator-declared, point-in-time estimate. It accounts for exact per-block tensor
bytes, controller-held input tensors and final-worker output tensors; the result
is still a requested placement, not backend allocation. `run` refuses to report success
without evidence. `run --measure-network` inserts a loopback byte relay and
synchronized native phase markers; it reports exact per-worker transmit/receive
bytes for RPC setup, model distribution, context allocation, prefill and decode,
plus proxy connection time and native RPC registration time. The relay is
byte-transparent and does not authenticate or encrypt the pinned RPC channel.

`resident` keeps one executor process alive for the whole session. It probes,
admits and spawns workers exactly like `run`, then loads the model and creates
the llama.cpp context once. Each request is framed on stdin (`GEN <id>
<max_tokens> <base64-prompt>`), clears KV memory before its prompt and returns
bounded output; weights are not transferred again. Requests are therefore
independent, not a shared conversation: a repeated prompt reproduces identical
bytes even after an intervening different prompt. One model load is reported
once, and the session journal records `mode: resident`.

`resident --reuse-prefix` opts in to token-prefix KV reuse. Every request still
carries its full prompt; the caller owns conversation construction. The
executor tokenizes that prompt with the same pinned tokenizer, compares token
IDs against the sequence it actually evaluated, removes only the stale suffix
through `llama_memory_seq_rm`, and prefills the remainder. An exact repeat
removes the final prompt token and evaluates it again, because the previous
reply's logits belong to the last sampled token, not to the final prompt token.
Each `OK` frame reports `matched_prefix`, `reused_prefix`, `evaluated_prompt`,
`prefill_us` and a fixed `reuse_reason` (`cold_start`, `partial_hit`,
`full_hit_replay`, `no_prefix`, `rollback_failed`, `encoder_decoder`,
`independent`). A failed rollback clears the cache and re-evaluates the whole
prompt. Encoder-decoder models are refused at the reuse layer and served
independently. There is no disk KV persistence, no cross-session state and no
sampler change; reports keep hashes and counts, never prompt text.
`scripts/test-prefix-reuse.sh` covers seven request shapes, the forced-fallback
seam, context bounds, worker loss and a three-path benchmark.

`run` accepts `--auto-plan` (derive the split from probed capacity) and the
lab flags `--impair-latency-ms`, `--impair-jitter-ms` and `--impair-bandwidth-bps`,
which require `--measure-network`. `--cache-live-quota` bounds spawned-worker
caches during the run, with an exclusive cleanup lock. `remote` refuses any
probe that is not carried by a pinned, strict SSH tunnel, and `link-probe`
reports nearest-rank RTT percentiles.

Each invocation also receives a 128-bit session ID. It is written to the report,
passed to spawned workers, and echoed by the native executor; a metric from a
different session is rejected. This is an evidence-correlation identity, not an
authentication credential.

### Admission and effective placement

Before a run transfers any weights, `run` bounds each worker's shard from the
tensor split that will actually be executed: the ceiling share of per-block
weights, proportional KV cache, per-worker scratch and a 128 MiB runtime
reserve. It compares that bound with the free memory the worker reported through
the read-only RPC probe, and also checks that the controller can hold the input
tensors plus its reserve. A shortfall aborts the run with an actionable error;
`--skip-admission` records the numbers and proceeds anyway (development only).
`plan` remains a requested placement. The report distinguishes
`planned_bytes` (the admission bound) from `allocated_bytes` (what the pinned
loader actually allocated), and refuses to report a run whose effective
allocation exceeds the free memory its probe reported.

### Pinned SSH transport

`pocketstation tunnel` runs the OpenSSH client with `StrictHostKeyChecking=yes`,
`-F /dev/null`, a caller-supplied `known_hosts` file and
`GlobalKnownHostsFile=/dev/null`, and refuses a target unless its host-key
fingerprint equals the required `--ssh-host-key`. There is no trust on first
use. Forwarding is `127.0.0.1:<local>` to the worker's `127.0.0.1:<remote>`, so
the raw RPC port never leaves the phone's loopback interface. The command probes
the RPC protocol through each tunnel, prints its evidence, and holds the
tunnels until Ctrl+C (`--probe-only` verifies and closes). SSH authenticates and
encrypts the transport only; the RPC data plane remains unauthenticated. See
[`docs/security.md`](docs/security.md) for the pinned-key setup.

### Session journal and restart-safe cache cleanup

`run/benchmark --session-dir DIR` writes a `0600` JSON record per run into a
`0700` directory: model SHA-256/size, endpoints, output hash, status and the
cache-file snapshots taken before and after inference. Prompt and response text
are never stored. A record left in `started` means the run never reported
success. `sessions list --dir DIR` shows records, `sessions inspect --dir DIR ID`
prints one, and `sessions clean-cache --dir DIR ID` removes cache files that
appeared or changed during an interrupted session before that cache is reused;
pre-existing unchanged files are kept and a completed session is refused. This
compensates conservatively for upstream's non-atomic cache writes, which the
project cannot fix without modifying the pinned backend.

### Worker tensor cache

`worker --cache-dir DIR` opts into the pinned RPC server's local tensor cache.
`run --spawn-workers N --cache-dir DIR` does the same for controller-spawned
workers, giving each worker its own `DIR/worker-<i>` subdirectory so concurrent
workers never write the same cache file. Each directory is created `0700`.
The path is a **root**, not the final directory: the server stores eligible
weights in `DIR/rpc`, selected upstream by a 10 MiB size threshold and a 64-bit
FNV tensor hash. A new root is created with mode `0700`; an existing root that
is accessible by group or others is rejected. `--cache-max-bytes SIZE` prunes
the oldest recognized files before the worker starts. This is a preflight
bound, not a live quota, because upstream writes while inference is running.

Upstream cache files have no authenticated checksum, no atomic temp-write/rename
and no eviction. An interrupted write can therefore leave a partial file, and
the filename is not a cryptographic integrity guarantee. Use
`pocketstation cache status --dir DIR` to inspect,
`pocketstation cache prune --dir DIR --max-bytes SIZE` to bound disk use, and
`pocketstation cache clear --dir DIR` after an interrupted run. The tools
only remove regular files named by exactly 16 hexadecimal digits; other files
and symlinks are left untouched. This is an operator-managed experimental
cache, not a durable or crash-safe store.

Global options: `--backend-dir DIR`, `--allow-unverified-backend` (development
only), `--json`.

## Android ARM64 / Termux

Cross-build and inspect a package with an NDK:

```bash
export ANDROID_NDK=/path/to/android-ndk-r27c
rustup target add aarch64-linux-android
./scripts/build-android.sh
```

This produces `dist/pocketstation-android-arm64.tar.gz` and a SHA-256 file. The
script checks AArch64, PIE, `/system/bin/linker64`, and rejects glibc-era
dependencies. The package contains the Rust CLI, native executor, pinned RPC
server, `share/phone-demo.sh`, licenses and the Termux guide.

Install, two-phone and three-phone instructions:
[`docs/termux.md`](docs/termux.md). For an untrusted network, use the SSH tunnel
procedure in [`docs/security.md`](docs/security.md). A phone run is **not**
verified here.

## Security

The llama.cpp RPC channel is **unauthenticated and unencrypted**. The pin is
`b12658`, which fixes CVE-2026-34159 and CVE-2026-137567; the previous `b12249`
was inside the CVE-2026-137567 affected range. That does not make the RPC data
plane safe against a malicious client, and the Rust control plane does not add
authentication or encryption.

- Workers bind `127.0.0.1` by default.
- Non-loopback bind/connection requires `--allow-trusted-lan` and warns.
- Never port-forward the RPC port or use public Wi-Fi.
- A hotspot is reachability control, not cryptographic security.
- For phone runs off a fully trusted network, use the SSH tunnel procedure in
  `docs/security.md`; keep the worker on loopback.

Read [`docs/security.md`](docs/security.md) before using phones.

## Limitations

- No transparent shared memory; devices contribute storage and compute.
- No recovery, request replay, discovery, RPC encryption/authentication or GPU
  offload. Worker loss fails the request; it is not retried.
- The upstream tensor cache is opt-in, non-atomic and has no content
  authentication. It is not a persistent-shard store or a crash-safe cache.
- The capability probe is read-only but unauthenticated; it checks protocol
  compatibility and coarse memory, not peer identity or inference readiness.
- `--measure-network` adds a loopback relay and phase synchronization. Its
  overhead is measured but not zero, and its byte counts are RPC payload bytes,
  not link-layer, TLS or SSH tunnel overhead.
- No physical-device performance, thermal or capacity result.
- The synthetic fixture is not a language model; its output is arbitrary bytes.
  The separate TinyStories Q4_0 test uses real weights but is still a tiny model
  and a multiprocess host result, not a phone capacity benchmark.
- Model weights are not distributed by this repository. Review the license of
  any GGUF you run.
- The Android ARM64 build is a cross-build; Termux runtime compatibility is
  designed for but not physically verified.

## Development

```
crates/pocketstation-core/     GGUF parsing, planner, endpoints, evidence
crates/pocketstation-backend/  pinned backend discovery, processes, executor
crates/pocketstation-cli/      commands and reports
native/                        narrow llama.cpp executor + CMake
scripts/                       fetch, build, fixture, integration, Android
fixtures/                      deterministic synthetic model generator
docs/                          architecture, ADR, security, Termux, verification
```

CI has independent Rust quality, F16/F32 host inference and Android ARM64 jobs:
[`.github/workflows/ci.yml`](.github/workflows/ci.yml). [Run
#9](https://github.com/aj5649169-svg/poKet-station/actions/runs/47289762239)
passed all three jobs and uploaded `pocketstation-host-evidence` and
`pocketstation-android-arm64`. CI does not replace a phone test.

## License and credits

Original Pocket Station code: MIT, copyright 2026 Anuj
(github.com/aj5649169-svg). llama.cpp/ggml are MIT by their contributors and are
pinned, unmodified upstream. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

Research inputs: llama.cpp, Distributed Llama, Prima.cpp, DistAi,
llama-cpp-android-node and cakess; exact revisions, licenses and the selection
rationale are in [`docs/research.md`](docs/research.md) and the ADR. No
third-party model weights are included.
