# Architecture

## Goal and non-goal

Pocket Station runs one GGUF model across two to four participating devices so
that model **storage and computation** are distributed. It does not merge the
devices' physical RAM into one address space, does not make Wi-Fi faster than a
single device that already fits the model, and does not provide fault tolerance.

## Executed topology

```
Controller (Rust CLI)
  |
  |  pocketstation-exec (native llama.cpp executor)
  |    - parses the GGUF on the controller
  |    - registers each worker as a remote ggml device
  |    - drives llama.cpp's scheduler and greedy sampler
  |
  +--- TCP (raw ggml RPC) ---> ggml-rpc-server #1 ---> CPU backend
  +--- TCP (raw ggml RPC) ---> ggml-rpc-server #2 ---> CPU backend
  `--- optional -------------> ggml-rpc-server #N ---> CPU backend
```

This is a **star**, not a peer-to-peer pipeline. The controller's llama.cpp
scheduler sends graph work to each worker; activations cross the controller's
network link at graph boundaries. Workers do not connect to each other.

### Who holds what

- **Weights:** the controller mmaps the GGUF and streams tensor data into
  buffers allocated on the remote backends. Workers do not need a model file and
  do not copy the model from one another.
- **KV cache:** allocated on the device that owns the corresponding layer.
- **Controller weights:** the executor passes only RPC devices in
  `llama_model_params.devices` and sets `n_gpu_layers = 999`, so the model
  layers are assigned to remote devices. The controller still tokenizes,
  schedules, samples and writes output.
- **Physical memory:** each phone's allocation is its own. The controller never
  adds installed RAM and never calls the result a shared pool.

### Layer placement

llama.cpp's layer split assigns a contiguous slice of layers (and the KV for
those layers) per device. In the verified host run with two workers and the
4-layer fixture, the loader reported:

```
load_tensors: layer   0 assigned to device RPC0, is_swa = 0
load_tensors: layer   1 assigned to device RPC0, is_swa = 0
load_tensors: layer   2 assigned to device RPC0, is_swa = 0
load_tensors: layer   3 assigned to device RPC1, is_swa = 0
load_tensors: layer   4 assigned to device RPC1, is_swa = 0
load_tensors: offloaded 5/5 layers to GPU
load_tensors: RPC0[127.0.0.1:50052] model buffer size =     0.21 MiB
load_tensors: RPC0[127.0.0.1:50053] model buffer size =     0.10 MiB
```

`layer 0..4` here counts the embedding/output stages as well as transformer
blocks. Note that upstream names the device on each server `RPC0`; the
allocation line's bracketed endpoint is the reliable per-worker identity.
Pocket Station therefore reports allocation per **endpoint** and does not claim
per-endpoint layer counts from the loader's ambiguous `RPC0` label.

The Rust planner in `crates/pocketstation-core/src/plan.rs` produces a
**requested** split from declared capacity. It is explicitly labelled
`estimated_request`; it is not proof of effective placement.

## Memory model

For a GGUF with `B` blocks, `H_kv` KV heads, head dimension `D`, context `C`:

```
block bytes[i]      = sum of padded blk.i.* tensor payloads
input bytes         = token_embd.* tensor payloads        (controller CPU)
output bytes        = all remaining non-block tensors     (final worker bucket)
KV bytes per layer  = 2 (K,V) * C * H_kv * D * 2 bytes     (FP16 assumption)
node requirement    = scratch + sum(assigned block bytes)
                      + assigned_KV + (output bytes if final node)
node usable         = min(observed_or_declared, optional_cap) - reserve
controller required = reserve + input bytes
```

This follows the pinned loader: `dev_input` is always the CPU device, while
`dev_output` uses the split bucket. The planner does not pretend that embedding
and output tensors are spread over every layer. Layer-count apportionment still
uses an average block size for capacity, then checks every node against its
exact assigned block sum, so a variable-size block cannot silently overcommit.

A plan is rejected when any worker has no usable memory, the cluster cannot
cover all layers, the controller cannot hold the input layer plus reserve, the
context exceeds the model's trained context, or arithmetic overflows. Worker
memory is operator-declared in `plan`; it is a point-in-time estimate, not
trusted telemetry.

The backend may repack tensors at load time, so `assigned_weight_bytes` is an
estimate. Actual allocation is read from llama.cpp's `model buffer size` lines
and reported per endpoint. Missing metrics are reported as unknown.

## Request lifecycle

1. `pocketstation` discovers the backend directory and verifies the manifest:
   llama.cpp pin `03813c56e…`, executor and RPC-server SHA-256.
2. It parses GGUF metadata with bounded reads and validates the context.
3. In host mode it spawns `ggml-rpc-server` processes on loopback with
   `GGML_RPC_DEBUG=2`, waits for TCP readiness, and records each worker's PID
   and `/proc/<pid>/stat` start time. A 128-bit session ID is generated for the
   invocation and passed to the workers and executor.
4. Before model loading, the controller sends the pinned RPC `HELLO` request and
   the read-only `DEVICE_COUNT` / `GET_DEVICE_MEMORY` commands. This rejects an
   incompatible protocol and records device capacity without allocating model
   buffers. It does not authenticate the peer or prove inference capability.
5. `pocketstation-exec` calls `ggml_backend_rpc_add_server` for each endpoint.
   The upstream RPC HELLO handshake rejects incompatible major protocol
   versions; an unreachable or incompatible worker makes the executor exit
   non-zero.
6. The model loader allocates remote buffers, streams tensors, and assigns
   layers/KV.
7. Each decode step submits graph work; workers log `GRAPH_COMPUTE` commands.
8. The controller samples greedily and prints the generated bytes.
9. Context, model and RPC registrations are freed. Rust terminates spawned
   workers on drop, on error, on Ctrl+C cancellation, and on controller death
   via a best-effort parent-death signal.

A worker failure produces an executor error and a nonzero exit. Spawned worker
identities, not bare PIDs, are monitored during inference; if a worker exits,
becomes a zombie or its start time changes (PID reuse), the executor is killed
rather than waiting for a confusing RPC error. Executor pipes are bounded to
16 MiB per stream, and timeout/error paths stop the child and join both reader
threads. There is no silent local fallback: a distributed run requires at least
two endpoints with nonzero reported allocation; a spawned-worker run additionally
requires every worker to have received `GRAPH_COMPUTE`.

## Resident sequence reuse

`--resident` keeps one `Engine` per executor process. Independent mode (the
default) calls `llama_memory_clear` before every prompt. `--reuse-prefix` keeps
the token IDs actually decoded into sequence 0 and plans each request from
token IDs only:

1. Tokenize the complete new prompt with the pinned tokenizer and
   special-token rules (`add_special = true`), so BOS is inserted exactly once.
2. Compare token IDs against the evaluated history; the longest common prefix
   is `matched`.
3. If the whole prompt matched, set `evaluate_from = n_prompt - 1`: the final
   prompt token is removed and evaluated again because the previous reply's
   logits belong to its last sampled token. Otherwise `evaluate_from = matched`.
4. `llama_memory_seq_rm(mem, 0, evaluate_from, -1)` removes the stale suffix.
   A `false` result (or the `--reuse-fault-rollback` lab seam) clears the
   cache, resets the accounting and re-evaluates the full prompt.
5. Prefill `[evaluate_from, n_prompt)` at absolute positions, then decode
   greedily as before. Only tokens whose decode succeeded enter the history;
   the final sampled token, an EOG token and emitted text bytes never do.
6. The `OK` frame reports `matched_prefix`, `reused_prefix`,
   `evaluated_prompt`, `prefill_us` and a fixed `reuse_reason`; the controller
   rejects a frame where `reused + evaluated != prompt_tokens`.

Encoder-decoder models are served by the independent path with
`reuse_fallback=encoder_decoder`. There is no disk KV persistence, no
cross-session or cross-model reuse, no speculative decoding and no sampler
change; `RESET`, `CLOSE`, cancellation, timeouts and every native failure clear
or discard the sequence history together with the cache.

## Session identity

Every `run`, `baseline` and benchmark iteration generates a 128-bit session ID
before launching workers. It is recorded in the report, exported as
`POCKETSTATION_SESSION_ID` to spawned workers and the executor, and echoed in
the executor's `POCKETSTATION_METRIC` (`schema: 2`). The controller rejects a
metric whose session does not match. This prevents evidence from another
invocation being attached to the current run; it is not a secret, signature or
peer-authentication mechanism.

## Evidence and metrics

| Metric | Source | Meaning |
|---|---|---|
| Model buffer bytes per endpoint | llama.cpp loader log | Backend allocation, not RSS |
| Layer assignments | llama.cpp loader log | Effective placement evidence; endpoint attribution is ambiguous for `RPC0` labels |
| `GRAPH_COMPUTE` count | `GGML_RPC_DEBUG=2` worker log | The worker received graph compute commands |
| Worker CPU ticks | `/proc/<pid>/stat` | Supplementary compute evidence; clock resolution can show 0 ms for tiny work |
| Worker RSS | `/proc/<pid>/status` before termination | Process resident memory, not model-buffer allocation |
| Controller RSS | `/proc/self/status` | Controller process resident memory |
| Requested tensor split | CLI request | Requested weights; effective placement is the allocation column |
| Worker protocol | Read-only RPC `HELLO` | Pinned protocol version; compatibility only, not identity |
| Worker device memory | Read-only `GET_DEVICE_MEMORY` | Coarse free/total capacity before model load |
| Session ID | Controller random ID + executor metric | Correlates one invocation's evidence; not authentication |
| TTFT | executor `ggml_time_us` | Prompt processing through first sampled token |
| Prefill time | executor `ggml_time_us` | Wall time of the prompt evaluation call (suffix decode, or ENCODE for encoder-decoder models) |
| Matched/reused/evaluated prompt tokens | executor `OK` frame | Token-ID bookkeeping; `reused + evaluated = prompt_tokens` and `reused <= matched` |
| Reuse reason | executor `OK` frame | `cold_start`, `partial_hit`, `full_hit_replay`, `no_prefix`, `rollback_failed`, `encoder_decoder` or `independent` |
| Decode rate | executor timings | `output_tokens - 1` divided by post-TTFT wall time |
| Prompt/output | byte counts and SHA-256 | Reports never store prompt text |
| Model | GGUF descriptors + SHA-256 | Exact file identity |

Host multiprocess tests share physical RAM and are labelled
`multiprocess_host`. Manual phone runs are labelled `manual_workers`; the
controller cannot read phone logs, so their compute trace is reported as not
observed unless the operator supplies it separately.

## Network measurement

`run --measure-network` keeps the pinned RPC protocol unchanged but places a
byte-transparent TCP relay between the executor and each worker:

```
executor -> 127.0.0.1:<ephemeral> relay -> worker HOST:PORT
```

The relay binds loopback only, sets `TCP_NODELAY`, forwards bytes without parsing
or modifying them, and counts exact bytes in each direction. Its own upstream
connection time and error count are recorded separately. The native executor
emits phase markers at `start`, `rpc_ready`, `model_loaded`, `context_ready`,
`prefill_done` and `decode_done`. In measurement mode it waits for one byte from
the controller at each marker, so the controller snapshots relay counters while
no RPC traffic can cross the phase boundary. The resulting deltas are:

| Phase | Meaning |
|---|---|
| `rpc_ready` | RPC registration/HELLO and initial control traffic |
| `model_loaded` | Tensor/model distribution to worker buffers |
| `context_ready` | Context and KV-cache allocation traffic |
| `prefill_done` | Prompt graph/activation traffic |
| `decode_done` | Per-token graph/activation traffic |

Counts are RPC payload bytes at the relay. They exclude TCP/IP, SSH, TLS and
link-layer overhead. The relay is diagnostic, not a security boundary: the raw
worker endpoint is still unauthenticated and the relay does not add encryption.
Without `--measure-network`, no relay or phase synchronization is used and the
report records that traffic was not measured.

## Android embeddable SDK (v0.2.0)

The Android library keeps the same planner, engine, evidence and cache code but
changes the process model. An AAR cannot execute a helper from app-writable
storage (Android mounts it `noexec` and blocks execution from writable app data),
so the CLI binaries are not shipped. Instead:

```text
Kotlin API (org.pocketstation.sdk)
  └── Rust control plane (crates/pocketstation-android, staticlib)
        └── C ABI (native/engine_abi.h)
              ├── native/engine.cpp        model, context, sampler, prefix reuse
              └── ggml RPC server          in-process, 127.0.0.1 only
Kotlin secure transport ── authenticated AES-GCM TCP ── peer device
```

- The controller engine connects to remote workers through a loopback relay
  (`SecureRelay`) that wraps every byte in the encrypted channel. The engine and
  llama.cpp only see `127.0.0.1`.
- A worker runs `ggml_backend_rpc_start_server` in the same process on a
  loopback endpoint and puts `SecureTransportServer` in front of it.
- The upstream RPC server has no shutdown entry point. The listener is therefore
  process-scoped; `startWorker` reuses it and `stopWorker` only closes the
  secure listener and discovery advertisement.
- One native session per process: the Rust registry rejects a second
  `session_create`, because log capture and the in-process worker are
  process-global and a second resident model would double the memory budget.
- Session lifecycle, event framing, cancellation (request ids) and argument
  validation stay in Rust. JNI only converts strings, arrays and return codes.
- Model loading uses `llama_model_load_from_file` on a path or
  `/proc/self/fd/<fd>`; SAF URIs and shared descriptors are never copied.

## Backend boundary

The stable boundary for an app integration is the process adapter and, for
Android, the C ABI:

```text
InferenceRequest { model, prompt, ctx, max_tokens, threads, endpoints,
                   tensor_split, timeout, baseline, worker_identities, cancel }
ExecutorOutput   { stdout bytes, stderr, metrics, devices, evidence, duration }
```

The CLI, planner and evidence validation do not depend on llama.cpp headers.
The v0.2.0 Android SDK adds the explicit C ABI (`native/engine_abi.h`): caller-
owned buffers, no C++ types or exceptions across the boundary, a documented
single-thread rule with an external cancel callback, and negative error codes
with sanitized text. The CLI still uses the in-process C++ engine directly.

## Unsupported in v0.1.0/v0.2.0

- Authentication or encryption on the raw RPC data plane itself. The Android SDK
  wraps it in an authenticated encrypted transport; the CLI does not.
- Automatic discovery in the CLI (the Android SDK provides NSD discovery with a
  manual address fallback), NAT traversal, public endpoints or port forwarding.
- Direct worker-to-worker pipelining.
- Fault tolerance, request replay or layer migration.
- GPU/Vulkan offload, heterogeneous performance scheduling or speculative
  decoding.
- Physical-device performance claims or an APK/GUI.
- Transparent shared memory across devices.
