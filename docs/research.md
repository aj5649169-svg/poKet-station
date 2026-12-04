# Phase II upstream engineering research

Date: 2026-12-03. This document records what was read, at which revision, and
what was or was not reused. Repository metadata and source were inspected
directly; performance numbers reported by other projects are labelled as their
claims, not as Pocket Station measurements.

## Decision summary

Pocket Station keeps the pinned llama.cpp RPC backend. No researched alternative
provides a smaller, better-tested route to the current requirement (CPU-only
ARM64 workers, GGUF F16/F32, manual trusted-LAN placement, no GPU requirement)
without replacing the executor and losing the current real-host evidence.

The useful ideas adopted from the research are control-plane only:

- explicit requested-versus-effective placement reporting;
- worker liveness tied to process identity, not a bare PID;
- bounded process output and explicit cancellation;
- malformed GGUF rejection before backend launch;
- RSS/allocation accounting separated from model-buffer estimates.

Ideas deliberately not adopted: Distributed Llama's private network protocol and
tensor-fragment engine, Prima.cpp's pipelined-ring scheduler/mmap prefetch, and
Cake's custom Rust inference stack. Each is a full inference-engine replacement,
not a control-plane improvement, and none has evidence for this project's exact
Android/Termux CPU path.

## llama.cpp RPC (selected backend)

- Repository: <https://github.com/ggml-org/llama.cpp>
- Revision: `03813c56e47f6cd7a9b9bc2ad8edcebed88ce342` (tag `b12658`)
- License: MIT.
- Inspected paths: `tools/rpc/rpc-server.cpp`,
  `ggml/src/ggml-rpc/ggml-rpc.cpp`, `tools/rpc/README.md`, `src/llama-model.cpp`,
  `src/llama-context.cpp`.
- Mechanism: the controller registers one or more RPC devices with
  `ggml_backend_rpc_add_server`; llama.cpp's layer split assigns contiguous
  layer ranges according to device free-memory proportions, or explicit
  `--tensor-split` weights. The RPC server exposes a remote `ggml` device; it
  does not run a separate model scheduler.
- Protocol: a mandatory `RPC_CMD_HELLO` (command 14) exchanges protocol and
  transport versions before other commands. A mismatch is rejected at startup.
  This is compatibility checking, **not authentication**.
- Security: upstream explicitly calls the RPC backend a fragile, insecure
  proof-of-concept and says never to run it on an open network. The server has
  no authentication, authorization or encryption. Pocket Station therefore
  defaults to loopback, requires `--allow-trusted-lan` for a non-loopback bind,
  and documents an SSH tunnel for phone use.
- Why retained: it is the only researched backend already used by this
  implementation, with actual F16/F32 two-, three- and four-worker evidence,
  GGUF support and an Android ARM64 build. Switching engines would invalidate
  that evidence and add a second unverified inference path.
- Cost: effective placement is chosen by the backend and can differ from the
  requested split. The controller records allocation per endpoint and must not
  present the requested split as effective placement.

## RPC network path (Phase III)

Re-inspected at the same pin (`03813c56e`):

- `ggml/src/ggml-rpc/ggml-rpc.cpp`: `rpc_dispatcher::start()` calls
  `socket_t::connect()` and then `negotiate_hello()`, which sends
  `RPC_CMD_HELLO` (command 14) and checks major/minor protocol versions before
  any tensor or graph command.
- Model transfer uses `RPC_CMD_SET_TENSOR`; `ggml_backend_rpc_set_tensor_async`
  copies the payload into an `rpc_writer` and calls
  `dispatcher->send_async(RPC_CMD_SET_TENSOR, ...)`. The comment explicitly says
  the caller may reuse the source data after return, so the writer copy is
  intentional.
- Graph execution serializes the graph and sends `RPC_CMD_GRAPH_COMPUTE`; graph
  caching can replace it with `RPC_CMD_GRAPH_RECOMPUTE`. The protocol has no
  per-command byte counter, socket statistic callback or phase label.
- `get_dispatcher()` caches dispatchers by endpoint using a `weak_ptr`, and
  `ggml_backend_rpc_add_server()` caches registrations by endpoint. This does not
  expose traffic totals and does not make connection lifetime a stable metric.
- `transport.cpp`: `socket_t` is a plain TCP socket with `send_data`/`recv_data`;
  there is no TLS or authentication layer.

Consequence: exact traffic must be observed outside the protocol. Pocket
Station's loopback relay counts bytes at the socket boundary without parsing or
changing the RPC messages. The relay is intentionally not a security control.

Placement evidence from `src/llama-model.cpp` (`load_tensors`): `dev_input` is
assigned to the CPU device with the comment that offloading the input layer has
little benefit; repeating blocks are assigned by `upper_bound` over the
normalized split points; `dev_output = get_layer_buft_list(n_layer_all)` assigns
the output bucket. Tensor creation uses `dev_input` for input tensors,
`dev_output` for output tensors and the per-block device for `blk.N` tensors.
This is why the planner now separates token-embedding, exact per-block and
output bytes instead of dividing the whole weight file by the block count.
Effective placement can still differ because the split points are computed from
device free memory unless an explicit tensor split is supplied.

## Distributed Llama

- Repository: <https://github.com/b4rtaz/distributed-llama>
- Revision: `56b665c9bd36d57c1559f3e0644f528b66552cfa` (2026-11-17)
- License: MIT.
- Inspected paths: `README.md`, `src/nn/nn-network.hpp`,
  `src/nn/nn-executor.hpp`, `src/nn/nn-cpu.cpp`, `src/nn/nn-vulkan.cpp`.
- Mechanism: custom C++ inference engine with tensor parallelism. Each node
  keeps only its assigned fragment of each layer; outputs needed by later
  layers are synchronized across the cluster. The root loads and forwards
  weights and also computes its own slice. `NnNetworkNodeSynchronizer` and
  `NnExecutor` implement the synchronization and per-node executor.
- Constraints documented by the project: one root plus `2^n - 1` workers; the
  maximum node count is the model's KV-head count; root RAM is slightly higher.
- Engineering tradeoff: excellent fit for homogeneous clusters and its own
  quantized formats, but adopting it means replacing llama.cpp/GGUF and the
  current executor. Its network protocol is also custom and would need a new
  security review. Not adopted.

## Prima.cpp

- Repository: <https://github.com/OpenCPIL/prima.cpp>
- Revision: `288df6a2cc2120387e12d6f40798f30cc525c9ea` (2026-09-01)
- License: MIT.
- Inspected paths: `README.md`, `docs/`, `prima.cpp/`, `ggml/`, `common/`.
- Mechanism: pipelined-ring parallelism (PRP) over a world/rank/master/next
  topology, mmap-based lazy weight loading with prefetch, and a
  heterogeneity-aware scheduler (Halda) that co-optimizes CPU/GPU work and
  device selection under RAM/VRAM limits. Commands expose `--world`, `--rank`,
  `--master`, `--next`, `--prefetch`, `--gpu-mem` and per-rank layer counts.
- Reported results (authors' ICLR 2026 paper, not reproduced here): 70B on four
  consumer devices at 674 ms/token, 32B with speculative decoding at 26 tok/s,
  5-17x lower TPOT than llama.cpp/exo/dllama.
- Engineering tradeoff: strong ideas for disk-backed, heterogeneous clusters,
  but it is a large fork with GPU and mmap assumptions, and its scheduler is
  coupled to its own pipeline. Not adopted for a CPU-only Android prototype.

## DistAI

- Repository: <https://github.com/alex8819/DistAi>
- Revision: `b1c17109498e87b3db99f8f23648d84483b68bb9` (2026-10-16)
- License: MIT.
- Inspected paths: `README.md`, `NOTES.md`, `ROADMAP.md`,
  `native/patches/`, `tools/`, Android app tree.
- Mechanism: Android app plus llama.cpp RPC, mDNS discovery, a weighted split
  planner using free RAM, bandwidth and latency, output layer kept on the
  coordinator, and patches for repacked RPC kernels and a persistent worker
  threadpool.
- Reported results (project claims): 14B Q3_K_M across three phones at about
  1.2 tok/s; 7B on PC plus phone at about 2 tok/s; a split 30B model drops from
  7.0 to 3.9 tok/s. It explicitly states that RPC adds memory, not speed, and
  the RPC channel has no authentication or encryption.
- Engineering tradeoff: closest practical design to Pocket Station. Its planner
  uses network measurements that this project does not collect, and its Android
  app/patches are outside the current no-GUI/upstream-pin scope. Its evidence
  supports the decision to describe distribution as a capacity mechanism, not a
  speedup, and to keep the RPC trust warning.

## LlamaNode (`llama-cpp-android-node`)

- Repository: <https://github.com/adil-adysh/llama-cpp-android-node>
- Revision: `1f763b55b2d9f1866eebe53d370971256388238e` (2026-10-14)
- License: no `LICENSE` file in the repository at this revision; GitHub reports
  no license. **Not reused.**
- Mechanism: Android foreground service wrapping `ggml-rpc-server`, bundled
  `libggml-rpc-server.so` built against llama.cpp `b11429`, NDK r28 API 28,
  Vulkan GPU or ARM CPU, multiple comma-separated RPC endpoints, wake/Wi-Fi
  locks.
- Engineering tradeoff: useful confirmation that a foreground RPC node and
  SELinux-safe `nativeLibraryDir` packaging work on Android. Its backend pin is
  older than Pocket Station's and the repository grants no reusable license, so
  only the operational lesson (foreground service, no GUI here) was considered.

## Cakess / Cake

- Requested `qheisenberg4/cakess` exists only as a fork of
  `evilsocket/cake` (`created_at` 2025-09-23, last push 2024-10-23, GitHub
  license `NOASSERTION`). It is not independent research code.
- Upstream Cake: <https://github.com/evilsocket/cake>, revision
  `be522af17a4a4da3e1113682ba39689c634d513f` (2026-04-24), GitHub license
  `NOASSERTION` (a custom license, not OSI-identified by GitHub).
- Mechanism: Rust/Candle inference server, transformer-block sharding across
  iOS/Android/macOS/Linux/Windows, contiguous blocks batched per worker, mDNS
  cluster keys and a manual topology.
- Engineering tradeoff: a different inference stack and a non-standard license;
  not suitable for vendoring into this MIT project. No code was copied.

## Adoption outcome

| Finding | Pocket Station action |
|---|---|
| Backend placement is free-memory proportional, not the requested split | Report `requested_tensor_split`, per-worker allocated bytes and RSS; do not equate them |
| Bare PID can be recycled | Capture `/proc/<pid>/stat` starttime and reject a changed identity |
| RPC is unauthenticated and has no encryption | Keep loopback default, explicit trusted-LAN opt-in and SSH-tunnel guidance |
| Subscription/output limits can hide failures | Bound both pipes, join reader threads on timeout/error, return explicit errors |
| RPC adds capacity, not speed | Keep the README and reports free of speedup claims; measure TTFT/TPS only as observations |
| Android RPC nodes need foreground/service and matching protocol | Document Termux/SSH operation; no Android GUI added |

## Not established

- No physical Android/Termux execution was performed; no phone performance or
  capacity claim is made.
- No Distributed Llama, Prima.cpp, DistAI or Cake code was executed here, and
  their published performance numbers were not reproduced.
- The RPC data plane remains unauthenticated; SSH tunneling is documented but
  was not exercised on phone hardware.
