# ADR 0001: backend selection

- Status: accepted
- Date: 2026-12-02
- Decision owner: Pocket Station repository owner (assignment authorization)

## Context

The prototype must let two to four Android ARM64 phones hold and compute parts
of one GGUF language model over a trusted local network. It must reuse mature
kernels, run on CPU first, preserve FP16 weights where supported, and avoid a
large unsafe FFI surface before the end-to-end path works. The controller is a
Rust CLI; the backend is a pinned native inference engine behind a process
boundary.

The repository was empty apart from `README.md`. The assignment's acceptance
gate P0 requires a real host run with one model and at least two useful worker
assignments, not a mock.

## Candidates inspected

Revisions resolved with `git ls-remote` on 2026-12-02:

| Candidate | Revision | License | Relevant capability | Why not chosen |
|---|---|---|---|---|
| llama.cpp | `03813c56e47f6cd7a9b9bc2ad8edcebed88ce342` (tag `b12658`) | MIT | `ggml-rpc-server` exposes remote ggml devices; llama.cpp loads GGUF, splits layers across devices, supports CPU/F16/F32, documents Android/Termux builds | Experimental, unauthenticated RPC; star topology; no fault tolerance |
| Distributed Llama | `56b665c9bd36d57c1559f3e0644f528b66552cfa` | MIT | Tensor-parallel CPU inference, ARM optimizations, power-of-two nodes | Requires its own converted model format and q40/f32 synchronization combinations; not GGUF-first; tensor split tied to KV heads |
| Prima.cpp | `288df6a2cc2120387e12d6f40798f30cc525c9ea` | MIT | Heterogeneous home clusters, pipelined-ring parallelism, mmap prefetch, Halda scheduler, 30-70B focus | Larger control/data plane (ZMQ, scheduler, disk prefetch) than the smallest 2-4 phone slice needs |
| DistAi | `b1c17109498e87b3db99f8f23648d84483b68bb9` | not reviewed for reuse | Android distributed prototype | Research input only; not a maintained inference backend dependency |
| llama-cpp-android-node | `1f763b55b2d9f1866eebe53d370971256388238e` | MIT (stated by project) | Android app wrapping `ggml-rpc-server` | Android GUI/service wrapper; assignment forbids an Android GUI and requires a Termux CLI |
| cakess | `afb792fd13169f49c2e53eb567fe40b6d0fae20c` | not reviewed for reuse | Distributed heterogeneous inference research | Research input only; not selected |

Sources: <https://github.com/ggml-org/llama.cpp>,
<https://github.com/b4rtaz/distributed-llama>,
<https://github.com/OpenCPIL/prima.cpp>, plus the GitHub repositories above.

## Decision

Use **llama.cpp's RPC backend at tag `b12658`** as the only inference engine,
with:

- unmodified upstream checkout pinned by commit;
- a narrow C++ executor in `native/pocketstation-exec.cpp` that registers RPC
  devices and calls upstream `llama.h`/`ggml-rpc` APIs;
- `ggml-rpc-server` as the worker process;
- Rust for CLI, GGUF metadata, planning, process lifecycle, deadlines and
  evidence validation.

## Why

1. **Smallest real distributed path.** The RPC backend turns a remote CPU
   backend into a normal ggml device. llama.cpp already handles GGUF parsing,
   layer assignment, KV placement and graph dispatch. No new tensor protocol or
   matrix kernels are required.
2. **GGUF and precision compatibility.** The same pinned engine reads GGUF
   metadata and supports F16/F32 tensors, so a single-device baseline and a
   distributed run can use the identical file and sampling path.
3. **Android feasibility.** Upstream documents an NDK `arm64-v8a` build and a
   Termux build. Pocket Station cross-builds the same pin for Android API 28.
4. **License boundary.** llama.cpp and ggml are MIT. Pocket Station's original
   code is MIT. Upstream is fetched, not vendored, so its notices stay intact.
5. **Process isolation.** Workers are separate processes and can be launched
   manually on phones. There is no unsafe in-process FFI requirement for v0.1.0.

## Consequences and limitations

- **Topology is star-shaped.** Each worker connects to the controller's
  executor. This is not direct phone-to-phone pipelining.
- **Placement is chosen by llama.cpp.** The Rust planner produces a requested
  layer split, but the effective allocation comes from the backend loader and is
  read back as evidence. The planner never claims exact layer placement.
- **Weights are streamed from the controller.** The executor mmaps the GGUF and
  allocates remote buffers; workers do not need the model file. This avoids
  materializing all weights in controller RAM, but the controller must be able
  to read the file.
- **No fault tolerance.** A worker loss fails the request; there is no automatic
  replay or migration. The assignment requires explicit failure, not silent
  recovery.
- **RPC is unauthenticated.** The pinned `b12658` includes fixes for
  CVE-2026-34159 and CVE-2026-137567, but upstream still calls the RPC backend
  fragile and insecure. The prototype binds loopback by default, requires an
  explicit `--allow-trusted-lan` flag elsewhere, and documents an SSH tunnel for
  phone runs. See `docs/security.md`.
- **Android runtime is unverified.** Cross-build and ELF inspection pass; no
  physical phone run is claimed.
- **No GPU work.** Vulkan/OpenCL/Heterogeneous offload is future work.

## Rejected alternatives

- **Distributed Llama** would require a second model conversion path and a
  power-of-two tensor split that does not match generic GGUF files.
- **Prima.cpp** targets large, heterogeneous, disk-offloaded clusters and adds
  scheduling and data-plane complexity that the 2-4 phone capacity slice does
  not need first.
- **Writing custom kernels or a C ABI** would not produce a working distributed
  request sooner and would increase correctness and safety risk.

## Verification links

- `docs/architecture.md` — actual execution path.
- `docs/verification.md` — commands and results.
- `docs/IMPLEMENTATION_LEDGER.md` — gate status and checkpoint.
