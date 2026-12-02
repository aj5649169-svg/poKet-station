# POCKET STATION — MASTER ENGINEERING ASSIGNMENT

**Target:** v0.1.0 experimental distributed inference prototype  
**Repository:** Existing empty Pocket Station repository (verify owner, remote and branch before editing)  
**License:** MIT for original Pocket Station code; preserve upstream licenses and notices  
**Platform:** Android ARM64 / Termux first; Linux host for development and CI  
**Execution:** Freebuff coding agent; implement and verify, not merely write a design report

## 0. Read this first

Build an independent engineering project that lets two to four Android phones participate in the inference of ONE local language model over a trusted local network. A controller displays the answer while workers retain and compute assigned parts of the model. The objective is to increase usable model capacity beyond a single phone's practical memory budget, not to promise that Wi-Fi makes inference faster.

Do not build a React Native application, Android GUI, cloud service or LittleBit Chat integration in this assignment. Do not touch the LittleBit Chat repository. A reusable native/backend boundary should make future integration possible without rewriting the protocol or coordinator.

The repository is expected to be nearly empty. Initialize it properly. Read existing account instructions and any repository instructions first. Create `AGENTS.md`, `.agents/skills/*/SKILL.md`, `SKILLS.txt`, README, MIT LICENSE, dependency notices, architecture and test documents, and an engineering ledger. Use the supplied starter files if available; adapt them to the real implementation. Do not treat starter documentation as evidence that code exists.

**Required execution discipline:** inspect upstream code; record exact revisions and evidence; implement a small working vertical slice first; add tests as work proceeds; commit independently reviewable changes; push the authorized development branch; run independent CI jobs together. Do not hand back an incomplete task merely because CI is running. Use productive intervals for tests, documentation, or review; grouped checks may use 30-second sleep intervals if allowed by account instructions and API limits. Never claim a device test, benchmark, passing CI or completed feature without evidence. If a genuine blocker or session limit occurs, checkpoint the exact state and next commands.

## 1. Architecture decision: Rust control plane + native inference backend

Preferred architecture:

- Rust: CLI, configuration, worker inventory, memory-aware planning, session management, bounded network/control operations, metrics, cancellation, error handling and backend process lifecycle.
- C/C++: pinned existing inference backend and optimized GGML/GGUF/ARM kernels, initially CPU. Reuse mature kernels rather than implementing matrix multiplication or quantization from scratch.
- Start with process isolation and a narrow Rust backend adapter around upstream executables. Do not create an elaborate unsafe FFI layer before the end-to-end distributed path works. If a stable library boundary is warranted, document ownership, lifetime, thread-safety and ABI contracts and expose a narrow C ABI later.
- Consider llama.cpp RPC as the baseline only after verifying the pinned revision's actual support for distributed tensor placement, available devices, CPU-only workers, Android builds and required precisions. If it cannot meet the demonstration requirements, compare Distributed Llama and Prima.cpp and choose the least complex viable alternative. Record an ADR explaining the choice, tradeoffs and limitations. Do not build multiple competing engines.
- A Rust rewrite of mature inference kernels is not a requirement. Rust is chosen for safe orchestration and maintainability, not an assumed tokens/sec advantage. Prefer small, maintained crates; pin and lock dependencies. Avoid unnecessary async runtimes or frameworks if simpler synchronous bounded I/O suffices.

**Terminology:** model sharding and remote execution are NOT transparent shared physical RAM. Do not call swap, remote file storage, independent replicas or remote execution of an entire model on a single phone a distributed inference success. A passing test must establish multiple participants actually compute parts of the same inference request.

### Intended data flow

```
Phone A: coordinator / CLI + optional local inference partition
    |-- trusted local link --> Phone B: inference partition / worker
    |-- trusted local link --> Phone C: inference partition / worker
    `-- optional ----------> Phone D: inference partition / worker

one logical model -> planned tensor/layer placement -> actual backend execution
                  -> streamed tokens on coordinator
```

The backend may use star-shaped RPC rather than direct worker-to-worker pipelining. Describe the topology that really executes. Do not claim layer-contiguous placement or peer-to-peer pipeline if the chosen backend cannot enforce it.

## 2. Phase A — Initialize and research

1. Verify repository access, actual remote HEAD, owner and default branch. Create a development branch such as `feat/v0.1.0-distributed-core`. No force push, unrelated repositories, releases or merging without approval.
2. Read upstream repositories and their build/license documentation. Use actual file-level inspection, not just README descriptions. Record exact commits, relevant paths, applicable license and what mechanism can be reused or studied.

Primary references:

| Reference | Inspect |
|---|---|
| https://github.com/ggml-org/llama.cpp | RPC backend, device enumeration, tensor placement, CLI, GGUF, Android build, CPU kernels, security warnings |
| https://github.com/b4rtaz/distributed-llama | Distributed inference, partition strategy, ARM support, communication |
| https://github.com/OpenCPIL/prima.cpp | Heterogeneous scheduling, memory-aware inference and Android/Termux feasibility |
| https://github.com/alex8819/DistAi | Android distributed prototype; confirm actual source and availability |
| https://github.com/adil-adysh/llama-cpp-android-node | Android worker setup and backend compatibility; confirm actual source and availability |
| https://github.com/qheisenberg4/cakess | Distributed heterogeneous inference; confirm actual source and availability |
| https://github.com/termux/termux-packages | Termux packaging/toolchain and runtime dependencies |
| https://doc.rust-lang.org/rustc/platform-support.html | Rust Android target and target restrictions |

Reference repos are research inputs, not mandatory dependencies. If a repository/link is unavailable, document that and proceed with authoritative available sources. Never silently use a similarly named repository. Review exact licenses before vendoring or copying. MIT applies to our original code only; if a backend would impose incompatible distribution conditions, select a compatible alternative or keep it separately installed and document the boundary.

3. Write `docs/architecture.md` and `docs/adr/0001-backend-selection.md` covering real backend capabilities, tensor placement and memory semantics, startup and teardown sequence, expected data movement, threat model and unsupported functionality. Record whether the coordinator itself hosts weights and computes, whether workers receive weights from the controller or load local files, and how the backend reports actual allocation. Verify how a model larger than controller RAM can be loaded (mmap/streamed transfer or alternative); do not first materialize all weights in coordinator RAM.
4. Scaffold a Rust Cargo workspace, minimal pinned native dependency/build system, host tests and ARM64 cross/native build. Use a layout like:

```
Cargo.toml
Cargo.lock
crates/pocketstation-cli/
crates/pocketstation-core/
crates/pocketstation-backend/
native/                         # backend build/adapter, only as needed
scripts/                        # build, install, integration test
fixtures/                       # small synthetic metadata, no large model files
.github/workflows/
.agents/skills/
docs/adr/
docs/architecture.md
docs/termux.md
docs/security.md
docs/verification.md
docs/IMPLEMENTATION_LEDGER.md
AGENTS.md
SKILLS.txt
README.md
LICENSE
THIRD_PARTY_NOTICES.md
```

Prefer actual modules over empty scaffolding. If the design can be simpler, consolidate crates with justification.

## 3. Phase B — Build the smallest real distributed inference slice

**P0 before enhancements:** Linux host coordinator + two real backend worker processes running a small GGUF model as a single inference session. Start by proving upstream execution works, then integrate the Rust CLI. No simulated success in place of real execution.

- Provide a deterministic test configuration: model revision, SHA-256, exact prompt bytes, seed/greedy sampling, context and output limit. Choose a small legal test model or upstream deterministic fixture with verified download/license. Never download multi-GB weights in CI without explicit budget approval. Never commit model binaries to git.
- Verify a single-device baseline with the same backend and model. Compare distributed output (exact tokens where deterministic and stable, otherwise documented tolerance/correctness criteria, including logits if available). A model answering a prompt alone is insufficient evidence of distribution.
- Map each requested worker to an actual backend device and capture evidence of tensor/weight allocation and compute during the same inference session. Assert at least two workers have nonzero useful assignments and participate. If a local process test uses shared physical RAM, label it as a multi-process functional test, not pooled physical capacity.
- Ensure controller starts and stops workers/backends predictably; support manual remote worker launch and connection rather than requiring remote shell execution. No automatic command execution on untrusted devices.
- Handle incompatible protocol/backend versions, unavailable devices, model metadata errors, zero eligible memory, context overflow and backend initialization errors with actionable errors. Avoid an unnoticed single-device fallback: explicitly reject or label degraded execution and require user opt-in.

### Proposed command-line contract

Implement a consistent CLI; exact syntax may be adapted after reading backend requirements. README must show the final real syntax.

```
pocketstation worker --bind 127.0.0.1 --port 50052
pocketstation status --worker 192.168.1.21:50052 --worker 192.168.1.22:50052
pocketstation plan --model /path/to/model.gguf --ctx 1024 --worker ...
pocketstation run --model /path/to/model.gguf --ctx 1024 --worker ... --prompt "Explain photosynthesis"
pocketstation benchmark --model /path/to/model.gguf --worker ...
```

The loopback default above is deliberate; any non-loopback bind requires an explicit trusted-LAN or secure-transport configuration. Ports and command flags are proposals; verify actual implementation. Support `--help`, `--version`, readable errors, useful exit codes, cancellation via Ctrl+C, and machine-readable status/plan output if practical. Do not implement a REPL before the one-shot path works. A small interactive CLI is welcome only after the vertical slice passes.

## 4. Phase C — Memory planning, precision and distributed metrics

Build a memory-aware planner for 2, 3 and 4 phones; exercise all counts in host tests. Do not sum installed RAM and assume all of it is available. Probe actual available memory per device, report it as a point-in-time estimate, honor explicit user caps, retain configurable safety reserves and account for weights, KV cache, graph/scratch buffers, allocator overhead, controller obligations and runtime headroom.

- Use checked arithmetic for dimensions, bytes, sums, conversions and offsets; reject malformed metadata and unsafe plans. Never allocate based solely on untrusted peer-reported values. Validate memory again before allocation and bound retries. Account for heterogeneous capacities and the minimum allocatable partition size.
- Inspect how actual backend supports layer/tensor splits, split ratios and KV placement. If the backend chooses placement internally, distinguish requested plan from effective placement; avoid falsely reporting precise layer assignments. A plan is not proof of allocated memory. Where possible, reconcile actual allocation with planned budget and abort unsafe mismatches.
- Prefer contiguous layer placement where supported to limit activation transfers; measure rather than assume its benefit. Do not introduce tensor parallelism or custom scheduling just to claim novelty. Include slowest-worker and network bottlenecks in the design.
- Support GGUF FP16 and FP32 weights when the actual backend supports their tensor types. Distinguish weight precision from accumulation/activation precision and mixed tensor formats. Never describe a quantized file as FP16/FP32 merely because a flag was selected.
- First validate small-model correctness with practical quantizations or F16. Then demonstrate a small F16 model across two host processes and prepare a real-phone F16 trial. Attempt F32 only with actual memory budget and compatible backend. Raw illustrative weight sizes: 3B F16 ≈ 6 GB, 3B F32 ≈ 12 GB; 8B F16 ≈ 16 GB, 8B F32 ≈ 32 GB, before overhead. Do not promise an 8B F32 model will fit three 12 GB phones.
- Provide per-device observed capacity, assigned/allocated bytes (when observable), tensor/layer participation, backend, model precision, TTFT, prefill/decode rates, output count, wall time and connection latency. If a measurement is unavailable, show unknown rather than inventing it. CPU utilization and RSS/PSS are supplementary evidence, not a substitute for actual execution evidence.
- Default to CPU ARM64 for first release; Vulkan and heterogeneous GPU offload are optional future work, not mandatory to prove distributed memory. Report CPU feature detection if supported. Do not claim Rust itself accelerates inference.

## 5. Phase D — Networking, safety and recovery

The prototype is LAN-first, with no cloud, telemetry, external transmission or automatic remote discovery required. Provide manual IP/port configuration and instructions for router Wi-Fi or hotspot; document client isolation and Android background/thermal limitations. Do not require root, disable OS security, or expose ports to the internet.

**Critical:** inspect the pinned backend RPC security warning. Raw llama.cpp RPC is not safe for untrusted clients/networks. Do not imply a Rust handshake authenticates or encrypts the underlying raw RPC channel. For development, bind loopback by default; for multi-phone testing provide an explicit trusted isolated LAN mode with a prominent warning, or use an authenticated encrypted tunnel whose data plane and endpoint binding are actually enforced. If choosing SSH tunneling, verify exact forwarding and host-key requirements on Termux and avoid weakening authentication. No router port forwarding. A trusted hotspot is not cryptographic security. Mark this prototype unsuitable for public networks.

Bound control-plane messages, timeouts, connection retries and process lifetimes; reject malformed input, unknown versions, invalid endpoints and excessive lengths. If implementing custom control transport, use established libraries rather than invent cryptography. Do not permit arbitrary remote file paths or shell commands. Clearly document native backend residual risks and what is not authenticated.

Test worker disconnect during prefill/decode, cancellation, repeated runs, startup failure, incompatible versions and bounded memory. On failure cancel and release resources; do not silently return fabricated output or automatically replay requests without explicit semantics. Avoid persistent prompt/response logs by default. No secrets in CLI logs or CI. Report aggregate telemetry locally only.

## 6. Phase E — Real Android ARM64 / Termux deliverable

Build on host and ARM64. Verify the supported Termux toolchain against actual documentation and environment. Provide both reproducible on-device build instructions and a downloadable ARM64 artifact where CI can build it correctly.

- Native Termux build using its Rust/Clang/CMake tooling or Android NDK cross-build targeting `aarch64-linux-android` with a documented minimum API and appropriate libc/runtime. Choose and test a coherent toolchain; Linux glibc aarch64 binaries are NOT automatically Android/Termux compatible.
- Build the same pinned native backend for Android, using Bionic and compatible C++ runtime/shared libs. Do not assume all desktop backend flags are Android-compatible. Package required executable/shared library files and legal notices, with executable permissions and instructions. No APK or React Native.
- Verify ELF machine AArch64, interpreter, dynamic dependencies and API compatibility with `readelf`/equivalent. If building dynamically, check the packaged runtime dependencies and loading assumptions. CI cross-compilation is not a Termux runtime test.
- Provide `docs/termux.md` with exact verified build/install commands, safe network setup, two-phone and three-phone demo, model download/import, worker launch, controller execution and troubleshooting. Include an isolated LAN warning, memory budgeting, battery/heat, background process survival and how to stop workers. Do not promise identical behavior on every Android OEM.
- Final physical-device proof target: at least two phones each executing a meaningful part of one model; then three/four as available. Demonstrate a F16 model whose practical capacity exceeds one participating phone, only if actually measured. Record per-device memory before/after, effective assignments and answer correctness. If no devices available, provide ready-to-run scripts and mark physical verification PENDING.

## 7. Phase F — Verification, CI and deliverable gates

Create independent workflow jobs appropriate to the repo; avoid gratuitous services or paid tools. Run concurrently when dependencies permit.

1. Rust quality: `cargo fmt --check` (or workspace equivalent), Clippy with appropriate warnings, unit tests, locked dependency build. Run lint in actual workspace. Do not weaken checks merely to make CI green.
2. Native/host build and distributed integration: build pinned backend; unit and integration tests; real one-model/multiple-worker smoke test using small verified fixture; capture placement/execution evidence, deterministic output checks and disconnect/cancel behavior. If actual model artifact cannot be fetched, report the integration gate blocked, not green by replacing it with a mock.
3. Android ARM64 artifact: cross/native build, inspect binaries, archive package plus install instructions, checksums and notices. If an Android ARM64 emulator/device is available, run smoke tests and report exactly which hardware/emulation was used.

Test at minimum: planning with 2/3/4 heterogeneous nodes, insufficient memory, checked-overflow edge cases, bad metadata, unsupported precision, mismatched backend versions, malformed control messages, connect timeout, cancellation, worker loss, backend lifecycle, repeated requests, explicit degradation behavior, real distributed inference and output baseline. Unit/mocked tests must be labeled separately from real distributed tests.

CI caching must key on locked dependencies, upstream pin and toolchain version. Avoid secrets in artifacts. Pin third-party actions to reviewed versions/revisions where practical. Provide clear artifact names and SHA-256 checksums; do not claim a signed release unless actually signed.

### Acceptance matrix

| Gate | Required evidence |
|---|---|
| P0 | Real host distributed inference: one model, >=2 useful worker assignments, correct output vs baseline |
| P1 | Rust CLI, bounded planner, explicit effective placement and honest failure handling |
| P2 | Android ARM64 build + artifact inspection, reproducible Termux guide |
| P3 | Functional test coverage + green configured CI on implementation SHA |
| P4 | Actual multi-phone test, F16 capacity demonstration, optional F32 trial — pending if no hardware |

Do not mark P4 complete on the basis of P0–P3. If upstream lacks needed Android/precision support, document the exact blocker and working partial result; no fake adapters or pretend remote computation.

## 8. Documentation, MIT licensing and future integration

README must explain what Pocket Station does, what it does not do, architecture, build/setup, command examples, privacy and RPC warning, actual verified test status, known limitations, credits and MIT license. Keep README free of speculative speed claims and invented screenshots. Make command examples match actual `--help` output.

Apply the standard MIT license to original Pocket Station code, with the verified copyright holder. Commercial use is allowed. Do not copy LittleBit Chat's restrictive license or relicense dependencies. Include upstream license texts/notices when required, record source pins and licenses, and preserve notices in distributed packages. Review model licenses separately from code licenses. No invented ownership. Use an existing verified owner identity or clearly mark an unresolved copyright holder for confirmation before public release.

Create an extensible backend boundary to make a future LittleBit Chat integration possible. Document the anticipated API/ABI and capability flags, but do not edit LittleBit Chat, build Android UI, implement future FFI unnecessarily, or make a product release now.

## 9. Final report and session checkpoints

Before ending, provide:

- branch and exact commit SHA; actual changed files and decisions;
- all phases and gates marked PASS / FAIL / BLOCKED / NOT RUN with evidence;
- upstream pins, licenses and actual backend selected;
- actual commands and results, workflow run IDs/links and artifacts;
- host inference evidence and effective placements, not just compile success;
- Android build status, device-test status, reproduction commands and remaining limitations;
- honest benchmark context: model SHA, quant/precision, context, prompt/output counts, seed, backend, worker count, hardware/network, memory and median of repeated runs when measured;
- next action, no unsupported performance or novelty claims.

Use `docs/IMPLEMENTATION_LEDGER.md` as persistent state. Score only if required by existing account/agent instructions; never substitute a score for acceptance evidence. Keep the first ticket focused on the smallest real working engine and subsequent work on robustness/Android packaging. If the session ends, commit a clean reproducible checkpoint with tests and explicitly list uncompleted work. No arbitrary minimum work time, no artificial waiting, no premature final success.

**Begin implementation now. The success condition is working distributed inference and a reproducible ARM64 engineering deliverable, not just documentation or a mock demonstration.**
