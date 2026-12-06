# AGENTS.md — Pocket Station

## Mission and scope

Build a real distributed ARM64 inference prototype for Termux/Linux. Rust owns
orchestration; a pinned, unmodified llama.cpp backend owns inference. No GUI,
APK, cloud service, telemetry, LittleBit Chat edits or unrelated features. MIT
for original code; preserve upstream licenses and notices.

Read `MASTER_PROMPT.md`, `SKILLS.txt`, the relevant `.agents/skills/*/SKILL.md`
and this file before editing. Task-specific user instructions take precedence.

## Current implementation

```
crates/pocketstation-core/     GGUF parser, endpoint rules, planner, evidence
crates/pocketstation-backend/  backend discovery/manifest, workers, executor
crates/pocketstation-cli/      worker/status/plan/baseline/run/benchmark
crates/pocketstation-android/  Android SDK control plane and C ABI (v0.2.0)
native/pocketstation-exec.cpp  narrow llama.cpp RPC executor
native/engine.{h,cpp}          shared model/context/sampler engine (CLI + SDK)
native/engine_abi.{h,cpp}      C ABI for the Rust control plane
native/jni_bridge.cpp          JNI bridge to the Rust C ABI
native/CMakeLists.txt          llama + ggml-rpc + RPC server + Android .so
android/pocketstation-sdk/     embeddable AAR (Kotlin + JNI)
scripts/                       fetch, build, fixture, integration, Android SDK
fixtures/                      deterministic synthetic GGUF generator
```

Backend pin: llama.cpp `03813c56e47f6cd7a9b9bc2ad8edcebed88ce342` (`b12658`).
Rust toolchain: 1.90.0. `Cargo.lock` and the backend manifest are authoritative.
Upstream source is fetched into `vendor/llama.cpp` and is not committed.

## Engineering contract

- Read actual source and pinned upstream implementations. Record assumptions,
  file-level evidence, revisions and licenses in the ADR, architecture doc and
  `docs/IMPLEMENTATION_LEDGER.md`.
- Establish a working single-device baseline before a multi-worker run. Mocks
  and local processes are not physical multi-phone validation. Do not claim
  combined physical memory from installed RAM or declared caps.
- Verify effective placement and meaningful participation. A distributed run
  must show at least two endpoints with nonzero model-buffer allocation; a
  spawned-worker run must also show `GRAPH_COMPUTE` on every worker. Reject
  silent fallback.
- Use checked arithmetic and bounded allocations, I/O, retries, worker counts
  and process lifetimes. Never invent a missing metric.
- Default to loopback. Raw RPC must never be exposed to untrusted networks. A
  manifest hash or control-plane check does not authenticate or encrypt the RPC
  data plane. Read `docs/security.md` before changing networking.
- Prefer the process adapter. Do not add unsafe FFI or backend rewrites without
  an explicit ownership/lifetime/thread-safety/ABI design.
- Keep changes focused and reviewable. Add regression tests; run format, Clippy,
  workspace tests, native build and the real integration test. Do not disable
  gates to get green results.
- No real-device performance or success claims without device evidence. No
  fabricated results, links or artifacts.
- Update the ledger after each meaningful milestone. Push only the authorized
  development branch; no merge/tag/release/force-push unless authorized.

## Build and verify

```bash
./scripts/fetch-llama.sh
./scripts/build-backend.sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo build --release --locked --workspace
python3 -m pip install --target .tools/pylibs numpy pyyaml   # fixture only
./scripts/gen-fixture.sh
./scripts/test-distributed.sh
ANDROID_NDK=/path/to/ndk ./scripts/build-android.sh
# Android SDK AAR (JDK 17, Gradle 8.11, NDK r28.2, Rust android target):
ANDROID_NDK=/path/to/ndk ./scripts/build-android-sdk.sh
```

Host integration shares physical RAM and must be labelled `multiprocess_host`.
Cross-compilation and `readelf` inspection are not Termux runtime tests.

## Skills

- `.agents/skills/distributed-inference` — placement, baseline, participation
- `.agents/skills/rust-ffi` — process boundary, checked I/O, no premature FFI
- `.agents/skills/network-security` — loopback, bounded messages, RPC risk
- `.agents/skills/android-arm64` — NDK/Termux ABI, ELF inspection
- `.agents/skills/verification` — evidence, CI, checkpointing

Also use enabled Freebuff skills that apply: verification-before-completion,
test-driven-development, requesting-code-review, cmake. Repository and account
instructions take precedence when they conflict.

## Known limits

P0/P1 are verified on a Linux host for F16 and F32. P2 is verified as a
cross-build and ELF inspection only; Termux/phone runtime is NOT RUN. P3 was
verified by CI run 46939388063 on implementation commit 0b36e25; each new commit
needs its own green run. P4 physical multi-phone and F16 capacity are NOT RUN.
The v0.2.0 Android SDK (`android/`) is source-complete and audited, but its AAR
build, JVM tests and host C ABI test are CI-delegated; emulator and
physical-device runtime are NOT RUN. Do not upgrade those gates without new
evidence.
