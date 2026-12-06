# Task: Pocket Station — Android Integration SDK

Source: `Pocket_Station_Android_SDK_Prompt.md` (attached specification), plus the
execution overrides recorded below. This file is the working contract for the
current branch `feat/android-sdk-v0.2.0`; read it before changing code.

## Objective

Work in `aj5649169-svg/poKet-station`, starting from
`feat/v0.1.0-distributed-core`. Inspect HEAD, `AGENTS.md`, repository skills,
architecture, implementation ledger, tests and CI before making changes.
Preserve the working distributed core and its evidence checks.

**Required order:** (1) complete and audit the Android SDK in Pocket Station;
(2) integrate it into LittleBit Chat Standard on a separate experimental branch
in a later task; (3) perform physical two-phone testing through LittleBit Chat.
No Termux, no separate standalone app, and no LittleBit Chat edits in this task.
Physical tests are not a prerequisite for this SDK handoff; record them as
NOT RUN.

## Implementation

Build a reusable, embeddable Android library (AAR) with a documented Kotlin API
and a narrow native bridge to the existing Rust/llama.cpp backend. Reuse existing
planner, RPC, resident sessions, prefix reuse, admission, quota and diagnostics
logic instead of duplicating them.

- Match LittleBit Chat's current Android requirements: ARM64-v8a, minSdk 28,
  compile/target SDK compatibility with 35, NDK r28.2, 16 KiB native page
  alignment. Check actual Gradle, Kotlin, NDK and libc++ compatibility; avoid
  native symbol and llama.cpp version collisions. Do not assume Termux
  executables can run from APK writable storage. Choose an Android-supported
  native packaging/execution design and document it.
- Provide controller and worker roles, LAN discovery with manual IP fallback,
  explicit authenticated pairing and encrypted transport. Keep unauthenticated
  RPC isolated behind the secure transport; never expose raw RPC on the LAN as
  the default. Reuse pinned transport principles; do not require an external
  Termux SSH installation.
- Provide model selection via app-provided file descriptors or supported paths,
  capacity probing, automatic placement, explicit configurable worker memory
  budget (e.g. 2 GiB), admission checks and honest effective allocation
  reporting. Avoid copying large GGUFs unnecessarily. Handle Android storage
  restrictions, memory pressure and thermal limitations.
- Implement a coroutine-friendly lifecycle API: discover, pair/connect,
  start/stop worker, load/unload model, generate with genuine incremental token
  streaming, cancel, disconnect and close. Keep resident sessions and optional
  prefix reuse. Define typed events, state transitions, errors, timeouts and
  cancellation semantics. Never fake streaming by splitting completed output.
- Handle foreground-service requirements, notification, network changes, worker
  loss, process death, resource cleanup, concurrent calls and repeated
  start/stop. Default to disabled; do not start services, discovery, network
  sockets or native inference until explicitly enabled. Make integration
  Standard-only possible without introducing networking or native payload into
  LittleBit Chat Offline.
- Expose useful diagnostics: connection/worker status, memory, model placement,
  TTFT, decode throughput, RTT, cache usage and sanitized errors. Keep prompts,
  responses and credentials out of diagnostic logs by default.

## Verification and thorough audit

Implement real functionality, not placeholders. Add JVM/native tests, Android
build and packaging checks, and emulator/instrumentation tests where supported.
Cover lifecycle races, cancellation during load/prefill/decode, worker loss,
malformed protocol inputs, pairing rejection, memory limits, interrupted
sessions, native crashes and repeated cleanup. Run existing host distributed and
prefix-reuse regressions as well.

Perform a thorough independent-style audit of the entire new SDK and its
interaction with the existing core: correctness, security, memory safety,
Android compatibility, native packaging, resource ownership, performance and API
usability. Fix findings, rerun affected tests and repeat until no known
unresolved critical/high-severity issue remains. Check ELF dependencies and
16 KiB alignment; verify the AAR actually contains its required libraries. Use CI
on a dedicated SDK feature branch; do not merge or publish a production release.
Do not repeatedly poll CI.

## Handoff

Deliver the SDK source, versioned AAR with SHA-256, API documentation, concise
integration example for LittleBit Chat Standard, dependency/packaging
instructions, CI evidence and audit report. The integration guide should explain
the experimental toggle, Main/Worker roles, model handoff, token streaming, Stop
and safe cleanup, including how to remove the integration cleanly. Do not modify
LittleBit Chat yet.

Report each gate as PASS, FAIL, BLOCKED or NOT RUN with evidence. Distinguish
host, emulator, Android build and physical-device results; never claim real
multi-phone functionality without testing it. If a blocker prevents completion,
state it precisely rather than declaring success. Update the implementation
ledger and open a reviewable PR against the distributed-core branch. No Termux
testing or physical phone testing in this task.

## Execution overrides (authoritative for this run)

- DO NOT download or install the Android SDK, NDK, Gradle, JDK or other
  heavyweight toolchains in Freebuff Cloud.
- Stop any unfinished toolchain installation.
- Complete the Android integration SDK implementation using the existing source
  files.
- Perform thorough source-level correctness, security, lifecycle and integration
  audits. Fix all findings.
- Run lightweight tests locally where dependencies already exist.
- Delegate Android compilation, AAR packaging and heavyweight tests to GitHub
  Actions.
- Push to the existing development branch and verify CI without continuous
  polling.
- Do not modify LittleBit Chat yet. No Termux or separate Android app.
- Never claim unexecuted tests passed.
- Prioritize implementation and auditing. Do not exhaust cloud resources
  installing build infrastructure.

## Working checkpoint

- Branch: `feat/android-sdk-v0.2.0` (base `feat/v0.1.0-distributed-core`,
  `08a0d78`).
- Native design: in-process llama.cpp engine plus in-process
  `ggml-rpc-server`; no process spawning from app storage.
- Raw RPC is loopback-only; the Kotlin secure transport is the only LAN path.
- Toolchains in this workspace: `python3` and `g++` only. Rust, JDK, Gradle,
  CMake and the NDK are intentionally absent. All compilation is delegated to
  GitHub Actions.
