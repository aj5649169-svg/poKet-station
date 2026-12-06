# Implementation ledger

Last updated: 2026-12-06. This file is the persistent checkpoint.

## Current checkpoint

- Branch: `feat/android-sdk-v0.2.0` (Android integration SDK, base
  `feat/v0.1.0-distributed-core` at `08a0d78`). Code and audit are complete;
  CI is delegated to GitHub Actions and is recorded below once green.
- Phase IV Android SDK code head: `054caa6abe342bc130d2b0a9a59860d797372fa4`
  (load-failure publication fix) on `feat/android-sdk-v0.2.0`; CI run
  [#35](https://github.com/aj5649169-svg/poKet-station/actions/runs/47690157542).
- Prior branch: `feat/v0.1.0-distributed-core`
- Base: `b75129abc8dca97999e39469257dbf752256e330` (remote `main`, initial commit)
- Phase I green commit: `7a89ae20fad5df823be8c8511dce1651d6faa57b`
- Phase I CI: run
  [#4](https://github.com/aj5649169-svg/poKet-station/actions/runs/47185751886),
  all three jobs passed on `7a89ae2`.
- Phase II code checkpoint: `b0dcdfce7aeb8159ff1ec147bfe211cf06fa2da3`.
- Phase II CI: run
  [#6](https://github.com/aj5649169-svg/poKet-station/actions/runs/47190210114),
  all three jobs passed on `b0dcdfc`. Run
  [#7](https://github.com/aj5649169-svg/poKet-station/actions/runs/47190994062)
  passed on documentation head `6f82cf4`.
- Phase III base: `6f82cf47f0634a5cd40a3c0b0f7a66fcf4b45a88`.
- Phase III code checkpoint: `6edfc2345012888ed8ca152d81b60d4439b6b1dc`.
- Phase III cache checkpoint: `4e0f9c3` (cache argv/env fix, private root,
  bounded inspector/pruner, cold/warm evidence).
- Phase III transport CI: run
  [#16](https://github.com/aj5649169-svg/poKet-station/actions/runs/47526855323),
  all three jobs passed on `13a2ef4` (Rust, real host distributed inference and
  Android ARM64 cross-build).
- Phase III transport/admission/session code checkpoint: `1437ba6` (pinned SSH
  tunnel, preflight admission with planned vs effective allocation, private
  per-worker spawned cache roots, session journal and interrupted-run cache
  cleanup).
- Phase III cache CI: run
  [#14](https://github.com/aj5649169-svg/poKet-station/actions/runs/47522352108),
  all three jobs passed on `4e0f9c3`.
- Phase III CI: run
  [#9](https://github.com/aj5649169-svg/poKet-station/actions/runs/47289762239),
  all three jobs passed on `6edfc23`. Run
  [#8](https://github.com/aj5649169-svg/poKet-station/actions/runs/47289403907)
  passed the same jobs on the preceding measured-network commit `84fc1ef`.
- Phase III workstreams B-E are implemented and host-verified on
  `8387c96`+; 96 unit tests, Clippy/fmt clean, `scripts/test-{remote,placement,link-lab,quota}.sh`
  PASS. No physical device, sshd or phone was available: remote success path and
  all device runtime remain NOT RUN.
- Phase III resident runtime (Workstream A): native `Engine` refactor with
  `--resident`, bounded line protocol, exact per-request `llama_memory_clear`,
  Rust `ResidentSession`, CLI `resident`, `scripts/test-resident.sh`. CI run
  `47531729110` completed successfully on `dccab43` (protocol v1 at that head).
- Phase III resident prefix reuse (Workstream A2): implemented in this commit.
  Local: 101 tests, Clippy/fmt/release build PASS, `scripts/test-resident.sh`
  PASS with protocol 2, `scripts/test-prefix-reuse.sh` PASS on the F32 fixture
  and TinyStories 15M F32 (5 trials). The CI run ID/status for this head is in
  the handover report.
- Backend: llama.cpp `03813c56e47f6cd7a9b9bc2ad8edcebed88ce342` (tag `b12658`),
  MIT. The pin is outside the CVE-2026-137567 affected range.
- Rust toolchain: 1.90.0; `Cargo.lock` committed; native manifest records both
  binary SHA-256 values.
- Skills applied: repository `.agents/skills/distributed-inference`,
  `rust-ffi`, `network-security`, `android-arm64`, `verification`; enabled
  Freebuff `verification-before-completion`, `test-driven-development`,
  `requesting-code-review` (code-review agent unavailable; direct diff review
  performed), `cmake`, and `systematic-debugging` for the CI failure.

## Gate status

| Gate | Status | Evidence |
|---|---|---|
| P0 real host distributed inference | PASS | F16 and F32: 2/3/4 workers with nonzero allocations and >=2 `GRAPH_COMPUTE` each; output equals baseline; see `docs/verification.md` |
| P1 CLI/planner/failure handling | PASS | 77 tests: 25 core (2/3/4-node planning, exact block/input/output accounting, shortages, overflow, context, duplicate/unaligned GGUF), 11 CLI and 41 backend (network relay, phase sync, cancellation, timeout, worker loss, PID reuse, bounded pipes, cache cleanup, SSH argv/pin/known_hosts rules, journal atomicity and cleanup, admission ceiling arithmetic) |
| P2 ARM64 artifact + Termux guide | PASS (build/inspection) | NDK r27c, API 28, AArch64 PIE, Bionic-only NEEDED;   rebuilt after Phase III network/session native changes, package SHA-256 `8f60934...` |
| P2 Termux/device runtime | NOT RUN | No phone; no runtime claim |
| P3 CI green on implementation SHA | PASS on Phase II `b0dcdfc` | Run #6, Rust + Android + real-host jobs all green; run #5 also green on `bfe4ec5`. |
| P4 physical multi-phone + F16 capacity | NOT RUN | No phones; no result claimed |
| P5 Android SDK source + security/lifecycle audit | SOURCE COMPLETE | AAR module, JNI bridge, Rust control plane, encrypted transport, pairing, discovery, foreground service and docs; findings fixed below |
| P5 Android AAR build + Kotlin JVM tests | PASS (CI) | Run #35 `android-sdk` job on `054caa6`: `pocketstation-sdk-0.2.0.aar`, 3,516,451 bytes, SHA-256 `86c739554e7929c86384d4dbee8ab266f5f6f2d9a11cbe38be51d62f5f39980f` (downloaded artifact, recomputed locally; matches the CI-written `.sha256`); Gradle `testDebugUnitTest` and `assembleRelease` passed, every LOAD segment 0x4000-aligned, JNI symbol `nativeSessionCreate` present. The earlier `4a5b9fc` build (`3,515,859` bytes, `8fc4349b...`) verified the same packaging but failed the Rust job on the session race fixed in `054caa6`. |
| P5 host engine C ABI regression | PASS (CI) | `Engine C ABI regression (host)` step in the `backend` job, run #35 |
| P5 emulator instrumentation | NOT RUN | arm64-v8a-only library; no arm64 emulator available |
| P5 physical-device SDK run | NOT RUN | No phones; no runtime claim |
| P5 LittleBit Chat integration | NOT RUN | Explicitly deferred to a later task |
| Phase III-A network observability | CI-VERIFIED | 2/3/4 workers F16/F32, exact per-worker tx/rx and phase deltas; direct/instrumented overhead measured; run #9 green |
| Phase III-A cache correction | HOST-VERIFIED, CI-VERIFIED | `-c` Boolean + `LLAMA_CACHE`; private `0700` root; cold/warm 36,864,000-byte hit avoided 36.9 MB; bounded inspector/pruner; 60 tests and full integration pass; run #14 green |
| Phase III-B tensor-aware planning | HOST-VERIFIED, CI-VERIFIED | Exact block/input/output accounting and controller-input rejection; 51 unit tests; run #9 green |
| Phase III-C capability/session identity | CI-VERIFIED | Read-only HELLO + device-memory probe, protocol rejection, bounded responses, real status and session correlation in integration; run #11 green on `cf8d86a` |
| Phase III-B pinned SSH transport | IMPLEMENTED, HOST-VERIFIED (enforcement paths) | OpenSSH with `-F /dev/null`, `StrictHostKeyChecking=yes`, pinned `known_hosts`, batch mode, loopback-only `-L`; wrong pin, missing pin and port-qualified lookup refused; closed port fails bounded. Successful tunnel NOT RUN (no sshd) |
| Phase III-C execution admission/effective placement | HOST-VERIFIED | Shard bound uses the executed split; 2 workers: required 179,944,192 B / 216,809,344 B vs 4,294,967,296 B free, allocated 15,938,355 B / 44,837,110 B; allocation above probed free memory is refused |
| Phase III-D persistent sessions and cache reuse | HOST-VERIFIED | Per-worker `0700` cache roots; cold 44,966,915 B vs warm 8,102,601 B worker tx (36,864,000 B file, identical output); `0700` journal with `0600` records; interrupted-run cleanup removed only post-snapshot files and completed sessions are refused |
| Phase III-A resident runtime | IMPLEMENTED, HOST-VERIFIED, CI-VERIFIED on `dccab43` (run 47531729110) | One executor process per session: single model/context load, bounded `GEN`/`RESET`/`CLOSE` frames, per-request KV clear, one-shot output parity, repeated-prompt independence, worker-loss abort and port reuse; see `docs/verification.md` |
| Phase III-A2 resident prefix reuse | IMPLEMENTED, HOST-VERIFIED (CI pending at write time) | Opt-in token-ID prefix reuse with final-token replay, exact `reused + evaluated = prompt_tokens` accounting and clear-and-full-prefill fallback; encoder-decoder fallback implemented but not exercised (no such GGUF offline); 101 tests; fixture and 15M F32 benchmark (640/1070 prompt tokens reused, eligible prefill 11.00 -> 4.75 ms median); see `docs/verification.md` |
| Phase III-B remote worker evidence | IMPLEMENTED, HOST-VERIFIED (refusal paths; success NOT RUN) | `remote` refuses any probe without a pinned SHA-256 host key, strict checking and a trusted known_hosts file, before connecting; evidence class is `authenticated_ssh_transport_unauthenticated_rpc`; no sshd/phone here |
| Phase III-C adaptive auto-placement | HOST-VERIFIED | `--auto-plan` derives a normalised split from probed usable capacity and feeds admission; `--assume-free-bytes` gives deterministic rejection (`admission rejected`, exit 5, and auto-placement rejection, exit 2) |
| Phase III-D network latency lab | HOST-VERIFIED | `link-probe` reports nearest-rank p50/p90/p99; `--impair-latency-ms/-jitter-ms/-bandwidth-bps` run inside the relay; F32 fixture TTFT 26.90 ms clean vs 4848.39 ms at 100 ms delay |
| Phase III-E resource control | HOST-VERIFIED | Exclusive cache cleanup lock with stale-lock recovery; `--cache-live-quota` pruned 36,864,000 B during a real-model run and held the bound at shutdown |
| Phase III-F real-model integration | HOST-VERIFIED | Public TinyStories 15M Q4_0 GGUF, output identical on 1/2/3/4 workers, 2/3/4 measured traffic, 3x benchmark and real mid-decode disconnect failure; CI optional/download script |

## Phase I completion fix

The Phase I commit initially failed CI run #3 in the backend job's "Build
controller" step. The log showed rustup, not Cargo, failing:

```
error: failed to install component: 'rustfmt-preview-x86_64-unknown-linux-gnu',
detected conflict: 'bin/cargo-fmt'
```

Root cause: the backend and Android jobs installed the pinned toolchain with
`--profile minimal` and no components, while `rust-toolchain.toml` requests
`rustfmt` and `clippy`. The first `cargo` invocation made the rustup proxy try
to add the missing components on a runner where `cargo-fmt` already existed.
Fix: install `--component rustfmt,clippy` in every job. Run #4 passed all three
jobs.

## Phase II work completed

1. Re-audited the Rust control plane, native executor, scripts and CI against
   the actual source rather than the previous summary.
2. Corrected `decode_tokens_per_second`: TTFT already covers the first token, so
   the decode interval now uses `output_tokens - 1`. Recomputing the earlier F16
   raw runs gives 107.7 tok/s instead of the previously reported 123.1 tok/s.
3. Hardened executor lifecycle: timeout and `try_wait` errors now stop the child
   and join both reader threads; missing pipe handles stop the child instead of
   leaking it. Added a timeout regression test.
4. Added worker identity `{pid, /proc/<pid>/stat starttime}`. Liveness rejects a
   recycled PID. Added a regression test.
5. Hardened GGUF parsing: reject duplicate metadata keys, duplicate tensor
   names, unaligned tensor offsets and non-integer `general.alignment`; avoid
   preallocating a declared array's entire capacity before reading. Added four
   regression tests.
6. Hardened the native executor: check `llama_batch_ext_init`, every
   `llama_batch_ext_add_token` index and output-logits call, reject zero
   `--tensor-split` values, and return `EXIT_EVAL` on token conversion or output
   write failure instead of emitting a partial success metric.
7. Enforced the planner's 16-worker bound in `run` for both spawned and manual
   endpoints, so an operator cannot bypass planning limits by naming workers
   directly.
8. Extended reports with `requested_tensor_split`, controller RSS and per-worker
   RSS, while keeping backend allocation as the placement evidence. Worker RSS
   is captured before termination.
9. Extended the real-host integration script to 2/3/4 workers for F16 and F32,
   requiring allocation, `GRAPH_COMPUTE`, RSS, controller RSS, identical output
   and requested-split length. Added malformed-GGUF and insufficient-memory
   integration checks.
10. Researched and recorded exact upstream revisions, licenses, source paths and
   tradeoffs in `docs/research.md`. No alternative engine was adopted or copied.

## Phase III Batch A: network observability

11. Added `network.rs`: a loopback-only, byte-transparent TCP relay per worker
    with atomic tx/rx/connection/connect-time/error counters. It does not parse
    or modify RPC messages and is dropped with the run, shutting down all
    sockets and joining relay threads.
12. Added native phase markers (`start`, `rpc_ready`, `model_loaded`,
    `context_ready`, `prefill_done`, `decode_done`) and per-worker RPC setup
    timings around `ggml_backend_rpc_add_server` (HELLO plus device
    registration). `--phase-sync` pauses the executor at each marker so the
    controller snapshots relay counters without cross-phase byte leakage.
13. Added `run/benchmark --measure-network`. Reports now include per-worker
    `rpc_endpoint`, exact tx/rx totals, connection count/time, errors, RPC setup
    time and model-load/context/prefill/decode byte deltas with durations. When
    disabled, reports explicitly state that network traffic was not measured.
14. Extended the real-host integration test to run direct and instrumented
    2-worker paths, instrumented 3/4-worker paths, and the 3x benchmark. It
    asserts phase names/order, nonzero tx/rx for every worker and every phase,
    exact output equality, and that phase sums do not exceed totals.

Host measurements (fixture `hello`, ctx 64, 8 tokens, greedy):

- F16 total tx: 598,503 B (2 workers), 610,083 B (3), 677,385 B (4).
- F32 total tx: 926,567 B (2), 938,147 B (3), 1,005,449 B (4).
- Model-load tx for F16 two workers: 231,512 B and 111,416 B against effective
  allocations 220,201 B and 104,858 B.
- Every measured worker produced five phase rows with nonzero tx/rx; prefill
  and decode traffic were nonzero on all workers.
- Direct vs measured two-worker TTFT/decode: F16 4.83 ms/510.32 tok/s versus
  7.08 ms/410.41 tok/s; F32 5.18 ms/468.45 versus 6.34 ms/456.29. Single-run
  numbers include five deliberate phase barriers and loopback relay cost.

## Phase III Batch B: tensor-aware planning

15. `ModelSummary` now carries exact padded bytes for each `blk.N` block,
    token-embedding bytes and output/other non-block bytes. Malformed or
    out-of-range block tensor names are rejected.
16. The planner assigns input bytes to the controller, output bytes to the final
    worker bucket, and exact per-block bytes to the worker that owns each block.
    It rejects a controller that cannot hold the input tensors plus reserve.
    Capacity apportionment remains average-block based, so it is conservative
    for variable block sizes and is still only a request.
17. The plan report exposes controller input bytes and output bytes; `ModelReport`
    exposes the same split for inference reports.

Planning remains `estimated_request`; effective placement is backend evidence.
The pinned loader assigns `dev_input` to CPU and `dev_output` through the split
bucket, as documented from `src/llama-model.cpp`.

## Phase III Batch C: capability and session identity

18. Added `rpc_probe.rs`: a read-only client for the pinned RPC HELLO,
    `DEVICE_COUNT` and `GET_DEVICE_MEMORY` commands. It uses one bounded
    deadline, exact response lengths, a 64 KiB cap and a 64-device cap. It never
    allocates buffers, sends tensors or submits graph work.
19. `status` now verifies protocol compatibility and reports device count and
    free/total memory instead of only testing TCP. It exits non-zero for an
    unreachable or incompatible worker. `run` performs the same probe before
    model loading so an incompatible worker is rejected before weight transfer.
20. Added per-invocation 128-bit session IDs from `/dev/urandom` (with a
    hashed fallback). The ID is recorded in reports, exported to spawned
    workers and the executor, and echoed in `POCKETSTATION_METRIC` schema 2.
    A metric from another session or the old schema is rejected.
21. Extended integration coverage with a real `pocketstation worker` status
    probe, a closed-port status failure, protocol/device assertions for every
    inference worker and report/metric session equality.

Host observation: the pinned worker reported protocol `10.0.2`, one device and
4 GiB free/total in this sandbox; probe latency was sub-millisecond after
connect. These are capability observations, not inference or phone results.

## Phase III Batch A: cache correction (2026-12-05)

22a. Confirmed the defect against pinned `tools/rpc/rpc-server.cpp`: `-c` is a
    Boolean that sets `params.use_cache`; the root comes from `LLAMA_CACHE` and
    upstream appends `/rpc`. The old `command.arg("-c").arg(cache)` made the
    path a positional argument and startup failed.
22b. `worker` now validates the cache root (creates parents, rejects a regular
    file, performs a create/remove write probe), requires it to be private
    (creates new roots `0700`; rejects group/other access), and emits exactly
    `-c` plus `LLAMA_CACHE=DIR`. `--cache-dir` is documented as a root, not the
    final directory. Unit tests assert argv, environment, no positional path,
    private mode and rejection of a regular file.
22c. Added `pocketstation cache status|clear|prune`. The backend cache module
    only recognizes regular files named by exactly 16 hexadecimal digits,
    never follows symlinks and leaves other entries alone. `prune` removes
    oldest recognized files to a preflight budget; it is not a live quota.
22d. Real cold/warm evidence with a public F32 15M model (98,357,920 bytes):
    both runs produced output SHA-256 `b6a73596...`; one worker's 36,864,000
    byte tensor hit, reducing `model_loaded` traffic from 42,103,651 to
    4,165,104 bytes and total traffic from 44,971,967 to 8,107,653 bytes. The
    other worker had no tensor above upstream's 10 MiB threshold, so no hit is
    claimed for it. Small TinyStories Q4_0 tensors likewise do not hit.
22e. Upstream cache files are not atomic, not eviction-bounded and not
    content-authenticated; the FNV filename is not cryptographic integrity.
    The adapter exposes explicit inspection/cleanup and documents that an
    interrupted run requires `cache clear`. No upstream source was modified.
22f. Integration now seeds a 4 KiB cache file and an unrecognized `notes.txt`,
    starts a real worker with `--cache-max-bytes 1KiB`, checks pruning and
    preservation, reads `LLAMA_CACHE` from `/proc/<pid>/environ`, and checks
    the path is absent from `/proc/<pid>/cmdline`.

Host baseline: 2 vCPU, 4 GiB, load 0.00, TinyStories Q4_0 (19,077,344 bytes,
SHA-256 `66967fbe...`), context 128, 16 tokens, one thread per worker. Local
baseline 5.36 ms TTFT / 429.50 tok/s; direct 2 workers 21.11 ms / 131.54 tok/s;
measured 2 workers 32.37 ms / 90.83 tok/s; 3 workers 23.74 ms / 37.81 tok/s;
4 workers 18.96 ms / 108.89 tok/s; 3x median on 2 workers 32.03 ms / 73.37
tok/s. Outputs were identical; more workers were slower on this 2-vCPU host.
These are multiprocess-host observations, not phone results or speedup claims.

## Phase III Batch F: real-model integration

23. Added `scripts/test-real-model.sh`: verifies a pinned public TinyStories
    Q4_0 GGUF hash, runs a single-device baseline and 2/3/4 workers, checks
    byte-identical output, capability/session evidence, nonzero traffic and a
    3x measured benchmark. Weights are downloaded into ignored `.tools/models`
    and are not committed or redistributed.
24. Real-model host result: 19,077,344-byte, 6-block Q4_0 model; output
    `66da57bf...` identical for 1/2/3/4 workers. Allocations were 2,243,953 /
    10,915,676 B (2), 1,688,207 / 1,121,976 / 10,359,931 B (3) and
    1,121,976 / 1,121,976 / 1,121,976 / 9,793,700 B (4). The output tensor on
    the final worker dominates capacity, so extra workers barely reduce the
    largest allocation. More workers were slower on this 2-vCPU host.
25. Added a real mid-decode disconnect test: two manual workers, wait for
    `GRAPH_COMPUTE`, kill one, require a nonzero controller exit and an empty
    success-report file. The executor reported `recv returned 0 (peer closed?)`
    and `Remote RPC server crashed or returned malformed response`. There is no
    replay, retry or migration; recovery remains explicit failure.

## Phase III Batch G: resident runtime (2026-12-05)

Workstream A is implemented end to end; B, C, D and E are not started, and the
stretch items and phone readiness were not attempted in this batch.

- **Native (`native/pocketstation-exec.cpp`).** All resources moved into one
  `Engine` (model, vocab, context, sampler, batch). `--resident` serves
  `GEN`, `RESET`, `PING` and `CLOSE` on stdin and answers with `READY`/`OK`/
  `RESET`/`PONG`/`BYE`/`ERR` frames. Limits: 4 MiB request lines, 1 MiB prompts,
  4096 tokens per request, 32-hex request IDs, 32 malformed frames before exit,
  1024 requests by default. Each `GEN` calls `llama_memory_clear(...)` and resets
  the sampler, so context state never crosses requests; the one-shot path shares
  the same engine and keeps its byte-identical stdout and markers.
- **Rust (`crates/pocketstation-backend/src/resident.rs`).** `ResidentSession`
  spawns a pinned executor, drains stderr bounded, reads stdout through a
  bounded frame reader on a backpressured channel, validates version, session
  ID, request ID and declared byte count, enforces startup and per-request
  deadlines, checks spawned worker identity between frames, and kills the
  executor on cancel, worker loss, timeout or protocol error. Drop always
  reaps the child.
- **CLI (`resident`).** Prompts come from repeated `--prompt` or stdin lines;
  setup, admission, journal, cache roots and verification rules match `run`.
  The report records one load window (`worker_tx_bytes` up to READY), per-request
  prompt/output hashes, tokens, TTFT, decode rate and relay deltas.
- **Host evidence.** TinyStories 15M F32, 2 spawned workers, 3 requests:
  load 543.4 ms carrying 15,965,828 B + 44,865,583 B once; request windows
  ~200 KB / ~160 KB; allocated 15,938,355 B and 44,837,110 B with 6
  `GRAPH_COMPUTE` each; request 0 and request 2 (same prompt) identical across an
  intervening different prompt; output matched `run` after normalizing the
  one-shot CLI's trailing newline.
- **Failure paths.** Killing a spawned worker mid-session exited the session
  non-zero with a worker diagnostic, and a second session then reused the same
  ports, proving no executor or worker survived.
- **Documented limitations.** There is no multi-turn prefix/KV reuse in this
  batch: clearing KV per request is deliberate independence, and caching a
  conversation prefix remains future work here; Batch H below implements it.
  The protocol is framing, not authentication; the RPC data plane is unchanged.
  One-shot stdout keeps its trailing newline while the resident report carries
  model bytes only.

## Phase III Batch H: resident prefix reuse (2026-12-05)

Workstream A2 completes the resident runtime's opt-in sequence reuse; the
Workstreams B-E features from the previous batch are unchanged.

- **Native.** `--reuse-prefix` keeps the token IDs actually decoded into
  sequence 0 and plans each request with `native/prefix-reuse.h`
  (`plan_prefix_reuse`): longest common token-ID prefix, replay of the final
  prompt token on a full match, `llama_memory_seq_rm(mem, 0, from, -1)` for the
  stale suffix, and clear-and-full-prefill when removal fails. Protocol v2
  reports `pin`, `reuse`, `matched_prefix`, `reused_prefix`, `evaluated_prompt`,
  `prefill_us` and `reuse_reason`; the one-shot metric schema 3 adds
  `prompt_eval_us`. Encoder-decoder models fall back to the independent path.
- **Rust.** `ResidentSession` rejects protocol 1, validates READY identity and
  reuse negotiation, and enforces `reused + evaluated == prompt_tokens`,
  `reused <= matched <= prompt_tokens` and bounded fixed reason tokens.
  `--reuse-fault-rollback` is a lab seam for the fallback path.
- **CLI.** `resident --reuse-prefix`; report schema 2 adds a reuse block,
  per-request token accounting, prefill time and model/context load counts.
- **Evidence.** Fixture F32 (2 trials): 273 prompt tokens, 138 reused, 135
  evaluated; 1,636/2,730 benchmark prompt tokens reused; eligible prefill
  16.50 -> 8.17 ms median (2 trials). TinyStories 15M F32 (5 trials, ctx 512,
  2 workers):
  640/1,070 prompt tokens reused, eligible prefill 11.00 -> 4.75 ms median,
  TTFT 17.73 -> 8.40 ms, relay tx 464,570 -> 259,086 B on the first eligible
  request; unrelated control 5.28 -> 4.66 ms (no gain claimed).
- **Limits.** No disk KV, cross-session or cross-model reuse and no speculative
  decoding. Freeing a long suffix can leave a fragmented cache, so a later
  unrelated long prompt can prefill slower than in a fresh context; reuse is
  opt-in and measured, not a default. No phone measurement exists.

## Verified findings

- llama.cpp `b12658` exposes a remote CPU device through `ggml-rpc-server`,
  splits contiguous layers by device free memory, and performs a mandatory
  HELLO protocol/transport handshake. It has no authentication or encryption.
- Effective placement differs from the requested equal split. On this host, two
  F16 workers received 220,201 and 104,858 bytes (2:1 layers); four received
  146,801 / 73,400 / 73,400 / 31,457 bytes. Reports now show both the request
  and the observed allocation.
- More workers did not improve latency on the 2-vCPU host: F16 TTFT was 4.80 ms
  with 2 workers, 6.58 ms with 3 and 9.33 ms with 4. F32 was 4.15 / 7.44 /
  25.71 ms. Distribution is a capacity mechanism here, not a speedup.
- Observed controller RSS was 6.4-8.9 MiB; worker RSS was about 9.6-11.7 MiB.
  These are process observations, not phone or pooled-memory measurements.
- F16 and F32 distributed outputs remain byte-identical to their single-device
  baselines and across 3 repeated runs.
- The prior `b12249` pin was inside CVE-2026-137567's affected range
  (`b11450`..`b12657`, fixed `b12658`); the upgrade remains required.
- OpenMP caused a host `libgomp` abort under gVisor; `GGML_OPENMP=OFF` remains
  in use.
- Upstream device labels are both `RPC0`, one per server; per-endpoint
  allocation lines are the reliable worker identity, not layer-label counts.
- F16 norm tensors caused an unsupported F32xF16 binary op; F32 norm tensors
  match the upstream F16 GGUF convention.

## Upstream research record

Exact revisions and license findings are in `docs/research.md`:

- llama.cpp `03813c56e` (MIT, selected)
- Distributed Llama `56b665c9b` (MIT, custom tensor-parallel engine, not adopted)
- Prima.cpp `288df6a2c` (MIT, pipelined-ring/mmap scheduler, not adopted)
- DistAI `b1c171094` (MIT, Android RPC + mDNS/weighted planner, not adopted)
- LlamaNode `1f763b55b` (no license file, not reused)
- Cakess `qheisenberg4/cakess` is a stale fork of `evilsocket/cake` with
  `NOASSERTION` license, not independent research code and not reused.

## Phase IV: Android integration SDK (2026-12-06)

Goal: an embeddable AAR with a documented Kotlin API and a narrow native bridge
that reuses the existing planner, RPC, resident session, prefix reuse, admission
and cache logic. No Termux package change, no standalone app and no LittleBit
Chat edit.

Executed design:

- `native/engine.{h,cpp}` extracted from the CLI executor so the CLI and the
  Android `.so` share one model/context/sampler implementation. Token pieces
  are delivered through a sink, cancellation uses an atomic flag plus an
  external callback, and model load observes the progress callback.
- `native/engine_abi.{h,cpp}` is the C ABI: caller-owned buffers, no C++ types
  across the boundary, strict argument validation, `stat()`-based worker cache
  validation, and an in-process `ggml_backend_rpc_start_server` restricted to
  `127.0.0.1` by `parse_loopback_endpoint`.
- `native/jni_bridge.cpp` converts UTF-8/UTF-16 explicitly, validates malformed
  sequences and unpaired surrogates, and maps native failures to
  `IllegalStateException` only when a handle or request id is invalid.
- `crates/pocketstation-android` owns lifecycle, request-id cancellation,
  bounded event queuing, GGUF inspection, admission planning and cache
  maintenance. Session tests use a fake engine; the FFI engine is Android-only.
- Kotlin owns Android lifecycle, NSD discovery, pairing UI handshake, the
  authenticated encrypted transport, Keystore-wrapped PSKs and the dataSync
  foreground service.

Audit findings fixed during this phase:

- A single `@Synchronized` session lock would have deadlocked the relay (the
  reader holds the monitor while blocked in `read`, the writer could never send
  the frame the peer waits for). Replaced with one lock per direction.
- `ps_worker_start` validated the cache root with `fopen`, which can succeed on
  a directory. Replaced with `stat()` + `S_ISDIR`.
- A 256-byte stack buffer silently failed generation for a GGUF token longer
  than 256 bytes. The first correction used a two-phase `llama_token_to_piece`
  length query, which is wrong for the pinned revision: the function returns a
  negated required size when the buffer is too small, including a zero-length
  probe (upstream `src/llama-vocab.cpp`, `token_to_piece_for_cache`). Replaced
  with a grow-and-retry loop; CI F16/F32 2/3-worker output is byte-identical to
  the single-device baseline.
- The JNI UTF-8 decoder accepted malformed continuation bytes and decoded them
  as different code points, and a 4-byte sequence above U+10FFFF produced a
  truncated code unit. It now replaces every invalid sequence with U+FFFD.
  UTF-16-to-UTF-8 also replaces unpaired surrogates instead of emitting invalid
  bytes.
- ``session_generate`` could succeed twice before the state flip and the C ABI
  allowed two resident sessions, which would interleave the process-global log
  capture. The session CAS and the C ABI now enforce one active request and one
  resident session.
- A token piece larger than the JNI output buffer was dropped silently. The Rust
  event sink now splits at 16 KiB.
- After a DONE event the session briefly still reported GENERATING, so a caller
  that immediately submitted the next request could observe a stale state. The
  session now returns to READY before the terminal event is queued.
- Unloading the model during a stream left the collecting coroutine polling a
  destroyed handle forever. The flow now emits `Failed(-1, ...)` and stops.
- The foreground wake lock used a single one-hour timeout that expired silently;
  it is now renewed in 30-minute slices while the service is alive.
- The load-failure path published `LOAD_FAILED` before marking the session
  closed, so a caller that reacted to the event could pass the closed check and
  get `NotReady` from `generate()` instead of `Closed`. CI caught it in
  `load_failure_is_reported_and_closes_the_queue`. The failure event, the
  `FAILED` state and the closed flag are now published in one step, and
  `generate()` treats `FAILED` as closed.

Verification state: CI run #35 on `054caa6` passed all four jobs (Rust
format/Clippy/tests/release, real-host F16/F32 2-3 worker inference with the
engine C ABI regression, Android ARM64 cross-build, and the Android SDK AAR with
Kotlin JVM tests). No Rust, Kotlin, Gradle, JDK, CMake or NDK execution happens
in this workspace. Emulator and physical-device runtime are NOT RUN, and the
only AAR evidence is the CI build plus the downloaded artifact hash.

## Known limitations

- No physical Android/Termux run; no multi-phone capacity or performance data.
- The opt-in upstream tensor cache is non-atomic and not content-authenticated.
  It is bounded only by an explicit preflight prune, not during inference.
- RPC is unauthenticated and unencrypted. The fixed pin removes known
  memory-corruption bugs, not the trust requirement. `pocketstation tunnel`
  enforces a pinned SSH host key and loopback-only forwarding, but a successful
  tunnel and any phone run are NOT RUN here: the host has no sshd and no phone.
- Admission is a preflight estimate from probe-reported free memory using the
  executed split. A shard that genuinely exceeds probed memory was not
  exercised (available test models are far smaller than host free memory), and
  the backend can still fail or place tensors differently after admission.
- The session journal covers controller-spawned worker caches only; a manual
  remote worker owns its local cache. It is an unsigned record and keeps
  pre-existing unchanged files on the assumption that they were complete.
- No fault tolerance or replay: worker loss aborts the request. Manual remote
  workers still require `--allow-unverified-compute` because their logs are not
  available to the controller.
- The planner now accounts for exact `blk.N` tensor bytes, controller input
  tensors and the final worker's output tensors. Capacity apportionment still
  uses an average block size and is a request, not proof of placement; backend
  repacking and free-memory-based split points can change effective allocation.
- Host tests are multiprocess on one kernel and share physical RAM.
- Network counts are RPC payload bytes at a loopback relay, not link-layer or
  tunnel bytes. Measurement is opt-in and adds relay/phase-sync overhead.
- The relay does not parse RPC or provide authentication/encryption; it is not a
  secure transport.
- RPC protocol version is now checked by both `pocketstation status` and the
executor, but remote pin identity is not cryptographically proven. The probe is
unauthenticated and does not make the data plane safe.
- Session IDs correlate evidence from one controller invocation; they are not
  secrets, signatures or peer authentication.
- Prefix reuse is opt-in and decoder-only: short prompts gain little, a cache
  fragmented by a rollback can make a later unrelated prefill slower, and there
  is no disk or cross-session KV persistence.
- The synthetic fixtures are not language models; their output is arbitrary bytes.
- The Android package was rebuilt locally and ELF-inspected; it has not been
  run on a phone.
- The Android SDK AAR is arm64-v8a only and has no emulator or device runtime
  evidence. Its JNI library embeds llama.cpp, so the AAR is large and the first
  model load still dominates startup.
- The in-process RPC server has no upstream shutdown call. Its loopback listener
  lives until the process exits and is reused by later `startWorker` calls.
- The SDK serialises one resident session per process, because log capture and
  the RPC worker are process-global. Concurrent model loads are rejected.
- Android 15 limits `dataSync` foreground services to six hours per day; the SDK
  does not attempt to bypass that platform limit.
- Discovery is LAN-only NSD plus manual addresses; there is no NAT traversal or
  cross-subnet discovery.

## Next commands

```bash
./scripts/fetch-llama.sh
./scripts/build-backend.sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo build --release --locked --workspace
./scripts/gen-fixture.sh --precision f16
./scripts/gen-fixture.sh --precision f32
./scripts/test-distributed.sh
./target/release/pocketstation run --spawn-workers 2 --measure-network \
  --model fixtures/generated/tiny-pocket-f16.gguf --prompt hello \
  --ctx 64 --max-tokens 8 --json
ANDROID_NDK=/path/to/ndk ./scripts/build-android.sh
./scripts/test-engine-abi.sh
ANDROID_NDK=/path/to/ndk ./scripts/build-android-sdk.sh
```

After pushing, check the `ci` workflow on the Phase II commit and record the run
ID, artifact results and Android package hash. Do not mark the checkpoint green
until all three jobs pass on that commit.

For phones, follow `docs/termux.md` and the pinned-key procedure in
`docs/security.md`. Gate E (Android/Termux runtime, multi-phone placement and
F16 capacity) remains blocked: it needs at least two real phones, an SSH server
on each, and out-of-band host-key fingerprints. Mark P4 only after actual
hardware evidence; do not infer it from host results.
