# Android ARM64 / Termux

Pocket Station's first Android target is a Termux CLI. It is not an APK, has no
Android GUI and needs no root.

> **Security:** the llama.cpp RPC listener has no authentication or encryption.
> A controller can send it arbitrary RPC commands; the pinned upstream code has
> an unauthenticated memory-safety advisory. Use an isolated hotspot or a
> trusted LAN you control, never port-forward it and never use it on public
> Wi-Fi. A Rust control-plane check does not secure the raw RPC data plane.

## What is verified and what is not

- Host Linux: real one-model, two-worker and three-worker multiprocess inference
  is tested by `scripts/test-distributed.sh`.
- Android: the ARM64 package is cross-built and its ELF headers, interpreter and
  dynamic dependencies are inspected by `scripts/build-android.sh`.
- **Not verified:** running this package on a physical phone. Treat phone
  behaviour, battery, thermals and OEM process killing as unverified until you
  run the demo below and record the result.

## Package contents

```
pocketstation-android-arm64/
  bin/pocketstation        # Rust controller/worker CLI
  bin/pocketstation-exec   # narrow llama.cpp executor
  bin/ggml-rpc-server      # pinned upstream RPC worker
  share/LLAMA_CPP_LICENSE
  share/THIRD_PARTY_NOTICES.md
  share/LICENSE
  share/termux.md
```

## Install from a package

On each phone, install Termux from F-Droid (recommended) or the project's
official source. Then:

```bash
pkg update
pkg install -y tar
mkdir -p "$HOME/pocketstation"
cd "$HOME/pocketstation"
tar -xzf /sdcard/Download/pocketstation-android-arm64.tar.gz
cd pocketstation-android-arm64
chmod 755 bin/*
export PATH="$PWD/bin:$PATH"
pocketstation --version
pocketstation-exec --version
```

Copy the archive to the phone with `adb push`, a file manager or `scp` over
your trusted network. Keep the model in `$HOME` if possible; Android storage
providers can make mmap reads slow.

## Build on the phone with Termux

This path is supported by llama.cpp's own documentation but is not exercised by
this repository's CI. The Rust controller is built with the Android target.

```bash
pkg update
pkg install -y git cmake ninja clang rust python
git clone https://github.com/aj5649169-svg/poKet-station.git
cd poKet-station
./scripts/fetch-llama.sh
cmake -S native -B native/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPOCKETSTATION_LLAMA_PIN=6122b566b0a93aac37d1c25f107333c39dd96b8a
cmake --build native/build --target pocketstation-exec ggml-rpc-server -j2
cargo build --release -p pocketstation-cli
```

Use the binaries from `native/build/`, `native/build/bin/` and
`target/release/`. Do not set `GGML_NATIVE=ON` when cross-compiling; the CMake
project turns it off for Android cross-builds.

## Build on a Linux host with the NDK

```bash
export ANDROID_NDK="$HOME/android-ndk-r27c"
rustup target add aarch64-linux-android
./scripts/build-android.sh
```

The script builds `arm64-v8a` with Android API 28, checks each executable with
`readelf` (AArch64, `/system/bin/linker64`, no glibc-era dependencies), and
writes a `.tar.gz` plus SHA-256 to `dist/`. The package is statically linked
against the NDK C++ runtime, so it carries no extra shared C++ library.

Cross-compilation is not a runtime test.

## Model import

No model is bundled. Use a GGUF model whose license you have reviewed. Start
with a small model so a mistake does not exhaust the phone.

```bash
mkdir -p "$HOME/models"
# Copy a small .gguf you are licensed to use, for example over adb:
# adb push model.gguf /sdcard/Download/
cp /sdcard/Download/model.gguf "$HOME/models/model.gguf"
sha256sum "$HOME/models/model.gguf"
```

Record the model SHA-256, quantization, context and license in your notes.
`pocketstation plan` reads real GGUF metadata; `--ctx` must not exceed the
model's trained context length.

## Memory budgeting

Do not add installed RAM. On each phone, observe what is actually available,
then declare a conservative cap:

```bash
awk '/MemAvailable|MemTotal/ {print}' /proc/meminfo
```

Leave room for Android, Termux and the OS. The planner subtracts an explicit
per-worker reserve plus a scratch budget. A plan is an estimate and a request,
not proof of allocation.

## Two-phone demo (no root)

Use a private hotspot from the controller phone or a trusted router with client
isolation disabled. Find each worker's Wi-Fi address:

```bash
ip addr show wlan0 | grep 'inet '
```

On worker B and worker C:

```bash
export PATH="$HOME/pocketstation/pocketstation-android-arm64/bin:$PATH"
pocketstation worker --bind 0.0.0.0 --port 50052 --threads 2 --allow-trusted-lan
```

`--allow-trusted-lan` is mandatory for a non-loopback bind. The command prints
a warning because the RPC channel is unauthenticated.

On controller A, first check reachability, then plan, then run:

```bash
pocketstation status --worker 192.168.43.21:50052 --worker 192.168.43.22:50052

pocketstation plan --model "$HOME/models/model.gguf" --ctx 512 \
  --worker 192.168.43.21:50052=2GiB \
  --worker 192.168.43.22:50052=2GiB

pocketstation run --model "$HOME/models/model.gguf" --ctx 512 \
  --max-tokens 32 --prompt "Explain photosynthesis" \
  --worker 192.168.43.21:50052 \
  --worker 192.168.43.22:50052 \
  --allow-trusted-lan --allow-unverified-compute
```

The controller cannot read the phones' worker logs, so it reports
`allocation_verified_compute_not_observed`. To turn that into compute evidence,
keep each worker's terminal output and look for `GRAPH_COMPUTE` lines. Do not
claim compute participation without them.

## Three-phone demo

Add `--worker 192.168.43.23:50052` to `status`, `plan` and `run`, and launch a
third `pocketstation worker`. The planner supports up to 16 declared workers and
rejects plans with fewer layers than workers. Four phones follow the same
pattern. Model capacity must fit each phone's declared budget, not the sum of
installed RAM.

## Stop workers and clean up

`Ctrl+C` in each worker terminal stops that worker. The worker command replaces
itself with `ggml-rpc-server`, so there is no wrapper process left behind.
Confirm:

```bash
ps -A | grep ggml-rpc || true
```

If a worker is stuck, close its Termux session or use Android's app settings to
stop Termux. Do not use `kill -9` unless necessary.

## Battery, thermals and Android backgrounding

- Keep phones charging for long runs; inference is CPU-heavy.
- Expect thermal throttling and slower tokens as phones heat.
- Android may freeze or kill background Termux processes. Keep Termux in the
  foreground during a demo, disable battery optimisation for Termux if your OEM
  requires it, and acquire a wake lock with `termux-wake-lock` if available.
- Do not expect identical behaviour across OEMs or Android versions.
- Wi-Fi latency and power saving can dominate decode time. Capacity, not speed,
  is the first goal.

## Troubleshooting

| Symptom | Check |
|---|---|
| `worker ... did not become ready` | bind address, port, firewall, hotspot client isolation, worker log |
| `RPC worker ... did not answer or is incompatible` | worker running? both sides built from the same pin? TCP port correct? |
| `only N worker(s) reported nonzero model allocation` | reduce context or model size, raise declared capacity, check `/proc/meminfo` |
| `worker(s) never received GRAPH_COMPUTE` | worker crashed or RPC connection dropped; inspect worker log |
| `context N is outside ...` | lower `--ctx`; it must fit the GGUF's trained context |
| `unsupported types` in llama.cpp log | use an upstream-supported GGUF quantization; verify with a single-device baseline |
| `pocketstation-exec: ... cannot be verified` | rebuild with `scripts/build-backend.sh` or set `POCKETSTATION_BACKEND_DIR` |
| Very slow tokens | expected on Wi-Fi and small phones; check thermal state and thread count |

## Reporting a device run

Record: phone model, SoC, Android version, Termux version, package SHA-256,
model SHA-256 and quantization, context, token counts, per-worker allocation
and `GRAPH_COMPUTE` evidence, and whether the answer matched the baseline.
