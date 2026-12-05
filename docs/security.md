# Security and privacy

## Summary

Pocket Station is a trusted-LAN experiment. The raw llama.cpp RPC data plane is
**unauthenticated and unencrypted**, and upstream explicitly says not to expose
the RPC server to an open network. The Rust control plane verifies local binary
hashes and backend identity; it does not authenticate peers, encrypt traffic, or
make the RPC protocol safe against a malicious client.

The pin is now llama.cpp `b12658`
(`03813c56e47f6cd7a9b9bc2ad8edcebed88ce342`), which contains fixes for the
published RPC memory-safety issues described below. That reduces known
memory-corruption risk; it does not add authentication, authorization or
transport encryption.

## Advisories and pinned status

| Advisory / CVE | Affected range | Fixed | Pinned status |
|---|---|---|---|
| `GHSA-j8rj-fmpv-wcxw` / CVE-2026-34159: `GRAPH_COMPUTE` `buffer=0` bypass in `deserialize_tensor()` | `<= b7991` according to the GHSA (CVE record: `< b8492`) | `b8492` | Not affected by this issue at `b12658`; `graph_compute()` now rejects a tensor with a data pointer but no buffer |
| CVE-2026-137567: out-of-bounds write via `RPC_CMD_COPY_TENSOR` with a zero-element destination | `b11450` through `b12657` | `b12658` | **The previous pin `b12249` was affected.** `b12658` validates the destination region in `copy_tensor()` before copying |

Evidence in the pinned checkout:

- `vendor/llama.cpp/ggml/src/ggml-rpc/ggml-rpc.cpp` — `graph_compute()` rejects
  `result->buffer == nullptr && result->data != nullptr` before creating nodes.
- The same file's `copy_tensor()` requires a valid source buffer and calls
  `rpc_check_region()` on the destination for the full source length.
- Upstream `SECURITY.md` still says: do not use the RPC backend in an untrusted
  environment, and encrypt data sent over the network.

These checks are not a substitute for network isolation. A future advisory or a
different RPC command may still be exploitable by any TCP peer. Do not describe
the pinned server as hardened or authenticated.

## Threat model

| Assets | Threats |
|---|---|
| Worker process memory and host | A reachable RPC client sends crafted graph/tensor/copy messages (past advisories show this class is real) |
| Prompts, activations and model data | A network observer on the LAN; there is no RPC transport encryption |
| Controller/worker binaries | Supply-chain substitution, accidental version mismatch, stale Android package |
| Local files | Unexpected model paths, shell injection through endpoint strings |
| Availability | Worker crash, disconnect, cancellation, unbounded logs or hangs |

## Controls actually implemented

- **Loopback default** for `pocketstation worker` and spawned host workers.
- **Explicit non-loopback acknowledgement**: `--allow-trusted-lan` on `worker`
  and `run`; otherwise the command refuses.
- **Strict endpoint parsing**: only `HOST:PORT` (bracketed IPv6 allowed), no URL
  schemes, paths, credentials, whitespace, control characters or port 0;
  duplicate targets are rejected.
- **Read-only capability probe**: `status` and `run` send the pinned RPC `HELLO`,
  `DEVICE_COUNT` and `GET_DEVICE_MEMORY` messages with one bounded deadline and
  exact response-size checks before inference. This verifies protocol
  compatibility and coarse device capacity only. It does not authenticate the
  worker, prove inference capability or protect later RPC commands.
- **Session correlation**: each invocation gets a 128-bit random session ID that
  is recorded in the report, exported to the executor and echoed in its metric.
  A mismatched metric is rejected. The ID is not a secret or an authentication
  token.
- **No shell invocation**: workers and the executor are spawned with an argv
  array, never a concatenated shell string.
- **Loopback-only measurement relay**: `--measure-network` binds an ephemeral
  `127.0.0.1` listener per worker and forwards to the configured endpoint. It
  is byte-transparent, does not parse protocol messages, and does not
  authenticate or encrypt the RPC data plane. It is a diagnostic, not a
  security boundary.
- **No remote paths or commands in RPC**: the worker accepts a bind address and
  port only; the executor takes a local model path from the controller.
- **Bounded control plane**: at most 16 planned workers, a bounded readiness
  wait, inference deadline, bounded metadata counts/strings/arrays, checked
  arithmetic and no automatic retry.
- **Bounded pipe capture**: executor stdout/stderr are drained but retained only
  up to 16 MiB per stream; crossing the limit fails the run rather than growing
  controller memory without bound.
- **Worker-loss detection**: spawned worker identities (PID plus procfs start
  time) are checked during inference; if one exits, becomes a zombie or the PID
  is reused, the executor is killed and the run fails with `worker process <pid>
  exited during inference`. No partial output is reported as success.
- **Cancellation**: Ctrl+C sets a cancellation flag checked by the executor
  poll loop; the executor is killed, pipes are drained, and spawned workers are
  terminated. A second Ctrl+C still terminates the process.
- **Pin and hash verification**: the executor's llama.cpp pin and both native
  binaries are checked against `backend-manifest.json` before a run. The
  executor's `POCKETSTATION_METRIC` pin must also match the controller's
  expected pin. The escape hatch is explicit: `--allow-unverified-backend`
  (development only).
- **Process lifetime**: spawned workers are terminated on drop and receive a
  best-effort parent-death signal so controller death does not leave them
  listening.
- **No telemetry, cloud calls, discovery or automatic reporting.**
- **No prompt/response persistence by default.** Reports contain prompt length
  and SHA-256, not prompt text. Worker debug logs contain tensor/graph metadata,
  not prompt text. Temporary worker logs remain on disk until the operator
  removes them.

## Deployment modes

### 1. Loopback development (default)

Both workers and the controller run on one host and use `127.0.0.1`. Raw RPC is
reachable only by local processes. The hash check protects against accidental
binary mismatch, not a local attacker.

### 2. Isolated trusted LAN (explicit risk)

Use a dedicated hotspot or isolated VLAN with client isolation disabled, no
internet route and no router port forwarding. Bind workers with
`--allow-trusted-lan`. This is **reachability control, not cryptographic
security**: anyone who can reach the port can send RPC commands.

### 3. SSH tunnel (recommended for phones)

An SSH tunnel authenticates the controller to each phone's SSH server, encrypts
the link, and keeps the raw RPC listener on the phone's loopback interface. It
does not authenticate the RPC application protocol, so a compromised phone
account or a local process on the phone can still send malicious RPC commands.

On each worker phone (Termux):

```bash
pkg install -y openssh
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
# Paste the controller's public key into authorized_keys:
cat >> "$HOME/.ssh/authorized_keys"
chmod 600 "$HOME/.ssh/authorized_keys"
whoami                 # e.g. u0_a123
sshd                   # Termux sshd default port: 8022
```

On the controller phone:

```bash
pkg install -y openssh
ssh-keygen -t ed25519 -C pocketstation   # if you do not already have a key
ssh-copy-id -p 8022 u0_a123@192.168.43.21

# Verify the host key fingerprint out of band before trusting it.
ssh -p 8022 u0_a123@192.168.43.21 \
  'ssh-keygen -lf "$PREFIX/etc/ssh/ssh_host_ed25519_key.pub"'

# Forward a local port to the worker's loopback RPC port.
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
  -L 15052:127.0.0.1:50052 -p 8022 u0_a123@192.168.43.21
```

For three phones, open a second tunnel on another local port:

```bash
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
  -L 15053:127.0.0.1:50052 -p 8022 u0_a456@192.168.43.22
```

Start each worker bound to **loopback** (no `--allow-trusted-lan`):

```bash
pocketstation worker --bind 127.0.0.1 --port 50052 --threads 2
```

Then run the controller against the local tunnel endpoints; they are loopback,
so no trusted-LAN flag is required:

```bash
pocketstation status --worker 127.0.0.1:15052 --worker 127.0.0.1:15053
pocketstation run --model "$HOME/models/model.gguf" --ctx 512 \
  --prompt "Explain photosynthesis" --max-tokens 32 \
  --worker 127.0.0.1:15052 --worker 127.0.0.1:15053 \
  --allow-unverified-compute
```

Operational requirements:

- Verify fingerprints out of band; do not accept an unknown host key blindly.
- Prefer key authentication; do not enable password authentication on a shared
  network.
- Keep `-L` bound to loopback (the default). Do not enable `GatewayPorts`.
- The tunnel protects transit, not the RPC endpoint. Anyone with access to the
  phone account or its loopback can still attack the worker.
- `status` performs a read-only HELLO and device-memory probe, so it verifies
  protocol compatibility and coarse capacity through the tunnel. It does not
  authenticate the peer or prove inference capability.

## What is not protected

- RPC commands and activations are visible inside the tunnel endpoints and to
  anyone who can reach the raw port.
- A malicious LAN peer can impersonate a worker, read model data, crash the
  controller, or exploit an unknown RPC defect.
- The Rust manifest check protects against accidental mismatch, not a local
  attacker who can replace binaries and the manifest.
- Model licenses, prompt confidentiality and legal compliance remain the
  operator's responsibility.
- Android background execution, battery optimizations and OEM process killing
  are outside this threat model.
- The opt-in upstream tensor cache is not encrypted or authenticated. Its
  filename is a 64-bit FNV hash, not a cryptographic checksum, and writes are
  not atomic. Treat the cache directory as private model storage and clear it
  after an interrupted run.

## Operational guidance

1. Prefer loopback for development and SSH tunnels for phone runs.
2. If using a trusted LAN directly, use a dedicated hotspot or isolated VLAN
   with no internet route and no port forwarding.
3. Verify every worker address manually; there is no discovery.
4. Keep the Termux session in the foreground; stop workers with Ctrl+C and
   confirm with `ps -A | grep ggml-rpc`.
5. Do not log prompts into issue reports; the CLI reports hashes and lengths.
6. Rebuild and re-verify after changing the llama.cpp pin. Do not assume a later
   tag fixes a security issue without reading the code and the advisory.
