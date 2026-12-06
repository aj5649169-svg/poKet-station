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
  array, never a concatenated shell string. SSH targets are validated as
  `USER@HOST[:PORT]` and passed as a single argv element, so they cannot inject
  SSH options.
- **Pinned SSH transport (opt-in)**: `pocketstation tunnel` starts the OpenSSH
  client with the strict options above and requires the fingerprint OpenSSH
  derives from the pinned `known_hosts` entry to equal the operator-supplied
  pin. It forwards only `127.0.0.1` to the worker's `127.0.0.1`. SSH
  authenticates and encrypts the transport; the RPC data plane stays
  unauthenticated.
- **Preflight admission**: before any weight transfer, `run` bounds each
  worker's shard from the split it will actually execute (ceiling share of
  per-block weights, proportional KV, scratch and reserve) and compares it with
  the free memory that worker reported. A shortfall fails the run; only an
  explicit `--skip-admission` records and proceeds.
- **Persistent session journal (opt-in)**: `run/benchmark --session-dir DIR`
  writes one `0600` JSON record per run into a `0700` directory. Records contain
  model identity, endpoints, cache-file name/size/mtime snapshots and output
  hashes, never prompt or response text. `sessions clean-cache` removes cache
  files that appeared during a session that never completed.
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

### 3. Pinned SSH tunnel (recommended for phones)

SSH authenticates the controller to each phone, encrypts the link, and keeps the
raw RPC listener on the phone's loopback interface. It does not authenticate the
RPC application protocol: a compromised phone account or a local process on the
phone can still send malicious RPC commands.

Prepare the worker phone (Termux):

```bash
pkg install -y openssh
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
# Paste the controller's public key as ONE line. Do not use ssh-copy-id: it
# trusts the host key on first use, which this project does not accept.
cat >> "$HOME/.ssh/authorized_keys"
chmod 600 "$HOME/.ssh/authorized_keys"
whoami                 # e.g. u0_a123
sshd                   # Termux sshd default port: 8022
```

Transfer the phone's **host** public key
(`$PREFIX/etc/ssh/ssh_host_ed25519_key.pub`) to the controller out of band, then
pin it there:

```bash
mkdir -p "$HOME/.ssh/pocketstation" && chmod 700 "$HOME/.ssh/pocketstation"
# Non-default SSH ports are stored as [host]:port.
printf '%s %s\n' '[192.168.43.21]:8022' 'ssh-ed25519 AAAA...' \
  >> "$HOME/.ssh/pocketstation/known_hosts"
chmod 600 "$HOME/.ssh/pocketstation/known_hosts"

# Compare this with `ssh-keygen -lf /path/to/ssh_host_ed25519_key.pub` on the
# phone; both must print the same SHA256: fingerprint.
ssh-keygen -lF '[192.168.43.21]:8022' -f "$HOME/.ssh/pocketstation/known_hosts"
```

Establish the tunnels. The command verifies the pinned key, probes the RPC
protocol through the tunnel and holds the forwarding until Ctrl+C:

```bash
pocketstation tunnel \
  --ssh u0_a123@192.168.43.21:8022 \
  --ssh-host-key 'SHA256:...' \
  --known-hosts "$HOME/.ssh/pocketstation/known_hosts" \
  --identity "$HOME/.ssh/id_ed25519" \
  --remote-port 50052
```

It prints `127.0.0.1:<local>` for each phone. `--probe-only` verifies and closes
the tunnels instead of holding them. The enforcement is in code: OpenSSH runs
with `-F /dev/null` (no user config can weaken this), `StrictHostKeyChecking=yes`,
`UserKnownHostsFile=<that file>`, `GlobalKnownHostsFile=/dev/null`,
`BatchMode=yes`, `PasswordAuthentication=no`, `ControlMaster=no`,
`PermitLocalCommand=no`, no agent/X11 forwarding, and a
`127.0.0.1:<local>:127.0.0.1:<remote>` forward. An unknown host, a missing pin or
a different key fails before any RPC byte is forwarded. There is no trust on
first use.

For a second phone, repeat `--ssh` and add the matching `--ssh-host-key` in the
same order. Start every worker bound to **loopback** (no `--allow-trusted-lan`):

```bash
pocketstation worker --bind 127.0.0.1 --port 50052 --threads 2
```

Then run the controller against the printed loopback endpoints; they are
loopback, so no trusted-LAN flag is required:

```bash
pocketstation status --worker 127.0.0.1:15052 --worker 127.0.0.1:15053
pocketstation run --model "$HOME/models/model.gguf" --ctx 512 \
  --prompt "Explain photosynthesis" --max-tokens 32 \
  --worker 127.0.0.1:15052 --worker 127.0.0.1:15053 \
  --allow-unverified-compute
```

Operational requirements:

- Compare fingerprints out of band; never use `ssh-copy-id`,
  `StrictHostKeyChecking=no` or `accept-new`.
- Use key authentication only. Batch mode refuses password prompts, and an
  identity file that is group or world accessible is rejected.
- Keep `-L` bound to loopback (the default). Do not enable `GatewayPorts`.
- The tunnel protects transit, not the RPC endpoint. Anyone with access to the
  phone account or its loopback can still attack the worker.
- `status` performs a read-only HELLO and device-memory probe, so it verifies
  protocol compatibility and coarse capacity through the tunnel. It does not
  authenticate the peer or prove inference capability.

Verified on the development host: a pin mismatch, a missing pin and a
port-qualified host lookup are refused before connecting, and an unreachable
pinned host fails within the bound. A **successful** tunnel and every phone run
are `NOT RUN`: the host has no sshd and no phone. See `docs/verification.md`.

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
- The session journal makes restart cleanup conservative, not the cache safe:
  a file that existed before an interrupted session and was not modified is kept
  on the assumption that it was complete. The journal is not signed and does not
  protect the cache contents.
- Admission is a preflight estimate from probe-reported free memory. The
  backend can still fail to allocate, and effective allocation can differ from
  the request.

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

## Resident executor protocol

`pocketstation resident` keeps one executor process alive and frames requests on
its stdin. The protocol is a local framing boundary, not a security control:

- The controller is the only intended writer. Frames are length-bounded
  (4 MiB line, 1 MiB decoded prompt, 4096 tokens) and a malformed frame is
  answered with `ERR` and counted; 32 malformed frames end the process.
  Protocol version 2 added backend identity and the prefix-reuse negotiation;
  a peer that reports version 1 is rejected before any request is served.
- Opt-in prefix reuse keeps the token IDs the executor evaluated in memory for
  the session's lifetime. They leave with the process and are never written to
  disk, sent to a worker or logged; `RESET`, failures and session teardown
  clear the history together with the KV cache. The controller validates the
  reported accounting (`reused + evaluated == prompt_tokens`,
  `reused <= matched <= prompt_tokens`) and a fixed reason token, so a buggy or
  hostile executor cannot report arbitrary text or impossible savings.
- Base64 is transport encoding, not authentication; it provides no integrity or
  secrecy guarantee.
- Request IDs are random 128-bit values echoed back so a reply cannot be
  attributed to the wrong request, in the same sense as the session ID above.
- The executor never invokes a shell, never opens a network listener, and
  inherits no credentials. Its only inputs are the pinned backend paths, the
  model path and the framed commands.
- Cancellation, worker loss, a stale frame or a timeout kills the executor
  rather than returning partial output; a new session always loads a new
  process.
- The RPC data plane used by resident sessions is the same unauthenticated,
  unencrypted channel described above; resident mode does not change its trust
  model.

## Android SDK transport and pairing

The Android library never exposes the raw RPC protocol. `ps_worker_start` in
`native/engine_abi.cpp` rejects any endpoint whose host is not literally
`127.0.0.1`; the only LAN-facing listener is the Kotlin secure transport.

Pairing and channel controls:

- Ephemeral ECDH P-256 on both sides; the transcript is SHA-256 of the exact
  client and server hello bytes. No long-term identity key is used.
- Interactive pairing derives a six-digit SAS from
  HMAC-SHA256(shared, "PS1 sas" || transcript). The controller and worker show
  the same value and each requires a local confirmation. The worker accepts
  pairing only inside an explicit window (15 s..10 min), and rejects the mode
  entirely otherwise.
- The PSK is HKDF-SHA256(shared, transcript, "PS1 pairing psk v1") and is stored
  wrapped by an AES-256-GCM key in the Android Keystore. If the Keystore entry
  is lost, the stored pairing is discarded and the user pairs again.
- Connection authentication is HMAC-SHA256(PSK, "PS1 client auth" || transcript)
  followed by the complementary server MAC. A wrong PSK, an unknown device or a
  modified transcript is rejected before any data frame is accepted.
- Session keys are HKDF-SHA256(shared, transcript, "PS1 session v1", 64), split
  per direction. Frames are AES-256-GCM with a 12-byte nonce built from the
  direction byte and a 64-bit counter, and the ciphertext length as AAD. A
  replayed, reordered, truncated or modified frame fails authentication and
  closes the channel.
- Eight failed authentication attempts in a minute stop new connections for the
  rest of the window. Pairing has a single pending slot; a second request is
  rejected.
- Prompts, completions, PSKs and Keystore material never enter diagnostics,
  notifications or logcat. Error strings are truncated to 300 characters.

Residual risks: discovery advertises the device name, a random device id and the
transport port in cleartext on the LAN; an active attacker can block or spoof
service records (the manual address path and the SAS confirmation are the
recovery). A compromised app process can read the unwrapped PSK, because the
Keystore protects data at rest, not a running process. Android 15's six-hour
`dataSync` foreground-service limit can stop a long worker; the app must surface
that instead of claiming uninterrupted service.

## Remote probe and cache ownership

- `pocketstation remote` refuses to probe unless SSH verified a caller-supplied
  SHA-256 host key against a caller-supplied `known_hosts` file with strict
  checking. The refusal happens before any connection attempt. This
  authenticates the SSH server and encrypts the transport; the RPC protocol
  behind it is still unauthenticated, and the evidence label says so.
- Cache cleanup takes an exclusive lock file inside the cache root. The lock
  records PID and process start ticks, so a recycled PID does not inherit
  ownership and a crashed controller's lock is recovered. This is advisory
  between Pocket Station processes, not a security boundary against another
  local user who can already write the cache directory.
- `--cache-live-quota` deletes only regular 16-hex cache files, never symlinks
  or unrelated entries. It is best effort against a writer that does not
  cooperate.
