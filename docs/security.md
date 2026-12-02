# Security and privacy

## Summary

Pocket Station is a trusted-LAN experiment. The raw llama.cpp RPC data plane is
**unauthenticated, unencrypted and unsafe on an untrusted network**. The Rust
control plane verifies local binary hashes; it does not authenticate peers,
encrypt traffic, or make the RPC protocol safe.

## Upstream advisory

llama.cpp advisory `GHSA-j8rj-fmpv-wcxw` describes an unauthenticated
remote-code-execution path through `GRAPH_COMPUTE` with `buffer = 0` in the RPC
deserializer: crafted messages can read and write process memory, and combined
with pointer leaks can bypass ASLR. The advisory lists affected versions
`<= b7991` and no patched versions.

The pinned revision is later (`b12249`), but the relevant code in
`ggml/src/ggml-rpc/ggml-rpc.cpp` still assigns `result->data` unconditionally
after only validating the buffer when `result->buffer` is non-null. Pocket
Station therefore treats the pinned RPC channel as **untrusted-input unsafe**
and does not claim the advisory is fixed.

Consequences:

- Bind workers to loopback by default.
- A non-loopback bind requires `--allow-trusted-lan` and prints a warning.
- Do not port-forward the RPC port, expose it on public Wi-Fi, or use it across
  an untrusted network.
- A private hotspot is not cryptographic security; it only limits reachability.
- An SSH tunnel or VPN would protect the transport only if correctly configured
  end to end. This repository does not configure or verify one.

## Threat model

| Assets | Threats |
|---|---|
| Worker process memory and host | Malicious RPC client sends crafted graph/tensor messages (the advisory class), causes crashes or code execution |
| Prompts and model data | Network observer on the LAN; no transport encryption |
| Controller/worker binaries | Supply-chain substitution or accidental version mismatch |
| Local files | Unexpected model paths, shell injection through endpoint strings |

## Controls actually implemented

- **Loopback default** for `pocketstation worker` and spawned host workers.
- **Explicit non-loopback acknowledgement**: `--allow-trusted-lan` on `worker`
  and `run`; otherwise the command refuses.
- **Strict endpoint parsing**: only `HOST:PORT` (with bracketed IPv6), no URL
  schemes, paths, credentials, whitespace, control characters or port 0;
  duplicate targets are rejected.
- **No shell invocation**: workers and the executor are spawned with an argv
  array, never a concatenated shell string.
- **No remote paths or commands in RPC**: the worker accepts a bind address and
  port only; the executor takes a local model path from the controller.
- **Bounded control plane**: at most 16 workers, bounded readiness wait,
  inference deadlines, bounded metadata lengths, checked arithmetic, bounded
  retry-free behavior.
- **Pin and hash verification**: the executor's llama.cpp pin and both native
  binaries are checked against `backend-manifest.json` before a run. The escape
  hatch is explicit: `--allow-unverified-backend` (development only).
- **Process lifetime**: spawned workers are terminated on drop and receive a
  best-effort parent-death signal so Ctrl+C does not leave them listening.
- **No telemetry, cloud calls, discovery or automatic reporting.**
- **No prompt/response persistence by default.** Reports contain prompt length
  and SHA-256, not prompt text. Worker debug logs contain tensor/graph metadata,
  not prompt text. Temporary worker logs remain on disk until the operator
  removes them.

## What is not protected

- RPC commands and activations are visible to anyone who can reach the port.
- A malicious LAN peer can impersonate a worker, read model data, crash the
  controller, or exploit the upstream memory-safety advisory.
- The Rust manifest check protects against accidental mismatch, not a local
  attacker who can replace binaries and the manifest.
- Model licenses, prompt confidentiality and legal compliance remain the
  operator's responsibility.
- Android background execution, battery optimizations and OEM process killing
  are outside this threat model.

## Operational guidance

1. Prefer loopback for development.
2. For phones, use a dedicated hotspot or an isolated VLAN with client
   isolation disabled and no route to the internet.
3. Verify every worker address manually; there is no discovery.
4. Keep the Termux session in the foreground; stop workers with Ctrl+C and
   confirm with `ps -A | grep ggml-rpc`.
5. Do not log prompts into issue reports; the CLI reports hashes and lengths.
6. Rebuild and re-verify after changing the llama.cpp pin. Do not assume a later
   tag fixes a security issue without reading the code.
