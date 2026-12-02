---
name: network-security
description: Constrain distributed inference networking and preserve local privacy.
---
# Network and security
1. Read actual pinned RPC security warnings. Loopback default; explicit isolated trusted LAN mode or verified authenticated encrypted transport. Do not confuse control-plane auth with data-plane protection.
2. No cloud, telemetry, public endpoints, port forwarding or automatic remote command execution.
3. Bound message lengths, deadlines, retries, process lifetimes and allocations. Validate endpoints and peer capabilities. Do not trust arbitrary paths or memory claims.
4. Cancel and clean up on disconnect or protocol failure. Do not silently replay or fabricate responses.
5. Avoid storing prompts or secrets by default. Document residual risks and security non-goals; never advertise unverified encryption or isolation.
