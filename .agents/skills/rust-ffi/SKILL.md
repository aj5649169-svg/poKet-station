---
name: rust-ffi
description: Implement safe Rust orchestration and a maintainable native inference boundary.
---
# Rust and native backend
1. Use Rust for control plane, planning, bounded I/O, errors, metrics and lifecycle. Reuse native inference kernels rather than rewrite math.
2. Begin with a small process-based backend adapter. Model capabilities and effective placement explicitly. Pass argv safely, not concatenated shell strings.
3. Minimize dependencies and unsafe blocks. Pin Cargo.lock and upstream commits. Test cleanup, partial startup failure and cancellation.
4. Only add a C ABI/FFI when needed: explicit ownership, buffer lengths, ABI version, lifetimes, callbacks, thread safety and error conventions. No unwinding across C boundaries.
5. Record real backend limitations and keep the future app integration boundary independent of current CLI.
