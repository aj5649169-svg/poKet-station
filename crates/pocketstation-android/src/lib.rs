//! Embeddable Android SDK for Pocket Station.
//!
//! This crate is the Rust half of the Android library. It owns session
//! lifecycle, cancellation, event framing, capacity planning and cache
//! maintenance, and it calls the narrow C ABI in `native/engine_abi.h` for the
//! model and the in-process RPC worker. The Kotlin half owns Android
//! lifecycle, discovery, pairing, the encrypted transport and the foreground
//! service.
//!
//! Layout:
//! * `session` — one resident model, one generation at a time, typed events.
//! * `engine` — engine abstraction; `ffi` is the Android implementation.
//! * `inspect` — GGUF metadata and admission planning, reused from core.
//! * `worker` — in-process loopback RPC worker and cache maintenance.
//! * `capi` — the stable C ABI used by the JNI bridge.

pub mod base64;
pub mod capi;
pub mod engine;
pub mod events;
#[cfg(target_os = "android")]
pub mod ffi;
pub mod inspect;
pub mod session;
pub mod worker;

pub use events::{
    Event, KIND_CANCELLED, KIND_DONE, KIND_ERROR, KIND_LOAD_FAILED, KIND_READY, KIND_TOKEN,
};
pub use session::{
    Poll, Session, SessionConfig, SessionError, STATE_CLOSED, STATE_FAILED, STATE_GENERATING,
    STATE_LOADING, STATE_READY,
};

/// Version of the C ABI and the Kotlin/JNI contract.
pub const ABI_VERSION: i32 = capi::ABI_VERSION;
