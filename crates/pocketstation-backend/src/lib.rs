//! Process adapter for the pinned llama.cpp RPC backend.
//!
//! The Rust control plane never speaks the raw RPC data plane itself. It
//! launches or connects to `ggml-rpc-server`, runs the native executor and
//! validates evidence from both processes.

pub mod cache;
pub mod executor;
pub mod hostinfo;
pub mod journal;
pub mod network;
pub mod paths;
pub mod process;
pub mod remote;
pub mod resident;
pub mod rpc_probe;
pub mod session;
pub mod tunnel;

pub use executor::{
    escape_bytes, run_inference, DeviceReport, ExecutorMetric, ExecutorOutput, InferenceRequest,
    PhaseRecord, RpcSetup, WorkerIdentity,
};
pub use journal::{
    clean_incomplete_cache, snapshot_cache, CacheSnapshot, SessionJournal, SessionRecord,
};
pub use network::{ProxySnapshot, ProxyStats, RpcProxy, RpcProxySet};
pub use paths::{
    manifest_for_paths, sha256_file, BackendError, BackendManifest, BackendPaths,
    EXPECTED_LLAMA_PIN, EXPECTED_LLAMA_TAG,
};
pub use process::{spawn_worker, SpawnedWorker, WorkerCache, WorkerSet};
pub use rpc_probe::{
    probe_rpc, RpcCapabilities, RpcDevice, RpcProbeError, RPC_PROTO_MAJOR, RPC_PROTO_MINOR,
    RPC_PROTO_PATCH,
};
pub use session::new_session_id;
pub use tunnel::{
    ssh_command, validate_fingerprint, SshTarget, SshTunnel, TunnelError, TunnelEvidence,
    TunnelOptions,
};
