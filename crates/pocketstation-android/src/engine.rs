//! Engine abstraction shared by the Android bridge and the host tests.
//!
//! The trait keeps session lifecycle, cancellation, event queuing and error
//! mapping testable on a machine without llama.cpp. The Android build supplies
//! an implementation that calls the narrow C ABI in `native/engine_abi.h`;
//! host builds use a fake and never link the native engine.

use std::sync::Arc;

use crate::session::Control;

/// Point-in-time capacity and placement evidence reported by the backend.
#[derive(Debug, Clone, Default)]
pub struct EngineInfo {
    pub model_bytes: u64,
    pub params: u64,
    pub context: u32,
    pub reuse_active: bool,
    pub load_ms: f64,
    /// Device label -> bytes the loader reported allocating there.
    pub allocations: Vec<(String, u64)>,
    /// Device label -> layers the loader reported assigning there.
    pub layers: Vec<(String, usize)>,
}

#[derive(Debug, Clone, Default)]
pub struct GenMetrics {
    pub prompt_tokens: u32,
    pub output_tokens: u32,
    pub ttft_us: u64,
    pub total_us: u64,
    pub prefill_us: u64,
    pub matched_prefix: u32,
    pub reused_prefix: u32,
    pub evaluated_prompt: u32,
    pub reuse_reason: String,
}

#[derive(Debug, Clone, Default)]
pub struct GenOutcome {
    pub metrics: GenMetrics,
    /// The caller's cancellation flag or the sink stopped generation. The
    /// partial metrics describe work that actually happened.
    pub cancelled: bool,
}

#[derive(Debug, Clone)]
pub struct EngineError {
    /// One of the engine EXIT_* classes where applicable, else -1.
    pub code: i32,
    pub message: String,
}

impl EngineError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            code: -1,
            message: message.into(),
        }
    }

    pub fn with_code(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

/// Incremental token sink. Returning `false` cancels generation. The bound is
/// `'static` so the native bridge can hold a plain pointer to the trait object
/// without erasing a lifetime; the session passes an owned `Arc` closure.
pub type TokenCallback = dyn FnMut(&[u8]) -> bool + 'static;

/// One loaded model and context. Not `Sync`: the owning session thread is the
/// only caller.
pub trait Engine: Send {
    fn generate(
        &mut self,
        prompt: &[u8],
        max_tokens: u32,
        sink: &mut TokenCallback,
    ) -> Result<GenOutcome, EngineError>;

    /// Drop KV memory and the evaluated history; weights stay resident.
    fn reset(&mut self);

    fn info(&self) -> EngineInfo;
}

/// Creates the engine and loads the model. Called on the session thread, so a
/// multi-second load never blocks the caller of `session_create`.
pub trait EngineFactory: Send + 'static {
    fn create(
        &self,
        config: &crate::session::SessionConfig,
        control: Arc<Control>,
    ) -> Result<Box<dyn Engine>, EngineError>;
}
