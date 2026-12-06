//! Android-only bindings to `native/engine_abi.h` and the concrete engine.
//!
//! Every call is validated in C (null pointers, sizes, loopback endpoints) and
//! again here where a Rust type can express the check. No C++ type, exception
//! or allocation ownership crosses this boundary.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::Arc;

use pocketstation_core::metrics::parse_backend_evidence;

use crate::engine::{Engine, EngineError, EngineFactory, EngineInfo, GenMetrics, GenOutcome};
use crate::session::{Control, SessionConfig};

pub const ABI_VERSION: i32 = 1;
pub const GEN_REASON_MAX: usize = 32;
const LOG_CAPACITY: usize = 2 * 1024 * 1024;

#[repr(C)]
pub struct PsEngine {
    _private: [u8; 0],
}

#[repr(C)]
pub struct PsEngineConfig {
    pub model_path: *const c_char,
    pub ctx: i32,
    pub threads: i32,
    pub rpc_endpoints: *const *const c_char,
    pub rpc_count: usize,
    pub tensor_split: *const f32,
    pub tensor_split_count: usize,
    pub baseline: i32,
    pub reuse_prefix: i32,
    pub reuse_fault_rollback: i32,
    pub phase_origin_us: i64,
    pub cancel_fn: Option<extern "C" fn(*mut c_void) -> i32>,
    pub cancel_user: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PsGenResult {
    pub prompt_tokens: i32,
    pub output_tokens: i32,
    pub ttft_us: i64,
    pub total_us: i64,
    pub prefill_us: i64,
    pub matched_prefix: i32,
    pub reused_prefix: i32,
    pub evaluated_prompt: i32,
    pub cancelled: i32,
    pub reuse_reason: [c_char; GEN_REASON_MAX],
}

impl Default for PsGenResult {
    fn default() -> Self {
        Self {
            prompt_tokens: 0,
            output_tokens: 0,
            ttft_us: 0,
            total_us: 0,
            prefill_us: 0,
            matched_prefix: 0,
            reused_prefix: 0,
            evaluated_prompt: 0,
            cancelled: 0,
            reuse_reason: [0; GEN_REASON_MAX],
        }
    }
}

extern "C" {
    pub fn ps_worker_start(
        endpoint: *const c_char,
        cache_dir: *const c_char,
        threads: i32,
        timeout_ms: i32,
        error: *mut c_char,
        error_len: usize,
    ) -> i32;
    pub fn ps_worker_endpoint(output: *mut c_char, capacity: usize) -> usize;

    fn ps_engine_create(
        config: *const PsEngineConfig,
        error: *mut c_char,
        error_len: usize,
    ) -> *mut PsEngine;
    fn ps_engine_generate(
        engine: *mut PsEngine,
        prompt: *const c_char,
        prompt_len: usize,
        max_tokens: i32,
        sink: Option<extern "C" fn(*mut c_void, *const c_char, usize, i32) -> c_int>,
        sink_user: *mut c_void,
        result: *mut PsGenResult,
        exit_class: *mut i32,
        error: *mut c_char,
        error_len: usize,
    ) -> i32;
    fn ps_engine_reset(engine: *mut PsEngine);
    fn ps_engine_destroy(engine: *mut PsEngine);
    fn ps_engine_reuse_active(engine: *const PsEngine) -> i32;
    fn ps_engine_model_bytes(engine: *const PsEngine) -> u64;
    fn ps_engine_model_params(engine: *const PsEngine) -> u64;
    fn ps_engine_context_size(engine: *const PsEngine) -> u32;
    fn ps_engine_load_ms(engine: *const PsEngine) -> f64;
    fn ps_engine_take_log(engine: *mut PsEngine, output: *mut c_char, capacity: usize) -> usize;
}

extern "C" fn cancel_callback(user: *mut c_void) -> c_int {
    if user.is_null() {
        return 0;
    }
    // SAFETY: `user` is the `Arc::into_raw` pointer stored by `FfiEngine` for
    // the engine's whole lifetime.
    let control = unsafe { &*(user as *const Control) };
    if control.closed() || control.cancel_requested() {
        1
    } else {
        0
    }
}

extern "C" fn token_trampoline(
    user: *mut c_void,
    data: *const c_char,
    length: usize,
    _index: i32,
) -> c_int {
    if user.is_null() || data.is_null() || length == 0 {
        return 0;
    }
    // SAFETY: `user` points at the `&mut TokenCallback` created in
    // `FfiEngine::generate`; it is valid for the duration of that call.
    let sink = unsafe { &mut *(user as *mut &mut crate::engine::TokenCallback) };
    let bytes = unsafe { std::slice::from_raw_parts(data as *const u8, length) };
    // A panic must never unwind into C++.
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sink(bytes))) {
        Ok(continue_generation) => c_int::from(continue_generation),
        Err(_) => 0,
    }
}

pub struct FfiEngine {
    engine: *mut PsEngine,
    info: EngineInfo,
    cancel_user: *mut c_void,
}

// SAFETY: the engine is only touched by the session thread that owns this
// value. The raw pointers are unique to this instance.
unsafe impl Send for FfiEngine {}

impl Drop for FfiEngine {
    fn drop(&mut self) {
        unsafe {
            ps_engine_destroy(self.engine);
            if !self.cancel_user.is_null() {
                drop(Arc::from_raw(self.cancel_user as *const Control));
                self.cancel_user = std::ptr::null_mut();
            }
        }
    }
}

impl Engine for FfiEngine {
    fn generate(
        &mut self,
        prompt: &[u8],
        max_tokens: u32,
        sink: &mut crate::engine::TokenCallback,
    ) -> Result<GenOutcome, EngineError> {
        let max_tokens = i32::try_from(max_tokens)
            .map_err(|_| EngineError::new("max tokens are out of range"))?;
        let mut result = PsGenResult::default();
        let mut exit_class: i32 = 0;
        let mut error = vec![0u8; 512];
        let mut sink_ref: &mut crate::engine::TokenCallback = sink;
        let sink_user = (&mut sink_ref) as *mut &mut crate::engine::TokenCallback as *mut c_void;
        let code = unsafe {
            ps_engine_generate(
                self.engine,
                prompt.as_ptr() as *const c_char,
                prompt.len(),
                max_tokens,
                Some(token_trampoline),
                sink_user,
                &mut result,
                &mut exit_class,
                error.as_mut_ptr() as *mut c_char,
                error.len(),
            )
        };
        if code != 0 {
            return Err(EngineError::with_code(exit_class, read_buffer(&error)));
        }
        Ok(GenOutcome {
            metrics: GenMetrics {
                prompt_tokens: result.prompt_tokens.max(0) as u32,
                output_tokens: result.output_tokens.max(0) as u32,
                ttft_us: result.ttft_us.max(0) as u64,
                total_us: result.total_us.max(0) as u64,
                prefill_us: result.prefill_us.max(0) as u64,
                matched_prefix: result.matched_prefix.max(0) as u32,
                reused_prefix: result.reused_prefix.max(0) as u32,
                evaluated_prompt: result.evaluated_prompt.max(0) as u32,
                reuse_reason: unsafe { CStr::from_ptr(result.reuse_reason.as_ptr()) }
                    .to_string_lossy()
                    .into_owned(),
            },
            cancelled: result.cancelled != 0,
        })
    }

    fn reset(&mut self) {
        unsafe { ps_engine_reset(self.engine) }
    }

    fn info(&self) -> EngineInfo {
        self.info.clone()
    }
}

fn read_buffer(buffer: &[u8]) -> String {
    let end = buffer
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(buffer.len());
    let message = String::from_utf8_lossy(&buffer[..end]).trim().to_owned();
    if message.is_empty() {
        "native engine failed".to_owned()
    } else {
        message
    }
}

pub struct FfiEngineFactory;

impl EngineFactory for FfiEngineFactory {
    fn create(
        &self,
        config: &SessionConfig,
        control: Arc<Control>,
    ) -> Result<Box<dyn Engine>, EngineError> {
        let model = CString::new(config.model.as_str())
            .map_err(|_| EngineError::new("model path contains a NUL byte"))?;
        let endpoints: Vec<CString> = config
            .endpoints
            .iter()
            .map(|endpoint| {
                CString::new(endpoint.as_str())
                    .map_err(|_| EngineError::new("worker endpoint contains a NUL byte"))
            })
            .collect::<Result<_, _>>()?;
        let endpoint_ptrs: Vec<*const c_char> =
            endpoints.iter().map(|value| value.as_ptr()).collect();

        let cancel_user = Arc::into_raw(control) as *mut c_void;
        let engine_config = PsEngineConfig {
            model_path: model.as_ptr(),
            ctx: i32::try_from(config.ctx)
                .map_err(|_| EngineError::new("context size is out of range"))?,
            threads: i32::try_from(config.threads)
                .map_err(|_| EngineError::new("thread count is out of range"))?,
            rpc_endpoints: if endpoint_ptrs.is_empty() {
                std::ptr::null()
            } else {
                endpoint_ptrs.as_ptr()
            },
            rpc_count: endpoint_ptrs.len(),
            tensor_split: if config.tensor_split.is_empty() {
                std::ptr::null()
            } else {
                config.tensor_split.as_ptr()
            },
            tensor_split_count: config.tensor_split.len(),
            baseline: if config.baseline { 1 } else { 0 },
            reuse_prefix: if config.reuse_prefix { 1 } else { 0 },
            reuse_fault_rollback: 0,
            phase_origin_us: 0,
            cancel_fn: Some(cancel_callback),
            cancel_user,
        };

        let mut error = vec![0u8; 1024];
        let engine = unsafe {
            ps_engine_create(
                &engine_config,
                error.as_mut_ptr() as *mut c_char,
                error.len(),
            )
        };
        if engine.is_null() {
            // The engine never took ownership of the Arc reference.
            unsafe { drop(Arc::from_raw(cancel_user as *const Control)) };
            return Err(EngineError::new(read_buffer(&error)));
        }

        let mut log_buffer = vec![0u8; LOG_CAPACITY];
        let length = unsafe {
            ps_engine_take_log(
                engine,
                log_buffer.as_mut_ptr() as *mut c_char,
                log_buffer.len(),
            )
        };
        let log = String::from_utf8_lossy(&log_buffer[..length.min(log_buffer.len())]);
        let evidence = parse_backend_evidence(&log);
        let info = EngineInfo {
            model_bytes: unsafe { ps_engine_model_bytes(engine) },
            params: unsafe { ps_engine_model_params(engine) },
            context: unsafe { ps_engine_context_size(engine) },
            reuse_active: unsafe { ps_engine_reuse_active(engine) } != 0,
            load_ms: unsafe { ps_engine_load_ms(engine) },
            allocations: evidence
                .model_buffers
                .iter()
                .map(|(name, bytes)| (name.clone(), *bytes))
                .collect(),
            layers: evidence
                .assigned_layers
                .iter()
                .map(|(name, count)| (name.clone(), *count))
                .collect(),
        };
        Ok(Box::new(FfiEngine {
            engine,
            info,
            cancel_user,
        }))
    }
}
