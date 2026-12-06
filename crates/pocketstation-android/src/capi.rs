//! The C ABI the JNI bridge calls. Every function is total: it validates its
//! arguments, never panics across the boundary and always NUL-terminates any
//! buffer it fills.
//!
//! Buffer protocol: return `0` (or a positive handle/id) on success, `1` for
//! "nothing available", `2` when the output buffer was too small, and `-1` on
//! failure with `error=<message>` written to the output buffer where one is
//! available.

use std::collections::HashMap;
use std::ffi::{c_char, CStr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use pocketstation_core::Endpoint;

use crate::engine::EngineFactory;
use crate::events::sanitize;
use crate::inspect::{self, PlannedWorker};
use crate::session::{
    Poll, Session, SessionConfig, STATE_CLOSED, STATE_FAILED, STATE_GENERATING, STATE_LOADING,
    STATE_READY,
};
use crate::worker;

pub const ABI_VERSION: i32 = 1;
const OK: i32 = 0;
const NONE: i32 = 1;
const SMALL: i32 = 2;
const FAILED: i32 = -1;
const MAX_WORKERS: usize = 16;
const MAX_TIMEOUT_MS: i32 = 5000;

static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);

fn registry() -> &'static Mutex<HashMap<u64, Arc<Session>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<u64, Arc<Session>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lock_registry() -> MutexGuard<'static, HashMap<u64, Arc<Session>>> {
    registry()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
}

fn lookup(handle: u64) -> Option<Arc<Session>> {
    if handle == 0 {
        return None;
    }
    lock_registry().get(&handle).cloned()
}

unsafe fn read_str<'a>(pointer: *const c_char) -> Result<&'a str, String> {
    if pointer.is_null() {
        return Err("null string".to_owned());
    }
    let text = unsafe { CStr::from_ptr(pointer) };
    text.to_str()
        .map_err(|_| "string is not valid UTF-8".to_owned())
}

fn write_text(output: *mut c_char, capacity: usize, text: &str) -> i32 {
    if output.is_null() || capacity == 0 {
        return SMALL;
    }
    let bytes = text.as_bytes();
    if bytes.len() + 1 > capacity {
        return SMALL;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), output as *mut u8, bytes.len());
        *output.add(bytes.len()) = 0;
    }
    OK
}

fn write_error(output: *mut c_char, capacity: usize, message: &str) -> i32 {
    write_text(output, capacity, &format!("error={}", sanitize(message)));
    FAILED
}

#[no_mangle]
pub extern "C" fn ps_android_abi_version() -> i32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn ps_android_version() -> *const c_char {
    // Static NUL-terminated literal; the caller must not free it. The version
    // comes from the package manifest so it cannot drift from the lockfile.
    concat!("pocketstation-android ", env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn ps_android_machine() -> *const c_char {
    c"arm64-v8a".as_ptr()
}

/// Inspect a GGUF file and report its metadata.
///
/// # Safety
/// `path` must be a valid NUL-terminated string, and `output` must point to
/// `output_len` writable bytes or be null with `output_len` equal to zero.
#[no_mangle]
pub unsafe extern "C" fn ps_android_inspect_model(
    path: *const c_char,
    ctx: i32,
    output: *mut c_char,
    output_len: usize,
) -> i32 {
    let result = (|| -> Result<String, String> {
        let path = unsafe { read_str(path) }?;
        if ctx <= 0 {
            return Err("context must be positive".to_owned());
        }
        let report = inspect::inspect_model(path, ctx as u64)?;
        Ok(report.encode())
    })();
    match result {
        Ok(text) => write_text(output, output_len, &text),
        Err(message) => write_error(output, output_len, &message),
    }
}

/// Plan layer placement from worker capacity.
///
/// # Safety
/// `path` must be a valid NUL-terminated string; `worker_free` and
/// `worker_caps` must point to `worker_count` readable values (the latter may
/// be null); `output` must point to `output_len` writable bytes or be null.
#[no_mangle]
#[allow(clippy::too_many_arguments)] // The JNI signature is fixed by jni_bridge.cpp.
pub unsafe extern "C" fn ps_android_plan_model(
    path: *const c_char,
    ctx: i32,
    controller_available: u64,
    worker_free: *const u64,
    worker_caps: *const u64,
    worker_count: usize,
    output: *mut c_char,
    output_len: usize,
) -> i32 {
    let result = (|| -> Result<String, String> {
        let path = unsafe { read_str(path) }?;
        if ctx <= 0 {
            return Err("context must be positive".to_owned());
        }
        if worker_count == 0 || worker_count > MAX_WORKERS {
            return Err(format!("worker count must be 1..={MAX_WORKERS}"));
        }
        if worker_free.is_null() {
            return Err("worker memory list is missing".to_owned());
        }
        let free = unsafe { std::slice::from_raw_parts(worker_free, worker_count) };
        let caps: &[u64] = if worker_caps.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(worker_caps, worker_count) }
        };
        let workers: Vec<PlannedWorker> = free
            .iter()
            .enumerate()
            .map(|(index, bytes)| PlannedWorker {
                free_bytes: *bytes,
                cap_bytes: caps.get(index).copied().unwrap_or(0),
            })
            .collect();
        let (report, plan) =
            inspect::inspect_and_plan(path, ctx as u64, controller_available, &workers)?;
        Ok(format!(
            "{};weight_bytes={};blocks={};ctx_train={}",
            plan.encode(),
            report.weight_bytes,
            report.block_count,
            report.context_length,
        ))
    })();
    match result {
        Ok(text) => write_text(output, output_len, &text),
        Err(message) => write_error(output, output_len, &message),
    }
}

/// Probe an RPC worker endpoint for capacity.
///
/// # Safety
/// `endpoint` must be a valid NUL-terminated string, and `output` must point
/// to `output_len` writable bytes or be null with `output_len` equal to zero.
#[no_mangle]
pub unsafe extern "C" fn ps_android_probe_worker(
    endpoint: *const c_char,
    timeout_ms: i32,
    output: *mut c_char,
    output_len: usize,
) -> i32 {
    let result = (|| -> Result<String, String> {
        let endpoint_text = unsafe { read_str(endpoint) }?;
        let endpoint = Endpoint::parse(endpoint_text).map_err(|error| error.to_string())?;
        let timeout = timeout_ms.clamp(100, MAX_TIMEOUT_MS);
        let capabilities = pocketstation_backend::rpc_probe::probe_rpc(
            &endpoint,
            Duration::from_millis(timeout as u64),
        )
        .map_err(|error| error.to_string())?;
        let devices = capabilities
            .devices
            .iter()
            .map(|device| {
                format!(
                    "{}:{}:{}",
                    device.index, device.free_bytes, device.total_bytes
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let first = capabilities.devices.first();
        Ok(format!(
            "protocol={};flags={};devices={};free={};total={};probe_ms={:.3};all={}",
            capabilities.protocol_version,
            capabilities.server_flags,
            capabilities.device_count,
            first.map_or(0, |device| device.free_bytes),
            first.map_or(0, |device| device.total_bytes),
            capabilities.probe_ms,
            devices,
        ))
    })();
    match result {
        Ok(text) => write_text(output, output_len, &text),
        Err(message) => write_error(output, output_len, &message),
    }
}

/// Create the single resident model session.
///
/// # Safety
/// `model` must be a valid NUL-terminated string; `endpoints` must point to
/// `endpoint_count` valid string pointers; `split` must point to
/// `split_count` readable floats; `output` must be writable for `output_len`
/// bytes or null.
#[no_mangle]
#[allow(clippy::too_many_arguments)] // The JNI signature is fixed by jni_bridge.cpp.
pub unsafe extern "C" fn ps_android_session_create(
    model: *const c_char,
    ctx: i32,
    threads: i32,
    endpoints: *const *const c_char,
    endpoint_count: usize,
    split: *const f32,
    split_count: usize,
    baseline: i32,
    reuse_prefix: i32,
    output: *mut c_char,
    output_len: usize,
) -> u64 {
    let result = (|| -> Result<Session, String> {
        // Log capture and the in-process RPC worker are process-global. More
        // than one resident session would interleave placement evidence and
        // duplicate memory budgets, so the ABI enforces one at a time.
        if !lock_registry().is_empty() {
            return Err("only one model session is supported in this process".to_owned());
        }
        let model = unsafe { read_str(model) }?.to_owned();
        if endpoint_count > MAX_WORKERS {
            return Err(format!("worker count exceeds {MAX_WORKERS}"));
        }
        let mut endpoint_list = Vec::with_capacity(endpoint_count);
        if endpoint_count > 0 {
            if endpoints.is_null() {
                return Err("worker endpoint list is missing".to_owned());
            }
            let pointers = unsafe { std::slice::from_raw_parts(endpoints, endpoint_count) };
            for pointer in pointers {
                endpoint_list.push(unsafe { read_str(*pointer) }?.to_owned());
            }
        }
        let split_list: Vec<f32> = if split_count == 0 {
            Vec::new()
        } else {
            if split.is_null() {
                return Err("tensor split list is missing".to_owned());
            }
            unsafe { std::slice::from_raw_parts(split, split_count) }.to_vec()
        };
        let config = SessionConfig {
            model,
            ctx: u32::try_from(ctx).map_err(|_| "context must be positive".to_owned())?,
            threads: u32::try_from(threads).map_err(|_| "threads must be positive".to_owned())?,
            endpoints: endpoint_list,
            tensor_split: split_list,
            baseline: baseline != 0,
            reuse_prefix: reuse_prefix != 0,
        };
        Session::start(config, engine_factory()).map_err(|error| error.to_string())
    })();
    match result {
        Ok(session) => {
            let handle = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
            lock_registry().insert(handle, Arc::new(session));
            handle
        }
        Err(message) => {
            write_error(output, output_len, &message);
            0
        }
    }
}

/// Queue one generation request.
///
/// # Safety
/// `prompt` must point to `prompt_len` readable bytes, and `output` must
/// point to `output_len` writable bytes or be null with `output_len` zero.
#[no_mangle]
pub unsafe extern "C" fn ps_android_session_generate(
    handle: u64,
    prompt: *const c_char,
    prompt_len: usize,
    max_tokens: i32,
    output: *mut c_char,
    output_len: usize,
) -> i64 {
    let Some(session) = lookup(handle) else {
        write_error(output, output_len, "unknown session");
        return 0;
    };
    if prompt.is_null() || prompt_len == 0 {
        write_error(output, output_len, "prompt is empty");
        return 0;
    }
    let bytes = unsafe { std::slice::from_raw_parts(prompt as *const u8, prompt_len) };
    let max_tokens = match u32::try_from(max_tokens) {
        Ok(value) => value,
        Err(_) => {
            write_error(output, output_len, "max tokens must be positive");
            return 0;
        }
    };
    match session.generate(bytes, max_tokens) {
        Ok(request) => i64::try_from(request).unwrap_or(i64::MAX),
        Err(error) => {
            write_error(output, output_len, &error.to_string());
            0
        }
    }
}

/// Poll one queued event.
///
/// # Safety
/// `output` must point to `output_len` writable bytes or be null with
/// `output_len` equal to zero.
#[no_mangle]
pub unsafe extern "C" fn ps_android_session_poll(
    handle: u64,
    timeout_ms: i32,
    output: *mut c_char,
    output_len: usize,
) -> i32 {
    let Some(session) = lookup(handle) else {
        return FAILED;
    };
    let timeout = Duration::from_millis(timeout_ms.clamp(0, MAX_TIMEOUT_MS) as u64);
    match session.poll(timeout) {
        Poll::Event(event) => write_text(output, output_len, &crate::events::encode(&event)),
        Poll::Empty => {
            write_text(output, output_len, "");
            NONE
        }
        Poll::Closed => {
            write_text(output, output_len, "");
            FAILED
        }
    }
}

#[no_mangle]
pub extern "C" fn ps_android_session_state(handle: u64) -> i32 {
    match lookup(handle) {
        Some(session) => session.state(),
        None => 0,
    }
}

/// Report session state and loaded-model evidence.
///
/// # Safety
/// `output` must point to `output_len` writable bytes or be null with
/// `output_len` equal to zero.
#[no_mangle]
pub unsafe extern "C" fn ps_android_session_info(
    handle: u64,
    output: *mut c_char,
    output_len: usize,
) -> i32 {
    let Some(session) = lookup(handle) else {
        return FAILED;
    };
    let state = session.state();
    let state_name = match state {
        STATE_LOADING => "loading",
        STATE_READY => "ready",
        STATE_GENERATING => "generating",
        STATE_FAILED => "failed",
        STATE_CLOSED => "closed",
        _ => "unknown",
    };
    let mut text = format!("state={state};state_name={state_name}");
    if let Some(info) = session.info() {
        let allocations = info
            .allocations
            .iter()
            .map(|(name, bytes)| format!("{}={}", sanitize(name), bytes))
            .collect::<Vec<_>>()
            .join(",");
        let layers = info
            .layers
            .iter()
            .map(|(name, count)| format!("{}={}", sanitize(name), count))
            .collect::<Vec<_>>()
            .join(",");
        text.push_str(&format!(
            ";model_bytes={};params={};ctx={};reuse={};load_ms={:.3};alloc={};layers={}",
            info.model_bytes,
            info.params,
            info.context,
            if info.reuse_active { 1 } else { 0 },
            info.load_ms,
            allocations,
            layers,
        ));
    }
    if let Some(failure) = session.failure() {
        text.push_str(&format!(";failure={}", sanitize(&failure)));
    }
    write_text(output, output_len, &text)
}

#[no_mangle]
pub extern "C" fn ps_android_session_cancel(handle: u64, request_id: i64) -> i32 {
    match lookup(handle) {
        Some(session) => {
            session.cancel(request_id.max(0) as u64);
            OK
        }
        None => FAILED,
    }
}

#[no_mangle]
pub extern "C" fn ps_android_session_reset(handle: u64) -> i32 {
    match lookup(handle) {
        Some(session) => match session.reset() {
            Ok(()) => OK,
            Err(_) => FAILED,
        },
        None => FAILED,
    }
}

#[no_mangle]
pub extern "C" fn ps_android_session_destroy(handle: u64) -> i32 {
    match lock_registry().remove(&handle) {
        Some(session) => {
            session.close();
            OK
        }
        None => FAILED,
    }
}

/// Start the in-process RPC worker.
///
/// # Safety
/// `endpoint` must be a valid NUL-terminated string, `cache_root` may be
/// null or a valid NUL-terminated string, and `output` must be writable for
/// `output_len` bytes or null.
#[no_mangle]
pub unsafe extern "C" fn ps_android_worker_start(
    endpoint: *const c_char,
    cache_root: *const c_char,
    threads: i32,
    timeout_ms: i32,
    output: *mut c_char,
    output_len: usize,
) -> i32 {
    let result = (|| -> Result<i32, String> {
        let endpoint = unsafe { read_str(endpoint) }?;
        let cache_root = if cache_root.is_null() {
            ""
        } else {
            unsafe { read_str(cache_root) }?
        };
        let threads = u32::try_from(threads).map_err(|_| "threads must be positive".to_owned())?;
        let timeout = timeout_ms.clamp(100, 30_000) as u32;
        worker::start(endpoint, cache_root, threads, timeout)
    })();
    match result {
        Ok(code) => code,
        Err(message) => write_error(output, output_len, &message),
    }
}

/// Copy the active worker endpoint into `output`.
///
/// # Safety
/// `output` must point to `output_len` writable bytes or be null with
/// `output_len` equal to zero.
#[no_mangle]
pub unsafe extern "C" fn ps_android_worker_endpoint(
    output: *mut c_char,
    output_len: usize,
) -> usize {
    let endpoint = worker::endpoint();
    if write_text(output, output_len, &endpoint) == OK {
        endpoint.len()
    } else {
        0
    }
}

/// Report cache statistics below `root`.
///
/// # Safety
/// `root` must be a valid NUL-terminated string, and `output` must point to
/// `output_len` writable bytes or be null with `output_len` equal to zero.
#[no_mangle]
pub unsafe extern "C" fn ps_android_cache_stats(
    root: *const c_char,
    output: *mut c_char,
    output_len: usize,
) -> i32 {
    let result = (|| -> Result<String, String> {
        let root = unsafe { read_str(root) }?;
        worker::cache_stats(root)
    })();
    match result {
        Ok(text) => write_text(output, output_len, &text),
        Err(message) => write_error(output, output_len, &message),
    }
}

/// Evict cache entries until the budget is met.
///
/// # Safety
/// `root` must be a valid NUL-terminated string, and `output` must point to
/// `output_len` writable bytes or be null with `output_len` equal to zero.
#[no_mangle]
pub unsafe extern "C" fn ps_android_cache_prune(
    root: *const c_char,
    max_bytes: u64,
    output: *mut c_char,
    output_len: usize,
) -> i32 {
    let result = (|| -> Result<String, String> {
        let root = unsafe { read_str(root) }?;
        worker::cache_prune(root, max_bytes)
    })();
    match result {
        Ok(text) => write_text(output, output_len, &text),
        Err(message) => write_error(output, output_len, &message),
    }
}

/// Remove recognized cache entries below `root`.
///
/// # Safety
/// `root` must be a valid NUL-terminated string, and `output` must point to
/// `output_len` writable bytes or be null with `output_len` equal to zero.
#[no_mangle]
pub unsafe extern "C" fn ps_android_cache_clear(
    root: *const c_char,
    output: *mut c_char,
    output_len: usize,
) -> i32 {
    let result = (|| -> Result<String, String> {
        let root = unsafe { read_str(root) }?;
        worker::cache_clear(root)
    })();
    match result {
        Ok(text) => write_text(output, output_len, &text),
        Err(message) => write_error(output, output_len, &message),
    }
}

#[no_mangle]
pub extern "C" fn ps_android_active_sessions() -> usize {
    lock_registry().len()
}

#[cfg(target_os = "android")]
fn engine_factory() -> Box<dyn EngineFactory> {
    Box::new(crate::ffi::FfiEngineFactory)
}

#[cfg(not(target_os = "android"))]
fn engine_factory() -> Box<dyn EngineFactory> {
    Box::new(UnavailableFactory)
}

#[cfg(not(target_os = "android"))]
struct UnavailableFactory;

#[cfg(not(target_os = "android"))]
impl EngineFactory for UnavailableFactory {
    fn create(
        &self,
        _config: &SessionConfig,
        _control: Arc<crate::session::Control>,
    ) -> Result<Box<dyn crate::engine::Engine>, crate::engine::EngineError> {
        Err(crate::engine::EngineError::new(
            "the native engine is only available in the Android build",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn buffer() -> Vec<u8> {
        vec![0u8; 4096]
    }

    fn text(buffer: &[u8]) -> String {
        let end = buffer.iter().position(|byte| *byte == 0).unwrap_or(0);
        String::from_utf8_lossy(&buffer[..end]).into_owned()
    }

    #[test]
    fn rejects_a_null_model_path_without_panicking() {
        let mut output = buffer();
        let code = unsafe {
            ps_android_inspect_model(
                std::ptr::null(),
                128,
                output.as_mut_ptr() as *mut c_char,
                output.len(),
            )
        };
        assert_eq!(code, FAILED);
        assert!(text(&output).starts_with("error="));
    }

    #[test]
    fn missing_model_reports_an_error_inside_the_buffer() {
        let path = CString::new("/nonexistent/model.gguf").unwrap();
        let mut output = buffer();
        let code = unsafe {
            ps_android_inspect_model(
                path.as_ptr(),
                128,
                output.as_mut_ptr() as *mut c_char,
                output.len(),
            )
        };
        assert_eq!(code, FAILED);
        assert!(text(&output).starts_with("error="), "{}", text(&output));
    }

    #[test]
    fn too_small_a_buffer_is_reported_not_truncated() {
        let mut output = [0u8; 4];
        assert_eq!(
            write_text(output.as_mut_ptr() as *mut c_char, output.len(), "abcdef"),
            SMALL
        );
        assert_eq!(output[0], 0);
    }

    #[test]
    fn unknown_session_handles_are_rejected() {
        assert_eq!(ps_android_session_state(999_999), 0);
        assert_eq!(ps_android_session_destroy(999_999), FAILED);
        assert_eq!(ps_android_session_cancel(999_999, 1), FAILED);
        assert_eq!(ps_android_session_reset(999_999), FAILED);
        let mut output = buffer();
        assert_eq!(
            unsafe {
                ps_android_session_poll(
                    999_999,
                    0,
                    output.as_mut_ptr() as *mut c_char,
                    output.len(),
                )
            },
            FAILED
        );
    }

    #[test]
    fn plan_rejects_an_empty_worker_list() {
        let path = CString::new("/nonexistent/model.gguf").unwrap();
        let mut output = buffer();
        let code = unsafe {
            ps_android_plan_model(
                path.as_ptr(),
                128,
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
                output.as_mut_ptr() as *mut c_char,
                output.len(),
            )
        };
        assert_eq!(code, FAILED);
        assert!(text(&output).contains("worker count"), "{}", text(&output));
    }

    #[test]
    fn version_is_stable_and_nul_terminated() {
        let pointer = ps_android_version();
        let version = unsafe { CStr::from_ptr(pointer) }.to_str().unwrap();
        assert!(
            version.starts_with(&format!(
                "pocketstation-android {}",
                env!("CARGO_PKG_VERSION")
            )),
            "{version}"
        );
        assert_eq!(ps_android_abi_version(), ABI_VERSION);
        assert_eq!(
            unsafe { CStr::from_ptr(ps_android_machine()) }
                .to_str()
                .unwrap(),
            "arm64-v8a"
        );
    }
}
