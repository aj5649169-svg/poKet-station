//! Worker-side helpers: the in-process RPC server and cache maintenance.
//!
//! The worker serves the pinned ggml RPC protocol on a loopback endpoint. It is
//! never bound to a routable address: the Kotlin transport is the only path
//! that leaves the device, and it is authenticated and encrypted. The upstream
//! RPC server has no shutdown entry point, so the listener is process-scoped;
//! `start` reports that explicitly instead of pretending it stopped.

use std::path::Path;

use pocketstation_backend::cache;

use crate::events::sanitize;

pub const WORKER_OK: i32 = 0;
pub const WORKER_ALREADY_STARTED: i32 = 1;
pub const WORKER_UNAVAILABLE: i32 = -2;

/// Validate the cache root the worker passes to upstream. It must be an
/// absolute directory the app owns; upstream appends `/rpc` itself.
#[cfg(any(target_os = "android", test))]
pub fn validate_cache_root(root: &str) -> Result<(), String> {
    if root.is_empty() {
        return Ok(());
    }
    if !root.starts_with('/') {
        return Err("worker cache directory must be absolute".to_owned());
    }
    if root.len() > 4096 {
        return Err("worker cache directory path is too long".to_owned());
    }
    let metadata = std::fs::metadata(Path::new(root))
        .map_err(|error| format!("worker cache directory is not accessible: {error}"))?;
    if !metadata.is_dir() {
        return Err("worker cache path is not a directory".to_owned());
    }
    Ok(())
}

#[cfg(target_os = "android")]
pub fn start(
    endpoint: &str,
    cache_root: &str,
    threads: u32,
    timeout_ms: u32,
) -> Result<i32, String> {
    validate_cache_root(cache_root)?;
    let endpoint_c = std::ffi::CString::new(endpoint)
        .map_err(|_| "worker endpoint contains a NUL byte".to_owned())?;
    let cache_c = std::ffi::CString::new(cache_root)
        .map_err(|_| "worker cache path contains a NUL byte".to_owned())?;
    let mut error = vec![0u8; 512];
    let thread_count = i32::try_from(threads).map_err(|_| "invalid thread count".to_owned())?;
    let timeout = i32::try_from(timeout_ms).unwrap_or(5000);
    let code = unsafe {
        crate::ffi::ps_worker_start(
            endpoint_c.as_ptr(),
            cache_c.as_ptr(),
            thread_count,
            timeout,
            error.as_mut_ptr() as *mut std::ffi::c_char,
            error.len(),
        )
    };
    match code {
        WORKER_OK | WORKER_ALREADY_STARTED => Ok(code),
        _ => Err(read_error(&error)),
    }
}

#[cfg(not(target_os = "android"))]
pub fn start(
    _endpoint: &str,
    _cache_root: &str,
    _threads: u32,
    _timeout_ms: u32,
) -> Result<i32, String> {
    Err("the in-process worker is only available in the Android build".to_owned())
}

#[cfg(target_os = "android")]
pub fn endpoint() -> String {
    let mut buffer = vec![0u8; 128];
    let length = unsafe {
        crate::ffi::ps_worker_endpoint(buffer.as_mut_ptr() as *mut std::ffi::c_char, buffer.len())
    };
    if length == 0 || length > buffer.len() {
        return String::new();
    }
    String::from_utf8_lossy(&buffer[..length]).into_owned()
}

#[cfg(not(target_os = "android"))]
pub fn endpoint() -> String {
    String::new()
}

#[cfg(target_os = "android")]
fn read_error(buffer: &[u8]) -> String {
    let end = buffer
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(buffer.len());
    let message = String::from_utf8_lossy(&buffer[..end]).trim().to_owned();
    if message.is_empty() {
        "worker failed to start".to_owned()
    } else {
        message
    }
}

fn validate_root(root: &str) -> Result<(), String> {
    if root.is_empty() {
        return Err("cache root is required".to_owned());
    }
    if !root.starts_with('/') {
        return Err("cache root must be absolute".to_owned());
    }
    if root.len() > 4096 {
        return Err("cache root path is too long".to_owned());
    }
    Ok(())
}

pub fn cache_stats(root: &str) -> Result<String, String> {
    validate_root(root)?;
    let stats = cache::inspect_cache(Path::new(root)).map_err(|error| error.to_string())?;
    Ok(format!(
        "files={};bytes={};ignored={};symlinks={};root={}",
        stats.files,
        stats.bytes,
        stats.ignored_entries,
        stats.symlinks,
        sanitize(&stats.rpc_directory),
    ))
}

pub fn cache_prune(root: &str, max_bytes: u64) -> Result<String, String> {
    validate_root(root)?;
    if !(1..=0x1_0000_0000_0000).contains(&max_bytes) {
        return Err("cache budget is outside 1 byte..1 TiB".to_owned());
    }
    let cleanup = cache::prune_cache(Path::new(root), max_bytes).map_err(|e| e.to_string())?;
    Ok(format!(
        "removed_files={};removed_bytes={};remaining_files={};remaining_bytes={}",
        cleanup.removed_files,
        cleanup.removed_bytes,
        cleanup.remaining_files,
        cleanup.remaining_bytes,
    ))
}

pub fn cache_clear(root: &str) -> Result<String, String> {
    validate_root(root)?;
    let cleanup = cache::clear_cache(Path::new(root)).map_err(|e| e.to_string())?;
    Ok(format!(
        "removed_files={};removed_bytes={};remaining_files={};remaining_bytes={}",
        cleanup.removed_files,
        cleanup.removed_bytes,
        cleanup.remaining_files,
        cleanup.remaining_bytes,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_relative_cache_roots() {
        assert!(validate_cache_root("cache").is_err());
        assert!(validate_cache_root("").is_ok());
        assert!(validate_root("").is_err());
        assert!(validate_root("relative").is_err());
    }

    #[test]
    fn prunes_and_clears_a_real_directory() {
        let root = std::env::temp_dir().join(format!(
            "pocketstation-cache-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let rpc = root.join("rpc");
        std::fs::create_dir_all(&rpc).expect("mkdir");
        std::fs::write(rpc.join("0123456789abcdef"), vec![7u8; 4096]).expect("seed cache");
        std::fs::write(rpc.join("notes.txt"), b"keep me").expect("seed note");
        let stats = cache_stats(root.to_str().unwrap()).expect("stats");
        assert!(stats.contains("files=1"), "{stats}");
        let pruned = cache_prune(root.to_str().unwrap(), 1024).expect("prune");
        assert!(pruned.contains("removed_files=1"), "{pruned}");
        assert!(
            rpc.join("notes.txt").exists(),
            "unrecognized files are kept"
        );
        let cleared = cache_clear(root.to_str().unwrap()).expect("clear");
        assert!(cleared.contains("removed_files=0"), "{cleared}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
