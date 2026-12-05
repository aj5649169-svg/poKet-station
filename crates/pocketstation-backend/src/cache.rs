//! Inspection and bounded cleanup for the pinned RPC server's tensor cache.
//!
//! Upstream stores each eligible tensor as a file named by a 64-bit FNV hash in
//! `$LLAMA_CACHE/rpc`. It has no eviction, no atomic rename, and no content
//! checksum beyond that filename. This module deliberately manages only files
//! whose names are exactly 16 hexadecimal characters, never follows symlinks,
//! and leaves every other entry untouched.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CacheError {
    #[error("cache path {0} exists but is not a directory")]
    NotADirectory(PathBuf),
    #[error("cannot read cache directory {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("another controller holds the cache cleanup lock at {0}")]
    Busy(PathBuf),
}

const LOCK_NAME: &str = ".pocketstation-cleanup.lock";

/// Exclusive cleanup ownership for one cache root.
///
/// Upstream appends cache files while inference runs, and the controller prunes
/// them. Two controllers pruning the same root can delete each other's newest
/// file; the lock makes ownership explicit. It is advisory between
/// Pocket Station processes only.
pub struct CacheLock {
    path: PathBuf,
}

pub enum LockAttempt {
    Acquired(CacheLock),
    Busy,
}

impl CacheLock {
    /// Try to take the lock without creating the cache directory. A missing
    /// `rpc` directory has nothing to clean and yields `Busy`-free absence.
    pub fn try_acquire(root: &Path) -> Result<LockAttempt, CacheError> {
        let rpc_dir = root.join("rpc");
        if !rpc_dir.is_dir() {
            return Ok(LockAttempt::Busy);
        }
        let path = rpc_dir.join(LOCK_NAME);
        for _ in 0..2 {
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(mut file) => {
                    let pid = std::process::id();
                    let ticks = crate::hostinfo::process_start_ticks(pid).unwrap_or(0);
                    let _ = writeln!(file, "{pid} {ticks}");
                    return Ok(LockAttempt::Acquired(Self { path }));
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    if !lock_is_stale(&path) {
                        return Ok(LockAttempt::Busy);
                    }
                    // A crashed controller left its lock behind; remove and retry once.
                    let _ = std::fs::remove_file(&path);
                }
                Err(source) => {
                    return Err(CacheError::Io {
                        path: path.clone(),
                        source,
                    })
                }
            }
        }
        Ok(LockAttempt::Busy)
    }
}

impl Drop for CacheLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn lock_is_stale(path: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(path) else {
        // An unreadable lock cannot prove ownership; treat it as live.
        return false;
    };
    let mut fields = text.split_whitespace();
    let pid = fields.next().and_then(|value| value.parse::<u32>().ok());
    let ticks = fields.next().and_then(|value| value.parse::<u64>().ok());
    match (pid, ticks) {
        (Some(pid), Some(ticks)) => crate::hostinfo::process_start_ticks(pid) != Some(ticks),
        _ => true,
    }
}

/// Live cache bound: periodically prune the root to `max_bytes` while a run is
/// active. This is best effort, not an upstream quota: llama.cpp may write a
/// file between passes, and a file being written is indistinguishable from a
/// stale one. It never touches non-cache entries.
pub struct LiveQuota {
    root: PathBuf,
    max_bytes: u64,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<(u64, u64)>>,
}

impl LiveQuota {
    pub fn start(root: PathBuf, max_bytes: u64, interval: Duration) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = stop.clone();
        let thread_root = root.clone();
        let handle = thread::spawn(move || {
            let mut removed_files = 0u64;
            let mut removed_bytes = 0u64;
            while !thread_stop.load(Ordering::Relaxed) {
                if let Ok(LockAttempt::Acquired(_lock)) = CacheLock::try_acquire(&thread_root) {
                    if let Ok(cleanup) = cleanup(&thread_root, max_bytes) {
                        removed_files = removed_files.saturating_add(cleanup.removed_files);
                        removed_bytes = removed_bytes.saturating_add(cleanup.removed_bytes);
                    }
                }
                thread::sleep(interval);
            }
            (removed_files, removed_bytes)
        });
        Self {
            root,
            max_bytes,
            stop,
            handle: Some(handle),
        }
    }

    /// Stop the worker, take one final pass so the bound holds at shutdown, and
    /// return how many cache files and bytes were removed.
    pub fn stop(mut self) -> (u64, u64) {
        self.stop.store(true, Ordering::Relaxed);
        let (mut files, mut bytes) = self
            .handle
            .take()
            .and_then(|handle| handle.join().ok())
            .unwrap_or((0, 0));
        if let Ok(LockAttempt::Acquired(_lock)) = CacheLock::try_acquire(&self.root) {
            if let Ok(cleanup) = cleanup(&self.root, self.max_bytes) {
                files = files.saturating_add(cleanup.removed_files);
                bytes = bytes.saturating_add(cleanup.removed_bytes);
            }
        }
        (files, bytes)
    }
}

impl Drop for LiveQuota {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheEntry {
    pub name: String,
    pub bytes: u64,
    pub modified_unix_seconds: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CacheStats {
    pub root: String,
    pub rpc_directory: String,
    pub files: u64,
    pub bytes: u64,
    /// Entries that are not regular 16-hex cache files; never touched.
    pub ignored_entries: u64,
    pub symlinks: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CacheCleanup {
    pub removed_files: u64,
    pub removed_bytes: u64,
    pub remaining_files: u64,
    pub remaining_bytes: u64,
}

/// Inspect `root/rpc` without creating or modifying it.
pub fn inspect_cache(root: &Path) -> Result<CacheStats, CacheError> {
    let rpc_dir = root.join("rpc");
    let mut stats = CacheStats {
        root: root.display().to_string(),
        rpc_directory: rpc_dir.display().to_string(),
        files: 0,
        bytes: 0,
        ignored_entries: 0,
        symlinks: 0,
    };
    let entries = match std::fs::read_dir(&rpc_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(stats),
        Err(source) => {
            return Err(CacheError::Io {
                path: rpc_dir,
                source,
            })
        }
    };
    for entry in entries {
        let entry = entry.map_err(|source| CacheError::Io {
            path: rpc_dir.clone(),
            source,
        })?;
        let metadata =
            std::fs::symlink_metadata(entry.path()).map_err(|source| CacheError::Io {
                path: entry.path(),
                source,
            })?;
        if metadata.file_type().is_symlink() {
            stats.symlinks = stats.symlinks.saturating_add(1);
            continue;
        }
        if !metadata.is_file() || !is_cache_name(&entry.file_name().to_string_lossy()) {
            stats.ignored_entries = stats.ignored_entries.saturating_add(1);
            continue;
        }
        stats.files = stats.files.saturating_add(1);
        stats.bytes = stats.bytes.saturating_add(metadata.len());
    }
    Ok(stats)
}

/// List recognized cache files with their size and modification time.
///
/// The same rules as `inspect_cache` apply: only regular files whose names are
/// exactly 16 hexadecimal digits are returned; symlinks and every other entry
/// are ignored.
pub fn list_cache_files(root: &Path) -> Result<Vec<CacheEntry>, CacheError> {
    let rpc_dir = root.join("rpc");
    let entries = match std::fs::read_dir(&rpc_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => {
            return Err(CacheError::Io {
                path: rpc_dir,
                source,
            })
        }
    };
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| CacheError::Io {
            path: rpc_dir.clone(),
            source,
        })?;
        let metadata =
            std::fs::symlink_metadata(entry.path()).map_err(|source| CacheError::Io {
                path: entry.path(),
                source,
            })?;
        if metadata.file_type().is_symlink()
            || !metadata.is_file()
            || !is_cache_name(&entry.file_name().to_string_lossy())
        {
            continue;
        }
        files.push(CacheEntry {
            name: entry.file_name().to_string_lossy().into_owned(),
            bytes: metadata.len(),
            modified_unix_seconds: modified_seconds(&metadata),
        });
    }
    files.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(files)
}

/// Remove one recognized cache file by name. Returns `false` when the entry is
/// not a recognized regular cache file, so callers can never delete anything
/// outside the documented namespace.
pub fn remove_cache_file(root: &Path, name: &str) -> Result<bool, CacheError> {
    if !is_cache_name(name) {
        return Ok(false);
    }
    let path = root.join("rpc").join(name);
    let metadata = match std::fs::symlink_metadata(&path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(source) => return Err(CacheError::Io { path, source }),
    };
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Ok(false);
    }
    std::fs::remove_file(&path).map_err(|source| CacheError::Io {
        path: path.clone(),
        source,
    })?;
    Ok(true)
}

/// Remove only regular files whose names are exactly 16 hexadecimal digits.
pub fn clear_cache(root: &Path) -> Result<CacheCleanup, CacheError> {
    match CacheLock::try_acquire(root)? {
        LockAttempt::Acquired(_lock) => cleanup(root, 0),
        LockAttempt::Busy if root.join("rpc").is_dir() => {
            Err(CacheError::Busy(root.join("rpc").join(LOCK_NAME)))
        }
        LockAttempt::Busy => cleanup(root, 0),
    }
}

/// Remove oldest eligible cache files until the remaining size is at most
/// `max_bytes`. This is a preflight bound, not a live quota: upstream may write
/// more data while an inference process is running.
pub fn prune_cache(root: &Path, max_bytes: u64) -> Result<CacheCleanup, CacheError> {
    match CacheLock::try_acquire(root)? {
        LockAttempt::Acquired(_lock) => cleanup(root, max_bytes),
        LockAttempt::Busy if root.join("rpc").is_dir() => {
            Err(CacheError::Busy(root.join("rpc").join(LOCK_NAME)))
        }
        LockAttempt::Busy => cleanup(root, max_bytes),
    }
}

fn cleanup(root: &Path, max_bytes: u64) -> Result<CacheCleanup, CacheError> {
    let rpc_dir = root.join("rpc");
    let mut entries = Vec::new();
    let mut total = 0u64;
    let dir = match std::fs::read_dir(&rpc_dir) {
        Ok(dir) => dir,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(CacheCleanup {
                removed_files: 0,
                removed_bytes: 0,
                remaining_files: 0,
                remaining_bytes: 0,
            })
        }
        Err(source) => {
            return Err(CacheError::Io {
                path: rpc_dir,
                source,
            })
        }
    };
    for entry in dir {
        let entry = entry.map_err(|source| CacheError::Io {
            path: rpc_dir.clone(),
            source,
        })?;
        let metadata =
            std::fs::symlink_metadata(entry.path()).map_err(|source| CacheError::Io {
                path: entry.path(),
                source,
            })?;
        if metadata.file_type().is_symlink()
            || !metadata.is_file()
            || !is_cache_name(&entry.file_name().to_string_lossy())
        {
            continue;
        }
        total = total.saturating_add(metadata.len());
        entries.push((
            entry.path(),
            metadata.len(),
            modified_seconds(&metadata),
            entry.file_name(),
        ));
    }
    entries.sort_by(|left, right| {
        left.2
            .cmp(&right.2)
            .then_with(|| left.3.as_os_str().cmp(right.3.as_os_str()))
    });
    let mut removed_files = 0u64;
    let mut removed_bytes = 0u64;
    let mut remaining = total;
    for (path, bytes, _, _) in entries {
        if remaining <= max_bytes {
            break;
        }
        std::fs::remove_file(&path).map_err(|source| CacheError::Io {
            path: path.clone(),
            source,
        })?;
        removed_files = removed_files.saturating_add(1);
        removed_bytes = removed_bytes.saturating_add(bytes);
        remaining = remaining.saturating_sub(bytes);
    }
    let stats = inspect_cache(root)?;
    Ok(CacheCleanup {
        removed_files,
        removed_bytes,
        remaining_files: stats.files,
        remaining_bytes: stats.bytes,
    })
}

fn modified_seconds(metadata: &std::fs::Metadata) -> u64 {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

/// A cache file name is exactly 16 lowercase or uppercase hexadecimal digits.
fn is_cache_name(name: &str) -> bool {
    name.len() == 16 && name.bytes().all(|byte| byte.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "pocketstation-cache-test-{}-{name}",
            std::process::id()
        ))
    }

    fn write(root: &Path, name: &str, bytes: &[u8]) {
        std::fs::create_dir_all(root.join("rpc")).expect("rpc dir");
        std::fs::write(root.join("rpc").join(name), bytes).expect("cache file");
    }

    #[test]
    fn inspects_only_hex_named_regular_files() {
        let root = temp_root("inspect");
        let _ = std::fs::remove_dir_all(&root);
        write(&root, "0123456789abcdef", b"1234");
        write(&root, "fedcba9876543210", b"12");
        write(&root, "README", b"do not touch");
        let stats = inspect_cache(&root).expect("inspect");
        assert_eq!(stats.files, 2);
        assert_eq!(stats.bytes, 6);
        assert_eq!(stats.ignored_entries, 1);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn prune_removes_oldest_eligible_files_within_budget() {
        let root = temp_root("prune");
        let _ = std::fs::remove_dir_all(&root);
        write(&root, "0123456789abcdef", b"12345678");
        write(&root, "fedcba9876543210", b"1234");
        let cleanup = prune_cache(&root, 4).expect("prune");
        assert_eq!(cleanup.removed_files, 1);
        assert_eq!(cleanup.removed_bytes, 8);
        assert_eq!(cleanup.remaining_files, 1);
        assert_eq!(cleanup.remaining_bytes, 4);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn clear_never_removes_unrecognized_entries() {
        let root = temp_root("clear");
        let _ = std::fs::remove_dir_all(&root);
        write(&root, "0123456789abcdef", b"1234");
        write(&root, "notes.txt", b"keep");
        let cleanup = clear_cache(&root).expect("clear");
        assert_eq!(cleanup.removed_files, 1);
        assert!(root.join("rpc/notes.txt").is_file());
        let stats = inspect_cache(&root).expect("inspect");
        assert_eq!(stats.files, 0);
        assert_eq!(stats.ignored_entries, 1);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn missing_cache_is_empty_not_an_error() {
        let root = temp_root("missing");
        let _ = std::fs::remove_dir_all(&root);
        let stats = inspect_cache(&root).expect("inspect missing");
        assert_eq!(stats.files, 0);
        assert_eq!(stats.bytes, 0);
    }

    #[test]
    fn modified_time_is_not_invented() {
        let metadata = std::fs::metadata(std::env::current_exe().expect("exe")).expect("metadata");
        assert!(modified_seconds(&metadata) > 0);
    }

    #[test]
    fn lists_files_so_callers_can_snapshot_and_remove_one_by_name() {
        let root = temp_root("list");
        let _ = std::fs::remove_dir_all(&root);
        write(&root, "0123456789abcdef", b"1234");
        write(&root, "notes.txt", b"keep");
        let files = list_cache_files(&root).expect("list");
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].name, "0123456789abcdef");
        assert_eq!(files[0].bytes, 4);
        assert!(!remove_cache_file(&root, "notes.txt").expect("ignore"));
        assert!(root.join("rpc/notes.txt").is_file());
        assert!(remove_cache_file(&root, "0123456789abcdef").expect("remove"));
        assert!(!root.join("rpc/0123456789abcdef").exists());
        assert!(!remove_cache_file(&root, "0123456789abcdef").expect("idempotent"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn cache_names_are_exactly_sixteen_hex_digits() {
        assert!(is_cache_name("0123456789abcdef"));
        assert!(is_cache_name("0123456789ABCDEF"));
        assert!(!is_cache_name("0123456789abcde"));
        assert!(!is_cache_name("0123456789abcdef0"));
        assert!(!is_cache_name("0123456789abcdeg"));
    }
}

#[cfg(test)]
mod lock_tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "pocketstation-lock-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|value| value.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(root.join("rpc")).expect("cache root");
        root
    }

    fn write_cache_file(root: &Path, name: &str, bytes: usize) {
        std::fs::write(root.join("rpc").join(name), vec![7u8; bytes]).expect("cache file");
    }

    #[test]
    fn only_one_cleanup_owner_at_a_time() {
        let root = scratch("exclusive");
        let first = CacheLock::try_acquire(&root).expect("lock");
        assert!(matches!(first, LockAttempt::Acquired(_)));
        assert!(matches!(
            CacheLock::try_acquire(&root).expect("second attempt"),
            LockAttempt::Busy
        ));
        drop(first);
        assert!(matches!(
            CacheLock::try_acquire(&root).expect("after release"),
            LockAttempt::Acquired(_)
        ));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn stale_lock_from_a_dead_process_is_recovered() {
        let root = scratch("stale");
        // A PID that cannot be running, with a matching start-ticks value.
        std::fs::write(root.join("rpc").join(LOCK_NAME), "4294967294 1\n").expect("stale lock");
        assert!(matches!(
            CacheLock::try_acquire(&root).expect("recover"),
            LockAttempt::Acquired(_)
        ));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn live_quota_prunes_files_that_appear_during_the_run() {
        let root = scratch("live");
        write_cache_file(&root, &"a".repeat(16), 64 * 1024);
        let quota = LiveQuota::start(root.clone(), 8 * 1024, Duration::from_millis(20));
        write_cache_file(&root, &"b".repeat(16), 64 * 1024);
        std::thread::sleep(Duration::from_millis(250));
        let (files, bytes) = quota.stop();
        assert!(files >= 1, "live quota removed no file");
        assert!(bytes >= 64 * 1024, "live quota removed too few bytes");
        let stats = inspect_cache(&root).expect("stats");
        assert!(
            stats.bytes <= 8 * 1024,
            "cache still holds {} bytes",
            stats.bytes
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
