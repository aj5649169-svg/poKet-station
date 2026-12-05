//! Inspection and bounded cleanup for the pinned RPC server's tensor cache.
//!
//! Upstream stores each eligible tensor as a file named by a 64-bit FNV hash in
//! `$LLAMA_CACHE/rpc`. It has no eviction, no atomic rename, and no content
//! checksum beyond that filename. This module deliberately manages only files
//! whose names are exactly 16 hexadecimal characters, never follows symlinks,
//! and leaves every other entry untouched.

use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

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
    cleanup(root, 0)
}

/// Remove oldest eligible cache files until the remaining size is at most
/// `max_bytes`. This is a preflight bound, not a live quota: upstream may write
/// more data while an inference process is running.
pub fn prune_cache(root: &Path, max_bytes: u64) -> Result<CacheCleanup, CacheError> {
    cleanup(root, max_bytes)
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
