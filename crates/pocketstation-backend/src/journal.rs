//! Persistent session journal and restart-safe cache cleanup.
//!
//! The pinned RPC server caches tensor payloads as files that carry no content
//! checksum, no completion marker and no atomic rename. A process killed while
//! writing can therefore leave a file that a later run would treat as a hit.
//!
//! A journal cannot fix upstream. What it can do is make *our* restarts
//! conservative: before inference we record which cache files already existed
//! (name, size, modification time). If a session never reaches `completed`,
//! every file that appeared or changed during it is treated as suspect and can
//! be removed before the cache is reused. Pre-existing files are left alone,
//! and only regular 16-hex names are ever touched.
//!
//! Snapshots cover controller-managed worker caches only. A manual remote
//! worker owns its local cache; the controller cannot and does not inspect it.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::cache::{list_cache_files, remove_cache_file, CacheEntry, CacheError};

pub const JOURNAL_SCHEMA: u32 = 1;
pub const STATUS_STARTED: &str = "started";
pub const STATUS_COMPLETED: &str = "completed";

#[derive(Debug, Error)]
pub enum JournalError {
    #[error("session directory {0} is not a directory")]
    NotADirectory(PathBuf),
    #[error("cannot create session directory {path}: {source}")]
    Create {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("session directory {path} is accessible by group/others; chmod 700 it")]
    Permissions { path: PathBuf },
    #[error("session id {0:?} is not a 32-character lowercase hexadecimal id")]
    InvalidId(String),
    #[error("session {id} was not found in {directory}")]
    NotFound { id: String, directory: PathBuf },
    #[error("cannot read session {path}: {source}")]
    Read {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("session {path} is not a valid journal record: {source}")]
    Parse {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error("cannot write session {path}: {source}")]
    Write {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("session {0} completed; refusing to treat its cache as suspect")]
    Completed(String),
    #[error("cache snapshot failed: {0}")]
    Cache(#[from] CacheError),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheSnapshot {
    pub root: String,
    pub files: Vec<CacheEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    pub schema: u32,
    pub session_id: String,
    pub started_unix_seconds: u64,
    pub finished_unix_seconds: Option<u64>,
    /// `started` or `completed`. A `started` record means the run never
    /// reported success: it was interrupted, failed or the controller died.
    pub status: String,
    pub mode: String,
    pub model_sha256: String,
    pub model_bytes: u64,
    pub ctx: u32,
    pub endpoints: Vec<String>,
    pub cache_before: Vec<CacheSnapshot>,
    pub cache_after: Vec<CacheSnapshot>,
    pub output_sha256: Option<String>,
    pub notes: Vec<String>,
}

pub struct SessionJournal {
    directory: PathBuf,
}

impl SessionJournal {
    /// Create or validate a private journal directory (mode 0700 on Unix).
    pub fn open(directory: &Path) -> Result<Self, JournalError> {
        if directory.as_os_str().is_empty() {
            return Err(JournalError::NotADirectory(directory.to_path_buf()));
        }
        let existed = directory.exists();
        std::fs::create_dir_all(directory).map_err(|source| JournalError::Create {
            path: directory.to_path_buf(),
            source,
        })?;
        if !directory.is_dir() {
            return Err(JournalError::NotADirectory(directory.to_path_buf()));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if !existed {
                std::fs::set_permissions(directory, std::fs::Permissions::from_mode(0o700))
                    .map_err(|source| JournalError::Create {
                        path: directory.to_path_buf(),
                        source,
                    })?;
            }
            let mode = std::fs::metadata(directory)
                .map_err(|source| JournalError::Create {
                    path: directory.to_path_buf(),
                    source,
                })?
                .permissions()
                .mode();
            if mode & 0o077 != 0 {
                return Err(JournalError::Permissions {
                    path: directory.to_path_buf(),
                });
            }
        }
        Ok(Self {
            directory: directory.to_path_buf(),
        })
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    fn record_path(&self, session_id: &str) -> Result<PathBuf, JournalError> {
        let valid = session_id.len() == 32
            && session_id
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase());
        if !valid {
            return Err(JournalError::InvalidId(session_id.to_owned()));
        }
        Ok(self.directory.join(format!("{session_id}.json")))
    }

    /// Write a record atomically: a private temporary file is synced and then
    /// renamed over the previous version, so a crash cannot leave half a JSON
    /// document behind.
    pub fn write(&self, record: &SessionRecord) -> Result<(), JournalError> {
        let path = self.record_path(&record.session_id)?;
        let body = serde_json::to_vec_pretty(record).map_err(|source| JournalError::Parse {
            path: path.clone(),
            source,
        })?;
        let temporary = self.directory.join(format!(".{}.tmp", record.session_id));
        {
            let mut options = std::fs::OpenOptions::new();
            options.write(true).create(true).truncate(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let mut file = options
                .open(&temporary)
                .map_err(|source| JournalError::Write {
                    path: temporary.clone(),
                    source,
                })?;
            use std::io::Write;
            file.write_all(&body)
                .and_then(|_| file.sync_all())
                .map_err(|source| JournalError::Write {
                    path: temporary.clone(),
                    source,
                })?;
        }
        std::fs::rename(&temporary, &path).map_err(|source| {
            let _ = std::fs::remove_file(&temporary);
            JournalError::Write {
                path: path.clone(),
                source,
            }
        })?;
        Ok(())
    }

    pub fn load(&self, session_id: &str) -> Result<SessionRecord, JournalError> {
        let path = self.record_path(session_id)?;
        let bytes = std::fs::read(&path).map_err(|source| JournalError::Read {
            path: path.clone(),
            source,
        })?;
        serde_json::from_slice(&bytes).map_err(|source| JournalError::Parse { path, source })
    }

    /// All records, newest first.
    pub fn records(&self) -> Result<Vec<SessionRecord>, JournalError> {
        let entries = match std::fs::read_dir(&self.directory) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(source) => {
                return Err(JournalError::Read {
                    path: self.directory.clone(),
                    source,
                })
            }
        };
        let mut records = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|source| JournalError::Read {
                path: self.directory.clone(),
                source,
            })?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !name.ends_with(".json") {
                continue;
            }
            let id = name.trim_end_matches(".json");
            let record = self.load(id).map_err(|error| match error {
                JournalError::InvalidId(_) => JournalError::NotFound {
                    id: id.to_owned(),
                    directory: self.directory.clone(),
                },
                other => other,
            })?;
            records.push(record);
        }
        records.sort_by(|left, right| {
            right
                .started_unix_seconds
                .cmp(&left.started_unix_seconds)
                .then_with(|| right.session_id.cmp(&left.session_id))
        });
        Ok(records)
    }
}

pub fn unix_seconds_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

/// Record which cache files exist right now, for later comparison.
pub fn snapshot_cache(roots: &[PathBuf]) -> Result<Vec<CacheSnapshot>, JournalError> {
    let mut snapshots = Vec::with_capacity(roots.len());
    for root in roots {
        snapshots.push(CacheSnapshot {
            root: root.display().to_string(),
            files: list_cache_files(root)?,
        });
    }
    Ok(snapshots)
}

#[derive(Debug, Clone, Serialize)]
pub struct RootCleanup {
    pub root: String,
    pub removed: Vec<String>,
    pub removed_bytes: u64,
    pub kept: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SuspectCacheCleanup {
    pub session_id: String,
    pub roots: Vec<RootCleanup>,
}

/// Remove cache files that appeared or changed after an interrupted session's
/// snapshot. Files already present with the same size and modification time are
/// kept: they were complete before this session started.
pub fn clean_incomplete_cache(record: &SessionRecord) -> Result<SuspectCacheCleanup, JournalError> {
    if record.status == STATUS_COMPLETED {
        return Err(JournalError::Completed(record.session_id.clone()));
    }
    let mut roots = Vec::with_capacity(record.cache_before.len());
    for snapshot in &record.cache_before {
        let root = PathBuf::from(&snapshot.root);
        let mut removed = Vec::new();
        let mut removed_bytes = 0u64;
        let mut kept = 0u64;
        for file in list_cache_files(&root)? {
            let previous = snapshot.files.iter().find(|entry| entry.name == file.name);
            let unchanged = previous.is_some_and(|entry| {
                entry.bytes == file.bytes
                    && entry.modified_unix_seconds == file.modified_unix_seconds
            });
            if unchanged {
                kept = kept.saturating_add(1);
                continue;
            }
            if remove_cache_file(&root, &file.name)? {
                removed_bytes = removed_bytes.saturating_add(file.bytes);
                removed.push(file.name);
            }
        }
        roots.push(RootCleanup {
            root: snapshot.root.clone(),
            removed,
            removed_bytes,
            kept,
        });
    }
    Ok(SuspectCacheCleanup {
        session_id: record.session_id.clone(),
        roots,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_dir(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "pocketstation-journal-test-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        path
    }

    fn session_id() -> String {
        format!("{:032x}", 0xabcdu128)
    }

    fn record(session_id: &str, status: &str, cache_before: Vec<CacheSnapshot>) -> SessionRecord {
        SessionRecord {
            schema: JOURNAL_SCHEMA,
            session_id: session_id.to_owned(),
            started_unix_seconds: unix_seconds_now(),
            finished_unix_seconds: None,
            status: status.to_owned(),
            mode: "multiprocess_host".to_owned(),
            model_sha256: "00".repeat(32),
            model_bytes: 1024,
            ctx: 64,
            endpoints: vec!["127.0.0.1:50052".to_owned()],
            cache_before,
            cache_after: Vec::new(),
            output_sha256: None,
            notes: vec!["test".to_owned()],
        }
    }

    fn write_cache(root: &Path, name: &str, bytes: &[u8]) {
        std::fs::create_dir_all(root.join("rpc")).expect("rpc dir");
        let mut file = std::fs::File::create(root.join("rpc").join(name)).expect("cache file");
        file.write_all(bytes).expect("write cache");
    }

    #[test]
    fn journal_round_trips_records_and_is_private() {
        let dir = temp_dir("roundtrip");
        let journal = SessionJournal::open(&dir).expect("open");
        let id = session_id();
        journal
            .write(&record(&id, STATUS_STARTED, Vec::new()))
            .expect("write");
        let loaded = journal.load(&id).expect("load");
        assert_eq!(loaded.session_id, id);
        assert_eq!(loaded.status, STATUS_STARTED);
        assert_eq!(journal.records().expect("records").len(), 1);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700);
            let mode = std::fs::metadata(dir.join(format!("{id}.json")))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_unsafe_session_ids_and_a_public_directory() {
        let dir = temp_dir("ids");
        let journal = SessionJournal::open(&dir).expect("open");
        let bad_ids = vec![
            String::new(),
            "../../etc/passwd".to_owned(),
            "ABCDEF".to_owned(),
            "a".repeat(31),
            format!("{:032X}", 0xabcdu128),
        ];
        for bad in bad_ids {
            assert!(
                matches!(journal.load(&bad), Err(JournalError::InvalidId(_))),
                "accepted {bad:?}"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
            assert!(matches!(
                SessionJournal::open(&dir),
                Err(JournalError::Permissions { .. })
            ));
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn cleanup_removes_only_files_written_after_an_interrupted_snapshot() {
        let dir = temp_dir("cleanup");
        let cache = dir.join("cache");
        write_cache(&cache, "0123456789abcdef", b"complete");
        std::fs::create_dir_all(cache.join("rpc")).unwrap();
        std::fs::write(cache.join("rpc/notes.txt"), b"keep").unwrap();
        // Work around coarse filesystem timestamps: the pre-existing file keeps
        // its identity, and cleanup compares size and mtime.
        let before = snapshot_cache(std::slice::from_ref(&cache)).expect("snapshot");
        write_cache(&cache, "fedcba9876543210", b"partial");
        let interrupted = record(&session_id(), STATUS_STARTED, before);

        let cleanup = clean_incomplete_cache(&interrupted).expect("cleanup");
        assert_eq!(cleanup.roots.len(), 1);
        assert_eq!(cleanup.roots[0].removed, vec!["fedcba9876543210"]);
        assert_eq!(cleanup.roots[0].removed_bytes, 7);
        assert_eq!(cleanup.roots[0].kept, 1);
        assert!(cache.join("rpc/0123456789abcdef").is_file());
        assert!(!cache.join("rpc/fedcba9876543210").exists());
        assert!(cache.join("rpc/notes.txt").is_file());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_completed_session_is_never_treated_as_suspect() {
        let dir = temp_dir("completed");
        let cache = dir.join("cache");
        write_cache(&cache, "0123456789abcdef", b"complete");
        let before = snapshot_cache(std::slice::from_ref(&cache)).expect("snapshot");
        let completed = record(&session_id(), STATUS_COMPLETED, before);
        assert!(matches!(
            clean_incomplete_cache(&completed),
            Err(JournalError::Completed(_))
        ));
        assert!(cache.join("rpc/0123456789abcdef").is_file());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn records_are_sorted_newest_first() {
        let dir = temp_dir("order");
        let journal = SessionJournal::open(&dir).expect("open");
        let mut older = record(&format!("{:032x}", 1), STATUS_COMPLETED, Vec::new());
        older.started_unix_seconds = 100;
        let mut newer = record(&format!("{:032x}", 2), STATUS_COMPLETED, Vec::new());
        newer.started_unix_seconds = 200;
        journal.write(&older).expect("older");
        journal.write(&newer).expect("newer");
        let records = journal.records().expect("records");
        assert_eq!(records[0].started_unix_seconds, 200);
        assert_eq!(records[1].started_unix_seconds, 100);
        let _ = std::fs::remove_dir_all(dir);
    }
}
