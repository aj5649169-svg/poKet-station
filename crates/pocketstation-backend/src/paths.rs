//! Locate and verify the pinned native backend binaries.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// llama.cpp release used for this implementation.
pub const EXPECTED_LLAMA_PIN: &str = "03813c56e47f6cd7a9b9bc2ad8edcebed88ce342";
pub const EXPECTED_LLAMA_TAG: &str = "b12658";
pub const MANIFEST_NAME: &str = "backend-manifest.json";

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("backend directory {0} does not exist")]
    MissingDirectory(PathBuf),
    #[error("backend binary {0} is missing; run scripts/build-backend.sh")]
    MissingBinary(PathBuf),
    #[error("cannot read {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("backend manifest is missing at {0}; run scripts/build-backend.sh")]
    MissingManifest(PathBuf),
    #[error("backend manifest is invalid: {0}")]
    InvalidManifest(String),
    #[error("backend pin mismatch: expected {expected}, manifest says {actual}")]
    PinMismatch { expected: String, actual: String },
    #[error("backend binary {path} hash mismatch: expected {expected}, got {actual}")]
    HashMismatch {
        path: PathBuf,
        expected: String,
        actual: String,
    },
    #[error("backend {0} could not be verified: {1}; rebuild with scripts/build-backend.sh")]
    Unverified(PathBuf, String),
    #[error("worker spawn failed: {0}")]
    Spawn(String),
    #[error("worker {endpoint} did not become ready within {seconds}s: {detail}")]
    WorkerStartup {
        endpoint: String,
        seconds: u64,
        detail: String,
    },
    #[error("inference timed out after {seconds}s")]
    Timeout { seconds: u64, stderr_tail: String },
    #[error("inference cancelled by user")]
    Cancelled,
    #[error("worker process {pid} exited during inference; cancelling the request")]
    WorkerLost { pid: u32 },
    #[error("native executor {stream} exceeded the {limit}-byte capture limit")]
    OutputLimit { stream: &'static str, limit: u64 },
    #[error("native executor exited with code {code}: {message}")]
    ExecutorFailed { code: i32, message: String },
    #[error("native executor returned malformed evidence: {0}")]
    InvalidEvidence(String),
    #[error("not enough workers: {found} found, at least 2 required for distributed execution")]
    TooFewWorkers { found: usize },
    #[error("worker participation check failed: {0}")]
    Participation(String),
    #[error("I/O error: {0}")]
    StdIo(#[from] std::io::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendManifest {
    pub schema: u32,
    pub llama_pin: String,
    pub llama_tag: String,
    pub executor_sha256: String,
    pub rpc_server_sha256: String,
}

#[derive(Debug, Clone)]
pub struct BackendPaths {
    pub executor: PathBuf,
    pub rpc_server: PathBuf,
    pub manifest: BackendManifest,
}

impl BackendPaths {
    pub fn discover(explicit: Option<&Path>, verify: bool) -> Result<Self, BackendError> {
        let root = if let Some(root) = explicit
            .map(Path::to_path_buf)
            .or_else(|| std::env::var_os("POCKETSTATION_BACKEND_DIR").map(PathBuf::from))
        {
            root
        } else {
            default_backend_roots()
                .into_iter()
                .find(|candidate| has_backend_binaries(candidate))
                .unwrap_or_else(|| PathBuf::from("native/build"))
        };

        if !root.is_dir() {
            return Err(BackendError::MissingDirectory(root));
        }

        let executor = first_existing(&[
            root.join("pocketstation-exec"),
            root.join("bin/pocketstation-exec"),
        ])
        .ok_or_else(|| BackendError::MissingBinary(root.join("pocketstation-exec")))?;
        let rpc_server = first_existing(&[
            root.join("bin/ggml-rpc-server"),
            root.join("ggml-rpc-server"),
        ])
        .ok_or_else(|| BackendError::MissingBinary(root.join("bin/ggml-rpc-server")))?;

        let manifest_path = root.join(MANIFEST_NAME);
        let manifest: BackendManifest = if manifest_path.is_file() {
            let bytes = std::fs::read(&manifest_path).map_err(|source| BackendError::Io {
                path: manifest_path.clone(),
                source,
            })?;
            serde_json::from_slice(&bytes)
                .map_err(|error| BackendError::InvalidManifest(error.to_string()))?
        } else if verify {
            return Err(BackendError::MissingManifest(manifest_path));
        } else {
            BackendManifest {
                schema: 1,
                llama_pin: EXPECTED_LLAMA_PIN.to_owned(),
                llama_tag: EXPECTED_LLAMA_TAG.to_owned(),
                executor_sha256: String::new(),
                rpc_server_sha256: String::new(),
            }
        };

        if manifest.schema != 1 {
            return Err(BackendError::InvalidManifest(format!(
                "unsupported schema {}",
                manifest.schema
            )));
        }
        if manifest.llama_pin != EXPECTED_LLAMA_PIN {
            return Err(BackendError::PinMismatch {
                expected: EXPECTED_LLAMA_PIN.to_owned(),
                actual: manifest.llama_pin,
            });
        }

        if verify {
            verify_hash(&executor, &manifest.executor_sha256)?;
            verify_hash(&rpc_server, &manifest.rpc_server_sha256)?;
        }

        Ok(Self {
            executor,
            rpc_server,
            manifest,
        })
    }
}

fn first_existing(paths: &[PathBuf]) -> Option<PathBuf> {
    paths.iter().find(|path| path.is_file()).cloned()
}

/// Candidate backend roots, most specific first:
/// - next to the CLI binary (installed package `bin/`),
/// - the package root one level above `bin/`,
/// - the development build directory.
fn default_backend_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(executable) = std::env::current_exe() {
        if let Some(directory) = executable.parent() {
            roots.push(directory.to_path_buf());
            if let Some(parent) = directory.parent() {
                roots.push(parent.to_path_buf());
            }
        }
    }
    roots.push(PathBuf::from("native/build"));
    roots
}

fn has_backend_binaries(root: &Path) -> bool {
    let executor =
        root.join("pocketstation-exec").is_file() || root.join("bin/pocketstation-exec").is_file();
    let rpc = root.join("ggml-rpc-server").is_file() || root.join("bin/ggml-rpc-server").is_file();
    executor && rpc && root.join(MANIFEST_NAME).is_file()
}

fn verify_hash(path: &Path, expected: &str) -> Result<(), BackendError> {
    if expected.is_empty() {
        return Err(BackendError::Unverified(
            path.to_path_buf(),
            "manifest has no hash".to_owned(),
        ));
    }
    let actual = sha256_file(path)?;
    if !actual.eq_ignore_ascii_case(expected) {
        return Err(BackendError::HashMismatch {
            path: path.to_path_buf(),
            expected: expected.to_owned(),
            actual,
        });
    }
    Ok(())
}

pub fn sha256_file(path: &Path) -> Result<String, BackendError> {
    let mut file = std::fs::File::open(path).map_err(|source| BackendError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        use std::io::Read;
        let read = file.read(&mut buffer).map_err(|source| BackendError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub fn manifest_for_paths(
    llama_pin: &str,
    llama_tag: &str,
    executor: &Path,
    rpc_server: &Path,
) -> Result<BackendManifest, BackendError> {
    Ok(BackendManifest {
        schema: 1,
        llama_pin: llama_pin.to_owned(),
        llama_tag: llama_tag.to_owned(),
        executor_sha256: sha256_file(executor)?,
        rpc_server_sha256: sha256_file(rpc_server)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn package_root_is_preferred_over_bin_without_manifest() {
        let root = std::env::temp_dir().join(format!(
            "pocketstation-discovery-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let bin = root.join("bin");
        std::fs::create_dir_all(&bin).expect("create temp package");
        std::fs::write(bin.join("pocketstation-exec"), b"exec").expect("exec");
        std::fs::write(bin.join("ggml-rpc-server"), b"rpc").expect("rpc");
        std::fs::write(root.join(MANIFEST_NAME), b"{}").expect("manifest");

        assert!(has_backend_binaries(&root), "package root must be usable");
        assert!(
            !has_backend_binaries(&bin),
            "bin without a manifest must not shadow the package root"
        );
        std::fs::remove_dir_all(&root).expect("cleanup");
    }
}
