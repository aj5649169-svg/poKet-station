//! Bounded worker process lifecycle.

use std::fs::File;
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use pocketstation_core::Endpoint;

use crate::cache::prune_cache;
use crate::executor::WorkerIdentity;
use crate::hostinfo;
use crate::paths::{BackendError, BackendPaths};

const READY_TIMEOUT: Duration = Duration::from_secs(10);
const READY_POLL: Duration = Duration::from_millis(50);

pub struct SpawnedWorker {
    pub endpoint: Endpoint,
    pub log_path: PathBuf,
    /// Private per-worker upstream cache root, when caching is enabled.
    pub cache_root: Option<PathBuf>,
    pub pid: u32,
    start_ticks: Option<u64>,
    child: Option<Child>,
}

impl SpawnedWorker {
    pub fn log_text(&self) -> String {
        std::fs::read_to_string(&self.log_path).unwrap_or_default()
    }

    pub fn cpu_ticks(&self) -> Option<u64> {
        hostinfo::process_cpu_ticks(self.pid)
    }

    pub fn identity(&self) -> WorkerIdentity {
        WorkerIdentity {
            pid: self.pid,
            start_ticks: self.start_ticks,
        }
    }

    pub fn terminate(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    pub fn is_running(&mut self) -> bool {
        match self.child.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(None)),
            None => false,
        }
    }
}

impl Drop for SpawnedWorker {
    fn drop(&mut self) {
        self.terminate();
    }
}

/// Controller-managed cache configuration for spawned workers.
///
/// Each worker gets its own private subdirectory. Upstream appends `rpc/` and
/// writes without atomic renames, so sharing one directory between concurrent
/// workers could interleave partial files. Isolation is enforced here, not by
/// upstream.
#[derive(Debug, Clone)]
pub struct WorkerCache {
    pub root: PathBuf,
    /// Preflight prune bound applied to each worker directory before startup.
    /// This is not a live quota.
    pub max_bytes: Option<u64>,
}

pub struct WorkerSet {
    workers: Vec<SpawnedWorker>,
}

impl WorkerSet {
    pub fn spawn(
        endpoints: &[Endpoint],
        backend: &BackendPaths,
        threads: u32,
        log_dir: &Path,
        session_id: &str,
        cache: Option<&WorkerCache>,
    ) -> Result<Self, BackendError> {
        std::fs::create_dir_all(log_dir).map_err(|source| BackendError::Io {
            path: log_dir.to_path_buf(),
            source,
        })?;
        let mut workers = Vec::with_capacity(endpoints.len());
        for (index, endpoint) in endpoints.iter().enumerate() {
            let cache_root = match cache {
                Some(cache) => Some(prepare_worker_cache(cache, index)?),
                None => None,
            };
            workers.push(spawn_worker(
                endpoint,
                backend,
                threads,
                log_dir,
                session_id,
                cache_root.as_deref(),
            )?);
        }
        Ok(Self { workers })
    }

    pub fn workers(&self) -> &[SpawnedWorker] {
        &self.workers
    }

    pub fn logs(&self) -> Vec<String> {
        self.workers.iter().map(SpawnedWorker::log_text).collect()
    }

    pub fn cpu_ticks(&self) -> Vec<Option<u64>> {
        self.workers.iter().map(SpawnedWorker::cpu_ticks).collect()
    }

    pub fn all_running(&mut self) -> bool {
        self.workers.iter_mut().all(SpawnedWorker::is_running)
    }

    pub fn terminate_all(&mut self) {
        for worker in &mut self.workers {
            worker.terminate();
        }
    }
}

impl Drop for WorkerSet {
    fn drop(&mut self) {
        self.terminate_all();
    }
}

/// Create a private cache directory for one spawned worker and apply the
/// preflight prune bound.
fn prepare_worker_cache(cache: &WorkerCache, index: usize) -> Result<PathBuf, BackendError> {
    let root = cache.root.join(format!("worker-{index}"));
    std::fs::create_dir_all(&root).map_err(|source| BackendError::Io {
        path: root.clone(),
        source,
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).map_err(
            |source| BackendError::Io {
                path: root.clone(),
                source,
            },
        )?;
    }
    if let Some(max_bytes) = cache.max_bytes {
        prune_cache(&root, max_bytes).map_err(|error| {
            BackendError::Spawn(format!(
                "cache preflight for {} failed: {error}",
                root.display()
            ))
        })?;
    }
    Ok(root)
}

pub fn spawn_worker(
    endpoint: &Endpoint,
    backend: &BackendPaths,
    threads: u32,
    log_dir: &Path,
    session_id: &str,
    cache_root: Option<&Path>,
) -> Result<SpawnedWorker, BackendError> {
    let log_path = log_dir.join(format!(
        "worker-{}-{}.log",
        endpoint.host.replace([':', '[', ']'], "_"),
        endpoint.port
    ));
    let log = File::create(&log_path).map_err(|source| BackendError::Io {
        path: log_path.clone(),
        source,
    })?;
    let stderr = log.try_clone().map_err(|source| BackendError::Io {
        path: log_path.clone(),
        source,
    })?;

    let mut command = Command::new(&backend.rpc_server);
    command
        .arg("-H")
        .arg(&endpoint.host)
        .arg("-p")
        .arg(endpoint.port.to_string())
        .arg("-t")
        .arg(threads.to_string())
        .env("GGML_RPC_DEBUG", "2")
        .env("POCKETSTATION_SESSION_ID", session_id)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(stderr));
    if let Some(cache_root) = cache_root {
        // Upstream: `-c` enables the cache; LLAMA_CACHE is the root and the
        // server appends `rpc/`.
        command.arg("-c").env("LLAMA_CACHE", cache_root);
    }
    configure_child_lifetime(&mut command);

    let mut child = command.spawn().map_err(|error| {
        BackendError::Spawn(format!("{}: {error}", backend.rpc_server.display()))
    })?;
    let pid = child.id();
    let start_ticks = hostinfo::process_start_ticks(pid);

    let deadline = Instant::now() + READY_TIMEOUT;
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
            return Err(BackendError::WorkerStartup {
                endpoint: endpoint.to_string(),
                seconds: READY_TIMEOUT.as_secs(),
                detail: format!("exited with {status}; log tail: {}", tail(&log_text, 8)),
            });
        }
        if let Some(address) = (endpoint.host.as_str(), endpoint.port)
            .to_socket_addrs()
            .ok()
            .and_then(|mut addresses| addresses.next())
        {
            if TcpStream::connect_timeout(&address, Duration::from_millis(250)).is_ok() {
                return Ok(SpawnedWorker {
                    endpoint: endpoint.clone(),
                    log_path,
                    cache_root: cache_root.map(Path::to_path_buf),
                    pid,
                    start_ticks,
                    child: Some(child),
                });
            }
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
            return Err(BackendError::WorkerStartup {
                endpoint: endpoint.to_string(),
                seconds: READY_TIMEOUT.as_secs(),
                detail: tail(&log_text, 8),
            });
        }
        std::thread::sleep(READY_POLL);
    }
}

/// Make child processes die if the controller exits unexpectedly.
///
/// This prevents orphaned RPC workers after Ctrl+C or a controller crash. It is
/// a lifetime guard only; it does not authenticate or encrypt the RPC channel.
pub(crate) fn configure_child_lifetime(command: &mut Command) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: pre_exec runs in the forked child before exec. prctl is
        // async-signal-safe and we only set a parent-death signal.
        unsafe {
            command.pre_exec(|| {
                // Best effort: some Android seccomp policies reject prctl. A
                // rejected lifetime guard must not prevent inference.
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                Ok(())
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = command;
    }
}

pub(crate) fn tail(text: &str, lines: usize) -> String {
    let collected: Vec<&str> = text.lines().collect();
    let start = collected.len().saturating_sub(lines);
    collected[start..].join("\n")
}
