//! Run the native executor and capture bounded evidence.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use pocketstation_core::{parse_backend_evidence, BackendEvidence, Endpoint};
use serde::{Deserialize, Serialize};

use crate::hostinfo;
use crate::network::{ProxySnapshot, ProxyStats};
use crate::paths::{BackendError, BackendPaths};
use crate::process::{configure_child_lifetime, tail};

/// A live worker process. `start_ticks` prevents a recycled PID from being
/// mistaken for the original worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerIdentity {
    pub pid: u32,
    pub start_ticks: Option<u64>,
}

impl WorkerIdentity {
    pub fn capture(pid: u32) -> Self {
        Self {
            pid,
            start_ticks: hostinfo::process_start_ticks(pid),
        }
    }
}

#[derive(Debug, Clone)]
pub struct InferenceRequest {
    /// Identity for this controller invocation. The native executor echoes it
    /// in its metric so output from another run cannot be accepted.
    pub session_id: String,
    pub model: PathBuf,
    pub prompt: String,
    pub ctx: u32,
    pub max_tokens: u32,
    pub threads: u32,
    pub endpoints: Vec<Endpoint>,
    pub tensor_split: Vec<f32>,
    pub timeout: Duration,
    pub baseline: bool,
    /// Spawned workers, monitored so a crash or PID reuse aborts inference.
    pub worker_identities: Vec<WorkerIdentity>,
    /// Set by the CLI's Ctrl+C handler. Checked by the executor polling loop.
    pub cancel: Option<Arc<AtomicBool>>,
    /// When non-empty, phase markers snapshot these proxy counters. The
    /// executor also acknowledges each marker before continuing.
    pub proxies: Vec<Arc<ProxyStats>>,
    pub phase_sync: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ExecutorMetric {
    pub schema: u32,
    pub session_id: String,
    pub backend: String,
    pub backend_pin: String,
    pub ttft_us: u64,
    pub total_us: u64,
    /// Prompt evaluation wall time. Schema 2 metrics do not report it.
    #[serde(default)]
    pub prompt_eval_us: Option<u64>,
    pub prompt_tokens: u32,
    pub output_tokens: u32,
    pub ctx: u32,
    pub max_tokens: u32,
    pub model_size_bytes: u64,
    pub model_params: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DeviceReport {
    pub index: u32,
    pub name: String,
    pub description: String,
    pub free_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PhaseMarker {
    pub phase: String,
    pub elapsed_us: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PhaseRecord {
    pub phase: String,
    pub elapsed_us: u64,
    pub proxies: Vec<ProxySnapshot>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RpcSetup {
    pub index: u32,
    pub elapsed_us: u64,
}

#[derive(Debug, Clone)]
pub struct ExecutorOutput {
    pub stdout: Vec<u8>,
    pub stderr: String,
    pub metric: ExecutorMetric,
    pub devices: Vec<DeviceReport>,
    pub evidence: BackendEvidence,
    pub phases: Vec<PhaseRecord>,
    pub rpc_setup: Vec<RpcSetup>,
    pub duration: Duration,
}

impl ExecutorOutput {
    pub fn output_escaped(&self) -> String {
        escape_bytes(&self.stdout)
    }
}

pub fn run_inference(
    backend: &BackendPaths,
    request: &InferenceRequest,
) -> Result<ExecutorOutput, BackendError> {
    let mut command = Command::new(&backend.executor);
    command
        .env("POCKETSTATION_SESSION_ID", &request.session_id)
        .arg("--model")
        .arg(&request.model)
        .arg("--prompt")
        .arg(&request.prompt)
        .arg("--ctx")
        .arg(request.ctx.to_string())
        .arg("--max-tokens")
        .arg(request.max_tokens.to_string())
        .arg("--threads")
        .arg(request.threads.to_string());
    if request.phase_sync {
        command.arg("--phase-sync");
    }
    command
        .stdin(if request.phase_sync {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if request.baseline {
        command.arg("--baseline");
    } else {
        for endpoint in &request.endpoints {
            command.arg("--rpc").arg(endpoint.to_string());
        }
        if !request.tensor_split.is_empty() {
            command.arg("--tensor-split").arg(
                request
                    .tensor_split
                    .iter()
                    .map(|value| format!("{value:.6}"))
                    .collect::<Vec<_>>()
                    .join(","),
            );
        }
    }
    configure_child_lifetime(&mut command);

    let started = Instant::now();
    let mut child = command
        .spawn()
        .map_err(|error| BackendError::Spawn(format!("{}: {error}", backend.executor.display())))?;
    let Some(stdout_pipe) = child.stdout.take() else {
        stop_child(&mut child);
        return Err(BackendError::InvalidEvidence(
            "executor stdout pipe missing".to_owned(),
        ));
    };
    let Some(stderr_pipe) = child.stderr.take() else {
        stop_child(&mut child);
        return Err(BackendError::InvalidEvidence(
            "executor stderr pipe missing".to_owned(),
        ));
    };
    let stdin_pipe = if request.phase_sync {
        match child.stdin.take() {
            Some(pipe) => Some(pipe),
            None => {
                stop_child(&mut child);
                return Err(BackendError::InvalidEvidence(
                    "executor stdin pipe missing".to_owned(),
                ));
            }
        }
    } else {
        None
    };

    let stdout_reader = std::thread::spawn(move || read_bounded(stdout_pipe, MAX_STDOUT_BYTES));
    let proxies = request.proxies.clone();
    let phase_sync = request.phase_sync;
    let stderr_reader = std::thread::spawn(move || {
        read_stderr_bounded(
            stderr_pipe,
            stdin_pipe,
            proxies,
            phase_sync,
            MAX_STDERR_BYTES,
        )
    });

    let status = loop {
        if request
            .cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            stop_child(&mut child);
            let _ = stdout_reader.join();
            let _ = stderr_reader.join();
            return Err(BackendError::Cancelled);
        }
        for worker in &request.worker_identities {
            if !process_alive(worker) {
                stop_child(&mut child);
                let _ = stdout_reader.join();
                let _ = stderr_reader.join();
                return Err(BackendError::WorkerLost { pid: worker.pid });
            }
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if started.elapsed() >= request.timeout {
                    stop_child(&mut child);
                    let _ = stdout_reader.join();
                    let stderr = stderr_reader
                        .join()
                        .unwrap_or((Vec::new(), false, Vec::new()))
                        .0;
                    return Err(BackendError::Timeout {
                        seconds: request.timeout.as_secs(),
                        stderr_tail: tail(&String::from_utf8_lossy(&stderr), 12),
                    });
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(error) => {
                stop_child(&mut child);
                let _ = stdout_reader.join();
                let _ = stderr_reader.join();
                return Err(BackendError::StdIo(error));
            }
        }
    };

    let (stdout, stdout_truncated) = stdout_reader.join().unwrap_or_else(|_| (Vec::new(), false));
    let (stderr_bytes, stderr_truncated, phases) = stderr_reader
        .join()
        .unwrap_or_else(|_| (Vec::new(), false, Vec::new()));
    let stderr = String::from_utf8_lossy(&stderr_bytes).into_owned();

    if stdout_truncated {
        return Err(BackendError::OutputLimit {
            stream: "stdout",
            limit: MAX_STDOUT_BYTES,
        });
    }
    if stderr_truncated {
        return Err(BackendError::OutputLimit {
            stream: "stderr",
            limit: MAX_STDERR_BYTES,
        });
    }
    let duration = started.elapsed();

    if !status.success() {
        return Err(BackendError::ExecutorFailed {
            code: status.code().unwrap_or(-1),
            message: tail(&stderr, 16),
        });
    }

    let metric = parse_marker::<ExecutorMetric>(&stderr, "POCKETSTATION_METRIC")
        .ok_or_else(|| BackendError::InvalidEvidence("missing POCKETSTATION_METRIC".to_owned()))?;
    let devices = parse_marker_lines::<DeviceReport>(&stderr, "POCKETSTATION_DEVICE");
    let rpc_setup = parse_marker_lines::<RpcSetup>(&stderr, "POCKETSTATION_RPC_SETUP");
    let evidence = parse_backend_evidence(&stderr);

    Ok(ExecutorOutput {
        stdout,
        stderr,
        metric,
        devices,
        evidence,
        phases,
        rpc_setup,
        duration,
    })
}

const MAX_STDOUT_BYTES: u64 = 16 * 1024 * 1024;
const MAX_STDERR_BYTES: u64 = 16 * 1024 * 1024;

fn stop_child(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

/// Drain a pipe without ever retaining more than `limit` bytes.
fn read_bounded<R: Read>(mut reader: R, limit: u64) -> (Vec<u8>, bool) {
    let mut collected = Vec::new();
    let mut total = 0u64;
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        };
        total = total.saturating_add(read as u64);
        let remaining = limit.saturating_sub(collected.len() as u64);
        if remaining > 0 {
            let take = usize::try_from(remaining.min(read as u64)).unwrap_or(0);
            collected.extend_from_slice(&buffer[..take]);
        }
    }
    (collected, total > limit)
}

/// Read stderr without retaining more than `limit` bytes. Phase markers are
/// handled as they arrive: snapshot every worker proxy and, in synchronized
/// mode, release the executor so no RPC bytes cross the phase boundary.
fn read_stderr_bounded<R: Read>(
    reader: R,
    mut stdin: Option<ChildStdin>,
    proxies: Vec<Arc<ProxyStats>>,
    phase_sync: bool,
    limit: u64,
) -> (Vec<u8>, bool, Vec<PhaseRecord>) {
    let mut reader = BufReader::new(reader);
    let mut collected = Vec::new();
    let mut phases = Vec::new();
    let mut total = 0u64;
    let mut line = Vec::new();
    loop {
        line.clear();
        match reader.read_until(b'\n', &mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
        total = total.saturating_add(line.len() as u64);
        let remaining = limit.saturating_sub(collected.len() as u64);
        if remaining > 0 {
            let take = usize::try_from(remaining.min(line.len() as u64)).unwrap_or(0);
            collected.extend_from_slice(&line[..take]);
        }
        let text = String::from_utf8_lossy(&line);
        if let Some(marker) = text
            .trim_end()
            .strip_prefix("POCKETSTATION_PHASE ")
            .and_then(|rest| serde_json::from_str::<PhaseMarker>(rest).ok())
        {
            phases.push(PhaseRecord {
                phase: marker.phase,
                elapsed_us: marker.elapsed_us,
                proxies: proxies.iter().map(|stats| stats.snapshot()).collect(),
            });
            if phase_sync {
                if let Some(pipe) = stdin.as_mut() {
                    if pipe.write_all(b"1").and_then(|_| pipe.flush()).is_err() {
                        // Closing stdin makes the executor's fgetc return EOF,
                        // so it proceeds instead of blocking forever.
                        stdin = None;
                    }
                }
            }
        }
    }
    (collected, total > limit, phases)
}

fn process_alive(worker: &WorkerIdentity) -> bool {
    #[cfg(target_os = "linux")]
    {
        let Ok(stat) = std::fs::read_to_string(format!("/proc/{}/stat", worker.pid)) else {
            return false;
        };
        let Some((_, rest)) = stat.rsplit_once(')') else {
            return false;
        };
        let mut fields = rest.split_whitespace();
        // Field 3 is the process state; zombies are no longer computing.
        if fields.next() == Some("Z") {
            return false;
        }
        if let Some(expected) = worker.start_ticks {
            let actual = hostinfo::process_start_ticks(worker.pid);
            if actual != Some(expected) {
                return false;
            }
        }
        true
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = worker;
        true
    }
}

fn parse_marker<T: for<'de> Deserialize<'de>>(log: &str, marker: &str) -> Option<T> {
    log.lines().find_map(|line| {
        line.strip_prefix(marker)
            .and_then(|rest| serde_json::from_str(rest.trim()).ok())
    })
}

fn parse_marker_lines<T: for<'de> Deserialize<'de>>(log: &str, marker: &str) -> Vec<T> {
    log.lines()
        .filter_map(|line| {
            line.strip_prefix(marker)
                .and_then(|rest| serde_json::from_str(rest.trim()).ok())
        })
        .collect()
}

pub fn escape_bytes(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len());
    for &byte in bytes {
        match byte {
            b'\n' => output.push_str("\\n"),
            b'\r' => output.push_str("\\r"),
            b'\t' => output.push_str("\\t"),
            b'\\' => output.push_str("\\\\"),
            0x20..=0x7e => output.push(byte as char),
            other => output.push_str(&format!("\\x{other:02x}")),
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_binary_output_without_dropping_bytes() {
        assert_eq!(escape_bytes(b"ok\n\xca\x13\\"), "ok\\n\\xca\\x13\\\\");
    }

    #[test]
    fn current_process_is_alive() {
        assert!(process_alive(&WorkerIdentity::capture(std::process::id())));
    }

    #[test]
    fn recycled_pid_identity_is_rejected() {
        let mut identity = WorkerIdentity::capture(std::process::id());
        identity.start_ticks = Some(u64::MAX);
        assert!(!process_alive(&identity));
    }

    #[test]
    fn bounded_reader_retains_only_the_limit() {
        let (bytes, truncated) = read_bounded(&b"abcdef"[..], 3);
        assert_eq!(bytes, b"abc");
        assert!(truncated);
        let (bytes, truncated) = read_bounded(&b"abc"[..], 3);
        assert_eq!(bytes, b"abc");
        assert!(!truncated);
    }

    #[cfg(unix)]
    fn fake_backend(script: &str) -> (std::path::PathBuf, BackendPaths) {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!(
            "pocketstation-executor-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&root).expect("temp backend");
        let executor = root.join("pocketstation-exec");
        std::fs::write(&executor, script).expect("script");
        std::fs::set_permissions(&executor, std::fs::Permissions::from_mode(0o755))
            .expect("exec bit");
        let paths = BackendPaths {
            executor: executor.clone(),
            rpc_server: executor,
            manifest: crate::BackendManifest {
                schema: 1,
                llama_pin: crate::EXPECTED_LLAMA_PIN.to_owned(),
                llama_tag: crate::EXPECTED_LLAMA_TAG.to_owned(),
                executor_sha256: String::new(),
                rpc_server_sha256: String::new(),
            },
        };
        (root, paths)
    }

    #[cfg(unix)]
    fn request(cancel: Option<Arc<AtomicBool>>, workers: Vec<u32>) -> InferenceRequest {
        InferenceRequest {
            session_id: "test".to_owned(),
            model: PathBuf::from("unused.gguf"),
            prompt: "unused".to_owned(),
            ctx: 8,
            max_tokens: 1,
            threads: 1,
            endpoints: Vec::new(),
            tensor_split: Vec::new(),
            timeout: Duration::from_secs(10),
            baseline: true,
            worker_identities: workers.into_iter().map(WorkerIdentity::capture).collect(),
            cancel,
            proxies: Vec::new(),
            phase_sync: false,
        }
    }

    #[cfg(unix)]
    #[test]
    fn cancellation_kills_the_executor() {
        let (root, backend) = fake_backend("#!/bin/sh\nexec sleep 5\n");
        let flag = Arc::new(AtomicBool::new(false));
        let trigger = flag.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            trigger.store(true, Ordering::SeqCst);
        });
        let started = Instant::now();
        let result = run_inference(&backend, &request(Some(flag), Vec::new()));
        assert!(matches!(result, Err(BackendError::Cancelled)), "{result:?}");
        assert!(started.elapsed() < Duration::from_secs(3));
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn timeout_kills_the_executor_and_drains_pipes() {
        let (root, backend) = fake_backend("#!/bin/sh\nexec sleep 5\n");
        let mut timed = request(None, Vec::new());
        timed.timeout = Duration::from_millis(200);
        let started = Instant::now();
        let result = run_inference(&backend, &timed);
        assert!(
            matches!(result, Err(BackendError::Timeout { .. })),
            "{result:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(3));
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn phase_sync_releases_the_executor_after_snapshotting() {
        let (root, backend) = fake_backend(
            "#!/bin/sh\n\
             printf 'POCKETSTATION_PHASE {\"phase\":\"start\",\"elapsed_us\":1}\n' >&2\n\
             dd bs=1 count=1 of=/dev/null 2>/dev/null\n\
             printf 'POCKETSTATION_METRIC {\"schema\":2,\"session_id\":\"test\",\"backend\":\"llama.cpp\",\"backend_pin\":\"test\",\"ttft_us\":1,\"total_us\":2,\"prompt_tokens\":1,\"output_tokens\":1,\"ctx\":8,\"max_tokens\":1,\"model_size_bytes\":1,\"model_params\":1}\n' >&2\n",
        );
        let mut synced = request(None, Vec::new());
        synced.phase_sync = true;
        let output = run_inference(&backend, &synced).expect("synced run");
        assert_eq!(output.phases.len(), 1);
        assert_eq!(output.phases[0].phase, "start");
        assert!(output.phases[0].proxies.is_empty());
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn worker_exit_aborts_the_executor() {
        let (root, backend) = fake_backend("#!/bin/sh\nexec sleep 5\n");
        let mut worker = Command::new("sleep")
            .arg("5")
            .spawn()
            .expect("spawn fake worker");
        let pid = worker.id();
        let killer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            let _ = worker.kill();
            let _ = worker.wait();
        });
        let started = Instant::now();
        let result = run_inference(&backend, &request(None, vec![pid]));
        assert!(
            matches!(result, Err(BackendError::WorkerLost { pid: lost }) if lost == pid),
            "{result:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(3));
        killer.join().expect("killer thread");
        let _ = std::fs::remove_dir_all(root);
    }
}
