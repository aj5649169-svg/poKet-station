//! Run the native executor and capture bounded evidence.

use std::io::Read;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use pocketstation_core::{parse_backend_evidence, BackendEvidence, Endpoint};
use serde::{Deserialize, Serialize};

use crate::paths::{BackendError, BackendPaths};
use crate::process::{configure_child_lifetime, tail};

#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub model: PathBuf,
    pub prompt: String,
    pub ctx: u32,
    pub max_tokens: u32,
    pub threads: u32,
    pub endpoints: Vec<Endpoint>,
    pub tensor_split: Vec<f32>,
    pub timeout: Duration,
    pub baseline: bool,
    /// Spawned worker PIDs, monitored so a worker crash aborts inference.
    pub worker_pids: Vec<u32>,
    /// Set by the CLI's Ctrl+C handler. Checked by the executor polling loop.
    pub cancel: Option<Arc<AtomicBool>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ExecutorMetric {
    pub schema: u32,
    pub backend: String,
    pub backend_pin: String,
    pub ttft_us: u64,
    pub total_us: u64,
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

#[derive(Debug, Clone)]
pub struct ExecutorOutput {
    pub stdout: Vec<u8>,
    pub stderr: String,
    pub metric: ExecutorMetric,
    pub devices: Vec<DeviceReport>,
    pub evidence: BackendEvidence,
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
        .arg("--model")
        .arg(&request.model)
        .arg("--prompt")
        .arg(&request.prompt)
        .arg("--ctx")
        .arg(request.ctx.to_string())
        .arg("--max-tokens")
        .arg(request.max_tokens.to_string())
        .arg("--threads")
        .arg(request.threads.to_string())
        .stdin(Stdio::null())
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
    let stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| BackendError::InvalidEvidence("executor stdout pipe missing".to_owned()))?;
    let stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| BackendError::InvalidEvidence("executor stderr pipe missing".to_owned()))?;

    let stdout_reader = std::thread::spawn(move || read_bounded(stdout_pipe, MAX_STDOUT_BYTES));
    let stderr_reader = std::thread::spawn(move || read_bounded(stderr_pipe, MAX_STDERR_BYTES));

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
        for pid in &request.worker_pids {
            if !process_alive(*pid) {
                stop_child(&mut child);
                let _ = stdout_reader.join();
                let _ = stderr_reader.join();
                return Err(BackendError::WorkerLost { pid: *pid });
            }
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if started.elapsed() >= request.timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    let stderr = stderr_reader.join().unwrap_or((Vec::new(), false)).0;
                    return Err(BackendError::Timeout {
                        seconds: request.timeout.as_secs(),
                        stderr_tail: tail(&String::from_utf8_lossy(&stderr), 12),
                    });
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(error) => return Err(BackendError::StdIo(error)),
        }
    };

    let (stdout, stdout_truncated) = stdout_reader.join().unwrap_or_else(|_| (Vec::new(), false));
    let (stderr_bytes, stderr_truncated) =
        stderr_reader.join().unwrap_or_else(|_| (Vec::new(), false));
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
    let evidence = parse_backend_evidence(&stderr);

    Ok(ExecutorOutput {
        stdout,
        stderr,
        metric,
        devices,
        evidence,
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

fn process_alive(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
            return false;
        };
        // Field 3 is the process state; zombies are no longer computing.
        stat.rsplit_once(')')
            .and_then(|(_, rest)| rest.split_whitespace().next())
            .map(|state| state != "Z")
            .unwrap_or(false)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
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
        assert!(process_alive(std::process::id()));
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
            model: PathBuf::from("unused.gguf"),
            prompt: "unused".to_owned(),
            ctx: 8,
            max_tokens: 1,
            threads: 1,
            endpoints: Vec::new(),
            tensor_split: Vec::new(),
            timeout: Duration::from_secs(10),
            baseline: true,
            worker_pids: workers,
            cancel,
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
