//! Run the native executor and capture bounded evidence.

use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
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
    let mut stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| BackendError::InvalidEvidence("executor stdout pipe missing".to_owned()))?;
    let mut stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| BackendError::InvalidEvidence("executor stderr pipe missing".to_owned()))?;

    let stdout_reader = std::thread::spawn(move || {
        let mut buffer = Vec::new();
        let _ = stdout_pipe.read_to_end(&mut buffer);
        buffer
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut buffer = Vec::new();
        let _ = stderr_pipe.read_to_end(&mut buffer);
        buffer
    });

    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if started.elapsed() >= request.timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    let stderr = stderr_reader.join().unwrap_or_default();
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

    let stdout = stdout_reader.join().unwrap_or_default();
    let stderr_bytes = stderr_reader.join().unwrap_or_default();
    let stderr = String::from_utf8_lossy(&stderr_bytes).into_owned();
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
}
