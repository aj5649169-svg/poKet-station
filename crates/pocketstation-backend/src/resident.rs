//! Resident multi-request session over the native executor's line protocol.
//!
//! One `pocketstation-exec --resident` process owns the model, the llama.cpp
//! context and every RPC registration for the whole session. By default each
//! `GEN` clears KV memory first, so requests are independent and no weights are
//! transferred again. With `reuse_prefix` the executor keeps its evaluated token
//! history and evaluates only the suffix that differs from the new prompt; the
//! controller still sends each request's complete prompt and never appends
//! hidden history. The controller never speaks RPC; it only frames bounded
//! requests on stdin and validates bounded replies on stdout.
//!
//! Every wait is bounded, cancellation kills the executor rather than
//! pretending partial output is a result, and the session never reconnects
//! silently. A lost worker, a dead executor, a malformed frame or a timeout
//! ends the session with an explicit error.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use pocketstation_core::Endpoint;

use crate::executor::WorkerIdentity;
use crate::paths::{BackendError, BackendPaths};
use crate::process::{configure_child_lifetime, tail};
use crate::session::new_session_id;

pub const RESIDENT_PROTOCOL_VERSION: u32 = 2;
pub const MAX_PROMPT_BYTES: usize = 1024 * 1024;
pub const MAX_TOKENS_PER_REQUEST: u32 = 4096;
pub const MAX_REQUESTS: u32 = 100_000;
const MAX_LINE_BYTES: usize = 8 * 1024 * 1024;
const MAX_STDERR_BYTES: usize = 16 * 1024 * 1024;
const POLL_INTERVAL: Duration = Duration::from_millis(20);

#[derive(Debug, Clone)]
pub struct ResidentConfig {
    /// Identity for this controller invocation; the executor echoes it.
    pub session_id: String,
    pub model: PathBuf,
    pub ctx: u32,
    pub threads: u32,
    pub endpoints: Vec<Endpoint>,
    pub tensor_split: Vec<f32>,
    pub baseline: bool,
    pub max_requests: u32,
    /// Opt in to token-prefix KV reuse. Every request still carries its full
    /// prompt; the executor only skips a token-ID prefix it already evaluated.
    pub reuse_prefix: bool,
    /// Lab seam: force the native rollback to fail so the fallback path runs.
    pub reuse_fault_rollback: bool,
    /// Bound for one request round trip.
    pub request_timeout: Duration,
    /// Bound for backend registration and model load before READY.
    pub startup_timeout: Duration,
    /// Set by the CLI's Ctrl+C handler.
    pub cancel: Option<Arc<AtomicBool>>,
    /// Controller-spawned workers, checked for liveness between requests.
    pub workers: Vec<WorkerIdentity>,
}

#[derive(Debug, Clone)]
pub struct ResidentReady {
    pub session_id: String,
    /// Negotiated line-protocol version.
    pub protocol: u32,
    /// Pinned llama.cpp revision the executor was built against.
    pub backend_pin: String,
    pub model_bytes: u64,
    pub params: u64,
    pub load_ms: f64,
    /// The executor negotiated the prefix-reuse path, not just the protocol.
    pub reuse_active: bool,
    /// Why reuse is inactive although the controller requested it.
    pub reuse_fallback: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ResidentReply {
    pub request_id: String,
    pub prompt_tokens: u32,
    pub output_tokens: u32,
    /// Request start (after tokenization and planning) to first sampled token.
    pub ttft_us: u64,
    pub total_us: u64,
    /// Wall time of the prompt evaluation call itself.
    pub prefill_us: u64,
    /// Longest common token-ID prefix against the evaluated history.
    pub matched_prefix_tokens: u32,
    /// Prompt tokens kept from KV memory for this request.
    pub reused_prefix_tokens: u32,
    /// Prompt tokens submitted to the backend for this request.
    pub evaluated_prompt_tokens: u32,
    /// Fixed identifier: independent, cold_start, partial_hit, full_hit_replay,
    /// no_prefix, rollback_failed or encoder_decoder.
    pub reuse_reason: String,
    pub text: Vec<u8>,
}

pub struct ResidentSession {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<Result<String, String>>,
    stderr: Arc<Mutex<Vec<u8>>>,
    config: ResidentConfig,
    ready: ResidentReady,
    closed: bool,
}

impl ResidentSession {
    pub fn start(backend: &BackendPaths, config: ResidentConfig) -> Result<Self, BackendError> {
        validate_config(&config)?;

        let mut command = Command::new(&backend.executor);
        command
            .env("POCKETSTATION_SESSION_ID", &config.session_id)
            .arg("--model")
            .arg(&config.model)
            .arg("--ctx")
            .arg(config.ctx.to_string())
            .arg("--threads")
            .arg(config.threads.to_string())
            .arg("--resident")
            .arg("--max-requests")
            .arg(config.max_requests.to_string());
        if config.reuse_prefix {
            command.arg("--reuse-prefix");
            if config.reuse_fault_rollback {
                command.arg("--reuse-fault-rollback");
            }
        }
        if config.baseline {
            command.arg("--baseline");
        } else {
            for endpoint in &config.endpoints {
                command.arg("--rpc").arg(endpoint.to_string());
            }
            if !config.tensor_split.is_empty() {
                command.arg("--tensor-split").arg(
                    config
                        .tensor_split
                        .iter()
                        .map(|value| format!("{value:.6}"))
                        .collect::<Vec<_>>()
                        .join(","),
                );
            }
        }
        configure_child_lifetime(&mut command);
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = command.spawn().map_err(|error| {
            BackendError::Spawn(format!("{}: {error}", backend.executor.display()))
        })?;
        let stdin = child.stdin.take().ok_or_else(|| {
            stop(&mut child);
            BackendError::InvalidEvidence("resident stdin pipe missing".to_owned())
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            stop(&mut child);
            BackendError::InvalidEvidence("resident stdout pipe missing".to_owned())
        })?;
        let stderr_pipe = child.stderr.take().ok_or_else(|| {
            stop(&mut child);
            BackendError::InvalidEvidence("resident stderr pipe missing".to_owned())
        })?;

        let (sender, lines) = mpsc::sync_channel(8);
        std::thread::spawn(move || read_lines(stdout, sender));
        let stderr = Arc::new(Mutex::new(Vec::new()));
        let stderr_sink = stderr.clone();
        std::thread::spawn(move || drain_stderr(stderr_pipe, stderr_sink));

        let mut session = Self {
            child,
            stdin: Some(stdin),
            lines,
            stderr,
            ready: ResidentReady {
                session_id: config.session_id.clone(),
                protocol: RESIDENT_PROTOCOL_VERSION,
                backend_pin: String::new(),
                model_bytes: 0,
                params: 0,
                load_ms: 0.0,
                reuse_active: false,
                reuse_fallback: None,
            },
            config,
            closed: false,
        };
        session.wait_ready()?;
        Ok(session)
    }

    pub fn ready(&self) -> &ResidentReady {
        &self.ready
    }

    pub fn session_id(&self) -> &str {
        &self.config.session_id
    }

    fn wait_ready(&mut self) -> Result<(), BackendError> {
        let deadline = Instant::now() + self.config.startup_timeout;
        let line = self.wait_for_line(deadline, self.config.startup_timeout)?;
        match parse_ready(&line, &self.config.session_id) {
            Ok(ready) => {
                self.ready = ready;
                Ok(())
            }
            Err(error) => {
                stop(&mut self.child);
                self.closed = true;
                Err(error)
            }
        }
    }

    /// Wait for one protocol line, enforcing the deadline, cancellation and
    /// worker/executor liveness so a hung backend cannot block forever.
    fn wait_for_line(
        &mut self,
        deadline: Instant,
        timeout: Duration,
    ) -> Result<String, BackendError> {
        loop {
            if self
                .config
                .cancel
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
            {
                self.abort();
                return Err(BackendError::Cancelled);
            }
            let lost = self
                .config
                .workers
                .iter()
                .find(|worker| !process_alive(worker))
                .map(|worker| worker.pid);
            if let Some(pid) = lost {
                self.abort();
                return Err(BackendError::WorkerLost { pid });
            }
            if let Ok(Some(status)) = self.child.try_wait() {
                self.closed = true;
                return Err(BackendError::ExecutorFailed {
                    code: status.code().unwrap_or(-1),
                    message: tail(&self.stderr_text(), 12),
                });
            }
            let now = Instant::now();
            if now >= deadline {
                self.abort();
                return Err(BackendError::Timeout {
                    seconds: timeout.as_secs().max(1),
                    stderr_tail: tail(&self.stderr_text(), 12),
                });
            }
            match self.lines.recv_timeout(POLL_INTERVAL.min(deadline - now)) {
                Ok(Ok(line)) => return Ok(line),
                Ok(Err(message)) => {
                    self.abort();
                    return Err(BackendError::InvalidEvidence(format!(
                        "resident executor stream failed: {message}"
                    )));
                }
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => {
                    self.abort();
                    return Err(BackendError::InvalidEvidence(
                        "resident executor closed its output without a result".to_owned(),
                    ));
                }
            }
        }
    }

    fn send_line(&mut self, line: &str) -> Result<(), BackendError> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| BackendError::InvalidEvidence("resident stdin is closed".to_owned()))?;
        stdin
            .write_all(line.as_bytes())
            .and_then(|_| stdin.write_all(b"\n"))
            .and_then(|_| stdin.flush())
            .map_err(|error| {
                self.abort();
                BackendError::StdIo(error)
            })
    }

    pub fn generate(
        &mut self,
        prompt: &str,
        max_tokens: u32,
    ) -> Result<ResidentReply, BackendError> {
        if self.closed {
            return Err(BackendError::InvalidEvidence(
                "resident session is closed".to_owned(),
            ));
        }
        if prompt.is_empty() || prompt.len() > MAX_PROMPT_BYTES {
            return Err(BackendError::InvalidEvidence(format!(
                "prompt must be 1..={MAX_PROMPT_BYTES} bytes"
            )));
        }
        if max_tokens == 0 || max_tokens > MAX_TOKENS_PER_REQUEST {
            return Err(BackendError::InvalidEvidence(format!(
                "max tokens must be 1..={MAX_TOKENS_PER_REQUEST}"
            )));
        }
        let request_id = new_session_id();
        let line = format!(
            "GEN {request_id} {max_tokens} {}",
            base64_encode(prompt.as_bytes())
        );
        self.send_line(&line)?;
        let deadline = Instant::now() + self.config.request_timeout;
        let reply = self.wait_for_line(deadline, self.config.request_timeout)?;
        let fields: Vec<&str> = reply.split_whitespace().collect();
        if fields.len() < 2 {
            return Err(BackendError::InvalidEvidence(format!(
                "malformed resident reply {:?}",
                tail(&reply, 1)
            )));
        }
        if fields[0] == "ERR" {
            let code = fields.get(2).and_then(|value| value.parse::<i32>().ok());
            let message = fields
                .get(3)
                .and_then(|value| base64_decode(value))
                .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
                .unwrap_or_else(|| "no message".to_owned());
            return Err(BackendError::ExecutorFailed {
                code: code.unwrap_or(-1),
                message,
            });
        }
        parse_reply(&reply, &request_id)
    }

    /// Clear the KV memory while keeping weights resident.
    pub fn reset(&mut self) -> Result<(), BackendError> {
        if self.closed {
            return Err(BackendError::InvalidEvidence(
                "resident session is closed".to_owned(),
            ));
        }
        let request_id = new_session_id();
        self.send_line(&format!("RESET {request_id}"))?;
        let deadline = Instant::now() + self.config.request_timeout;
        let reply = self.wait_for_line(deadline, self.config.request_timeout)?;
        let expected = format!("RESET {request_id} ok");
        if reply != expected {
            return Err(BackendError::InvalidEvidence(format!(
                "unexpected RESET reply {:?}",
                tail(&reply, 1)
            )));
        }
        Ok(())
    }

    /// Ask the executor to exit cleanly and collect its stderr.
    pub fn shutdown(&mut self) -> Result<String, BackendError> {
        if self.closed {
            return Ok(self.stderr_text());
        }
        let request_id = new_session_id();
        self.send_line(&format!("CLOSE {request_id}"))?;
        let close_timeout = self.config.request_timeout.min(Duration::from_secs(10));
        let deadline = Instant::now() + close_timeout;
        let reply = self.wait_for_line(deadline, close_timeout)?;
        if reply != format!("BYE {request_id}") {
            self.abort();
            return Err(BackendError::InvalidEvidence(format!(
                "unexpected CLOSE reply {:?}",
                tail(&reply, 1)
            )));
        }
        self.stdin = None;
        let _ = self.child.wait();
        self.closed = true;
        Ok(self.stderr_text())
    }

    pub fn stderr_text(&self) -> String {
        self.stderr
            .lock()
            .map(|guard| String::from_utf8_lossy(&guard).into_owned())
            .unwrap_or_default()
    }

    fn abort(&mut self) {
        if !self.closed {
            stop(&mut self.child);
            self.closed = true;
        }
        self.stdin = None;
    }
}

fn validate_config(config: &ResidentConfig) -> Result<(), BackendError> {
    if config.session_id.len() != 32
        || !config
            .session_id
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(BackendError::Spawn(
            "resident session id must be 32 hexadecimal characters".to_owned(),
        ));
    }
    if config.max_requests == 0 || config.max_requests > MAX_REQUESTS {
        return Err(BackendError::Spawn(format!(
            "resident max requests must be in 1..={MAX_REQUESTS}"
        )));
    }
    if config.threads == 0 || config.ctx == 0 {
        return Err(BackendError::Spawn(
            "resident context and threads must be positive".to_owned(),
        ));
    }
    if config.baseline && !config.endpoints.is_empty() {
        return Err(BackendError::Spawn(
            "resident baseline cannot use RPC endpoints".to_owned(),
        ));
    }
    if !config.baseline && config.endpoints.is_empty() {
        return Err(BackendError::Spawn(
            "resident distributed mode needs at least one RPC endpoint".to_owned(),
        ));
    }
    if !config.tensor_split.is_empty() && config.tensor_split.len() != config.endpoints.len() {
        return Err(BackendError::Spawn(
            "resident tensor split needs one value per endpoint".to_owned(),
        ));
    }
    if config.reuse_fault_rollback && !config.reuse_prefix {
        return Err(BackendError::Spawn(
            "resident rollback fault injection requires prefix reuse".to_owned(),
        ));
    }
    Ok(())
}

impl Drop for ResidentSession {
    fn drop(&mut self) {
        self.abort();
    }
}

/// Validate the READY frame before the session is allowed to serve a request.
///
/// Protocol 2 added backend identity and the prefix-reuse negotiation; a peer
/// that speaks version 1 would answer frames this controller would silently
/// misread, so the version must match exactly.
fn parse_ready(line: &str, expected_session: &str) -> Result<ResidentReady, BackendError> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.len() < 4 || fields[0] != "READY" {
        return Err(BackendError::InvalidEvidence(format!(
            "resident executor did not send READY: {}",
            tail(line, 1)
        )));
    }
    let version = fields[1].parse::<u32>().map_err(|_| {
        BackendError::InvalidEvidence(format!("invalid resident version {0:?}", fields[1]))
    })?;
    if version != RESIDENT_PROTOCOL_VERSION {
        return Err(BackendError::InvalidEvidence(format!(
            "native resident protocol {version} is incompatible with controller {RESIDENT_PROTOCOL_VERSION}"
        )));
    }
    if fields[2] != expected_session {
        return Err(BackendError::InvalidEvidence(format!(
            "resident executor reports session {:?}, expected {expected_session:?}",
            fields[2]
        )));
    }
    let mut model_bytes = None;
    let mut params = None;
    let mut load_us = None;
    let mut pin = None;
    let mut reuse = None;
    let mut fallback = None;
    for field in &fields[3..] {
        let (key, value) = field.split_once('=').ok_or_else(|| {
            BackendError::InvalidEvidence(format!("malformed READY field {field:?}"))
        })?;
        match key {
            "model_bytes" => model_bytes = Some(parse_u64(value)?),
            "params" => params = Some(parse_u64(value)?),
            "load_us" => load_us = Some(parse_u64(value)?),
            "pin" => {
                const PIN_LIMIT: usize = 64;
                if value.is_empty()
                    || value.len() > PIN_LIMIT
                    || !value.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-')
                    })
                {
                    return Err(BackendError::InvalidEvidence(format!(
                        "invalid READY pin {value:?}"
                    )));
                }
                pin = Some(value.to_owned());
            }
            "reuse" => {
                reuse = Some(match value {
                    "0" => false,
                    "1" => true,
                    other => {
                        return Err(BackendError::InvalidEvidence(format!(
                            "invalid READY reuse flag {other:?}"
                        )))
                    }
                });
            }
            "reuse_fallback" => {
                fallback = Some(validate_reuse_reason(value)?.to_owned());
            }
            _ => {
                return Err(BackendError::InvalidEvidence(format!(
                    "unknown READY field {key:?}"
                )))
            }
        }
    }
    let missing = |name: &str| BackendError::InvalidEvidence(format!("READY lacks {name}"));
    let ready = ResidentReady {
        session_id: expected_session.to_owned(),
        protocol: RESIDENT_PROTOCOL_VERSION,
        backend_pin: pin.ok_or_else(|| missing("pin"))?,
        model_bytes: model_bytes.ok_or_else(|| missing("model_bytes"))?,
        params: params.ok_or_else(|| missing("params"))?,
        load_ms: load_us.ok_or_else(|| missing("load_us"))? as f64 / 1000.0,
        reuse_active: reuse.ok_or_else(|| missing("reuse"))?,
        reuse_fallback: fallback,
    };
    if ready.reuse_active && ready.reuse_fallback.is_some() {
        return Err(BackendError::InvalidEvidence(
            "READY reports a reuse fallback while reuse is active".to_owned(),
        ));
    }
    Ok(ready)
}

fn parse_reply(reply: &str, request_id: &str) -> Result<ResidentReply, BackendError> {
    let fields: Vec<&str> = reply.split_whitespace().collect();
    if fields.len() < 2 {
        return Err(BackendError::InvalidEvidence(format!(
            "malformed resident reply {:?}",
            tail(reply, 1)
        )));
    }
    if fields[0] != "OK" {
        return Err(BackendError::InvalidEvidence(format!(
            "unexpected resident frame {:?}",
            fields[0]
        )));
    }
    if fields[1] != request_id {
        return Err(BackendError::InvalidEvidence(format!(
            "resident reply is for request {:?}, expected {request_id:?}",
            fields[1]
        )));
    }
    let mut prompt_tokens = None;
    let mut output_tokens = None;
    let mut ttft_us = None;
    let mut total_us = None;
    let mut prefill_us = None;
    let mut matched_prefix_tokens = None;
    let mut reused_prefix_tokens = None;
    let mut evaluated_prompt_tokens = None;
    let mut reuse_reason = None;
    let mut declared_bytes = None;
    let mut text = None;
    for field in &fields[2..] {
        let (key, value) = field.split_once('=').ok_or_else(|| {
            BackendError::InvalidEvidence(format!("malformed resident field {field:?}"))
        })?;
        match key {
            "prompt_tokens" => prompt_tokens = Some(parse_u32(value)?),
            "output_tokens" => output_tokens = Some(parse_u32(value)?),
            "ttft_us" => ttft_us = Some(parse_u64(value)?),
            "total_us" => total_us = Some(parse_u64(value)?),
            "prefill_us" => prefill_us = Some(parse_u64(value)?),
            "matched_prefix" => matched_prefix_tokens = Some(parse_u32(value)?),
            "reused_prefix" => reused_prefix_tokens = Some(parse_u32(value)?),
            "evaluated_prompt" => evaluated_prompt_tokens = Some(parse_u32(value)?),
            "reuse_reason" => reuse_reason = Some(validate_reuse_reason(value)?.to_owned()),
            "bytes" => declared_bytes = Some(parse_u64(value)?),
            "output" => {
                text = Some(base64_decode(value).ok_or_else(|| {
                    BackendError::InvalidEvidence("resident output is not valid base64".to_owned())
                })?);
            }
            _ => {
                return Err(BackendError::InvalidEvidence(format!(
                    "unknown resident field {key:?}"
                )))
            }
        }
    }
    let text = text
        .ok_or_else(|| BackendError::InvalidEvidence("resident reply lacks output".to_owned()))?;
    if let Some(declared) = declared_bytes {
        if declared != text.len() as u64 {
            return Err(BackendError::InvalidEvidence(format!(
                "resident reply declares {declared} bytes but carries {}",
                text.len()
            )));
        }
    }
    let missing =
        |name: &str| BackendError::InvalidEvidence(format!("resident reply lacks {name}"));
    let prompt_tokens = prompt_tokens.ok_or_else(|| missing("prompt_tokens"))?;
    let matched = matched_prefix_tokens.ok_or_else(|| missing("matched_prefix"))?;
    let reused = reused_prefix_tokens.ok_or_else(|| missing("reused_prefix"))?;
    let evaluated = evaluated_prompt_tokens.ok_or_else(|| missing("evaluated_prompt"))?;
    validate_reuse_metrics(prompt_tokens, matched, reused, evaluated)?;
    Ok(ResidentReply {
        request_id: request_id.to_owned(),
        prompt_tokens,
        output_tokens: output_tokens.ok_or_else(|| missing("output_tokens"))?,
        ttft_us: ttft_us.ok_or_else(|| missing("ttft_us"))?,
        total_us: total_us.ok_or_else(|| missing("total_us"))?,
        prefill_us: prefill_us.ok_or_else(|| missing("prefill_us"))?,
        matched_prefix_tokens: matched,
        reused_prefix_tokens: reused,
        evaluated_prompt_tokens: evaluated,
        reuse_reason: reuse_reason.ok_or_else(|| missing("reuse_reason"))?,
        text,
    })
}

/// A reuse reason is a fixed protocol token, never free text. Bounding it keeps
/// a hostile or buggy executor from injecting arbitrary strings into reports.
fn validate_reuse_reason(value: &str) -> Result<&str, BackendError> {
    const REASON_LIMIT: usize = 32;
    if value.is_empty()
        || value.len() > REASON_LIMIT
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
    {
        return Err(BackendError::InvalidEvidence(format!(
            "invalid reuse reason {value:?}"
        )));
    }
    Ok(value)
}

/// Prompt-token bookkeeping must account for the whole prompt: kept prefix plus
/// submitted suffix. A reply that cannot satisfy this invariant is rejected
/// rather than reported as a partial success.
fn validate_reuse_metrics(
    prompt_tokens: u32,
    matched: u32,
    reused: u32,
    evaluated: u32,
) -> Result<(), BackendError> {
    if matched > prompt_tokens {
        return Err(BackendError::InvalidEvidence(format!(
            "resident reply matched {matched} of {prompt_tokens} prompt tokens"
        )));
    }
    if reused > matched {
        return Err(BackendError::InvalidEvidence(format!(
            "resident reply reused {reused} tokens but matched only {matched}"
        )));
    }
    match reused.checked_add(evaluated) {
        Some(total) if total == prompt_tokens => Ok(()),
        Some(total) => Err(BackendError::InvalidEvidence(format!(
            "resident reply accounts for {total} prompt tokens (reused {reused} + evaluated {evaluated}) but reports {prompt_tokens}"
        ))),
        None => Err(BackendError::InvalidEvidence(
            "resident reply token counts overflow".to_owned(),
        )),
    }
}

fn parse_u64(value: &str) -> Result<u64, BackendError> {
    value
        .parse::<u64>()
        .map_err(|_| BackendError::InvalidEvidence(format!("invalid resident number {value:?}")))
}

fn parse_u32(value: &str) -> Result<u32, BackendError> {
    value
        .parse::<u32>()
        .map_err(|_| BackendError::InvalidEvidence(format!("invalid resident number {value:?}")))
}

fn stop(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

fn process_alive(worker: &WorkerIdentity) -> bool {
    let proc_path = format!("/proc/{}", worker.pid);
    if !std::path::Path::new(&proc_path).exists() {
        return false;
    }
    match worker.start_ticks {
        Some(expected) => crate::hostinfo::process_start_ticks(worker.pid) == Some(expected),
        None => true,
    }
}

struct LineReader<R: Read> {
    inner: R,
    buffer: Vec<u8>,
    start: usize,
}

impl<R: Read> LineReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            buffer: Vec::new(),
            start: 0,
        }
    }

    fn read_line(&mut self) -> Result<Option<String>, String> {
        loop {
            if let Some(position) = self.buffer[self.start..]
                .iter()
                .position(|byte| *byte == b'\n')
            {
                let line = self.buffer[self.start..self.start + position].to_vec();
                self.start += position + 1;
                if self.start == self.buffer.len() {
                    self.buffer.clear();
                    self.start = 0;
                }
                return Ok(Some(String::from_utf8_lossy(&line).into_owned()));
            }
            if self.buffer.len().saturating_sub(self.start) > MAX_LINE_BYTES {
                return Err(format!(
                    "resident protocol line exceeds {MAX_LINE_BYTES} bytes"
                ));
            }
            if self.start > 0 {
                self.buffer.drain(..self.start);
                self.start = 0;
            }
            let mut chunk = [0u8; 8192];
            match self.inner.read(&mut chunk) {
                Ok(0) => {
                    return Ok(if self.buffer.is_empty() {
                        None
                    } else {
                        let line = String::from_utf8_lossy(&self.buffer).into_owned();
                        self.buffer.clear();
                        Some(line)
                    })
                }
                Ok(read) => self.buffer.extend_from_slice(&chunk[..read]),
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error.to_string()),
            }
        }
    }
}

fn read_lines<R: Read>(stdout: R, sender: SyncSender<Result<String, String>>) {
    let mut reader = LineReader::new(stdout);
    loop {
        match reader.read_line() {
            Ok(Some(line)) => {
                if sender.send(Ok(line)).is_err() {
                    return;
                }
            }
            Ok(None) => return,
            Err(message) => {
                let _ = sender.send(Err(message));
                return;
            }
        }
    }
}

fn drain_stderr<R: Read>(mut stderr: R, sink: Arc<Mutex<Vec<u8>>>) {
    let mut buffer = [0u8; 8192];
    loop {
        match stderr.read(&mut buffer) {
            Ok(0) | Err(_) => break,
            Ok(read) => {
                if let Ok(mut guard) = sink.lock() {
                    let remaining = MAX_STDERR_BYTES.saturating_sub(guard.len());
                    let take = remaining.min(read);
                    guard.extend_from_slice(&buffer[..take]);
                }
            }
        }
    }
}

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHABET[((triple >> 18) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[((triple >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64_ALPHABET[((triple >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64_ALPHABET[(triple & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

pub fn base64_decode(text: &str) -> Option<Vec<u8>> {
    if text.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity((text.len() / 4) * 3);
    let bytes = text.as_bytes();
    for (chunk_index, chunk) in bytes.chunks(4).enumerate() {
        let mut values = [0u32; 4];
        let mut padding = 0usize;
        for (index, byte) in chunk.iter().enumerate() {
            if *byte == b'=' {
                if chunk_index + 1 != bytes.len() / 4 || index < 2 {
                    return None;
                }
                padding += 1;
                continue;
            }
            // A data character after padding would silently change the value.
            if padding > 0 {
                return None;
            }
            let position = B64_ALPHABET.iter().position(|value| value == byte)?;
            values[index] = position as u32;
        }
        let triple = (values[0] << 18) | (values[1] << 12) | (values[2] << 6) | values[3];
        out.push((triple >> 16) as u8);
        if padding < 2 {
            out.push((triple >> 8) as u8);
        }
        if padding < 1 {
            out.push(triple as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trips_binary_and_padding() {
        for case in [
            &b""[..],
            &b"a"[..],
            &b"ab"[..],
            &b"abc"[..],
            &b"hello world"[..],
            &[0u8, 255, 1, 128, 64][..],
        ] {
            let encoded = base64_encode(case);
            assert_eq!(base64_decode(&encoded).as_deref(), Some(case));
        }
        assert_eq!(base64_encode(b"hello"), "aGVsbG8=");
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
    }

    #[test]
    fn base64_rejects_malformed_input() {
        for bad in ["a", "abc", "a===", "ab=c", "a!b=", "====", "ab=c="] {
            assert!(base64_decode(bad).is_none(), "accepted {bad:?}");
        }
    }

    #[test]
    fn line_reader_is_bounded_and_framed() {
        let mut reader = LineReader::new(&b"one\ntwo\nthree\n"[..]);
        assert_eq!(reader.read_line().unwrap().as_deref(), Some("one"));
        assert_eq!(reader.read_line().unwrap().as_deref(), Some("two"));
        assert_eq!(reader.read_line().unwrap().as_deref(), Some("three"));
        assert_eq!(reader.read_line().unwrap(), None);
    }

    #[test]
    fn line_reader_rejects_an_unterminated_flood() {
        let data = vec![b'x'; MAX_LINE_BYTES + 32];
        let mut reader = LineReader::new(&data[..]);
        assert!(reader.read_line().is_err());
    }

    #[test]
    fn config_validation_rejects_unsafe_sessions() {
        let mut config = ResidentConfig {
            session_id: "ab".repeat(16),
            model: PathBuf::from("model.gguf"),
            ctx: 64,
            threads: 1,
            endpoints: Vec::new(),
            tensor_split: Vec::new(),
            baseline: false,
            max_requests: 4,
            reuse_prefix: false,
            reuse_fault_rollback: false,
            request_timeout: Duration::from_secs(5),
            startup_timeout: Duration::from_secs(5),
            cancel: None,
            workers: Vec::new(),
        };
        // Distributed mode with no endpoint is refused before spawning.
        assert!(validate_config(&config).is_err());
        config.baseline = true;
        config.session_id = "not-hex".to_owned();
        assert!(validate_config(&config).is_err());
        config.session_id = "ab".repeat(16);
        config.max_requests = 0;
        assert!(validate_config(&config).is_err());
        config.max_requests = 4;
        config.ctx = 0;
        assert!(validate_config(&config).is_err());
        config.ctx = 64;
        config.endpoints = vec![Endpoint::parse("127.0.0.1:50052").expect("endpoint")];
        config.tensor_split = vec![1.0, 1.0];
        assert!(validate_config(&config).is_err());
        config.tensor_split = vec![1.0];
        config.baseline = false;
        assert!(validate_config(&config).is_ok());
        config.reuse_fault_rollback = true;
        assert!(validate_config(&config).is_err());
        config.reuse_fault_rollback = false;
        config.reuse_prefix = true;
        assert!(validate_config(&config).is_ok());
    }

    fn session() -> String {
        "ab".repeat(16)
    }

    fn ready_frame(reuse: &str, extra: &str) -> String {
        format!(
            "READY 2 {} model_bytes=100 params=10 load_us=2500 pin=03813c56e47f6cd7a9b9bc2ad8edcebed88ce342 reuse={reuse}{extra}",
            session()
        )
    }

    #[test]
    fn ready_frame_reports_identity_and_reuse_negotiation() {
        let ready = parse_ready(&ready_frame("1", ""), &session()).expect("active reuse");
        assert_eq!(
            ready.backend_pin,
            "03813c56e47f6cd7a9b9bc2ad8edcebed88ce342"
        );
        assert_eq!(ready.model_bytes, 100);
        assert_eq!(ready.params, 10);
        assert!((ready.load_ms - 2.5).abs() < 1e-9);
        assert!(ready.reuse_active);
        assert!(ready.reuse_fallback.is_none());

        let fallback = parse_ready(
            &ready_frame("0", " reuse_fallback=encoder_decoder"),
            &session(),
        )
        .expect("documented fallback");
        assert!(!fallback.reuse_active);
        assert_eq!(fallback.reuse_fallback.as_deref(), Some("encoder_decoder"));
    }

    #[test]
    fn ready_frame_rejects_incompatible_or_inconsistent_peers() {
        let session = session();
        let v1 = format!("READY 1 {session} model_bytes=1 params=1 load_us=1 pin=x reuse=0");
        assert!(parse_ready(&v1, &session).is_err());
        assert!(parse_ready(&ready_frame("2", ""), &session).is_err());
        assert!(parse_ready(
            &ready_frame("1", " reuse_fallback=encoder_decoder"),
            &session
        )
        .is_err());
        assert!(parse_ready(&ready_frame("0", " surprise=1"), &session).is_err());
        assert!(parse_ready(&ready_frame("0", " reuse_fallback=Bad-Reason"), &session).is_err());
        let no_pin = format!("READY 2 {session} model_bytes=1 params=1 load_us=1 reuse=0");
        assert!(parse_ready(&no_pin, &session).is_err());
        let bad_pin =
            format!("READY 2 {session} model_bytes=1 params=1 load_us=1 pin=bad!pin reuse=0");
        assert!(parse_ready(&bad_pin, &session).is_err());
        let other = format!(
            "READY 2 {} model_bytes=1 params=1 load_us=1 pin=x reuse=0",
            "cd".repeat(16)
        );
        assert!(parse_ready(&other, &session).is_err());
    }

    fn reply_frame(
        id: &str,
        prompt: u32,
        matched: u32,
        reused: u32,
        evaluated: u32,
        reason: &str,
    ) -> String {
        format!(
            "OK {id} prompt_tokens={prompt} output_tokens=2 ttft_us=100 total_us=200 \
             prefill_us=80 matched_prefix={matched} reused_prefix={reused} \
             evaluated_prompt={evaluated} reuse_reason={reason} bytes=2 output=aGk="
        )
    }

    #[test]
    fn reply_frame_requires_token_bookkeeping_invariants() {
        let id = "cd".repeat(16);
        let reply =
            parse_reply(&reply_frame(&id, 10, 9, 8, 2, "partial_hit"), &id).expect("partial hit");
        assert_eq!(reply.prompt_tokens, 10);
        assert_eq!(reply.matched_prefix_tokens, 9);
        assert_eq!(reply.reused_prefix_tokens, 8);
        assert_eq!(reply.evaluated_prompt_tokens, 2);
        assert_eq!(reply.prefill_us, 80);
        assert_eq!(reply.reuse_reason, "partial_hit");
        assert_eq!(reply.text, b"hi");

        let full = parse_reply(&reply_frame(&id, 5, 5, 4, 1, "full_hit_replay"), &id)
            .expect("full hit replay");
        assert_eq!(
            full.reused_prefix_tokens + full.evaluated_prompt_tokens,
            full.prompt_tokens
        );

        // Reused and evaluated must account for exactly the prompt.
        assert!(parse_reply(&reply_frame(&id, 10, 9, 7, 2, "partial_hit"), &id).is_err());
        // A reused prefix cannot exceed the matched prefix.
        assert!(parse_reply(&reply_frame(&id, 3, 2, 3, 0, "partial_hit"), &id).is_err());
        // A matched prefix cannot exceed the prompt.
        assert!(parse_reply(&reply_frame(&id, 3, 4, 2, 1, "partial_hit"), &id).is_err());
        // Evaluated work must not exceed the prompt either.
        assert!(parse_reply(&reply_frame(&id, 3, 3, 3, 1, "partial_hit"), &id).is_err());
    }

    #[test]
    fn reply_frame_rejects_unknown_fields_and_bad_reasons() {
        let id = "cd".repeat(16);
        let good = reply_frame(&id, 10, 9, 8, 2, "partial_hit");
        let with_unknown = good.replace(
            "reuse_reason=partial_hit",
            "reuse_reason=partial_hit surprise=1",
        );
        assert!(parse_reply(&with_unknown, &id).is_err());
        assert!(parse_reply(&reply_frame(&id, 10, 9, 8, 2, "Partial-Hit"), &id).is_err());
        assert!(parse_reply(&good, &"ef".repeat(16)).is_err());
        assert!(parse_reply(&good.replace("bytes=2", "bytes=3"), &id).is_err());
        assert!(parse_reply(&good.replace("evaluated_prompt=2 ", ""), &id).is_err());
        assert!(parse_reply(&good.replace("OK ", "PONG "), &id).is_err());
    }
}
