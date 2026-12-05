//! SSH-managed transport for the unauthenticated llama.cpp RPC data plane.
//!
//! The pinned RPC server has no authentication, authorization or transport
//! encryption. This module does not add any of that to RPC. Instead it uses a
//! reviewed component, OpenSSH, to establish an authenticated, encrypted
//! channel and forwards a *loopback* RPC endpoint through it:
//!
//! ```text
//! controller 127.0.0.1:<local>  --ssh-->  worker 127.0.0.1:<remote>
//! ```
//!
//! Security properties this module actually enforces:
//!
//! - `StrictHostKeyChecking=yes` with a caller-supplied `known_hosts` file and
//!   `GlobalKnownHostsFile=/dev/null`, so no other trust store can satisfy the
//!   connection.
//! - `-F /dev/null`, so a user `~/.ssh/config` cannot weaken the options below.
//! - The expected SHA-256 host-key fingerprint must already appear in that
//!   file for the target. There is no trust-on-first-use: an unknown or
//!   different host key fails before a single RPC byte moves.
//! - The forward is bound to `127.0.0.1` locally and dials `127.0.0.1` on the
//!   worker, so the raw RPC listener never leaves the phone's loopback
//!   interface and the controller never opens a LAN port.
//! - Batch mode only: no password or keyboard-interactive prompt, no agent or
//!   X11 forwarding, no local command, no connection sharing.
//!
//! It does not authenticate the RPC protocol or the worker process. Any local
//! process on either endpoint, or anyone who can log into the worker account,
//! can still speak raw RPC.

use std::io::Read;
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use thiserror::Error;

/// OpenSSH client used for the authenticated channel.
pub const SSH_BINARY: &str = "ssh";
/// OpenSSH key utility used to read the pinned host key fingerprint.
pub const SSH_KEYGEN_BINARY: &str = "ssh-keygen";
/// Termux sshd listens on 8022 by default; plain OpenSSH servers use 22.
pub const DEFAULT_SSH_PORT: u16 = 22;
/// The pinned RPC server's default port.
pub const DEFAULT_REMOTE_RPC_PORT: u16 = 50052;

const READY_POLL: Duration = Duration::from_millis(50);
const MAX_STDERR_BYTES: usize = 8 * 1024;
/// Extra time allowed beyond the SSH connect timeout for key exchange and
/// forward setup. Bounded so a hung ssh can never block the controller.
const STARTUP_GRACE: Duration = Duration::from_secs(5);

#[derive(Debug, Error)]
pub enum TunnelError {
    #[error("invalid SSH target {target:?}: {reason}")]
    InvalidTarget {
        target: String,
        reason: &'static str,
    },
    #[error("SSH known_hosts file {path} does not exist; add the worker host key out of band")]
    KnownHostsMissing { path: String },
    #[error("SSH known_hosts path {path} is not a regular file")]
    KnownHostsNotFile { path: String },
    #[error("SSH known_hosts file {path} is writable by group or others; chmod 600 it")]
    KnownHostsPermissions { path: String },
    #[error("SSH known_hosts file {path} is not owned by the current user")]
    KnownHostsOwner { path: String },
    #[error("SSH known_hosts file {path} is empty; add the worker host key out of band")]
    KnownHostsEmpty { path: String },
    #[error("host key fingerprint {0:?} must be an OpenSSH SHA256: fingerprint")]
    InvalidFingerprint(String),
    #[error(
        "no pinned host key for {host} in {path}; add it out of band (no automatic trust on first use)"
    )]
    HostKeyMissing { host: String, path: String },
    #[error(
        "host key for {host} does not match the pinned fingerprint {expected}; found {found:?}"
    )]
    HostKeyMismatch {
        host: String,
        found: Vec<String>,
        expected: String,
    },
    #[error("ssh-keygen could not read {path}: {detail}")]
    KeygenFailed { path: String, detail: String },
    #[error("SSH identity file {path} does not exist")]
    IdentityMissing { path: String },
    #[error("SSH identity file {path} is not a regular file")]
    IdentityNotFile { path: String },
    #[error("SSH identity file {path} has mode {mode:o}; chmod 600 it")]
    IdentityPermissions { path: String, mode: u32 },
    #[error("SSH tunnel for {target} exited during startup with {status}: {stderr}")]
    StartupFailed {
        target: String,
        status: String,
        stderr: String,
    },
    #[error("SSH tunnel for {target} was not ready after {seconds} s: {stderr}")]
    StartupTimeout {
        target: String,
        seconds: u64,
        stderr: String,
    },
    #[error("SSH tunnel startup cancelled")]
    Cancelled,
    #[error("cannot start {binary}: {source}")]
    Spawn {
        binary: String,
        source: std::io::Error,
    },
    #[error("cannot reserve a loopback port: {0}")]
    Loopback(std::io::Error),
    #[error("SSH tunnel for {target} exited while active with {status}: {stderr}")]
    Exited {
        target: String,
        status: String,
        stderr: String,
    },
}

/// A manually configured SSH destination. No discovery, no shell syntax and no
/// arguments that could be reinterpreted by the SSH client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SshTarget {
    pub user: String,
    pub host: String,
    pub port: u16,
}

impl SshTarget {
    pub fn parse(input: &str) -> Result<Self, TunnelError> {
        let invalid = |reason: &'static str| TunnelError::InvalidTarget {
            target: input.to_owned(),
            reason,
        };
        if input.is_empty() {
            return Err(invalid("the target is empty"));
        }
        if input.len() > 320 {
            return Err(invalid("the target is longer than 320 bytes"));
        }
        if input
            .chars()
            .any(|character| character.is_whitespace() || character.is_control())
        {
            return Err(invalid("whitespace and control characters are not allowed"));
        }
        let (user, rest) = input
            .split_once('@')
            .ok_or_else(|| invalid("expected USER@HOST[:PORT]"))?;
        if user.is_empty() {
            return Err(invalid("the user is empty"));
        }
        if rest.contains('@') {
            return Err(invalid("only one @ separator is allowed"));
        }
        if user.starts_with('-') {
            return Err(invalid("the user must not start with '-'"));
        }
        if !user
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || "._-".contains(character))
        {
            return Err(invalid(
                "the user may only contain ASCII letters, digits, '.', '_' and '-'",
            ));
        }
        if rest.is_empty() {
            return Err(invalid("the host is empty"));
        }
        if rest.contains(':') && rest.matches(':').count() > 1 {
            return Err(invalid(
                "IPv6 SSH targets are not supported; use the IPv4 address",
            ));
        }
        if rest.contains(['[', ']']) {
            return Err(invalid(
                "bracketed hosts are not supported; use the IPv4 address",
            ));
        }
        let (host, port) = match rest.rsplit_once(':') {
            Some((host, port_text)) => {
                let port = port_text
                    .parse::<u16>()
                    .ok()
                    .filter(|port| *port != 0)
                    .ok_or_else(|| invalid("the port must be in 1..=65535"))?;
                (host, port)
            }
            None => (rest, DEFAULT_SSH_PORT),
        };
        if host.is_empty() {
            return Err(invalid("the host is empty"));
        }
        if host.len() > 253 {
            return Err(invalid("the host is longer than 253 bytes"));
        }
        if host.starts_with('-') {
            return Err(invalid("the host must not start with '-'"));
        }
        if !host
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || ".-_".contains(character))
        {
            return Err(invalid(
                "the host may only contain ASCII letters, digits, '.', '-' and '_'",
            ));
        }
        Ok(Self {
            user: user.to_owned(),
            host: host.to_owned(),
            port,
        })
    }

    /// `USER@HOST` as passed to the SSH client.
    pub fn destination(&self) -> String {
        format!("{}@{}", self.user, self.host)
    }

    /// Name the host uses in `known_hosts`. OpenSSH stores non-default ports as
    /// `[host]:port`.
    pub fn known_hosts_name(&self) -> String {
        if self.port == DEFAULT_SSH_PORT {
            self.host.clone()
        } else {
            format!("[{}]:{}", self.host, self.port)
        }
    }
}

impl std::fmt::Display for SshTarget {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}@{}:{}", self.user, self.host, self.port)
    }
}

#[derive(Debug, Clone)]
pub struct TunnelOptions {
    /// Pinned `known_hosts` file trusted for this target, and only this file.
    pub known_hosts: PathBuf,
    /// Exact SHA-256 fingerprint the host key must have, e.g. `SHA256:abc...`.
    pub expected_host_key: String,
    /// Worker-loopback RPC port on the remote host.
    pub remote_port: u16,
    pub identity_file: Option<PathBuf>,
    pub connect_timeout: Duration,
}

impl TunnelOptions {
    pub fn new(known_hosts: PathBuf, expected_host_key: impl Into<String>) -> Self {
        Self {
            known_hosts,
            expected_host_key: expected_host_key.into(),
            remote_port: DEFAULT_REMOTE_RPC_PORT,
            identity_file: None,
            connect_timeout: Duration::from_secs(10),
        }
    }
}

/// Evidence produced by one established tunnel. This describes the transport
/// only; it is not RPC authentication.
#[derive(Debug, Clone, Serialize)]
pub struct TunnelEvidence {
    pub ssh_target: String,
    pub ssh_destination: String,
    pub ssh_port: u16,
    /// Loopback endpoint the controller connects to.
    pub local_endpoint: String,
    /// Loopback endpoint SSH dials on the worker.
    pub remote_endpoint: String,
    pub known_hosts: String,
    pub host_key_fingerprint: String,
    pub host_key_pinned: bool,
    pub strict_host_key_checking: bool,
    pub ssh_binary: String,
    pub startup_ms: f64,
}

pub struct SshTunnel {
    child: Child,
    evidence: TunnelEvidence,
    stderr: Arc<Mutex<Vec<u8>>>,
    finished: bool,
}

impl SshTunnel {
    /// Verify the pinned host key, start OpenSSH and wait for the local forward
    /// to accept connections. The whole startup is bounded.
    pub fn start(
        target: &SshTarget,
        options: &TunnelOptions,
        cancelled: &AtomicBool,
    ) -> Result<Self, TunnelError> {
        Self::start_with(SSH_BINARY, target, options, cancelled)
    }

    pub fn start_with(
        ssh_binary: &str,
        target: &SshTarget,
        options: &TunnelOptions,
        cancelled: &AtomicBool,
    ) -> Result<Self, TunnelError> {
        if options.remote_port == 0 {
            return Err(TunnelError::InvalidTarget {
                target: target.to_string(),
                reason: "the remote RPC port must be in 1..=65535",
            });
        }
        let timeout = options
            .connect_timeout
            .clamp(Duration::from_secs(1), Duration::from_secs(60));
        validate_known_hosts(&options.known_hosts)?;
        let found = pinned_fingerprints(target, &options.known_hosts)?;
        if !found
            .iter()
            .any(|found| found == &options.expected_host_key)
        {
            if found.is_empty() {
                return Err(TunnelError::HostKeyMissing {
                    host: target.known_hosts_name(),
                    path: options.known_hosts.display().to_string(),
                });
            }
            return Err(TunnelError::HostKeyMismatch {
                host: target.known_hosts_name(),
                found,
                expected: options.expected_host_key.clone(),
            });
        }
        if let Some(identity) = &options.identity_file {
            validate_identity(identity)?;
        }

        let local_port = reserve_loopback_port()?;
        let started = Instant::now();
        let mut command = ssh_command(ssh_binary, target, options, local_port, timeout);
        let mut child = command.spawn().map_err(|source| TunnelError::Spawn {
            binary: ssh_binary.to_owned(),
            source,
        })?;
        let stderr = child.stderr.take().map(drain_stderr).unwrap_or_default();

        let deadline = started + timeout + STARTUP_GRACE;
        loop {
            if let Ok(Some(status)) = child.try_wait() {
                return Err(TunnelError::StartupFailed {
                    target: target.to_string(),
                    status: status.to_string(),
                    stderr: tail(&stderr),
                });
            }
            if cancelled.load(Ordering::SeqCst) {
                terminate(&mut child);
                return Err(TunnelError::Cancelled);
            }
            if TcpStream::connect_timeout(
                &(Ipv4Addr::LOCALHOST, local_port).into(),
                Duration::from_millis(250),
            )
            .is_ok()
            {
                let evidence = TunnelEvidence {
                    ssh_target: target.to_string(),
                    ssh_destination: target.destination(),
                    ssh_port: target.port,
                    local_endpoint: format!("127.0.0.1:{local_port}"),
                    remote_endpoint: format!("127.0.0.1:{}", options.remote_port),
                    known_hosts: options.known_hosts.display().to_string(),
                    host_key_fingerprint: options.expected_host_key.clone(),
                    host_key_pinned: true,
                    strict_host_key_checking: true,
                    ssh_binary: ssh_binary.to_owned(),
                    startup_ms: started.elapsed().as_secs_f64() * 1000.0,
                };
                return Ok(Self {
                    child,
                    evidence,
                    stderr,
                    finished: false,
                });
            }
            if Instant::now() >= deadline {
                terminate(&mut child);
                return Err(TunnelError::StartupTimeout {
                    target: target.to_string(),
                    seconds: (deadline - started).as_secs(),
                    stderr: tail(&stderr),
                });
            }
            std::thread::sleep(READY_POLL);
        }
    }

    pub fn evidence(&self) -> &TunnelEvidence {
        &self.evidence
    }

    pub fn local_endpoint(&self) -> String {
        self.evidence.local_endpoint.clone()
    }

    /// `false` once the SSH process has exited or been stopped.
    pub fn is_running(&mut self) -> bool {
        if self.finished {
            return false;
        }
        match self.child.try_wait() {
            Ok(None) => true,
            _ => {
                self.finished = true;
                let _ = self.child.wait();
                false
            }
        }
    }

    /// Fail loudly if the authenticated channel died while it was still needed.
    pub fn ensure_running(&mut self) -> Result<(), TunnelError> {
        if self.is_running() {
            return Ok(());
        }
        let status = self
            .child
            .try_wait()
            .ok()
            .flatten()
            .map(|status| status.to_string())
            .unwrap_or_else(|| "unknown".to_owned());
        Err(TunnelError::Exited {
            target: self.evidence.ssh_target.clone(),
            status,
            stderr: tail(&self.stderr),
        })
    }

    pub fn stderr_tail(&self) -> String {
        tail(&self.stderr)
    }

    pub fn stop(&mut self) {
        if !self.finished {
            terminate(&mut self.child);
            self.finished = true;
        }
    }
}

impl Drop for SshTunnel {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Build the SSH invocation. Pure so the exact argv can be tested without
/// connecting to anything.
pub fn ssh_command(
    ssh_binary: &str,
    target: &SshTarget,
    options: &TunnelOptions,
    local_port: u16,
    connect_timeout: Duration,
) -> Command {
    let mut command = Command::new(ssh_binary);
    // Ignore ~/.ssh/config: a user config must not be able to weaken host key
    // checking, add a ProxyCommand or forward ports.
    command.arg("-F").arg("/dev/null");
    command.arg("-T").arg("-N");
    for option in [
        "BatchMode=yes".to_owned(),
        "StrictHostKeyChecking=yes".to_owned(),
        format!("UserKnownHostsFile={}", options.known_hosts.display()),
        "GlobalKnownHostsFile=/dev/null".to_owned(),
        "UpdateHostKeys=no".to_owned(),
        "ExitOnForwardFailure=yes".to_owned(),
        "ControlMaster=no".to_owned(),
        "ControlPath=none".to_owned(),
        "PermitLocalCommand=no".to_owned(),
        "ForwardAgent=no".to_owned(),
        "ForwardX11=no".to_owned(),
        "ForwardX11Trusted=no".to_owned(),
        "PasswordAuthentication=no".to_owned(),
        "KbdInteractiveAuthentication=no".to_owned(),
        "PubkeyAuthentication=yes".to_owned(),
        "LogLevel=ERROR".to_owned(),
        format!("ConnectTimeout={}", connect_timeout.as_secs()),
        "ServerAliveInterval=15".to_owned(),
        "ServerAliveCountMax=3".to_owned(),
    ] {
        command.arg("-o").arg(option);
    }
    if let Some(identity) = &options.identity_file {
        command.arg("-o").arg("IdentitiesOnly=yes");
        command.arg("-i").arg(identity);
    }
    command.arg("-p").arg(target.port.to_string());
    // Local listener on loopback only; the remote side dials the worker's own
    // loopback RPC endpoint.
    command.arg("-L").arg(format!(
        "127.0.0.1:{local_port}:127.0.0.1:{}",
        options.remote_port
    ));
    command.arg(target.destination());
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    command
}

fn reserve_loopback_port() -> Result<u16, TunnelError> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).map_err(TunnelError::Loopback)?;
    let port = listener.local_addr().map_err(TunnelError::Loopback)?.port();
    drop(listener);
    Ok(port)
}

fn validate_known_hosts(path: &Path) -> Result<(), TunnelError> {
    let display = path.display().to_string();
    let metadata = std::fs::metadata(path).map_err(|_| TunnelError::KnownHostsMissing {
        path: display.clone(),
    })?;
    if !metadata.is_file() {
        return Err(TunnelError::KnownHostsNotFile { path: display });
    }
    if metadata.len() == 0 {
        return Err(TunnelError::KnownHostsEmpty { path: display });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if metadata.mode() & 0o022 != 0 {
            return Err(TunnelError::KnownHostsPermissions { path: display });
        }
        // SAFETY: geteuid has no preconditions and cannot fail.
        let effective_uid = unsafe { libc::geteuid() };
        if metadata.uid() != effective_uid {
            return Err(TunnelError::KnownHostsOwner { path: display });
        }
    }
    Ok(())
}

fn validate_identity(path: &Path) -> Result<(), TunnelError> {
    let display = path.display().to_string();
    let metadata = std::fs::metadata(path).map_err(|_| TunnelError::IdentityMissing {
        path: display.clone(),
    })?;
    if !metadata.is_file() {
        return Err(TunnelError::IdentityNotFile { path: display });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let mode = metadata.mode() & 0o777;
        if mode & 0o077 != 0 {
            return Err(TunnelError::IdentityPermissions {
                path: display,
                mode,
            });
        }
    }
    Ok(())
}

/// Read the fingerprints OpenSSH itself computes for the target's entries in
/// the pinned `known_hosts` file. An absent or unreadable entry is an error,
/// never an accepted key.
pub fn pinned_fingerprints(
    target: &SshTarget,
    known_hosts: &Path,
) -> Result<Vec<String>, TunnelError> {
    let output = Command::new(SSH_KEYGEN_BINARY)
        .arg("-l")
        .arg("-F")
        .arg(target.known_hosts_name())
        .arg("-f")
        .arg(known_hosts)
        .output()
        .map_err(|error| TunnelError::KeygenFailed {
            path: known_hosts.display().to_string(),
            detail: error.to_string(),
        })?;
    if !output.status.success() {
        // Exit status 1 simply means the host is absent from the file.
        let detail = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        if output.stdout.is_empty() && detail.is_empty() {
            return Ok(Vec::new());
        }
        if output.stdout.is_empty() {
            return Err(TunnelError::KeygenFailed {
                path: known_hosts.display().to_string(),
                detail,
            });
        }
    }
    Ok(parse_fingerprints(&String::from_utf8_lossy(&output.stdout)))
}

/// Extract SHA-256 fingerprints from `ssh-keygen` output.
///
/// Two layouts are supported because OpenSSH prints them differently:
/// `-l -f file` yields `<bits> <SHA256:...> <comment> (<type>)`, while
/// `-l -F host -f file` yields `<host> <TYPE> <SHA256:...> <comment>` and a
/// leading `# Host ... found: line N` comment. The fingerprint token is located
/// by prefix instead of by position so neither layout can be misread.
fn parse_fingerprints(output: &str) -> Vec<String> {
    output
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .filter_map(|line| {
            line.split_whitespace()
                .find(|field| field.starts_with("SHA256:"))
                .map(|fingerprint| fingerprint.to_owned())
        })
        .collect()
}

/// Validate the operator-supplied pin before comparing it with anything.
pub fn validate_fingerprint(fingerprint: &str) -> Result<(), TunnelError> {
    let valid = fingerprint.len() <= 128
        && fingerprint.starts_with("SHA256:")
        && fingerprint.len() > "SHA256:".len()
        && !fingerprint
            .chars()
            .any(|character| character.is_whitespace() || character.is_control());
    if valid {
        Ok(())
    } else {
        Err(TunnelError::InvalidFingerprint(fingerprint.to_owned()))
    }
}

fn drain_stderr(mut stderr: std::process::ChildStderr) -> Arc<Mutex<Vec<u8>>> {
    let buffer = Arc::new(Mutex::new(Vec::new()));
    let shared = buffer.clone();
    std::thread::spawn(move || {
        let mut chunk = [0u8; 1024];
        loop {
            match stderr.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(read) => {
                    if let Ok(mut guard) = shared.lock() {
                        let remaining = MAX_STDERR_BYTES.saturating_sub(guard.len());
                        let take = remaining.min(read);
                        guard.extend_from_slice(&chunk[..take]);
                    }
                }
            }
        }
    });
    buffer
}

fn tail(stderr: &Arc<Mutex<Vec<u8>>>) -> String {
    let text = stderr
        .lock()
        .map(|guard| String::from_utf8_lossy(&guard).trim().to_owned())
        .unwrap_or_default();
    if text.is_empty() {
        "no ssh diagnostics".to_owned()
    } else {
        text
    }
}

fn terminate(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command as StdCommand;

    fn target(text: &str) -> SshTarget {
        SshTarget::parse(text).expect("valid target")
    }

    fn options() -> TunnelOptions {
        TunnelOptions::new(PathBuf::from("/tmp/known_hosts"), "SHA256:abc")
    }

    fn ssh_available() -> bool {
        StdCommand::new(SSH_BINARY)
            .arg("-V")
            .output()
            .map(|_| true)
            .unwrap_or(false)
    }

    fn keygen_available() -> bool {
        StdCommand::new(SSH_KEYGEN_BINARY)
            .arg("-?")
            .output()
            .map(|_| true)
            .unwrap_or(false)
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "pocketstation-tunnel-{}-{name}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("temp dir");
            Self(path)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[cfg(unix)]
    fn set_mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).expect("chmod");
    }

    #[test]
    fn parses_manual_targets_with_and_without_a_port() {
        let parsed = target("u0_a123@192.168.43.21");
        assert_eq!(parsed.user, "u0_a123");
        assert_eq!(parsed.host, "192.168.43.21");
        assert_eq!(parsed.port, 22);
        assert_eq!(parsed.destination(), "u0_a123@192.168.43.21");
        assert_eq!(parsed.known_hosts_name(), "192.168.43.21");

        let parsed = target("termux@phone.lan:8022");
        assert_eq!(parsed.port, 8022);
        assert_eq!(parsed.known_hosts_name(), "[phone.lan]:8022");
        assert_eq!(parsed.to_string(), "termux@phone.lan:8022");
    }

    #[test]
    fn rejects_targets_that_could_be_reinterpreted_by_ssh() {
        for bad in [
            "",
            "phone.lan",
            "user@",
            "@phone.lan",
            "u@ser@phone.lan",
            "-oProxyCommand@phone.lan",
            "user@-oProxyCommand=x",
            "user@phone.lan:0",
            "user@phone.lan:99999",
            "user@phone.lan:abc",
            "user @phone.lan",
            "user@phone.lan\n",
            "user@phone.lan; rm -rf /",
            "user@phone.lan/path",
            "user@ho st",
            "user@[::1]:8022",
            "user@::1",
        ] {
            assert!(
                SshTarget::parse(bad).is_err(),
                "accepted invalid target {bad:?}"
            );
        }
    }

    #[test]
    fn argv_pins_the_host_key_and_forwards_only_loopback() {
        let command = ssh_command(
            SSH_BINARY,
            &target("u0_a123@192.168.43.21:8022"),
            &options(),
            15052,
            Duration::from_secs(10),
        );
        let args: Vec<String> = command
            .get_args()
            .map(|argument| argument.to_string_lossy().into_owned())
            .collect();
        let joined = args.join(" ");
        assert!(args.starts_with(&["-F".to_owned(), "/dev/null".to_owned()]));
        assert!(args.iter().any(|argument| argument == "-N"));
        for required in [
            "BatchMode=yes",
            "StrictHostKeyChecking=yes",
            "UserKnownHostsFile=/tmp/known_hosts",
            "GlobalKnownHostsFile=/dev/null",
            "ExitOnForwardFailure=yes",
            "ControlMaster=no",
            "ControlPath=none",
            "PermitLocalCommand=no",
            "ForwardAgent=no",
            "PasswordAuthentication=no",
            "KbdInteractiveAuthentication=no",
            "ConnectTimeout=10",
        ] {
            assert!(
                args.iter().any(|argument| argument == required),
                "missing {required}: {joined}"
            );
        }
        assert!(!joined.contains("StrictHostKeyChecking=no"));
        assert!(!joined.contains("StrictHostKeyChecking=accept-new"));
        assert!(!joined.contains("ProxyCommand"));
        assert!(!joined.contains("GatewayPorts=yes"));
        let forward = args
            .iter()
            .position(|argument| argument == "-L")
            .map(|index| args[index + 1].clone())
            .expect("forward flag");
        assert_eq!(forward, "127.0.0.1:15052:127.0.0.1:50052");
        assert!(!forward.contains("0.0.0.0"));
        assert!(!forward.contains("192.168.43.21"));
        let port = args
            .iter()
            .position(|argument| argument == "-p")
            .map(|index| args[index + 1].clone())
            .expect("port flag");
        assert_eq!(port, "8022");
        assert_eq!(
            args.last().map(String::as_str),
            Some("u0_a123@192.168.43.21")
        );
    }

    #[test]
    fn identity_must_be_explicit_and_only_when_configured() {
        let command = ssh_command(
            SSH_BINARY,
            &target("user@host"),
            &options(),
            15000,
            Duration::from_secs(5),
        );
        let args: Vec<String> = command
            .get_args()
            .map(|argument| argument.to_string_lossy().into_owned())
            .collect();
        assert!(!args.iter().any(|argument| argument == "-i"));
        assert!(!args.iter().any(|argument| argument == "IdentitiesOnly=yes"));

        let mut options = options();
        options.identity_file = Some(PathBuf::from("/tmp/id_ed25519"));
        let command = ssh_command(
            SSH_BINARY,
            &target("user@host"),
            &options,
            15000,
            Duration::from_secs(5),
        );
        let args: Vec<String> = command
            .get_args()
            .map(|argument| argument.to_string_lossy().into_owned())
            .collect();
        assert!(args.iter().any(|argument| argument == "IdentitiesOnly=yes"));
        let index = args
            .iter()
            .position(|argument| argument == "-i")
            .expect("identity flag");
        assert_eq!(args[index + 1], "/tmp/id_ed25519");
    }

    #[test]
    fn rejects_a_missing_or_untrusted_known_hosts_file() {
        assert!(matches!(
            validate_known_hosts(Path::new("/nonexistent/known_hosts")),
            Err(TunnelError::KnownHostsMissing { .. })
        ));
        let dir = TempDir::new("known-hosts");
        let empty = dir.path().join("empty");
        std::fs::write(&empty, b"").expect("write");
        #[cfg(unix)]
        set_mode(&empty, 0o600);
        assert!(matches!(
            validate_known_hosts(&empty),
            Err(TunnelError::KnownHostsEmpty { .. })
        ));
        let writable = dir.path().join("writable");
        std::fs::write(&writable, b"host SHA256:abc\n").expect("write");
        #[cfg(unix)]
        {
            set_mode(&writable, 0o666);
            assert!(matches!(
                validate_known_hosts(&writable),
                Err(TunnelError::KnownHostsPermissions { .. })
            ));
            set_mode(&writable, 0o600);
            assert!(validate_known_hosts(&writable).is_ok());
        }
        assert!(matches!(
            validate_known_hosts(dir.path()),
            Err(TunnelError::KnownHostsNotFile { .. })
        ));
    }

    #[test]
    fn identity_file_must_be_private() {
        let dir = TempDir::new("identity");
        let identity = dir.path().join("id_ed25519");
        std::fs::write(&identity, b"secret").expect("write");
        #[cfg(unix)]
        {
            set_mode(&identity, 0o644);
            assert!(matches!(
                validate_identity(&identity),
                Err(TunnelError::IdentityPermissions { .. })
            ));
            set_mode(&identity, 0o600);
            assert!(validate_identity(&identity).is_ok());
        }
        assert!(matches!(
            validate_identity(&dir.path().join("absent")),
            Err(TunnelError::IdentityMissing { .. })
        ));
    }

    #[test]
    fn validates_the_pinned_fingerprint_shape() {
        assert!(validate_fingerprint("SHA256:47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU").is_ok());
        for bad in [
            "",
            "SHA256:",
            "MD5:aa:bb",
            "47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU",
            "SHA256:abc def",
        ] {
            assert!(validate_fingerprint(bad).is_err(), "accepted {bad:?}");
        }
    }

    fn write_host_key(name: &str, hosts: &[&str]) -> (TempDir, PathBuf, String) {
        let dir = TempDir::new(name);
        let key = dir.path().join("host_ed25519");
        let status = StdCommand::new(SSH_KEYGEN_BINARY)
            .args([
                "-q",
                "-t",
                "ed25519",
                "-N",
                "",
                "-C",
                "pocketstation-test",
                "-f",
            ])
            .arg(&key)
            .status()
            .expect("ssh-keygen");
        assert!(status.success(), "ssh-keygen failed");
        let public = String::from_utf8_lossy(
            &StdCommand::new(SSH_KEYGEN_BINARY)
                .arg("-y")
                .arg("-f")
                .arg(&key)
                .output()
                .expect("public key")
                .stdout,
        )
        .trim()
        .to_owned();
        let known_hosts = dir.path().join("known_hosts");
        let mut text = String::new();
        for host in hosts {
            text.push_str(&format!("{host} {public}\n"));
        }
        std::fs::write(&known_hosts, text).expect("known_hosts");
        #[cfg(unix)]
        set_mode(&known_hosts, 0o600);
        let fingerprint = parse_fingerprints(&String::from_utf8_lossy(
            &StdCommand::new(SSH_KEYGEN_BINARY)
                .arg("-l")
                .arg("-f")
                .arg(&key)
                .output()
                .expect("fingerprint")
                .stdout,
        ))
        .into_iter()
        .next()
        .expect("host key fingerprint");
        (dir, known_hosts, fingerprint)
    }

    fn closed_loopback_port() -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").expect("reserve port");
        let port = listener.local_addr().expect("address").port();
        drop(listener);
        port
    }

    #[test]
    fn verifies_the_pinned_key_with_the_real_openssh_tool() {
        if !keygen_available() {
            eprintln!("skipping: ssh-keygen is unavailable");
            return;
        }
        let (_dir, known_hosts, fingerprint) = write_host_key("pin", &["192.168.43.21"]);
        let peer = target("u0_a123@192.168.43.21");
        assert_eq!(
            pinned_fingerprints(&peer, &known_hosts).expect("fingerprints"),
            vec![fingerprint.clone()]
        );

        let cancelled = AtomicBool::new(false);
        let mut wrong = options();
        wrong.known_hosts = known_hosts.clone();
        wrong.expected_host_key = "SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA".to_owned();
        assert!(matches!(
            SshTunnel::start(&peer, &wrong, &cancelled),
            Err(TunnelError::HostKeyMismatch { .. })
        ));

        let unknown = target("u0_a123@192.168.43.99");
        let mut pinned = options();
        pinned.known_hosts = known_hosts.clone();
        pinned.expected_host_key = fingerprint;
        assert!(matches!(
            SshTunnel::start(&unknown, &pinned, &cancelled),
            Err(TunnelError::HostKeyMissing { .. })
        ));
    }

    #[test]
    fn a_pinned_but_unreachable_host_fails_within_the_bound() {
        if !ssh_available() || !keygen_available() {
            eprintln!("skipping: OpenSSH client tools are unavailable");
            return;
        }
        let port = closed_loopback_port();
        // OpenSSH looks up `[host]:port` for a non-default SSH port.
        let known_hosts_name = format!("[127.0.0.1]:{port}");
        let (_dir, known_hosts, fingerprint) =
            write_host_key("unreachable", &[known_hosts_name.as_str()]);
        let mut options = options();
        options.known_hosts = known_hosts;
        options.expected_host_key = fingerprint;
        options.connect_timeout = Duration::from_secs(5);
        let peer = SshTarget {
            user: "nobody".to_owned(),
            host: "127.0.0.1".to_owned(),
            port,
        };
        let cancelled = AtomicBool::new(false);
        let started = Instant::now();
        let error = SshTunnel::start(&peer, &options, &cancelled)
            .err()
            .expect("a closed port must fail");
        assert!(
            matches!(error, TunnelError::StartupFailed { .. }),
            "unexpected error: {error}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "startup failure was not bounded"
        );
    }
}
