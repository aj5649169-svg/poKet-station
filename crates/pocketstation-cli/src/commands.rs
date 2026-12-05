//! Command implementations and evidence checks.

use std::io::BufRead;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use pocketstation_backend::cache::{clear_cache, inspect_cache, prune_cache, LiveQuota};
use pocketstation_backend::journal::{
    clean_incomplete_cache, snapshot_cache, SessionJournal, SessionRecord, JOURNAL_SCHEMA,
    STATUS_COMPLETED, STATUS_STARTED,
};
use pocketstation_backend::network::LinkProfile;
use pocketstation_backend::remote::probe_over_tunnel;
use pocketstation_backend::resident::{ResidentConfig, ResidentSession};
use pocketstation_backend::{
    escape_bytes, hostinfo, new_session_id, probe_rpc, run_inference, sha256_file, BackendError,
    BackendPaths, ExecutorMetric, InferenceRequest, PhaseRecord, RpcCapabilities, RpcProbeError,
    RpcProxySet, RpcSetup, WorkerSet, EXPECTED_LLAMA_PIN,
};
use pocketstation_backend::{
    validate_fingerprint, SshTarget, SshTunnel, TunnelError, TunnelOptions, WorkerCache,
};
use pocketstation_core::latency::summarize;
use pocketstation_core::metrics::parse_backend_evidence;
use pocketstation_core::plan::{auto_split, plan as build_plan, MAX_WORKERS};
use pocketstation_core::{Endpoint, GgufModel, ModelSummary, NodeBudget, PlanConfig, PlanInput};
use sha2::{Digest, Sha256};

use crate::report::{
    AdmissionReport, AdmissionWorkerReport, BenchmarkReport, MetricReport, ModelReport,
    NetworkPhaseReport, OutputReport, PromptReport, ResidentLoadReport, ResidentReport,
    ResidentRequestReport, ResidentReuseReport, RunReport, VerificationReport, WorkerNetworkReport,
    WorkerReport,
};
use crate::{
    BaselineArgs, BenchmarkArgs, CacheAction, CacheArgs, CommandError, LinkProbeArgs, PlanArgs,
    RemoteArgs, ResidentArgs, RunArgs, SessionsAction, SessionsArgs, StatusArgs, TunnelArgs,
    WorkerArgs,
};

pub struct CliOptions {
    pub backend_dir: Option<PathBuf>,
    pub verify_backend: bool,
    pub json: bool,
    pub cancelled: Arc<AtomicBool>,
}

fn backend(options: &CliOptions) -> Result<BackendPaths, CommandError> {
    BackendPaths::discover(options.backend_dir.as_deref(), options.verify_backend)
        .map_err(map_backend)
}

fn map_backend(error: BackendError) -> CommandError {
    match error {
        BackendError::TooFewWorkers { .. }
        | BackendError::Participation(_)
        | BackendError::InvalidEvidence(_) => CommandError::evidence(error.to_string()),
        BackendError::WorkerStartup { .. }
        | BackendError::Timeout { .. }
        | BackendError::Cancelled
        | BackendError::WorkerLost { .. }
        | BackendError::OutputLimit { .. }
        | BackendError::ExecutorFailed { .. }
        | BackendError::Spawn(_) => CommandError::runtime(error),
        other => CommandError::backend(other.to_string()),
    }
}

fn validate_executor_metric(metric: &ExecutorMetric, session_id: &str) -> Result<(), CommandError> {
    // Schema 3 adds prompt_eval_us; schema 2 remains readable so an older
    // pinned executor still produces a valid report without the new timing.
    if !matches!(metric.schema, 2 | 3) {
        return Err(CommandError::evidence(format!(
            "native executor reported unsupported metric schema {}",
            metric.schema
        )));
    }
    if metric.session_id != session_id {
        return Err(CommandError::evidence(format!(
            "native executor metric belongs to session {:?}, expected {session_id:?}",
            metric.session_id
        )));
    }
    if metric.backend_pin != EXPECTED_LLAMA_PIN {
        return Err(CommandError::evidence(format!(
            "native executor was built against {} but this controller requires {}",
            metric.backend_pin, EXPECTED_LLAMA_PIN
        )));
    }
    Ok(())
}

fn parse_size(text: &str) -> Result<u64, CommandError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(CommandError::usage("memory size is empty"));
    }
    let upper = trimmed.to_ascii_uppercase();
    const SUFFIXES: [(&str, u64); 11] = [
        ("TIB", 1 << 40),
        ("GIB", 1 << 30),
        ("MIB", 1 << 20),
        ("KIB", 1 << 10),
        ("TB", 1_000_000_000_000),
        ("GB", 1_000_000_000),
        ("MB", 1_000_000),
        ("KB", 1_000),
        ("G", 1 << 30),
        ("M", 1 << 20),
        ("K", 1 << 10),
    ];
    for (suffix, multiplier) in SUFFIXES {
        if let Some(number) = upper.strip_suffix(suffix) {
            let value = number
                .trim()
                .parse::<u64>()
                .map_err(|_| CommandError::usage(format!("invalid memory size {text:?}")))?;
            return value
                .checked_mul(multiplier)
                .ok_or_else(|| CommandError::usage(format!("memory size {text:?} overflows")));
        }
    }
    if let Some(number) = upper.strip_suffix('B') {
        return number
            .trim()
            .parse::<u64>()
            .map_err(|_| CommandError::usage(format!("invalid memory size {text:?}")));
    }
    upper
        .parse::<u64>()
        .map_err(|_| CommandError::usage(format!("invalid memory size {text:?}")))
}

fn hash_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

fn load_model(path: &Path) -> Result<(ModelSummary, ModelReport), CommandError> {
    let model =
        GgufModel::from_path(path).map_err(|error| CommandError::model(error.to_string()))?;
    let summary = model
        .summary()
        .map_err(|error| CommandError::model(error.to_string()))?;
    let sha = sha256_file(path).map_err(map_backend)?;
    let report = ModelReport::from_summary(&summary, sha);
    Ok((summary, report))
}

pub fn worker(options: &CliOptions, args: WorkerArgs) -> Result<(), CommandError> {
    let bind: IpAddr = args
        .bind
        .parse()
        .map_err(|_| CommandError::usage(format!("invalid bind address {:?}", args.bind)))?;
    if args.port == 0 {
        return Err(CommandError::usage("port must be in 1..=65535"));
    }
    if args.threads == 0 {
        return Err(CommandError::usage("threads must be positive"));
    }
    if !bind.is_loopback() && !args.allow_trusted_lan {
        return Err(CommandError::usage(
            "refusing non-loopback bind without --allow-trusted-lan; raw RPC is unauthenticated",
        ));
    }
    if !bind.is_loopback() {
        let port = args.port;
        eprintln!(
            "WARNING: binding raw, unauthenticated llama.cpp RPC on {bind}:{port}. \
             Use only an isolated trusted LAN you control. Never forward this port."
        );
    }

    let backend = backend(options)?;
    let cache_root = args
        .cache_dir
        .as_deref()
        .map(prepare_cache_root)
        .transpose()?;
    if let Some(max_bytes) = &args.cache_max_bytes {
        let root = cache_root
            .as_deref()
            .ok_or_else(|| CommandError::usage("--cache-max-bytes requires --cache-dir"))?;
        let max_bytes = parse_size(max_bytes)?;
        let cleanup = prune_cache(root, max_bytes).map_err(CommandError::runtime)?;
        eprintln!(
            "cache preflight: removed {} file(s), {} B; {} file(s), {} B remain (preflight bound, not a live quota)",
            cleanup.removed_files,
            cleanup.removed_bytes,
            cleanup.remaining_files,
            cleanup.remaining_bytes
        );
    }
    let command = build_worker_command(
        &backend.rpc_server,
        &bind,
        args.port,
        args.threads,
        cache_root.as_deref(),
    );
    exec_worker(command, &backend.rpc_server)
}

pub fn cache(options: &CliOptions, args: CacheArgs) -> Result<(), CommandError> {
    match args.action {
        CacheAction::Status { dir } => {
            let stats = inspect_cache(&dir).map_err(CommandError::runtime)?;
            if options.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&stats).map_err(CommandError::runtime)?
                );
            } else {
                println!("cache root: {}", stats.root);
                println!("rpc directory: {}", stats.rpc_directory);
                println!("files: {} ({} B)", stats.files, stats.bytes);
                println!(
                    "ignored entries: {} (symlinks: {})",
                    stats.ignored_entries, stats.symlinks
                );
            }
        }
        CacheAction::Clear { dir } => {
            report_cleanup(
                options,
                &dir,
                clear_cache(&dir).map_err(CommandError::runtime)?,
            )?;
        }
        CacheAction::Prune { dir, max_bytes } => {
            let max_bytes = parse_size(&max_bytes)?;
            report_cleanup(
                options,
                &dir,
                prune_cache(&dir, max_bytes).map_err(CommandError::runtime)?,
            )?;
        }
    }
    Ok(())
}

fn report_cleanup(
    options: &CliOptions,
    dir: &Path,
    cleanup: pocketstation_backend::cache::CacheCleanup,
) -> Result<(), CommandError> {
    if options.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&cleanup).map_err(CommandError::runtime)?
        );
    } else {
        println!(
            "cache {}: removed {} file(s), {} B; {} file(s), {} B remain",
            dir.display(),
            cleanup.removed_files,
            cleanup.removed_bytes,
            cleanup.remaining_files,
            cleanup.remaining_bytes
        );
    }
    Ok(())
}

/// Prepare the upstream cache root.
///
/// The pinned `rpc-server` takes `-c` as a Boolean and reads the root from
/// `LLAMA_CACHE`; it then appends `rpc/`. The path must therefore be passed
/// through the environment, never as a positional argument.
fn prepare_cache_root(path: &Path) -> Result<PathBuf, CommandError> {
    if path.as_os_str().is_empty() {
        return Err(CommandError::usage("cache directory is empty"));
    }
    let existed = path.exists();
    std::fs::create_dir_all(path).map_err(|error| {
        CommandError::usage(format!(
            "cannot create cache directory {}: {error}",
            path.display()
        ))
    })?;
    if !path.is_dir() {
        return Err(CommandError::usage(format!(
            "cache path {} is not a directory",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if !existed {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700)).map_err(
                |error| {
                    CommandError::usage(format!(
                        "cannot make cache directory {} private: {error}",
                        path.display()
                    ))
                },
            )?;
        }
        let mode = std::fs::metadata(path)
            .map_err(|error| {
                CommandError::usage(format!(
                    "cannot inspect cache directory {}: {error}",
                    path.display()
                ))
            })?
            .permissions()
            .mode();
        if mode & 0o077 != 0 {
            return Err(CommandError::usage(format!(
                "cache directory {} is accessible by group/others; chmod 700 it or choose a private path",
                path.display()
            )));
        }
    }
    let probe = path.join(format!(
        ".pocketstation-write-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
    ));
    match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
        }
        Err(error) => {
            return Err(CommandError::usage(format!(
                "cache directory {} is not writable: {error}",
                path.display()
            )));
        }
    }
    Ok(path.to_path_buf())
}

fn build_worker_command(
    binary: &Path,
    bind: &IpAddr,
    port: u16,
    threads: u32,
    cache_root: Option<&Path>,
) -> std::process::Command {
    let mut command = std::process::Command::new(binary);
    command
        .arg("-H")
        .arg(bind.to_string())
        .arg("-p")
        .arg(port.to_string())
        .arg("-t")
        .arg(threads.to_string());
    if let Some(cache_root) = cache_root {
        // Upstream: `-c` is a Boolean; LLAMA_CACHE is the root and the server
        // appends `rpc/` itself.
        command.arg("-c").env("LLAMA_CACHE", cache_root);
    }
    if std::env::var_os("GGML_RPC_DEBUG").is_none() {
        command.env("GGML_RPC_DEBUG", "2");
    }
    command
}

#[cfg(unix)]
fn exec_worker(mut command: std::process::Command, binary: &Path) -> Result<(), CommandError> {
    use std::os::unix::process::CommandExt;
    let error = command.exec();
    Err(CommandError::runtime(format!(
        "failed to exec {}: {error}",
        binary.display()
    )))
}

#[cfg(not(unix))]
fn exec_worker(mut command: std::process::Command, binary: &Path) -> Result<(), CommandError> {
    let status = command.status().map_err(|error| {
        CommandError::runtime(format!("failed to start {}: {error}", binary.display()))
    })?;
    if status.success() {
        Ok(())
    } else {
        Err(CommandError::runtime(format!(
            "{} exited with {status}",
            binary.display()
        )))
    }
}

pub fn status(options: &CliOptions, args: StatusArgs) -> Result<(), CommandError> {
    let endpoints = parse_endpoints(&args.workers)?;
    // Bound even an operator-supplied timeout so status cannot hang a script.
    let timeout = Duration::from_millis(args.timeout_ms.clamp(1, 30_000));
    let mut results = Vec::with_capacity(endpoints.len());
    let mut failed = Vec::new();
    for endpoint in endpoints {
        let started = Instant::now();
        let probe_result = probe_rpc(&endpoint, timeout);
        let reachable = !matches!(
            &probe_result,
            Err(RpcProbeError::Connect { .. } | RpcProbeError::Resolve { .. })
        );
        let protocol_verified = probe_result.is_ok();
        let probe = probe_result.ok();
        if !reachable || !protocol_verified {
            failed.push(endpoint.to_string());
        }
        results.push(serde_json::json!({
            "endpoint": endpoint.to_string(),
            "tcp_reachable": reachable,
            "protocol_verified": protocol_verified,
            "latency_ms": started.elapsed().as_secs_f64() * 1000.0,
            "capability": probe,
            "inference_checked": false,
            "note": "Read-only HELLO/device-capacity probe; it does not authenticate the peer or prove inference"
        }));
    }
    if options.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&results).unwrap_or_else(|_| "[]".to_owned())
        );
    } else {
        for result in &results {
            let capability = result.get("capability");
            println!(
                "{}: {} ({:.1} ms)",
                result["endpoint"].as_str().unwrap_or("?"),
                if result["protocol_verified"].as_bool().unwrap_or(false) {
                    "RPC compatible"
                } else if result["tcp_reachable"].as_bool().unwrap_or(false) {
                    "TCP reachable, RPC probe failed"
                } else {
                    "unreachable"
                },
                result["latency_ms"].as_f64().unwrap_or(0.0)
            );
            if let Some(capability) = capability {
                println!(
                    "  protocol {} devices={} probe={:.2} ms",
                    capability["protocol_version"].as_str().unwrap_or("?"),
                    capability["device_count"].as_u64().unwrap_or(0),
                    capability["probe_ms"].as_f64().unwrap_or(0.0)
                );
                for device in capability["devices"].as_array().into_iter().flatten() {
                    println!(
                        "  device {}: {} B free / {} B total",
                        device["index"].as_u64().unwrap_or(0),
                        device["free_bytes"].as_u64().unwrap_or(0),
                        device["total_bytes"].as_u64().unwrap_or(0)
                    );
                }
            }
        }
        println!(
            "note: read-only HELLO and device-memory probe; it does not authenticate the peer, prove inference capability or measure performance"
        );
    }
    if failed.is_empty() {
        Ok(())
    } else {
        Err(CommandError::runtime(format!(
            "worker capability check failed for {}",
            failed.join(", ")
        )))
    }
}

fn map_tunnel(error: TunnelError) -> CommandError {
    let invalid_input = matches!(
        error,
        TunnelError::InvalidTarget { .. }
            | TunnelError::InvalidFingerprint(_)
            | TunnelError::KnownHostsMissing { .. }
            | TunnelError::KnownHostsNotFile { .. }
            | TunnelError::KnownHostsPermissions { .. }
            | TunnelError::KnownHostsOwner { .. }
            | TunnelError::KnownHostsEmpty { .. }
            | TunnelError::IdentityMissing { .. }
            | TunnelError::IdentityNotFile { .. }
            | TunnelError::IdentityPermissions { .. }
    );
    let message = error.to_string();
    if invalid_input {
        CommandError::usage(message)
    } else {
        CommandError::runtime(message)
    }
}

fn unix_seconds() -> u64 {
    pocketstation_backend::journal::unix_seconds_now()
}

fn map_journal(error: pocketstation_backend::journal::JournalError) -> CommandError {
    use pocketstation_backend::journal::JournalError;
    let invalid = matches!(
        error,
        JournalError::InvalidId(_)
            | JournalError::NotFound { .. }
            | JournalError::Completed(_)
            | JournalError::Permissions { .. }
            | JournalError::NotADirectory(_)
    );
    let message = error.to_string();
    if invalid {
        CommandError::usage(message)
    } else {
        CommandError::runtime(message)
    }
}

fn short_hash(hash: &str) -> &str {
    &hash[..hash.len().min(12)]
}

/// Inspect the persistent run journal and remove cache files left by an
/// interrupted session before that cache is reused.
pub fn sessions(options: &CliOptions, args: SessionsArgs) -> Result<(), CommandError> {
    match args.action {
        SessionsAction::List { dir } => {
            let journal = SessionJournal::open(&dir).map_err(map_journal)?;
            let records = journal.records().map_err(map_journal)?;
            if options.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&records)
                        .map_err(|error| CommandError::runtime(error.to_string()))?
                );
            } else if records.is_empty() {
                println!("no sessions recorded in {}", dir.display());
            } else {
                println!(
                    "{:<34} {:<10} {:<18} {:>12} {:<12} model_sha256",
                    "session", "status", "mode", "model_bytes", "cache_roots"
                );
                for record in &records {
                    println!(
                        "{:<34} {:<10} {:<18} {:>12} {:<12} {}",
                        record.session_id,
                        record.status,
                        record.mode,
                        record.model_bytes,
                        record.cache_before.len(),
                        short_hash(&record.model_sha256)
                    );
                }
                if records
                    .iter()
                    .any(|record| record.status != STATUS_COMPLETED)
                {
                    println!(
                        "note: a session that is not 'completed' may have left partial cache files; run `sessions clean-cache ID` before reusing that cache"
                    );
                }
            }
        }
        SessionsAction::Inspect { dir, id } => {
            let journal = SessionJournal::open(&dir).map_err(map_journal)?;
            let record = journal.load(&id).map_err(map_journal)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&record)
                    .map_err(|error| CommandError::runtime(error.to_string()))?
            );
        }
        SessionsAction::CleanCache { dir, id } => {
            let journal = SessionJournal::open(&dir).map_err(map_journal)?;
            let record = journal.load(&id).map_err(map_journal)?;
            let cleanup = clean_incomplete_cache(&record).map_err(map_journal)?;
            if options.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&cleanup)
                        .map_err(|error| CommandError::runtime(error.to_string()))?
                );
            } else {
                let mut removed = 0u64;
                let mut removed_bytes = 0u64;
                for root in &cleanup.roots {
                    removed = removed.saturating_add(root.removed.len() as u64);
                    removed_bytes = removed_bytes.saturating_add(root.removed_bytes);
                    println!(
                        "{}: removed {} suspect file(s), {} B; kept {} pre-existing file(s)",
                        root.root,
                        root.removed.len(),
                        root.removed_bytes,
                        root.kept
                    );
                    for name in &root.removed {
                        println!("  removed {name}");
                    }
                }
                println!(
                    "session {}: removed {removed} suspect file(s), {removed_bytes} B total",
                    cleanup.session_id
                );
            }
        }
    }
    Ok(())
}

fn tunnel_specs(
    ssh: &[String],
    host_keys: &[String],
) -> Result<Vec<(SshTarget, String)>, CommandError> {
    if ssh.len() != host_keys.len() {
        return Err(CommandError::usage(format!(
            "{} --ssh target(s) but {} --ssh-host-key value(s); provide exactly one pinned fingerprint per target, in the same order",
            ssh.len(),
            host_keys.len()
        )));
    }
    let mut specs = Vec::with_capacity(ssh.len());
    for (target_text, host_key) in ssh.iter().zip(host_keys) {
        let target = SshTarget::parse(target_text)
            .map_err(|error| CommandError::usage(error.to_string()))?;
        validate_fingerprint(host_key).map_err(|error| CommandError::usage(error.to_string()))?;
        if specs.iter().any(|(existing, _)| existing == &target) {
            return Err(CommandError::usage(format!(
                "SSH target {target} is listed more than once"
            )));
        }
        specs.push((target, host_key.clone()));
    }
    Ok(specs)
}

/// Establish pinned SSH tunnels, verify the RPC protocol through each one and
/// either hold them open (default) or close them after verification.
///
/// The forward is loopback-only on both sides. SSH authenticates and encrypts
/// the transport; the raw RPC protocol behind it is still unauthenticated.
pub fn tunnel(options: &CliOptions, args: TunnelArgs) -> Result<(), CommandError> {
    if args.remote_port == 0 {
        return Err(CommandError::usage("remote RPC port must be in 1..=65535"));
    }
    let specs = tunnel_specs(&args.ssh, &args.ssh_host_key)?;
    let probe_timeout = Duration::from_millis(args.probe_timeout_ms.clamp(100, 30_000));
    let mut tunnels = Vec::with_capacity(specs.len());
    let mut records = Vec::with_capacity(specs.len());
    for (target, host_key) in specs {
        let mut tunnel_options = TunnelOptions::new(args.known_hosts.clone(), host_key);
        tunnel_options.remote_port = args.remote_port;
        tunnel_options.identity_file = args.identity.clone();
        tunnel_options.connect_timeout = Duration::from_secs(args.connect_timeout.clamp(1, 60));
        let tunnel =
            SshTunnel::start(&target, &tunnel_options, &options.cancelled).map_err(map_tunnel)?;
        let local = Endpoint::parse(&tunnel.local_endpoint())
            .map_err(|error| CommandError::runtime(error.to_string()))?;
        let probe = probe_rpc(&local, probe_timeout).map_err(|error| {
            CommandError::evidence(format!(
                "SSH tunnel to {target} is established, but the RPC capability probe through {local} failed: {error}"
            ))
        })?;
        if !options.json {
            let evidence = tunnel.evidence();
            println!(
                "{} -> {} (worker {})",
                evidence.ssh_target, evidence.local_endpoint, evidence.remote_endpoint
            );
            println!(
                "  host key {} pinned in {}",
                evidence.host_key_fingerprint, evidence.known_hosts
            );
            println!(
                "  ssh startup {:.1} ms; RPC protocol {} devices={}",
                evidence.startup_ms, probe.protocol_version, probe.device_count
            );
            for device in &probe.devices {
                println!(
                    "  device {}: {} B free / {} B total",
                    device.index, device.free_bytes, device.total_bytes
                );
            }
            println!(
                "  note: SSH encrypts and authenticates the transport; the RPC data plane behind it is not authenticated"
            );
        }
        records.push(serde_json::json!({
            "transport": tunnel.evidence(),
            "rpc_probe": probe,
            "rpc_authenticated": false,
            "note": "SSH authenticates and encrypts the transport only; the raw RPC protocol remains unauthenticated"
        }));
        tunnels.push(tunnel);
    }
    if options.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&records).unwrap_or_else(|_| "[]".to_owned())
        );
    }
    if args.probe_only {
        for tunnel in &mut tunnels {
            tunnel.stop();
        }
        if !options.json {
            println!(
                "probe only: {} tunnel(s) verified and closed; no forwarding remains",
                tunnels.len()
            );
        }
        return Ok(());
    }
    if !options.json {
        println!(
            "holding {} tunnel(s) on 127.0.0.1; pass these local endpoints to run/status and press Ctrl+C to close",
            tunnels.len()
        );
    }
    while !options.cancelled.load(Ordering::SeqCst) {
        for tunnel in &mut tunnels {
            tunnel.ensure_running().map_err(map_tunnel)?;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    for tunnel in &mut tunnels {
        tunnel.stop();
    }
    if !options.json {
        println!("closed {} tunnel(s)", tunnels.len());
    }
    Ok(())
}

fn parse_endpoints(texts: &[String]) -> Result<Vec<Endpoint>, CommandError> {
    Endpoint::parse_all(texts).map_err(|error| CommandError::usage(error.to_string()))
}

pub fn plan(options: &CliOptions, args: PlanArgs) -> Result<(), CommandError> {
    let (model, _) = load_model(&args.model)?;
    let ctx = u64::from(args.ctx);
    let reserve = parse_size(&args.worker_reserve)?;
    let scratch = parse_size(&args.scratch)?;
    let controller_reserve = parse_size(&args.controller_reserve)?;
    let controller_available = match &args.controller_memory {
        Some(text) => parse_size(text)?,
        None => hostinfo::memory_info()
            .map(|info| info.available_bytes)
            .ok_or_else(|| {
                CommandError::model(
                    "cannot read /proc/meminfo; pass --controller-memory explicitly",
                )
            })?,
    };

    if args.workers.is_empty() {
        return Err(CommandError::usage("at least one --worker is required"));
    }
    let mut nodes = Vec::with_capacity(args.workers.len());
    for spec in &args.workers {
        let (endpoint_text, size_text) = spec.rsplit_once('=').ok_or_else(|| {
            CommandError::usage(format!(
                "worker {spec:?} must be HOST:PORT=SIZE, e.g. 192.168.1.21:50052=3GiB"
            ))
        })?;
        let endpoint = Endpoint::parse(endpoint_text)
            .map_err(|error| CommandError::usage(error.to_string()))?;
        let available = parse_size(size_text)?;
        nodes.push(NodeBudget {
            endpoint: endpoint.to_string(),
            available_bytes: available,
            reserve_bytes: reserve,
            cap_bytes: None,
        });
    }

    let input = PlanInput {
        model,
        controller_available_bytes: controller_available,
        controller_reserve_bytes: controller_reserve,
        nodes,
        config: PlanConfig {
            ctx_tokens: ctx,
            scratch_bytes_per_node: scratch,
        },
    };
    let result = build_plan(&input).map_err(|error| CommandError::model(error.to_string()))?;

    if options.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&result).unwrap_or_default()
        );
        return Ok(());
    }

    println!("model bytes: {}", result.model_bytes);
    println!(
        "weight bytes: {} (controller input {}, worker output {})",
        result.weight_bytes, result.controller_input_bytes, result.output_weight_bytes
    );
    println!(
        "layers: {} at ctx {}; estimated weight/layer {} B; FP16 KV/layer {} B",
        result.block_count,
        result.ctx_tokens,
        result.weight_bytes_per_layer,
        result.kv_bytes_per_layer
    );
    println!(
        "{:<28} {:>12} {:>7} {:>10} {:>12} {:>10}",
        "worker", "usable", "layers", "weights", "required", "headroom"
    );
    for node in &result.nodes {
        println!(
            "{:<28} {:>12} {:>7} {:>10} {:>12} {:>10}",
            node.endpoint,
            node.usable_bytes,
            node.assigned_layers.end_exclusive - node.assigned_layers.start,
            node.assigned_weight_bytes,
            node.total_required_bytes,
            node.headroom_bytes
        );
    }
    println!(
        "requested tensor split: {:?}",
        result.requested_tensor_split
    );
    println!("placement confidence: {}", result.placement_confidence);
    for note in &result.notes {
        println!("note: {note}");
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct RunConfig {
    model: PathBuf,
    prompt: String,
    ctx: u32,
    max_tokens: u32,
    threads: u32,
    workers: Vec<String>,
    spawn_workers: Option<usize>,
    base_port: u16,
    tensor_split: Option<String>,
    timeout: u64,
    worker_logs: Option<PathBuf>,
    allow_trusted_lan: bool,
    allow_unverified_compute: bool,
    measure_network: bool,
    skip_admission: bool,
    cache_dir: Option<PathBuf>,
    cache_max_bytes: Option<String>,
    session_dir: Option<PathBuf>,
    auto_plan: bool,
    assume_free_bytes: Option<String>,
    impair_latency_ms: u64,
    impair_jitter_ms: u64,
    impair_bandwidth_bps: Option<u64>,
    cache_live_quota: bool,
}

impl From<&RunArgs> for RunConfig {
    fn from(args: &RunArgs) -> Self {
        Self {
            model: args.model.clone(),
            prompt: args.prompt.clone(),
            ctx: args.ctx,
            max_tokens: args.max_tokens,
            threads: args.threads,
            workers: args.workers.clone(),
            spawn_workers: args.spawn_workers,
            base_port: args.base_port,
            tensor_split: args.tensor_split.clone(),
            timeout: args.timeout,
            worker_logs: args.worker_logs.clone(),
            allow_trusted_lan: args.allow_trusted_lan,
            allow_unverified_compute: args.allow_unverified_compute,
            measure_network: args.measure_network,
            skip_admission: args.skip_admission,
            cache_dir: args.cache_dir.clone(),
            cache_max_bytes: args.cache_max_bytes.clone(),
            session_dir: args.session_dir.clone(),
            auto_plan: args.auto_plan,
            assume_free_bytes: args.assume_free_bytes.clone(),
            impair_latency_ms: args.impair_latency_ms,
            impair_jitter_ms: args.impair_jitter_ms,
            impair_bandwidth_bps: args.impair_bandwidth_bps,
            cache_live_quota: args.cache_live_quota,
        }
    }
}

impl From<&BenchmarkArgs> for RunConfig {
    fn from(args: &BenchmarkArgs) -> Self {
        Self {
            model: args.model.clone(),
            prompt: args.prompt.clone(),
            ctx: args.ctx,
            max_tokens: args.max_tokens,
            threads: args.threads,
            workers: args.workers.clone(),
            spawn_workers: args.spawn_workers,
            base_port: args.base_port,
            tensor_split: args.tensor_split.clone(),
            timeout: args.timeout,
            worker_logs: args.worker_logs.clone(),
            allow_trusted_lan: args.allow_trusted_lan,
            allow_unverified_compute: args.allow_unverified_compute,
            measure_network: args.measure_network,
            skip_admission: args.skip_admission,
            cache_dir: args.cache_dir.clone(),
            cache_max_bytes: args.cache_max_bytes.clone(),
            session_dir: args.session_dir.clone(),
            auto_plan: false,
            assume_free_bytes: None,
            impair_latency_ms: 0,
            impair_jitter_ms: 0,
            impair_bandwidth_bps: None,
            cache_live_quota: false,
        }
    }
}

fn resolve_workers(config: &RunConfig) -> Result<(Vec<Endpoint>, bool), CommandError> {
    if !config.workers.is_empty() && config.spawn_workers.is_some() {
        return Err(CommandError::usage(
            "use either --worker endpoints or --spawn-workers, not both",
        ));
    }
    if config.workers.is_empty() && config.spawn_workers.is_none() {
        return Err(CommandError::usage(
            "provide at least two --worker endpoints or --spawn-workers N",
        ));
    }

    if let Some(count) = config.spawn_workers {
        if count < 2 {
            return Err(CommandError::usage(
                "distributed execution needs at least two workers; use the baseline command for one device",
            ));
        }
        if count > MAX_WORKERS {
            return Err(CommandError::usage(format!(
                "{count} workers exceed the supported maximum of {MAX_WORKERS}"
            )));
        }
        let mut endpoints = Vec::with_capacity(count);
        for index in 0..count {
            let port = u32::from(config.base_port)
                .checked_add(index as u32)
                .filter(|port| *port <= 65535)
                .ok_or_else(|| CommandError::usage("worker port range overflows 65535"))?;
            endpoints.push(Endpoint {
                host: "127.0.0.1".to_owned(),
                port: port as u16,
            });
        }
        return Ok((endpoints, true));
    }

    let endpoints = parse_endpoints(&config.workers)?;
    if endpoints.len() < 2 {
        return Err(CommandError::usage(
            "distributed execution needs at least two workers; use the baseline command for one device",
        ));
    }
    if endpoints.len() > MAX_WORKERS {
        return Err(CommandError::usage(format!(
            "{} workers exceed the supported maximum of {MAX_WORKERS}",
            endpoints.len()
        )));
    }
    if !config.allow_trusted_lan && endpoints.iter().any(|endpoint| !endpoint.is_loopback()) {
        return Err(CommandError::usage(
            "non-loopback workers require --allow-trusted-lan; raw RPC is unauthenticated and unencrypted",
        ));
    }
    if !config.allow_unverified_compute {
        return Err(CommandError::usage(
            "manual workers cannot report compute traces to the controller; pass --allow-unverified-compute \
             to accept allocation-only evidence, or use --spawn-workers for a verified host run",
        ));
    }
    Ok((endpoints, false))
}

fn parse_tensor_split(text: Option<&str>, expected: usize) -> Result<Vec<f32>, CommandError> {
    let Some(text) = text else {
        return Ok(vec![1.0; expected]);
    };
    let mut values = Vec::new();
    for part in text.split(',') {
        let value = part
            .trim()
            .parse::<f32>()
            .map_err(|_| CommandError::usage(format!("invalid --tensor-split value {part:?}")))?;
        if !value.is_finite() || value <= 0.0 {
            return Err(CommandError::usage(
                "tensor split values must be finite and positive",
            ));
        }
        values.push(value);
    }
    if values.len() != expected {
        return Err(CommandError::usage(format!(
            "--tensor-split has {} values but {} workers are configured",
            values.len(),
            expected
        )));
    }
    Ok(values)
}

fn temp_log_dir() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("pocketstation-{}-{nanos}", std::process::id()))
}

fn network_report(
    phases: &[PhaseRecord],
    index: usize,
    rpc_setup: &[RpcSetup],
    proxy_endpoint: &str,
) -> Option<WorkerNetworkReport> {
    let samples: Vec<(&str, u64, pocketstation_backend::ProxySnapshot)> = phases
        .iter()
        .filter_map(|phase| {
            phase
                .proxies
                .get(index)
                .map(|snapshot| (phase.phase.as_str(), phase.elapsed_us, *snapshot))
        })
        .collect();
    if samples.len() < 2 {
        return None;
    }
    let first = samples[0].2;
    let last = samples[samples.len() - 1].2;
    let total = first.delta(last);
    let mut phase_reports = Vec::with_capacity(samples.len() - 1);
    for window in samples.windows(2) {
        let (_, previous_us, previous) = window[0];
        let (name, current_us, current) = window[1];
        let delta = previous.delta(current);
        let duration_us = current_us.saturating_sub(previous_us);
        let seconds = duration_us as f64 / 1_000_000.0;
        phase_reports.push(NetworkPhaseReport {
            phase: name.to_owned(),
            duration_ms: duration_us as f64 / 1000.0,
            tx_bytes: delta.tx_bytes,
            rx_bytes: delta.rx_bytes,
            total_bytes: delta.total_bytes(),
            tx_bytes_per_second: if seconds > 0.0 {
                delta.tx_bytes as f64 / seconds
            } else {
                0.0
            },
            rx_bytes_per_second: if seconds > 0.0 {
                delta.rx_bytes as f64 / seconds
            } else {
                0.0
            },
        });
    }
    Some(WorkerNetworkReport {
        proxy_endpoint: proxy_endpoint.to_owned(),
        tx_bytes: total.tx_bytes,
        rx_bytes: total.rx_bytes,
        total_bytes: total.total_bytes(),
        connections: total.connections,
        connect_ms: total.connect_us as f64 / 1000.0,
        errors: total.errors,
        rpc_setup_ms: rpc_setup
            .iter()
            .find(|setup| setup.index as usize == index)
            .map(|setup| setup.elapsed_us as f64 / 1000.0),
        phases: phase_reports,
    })
}

const ADMISSION_WORKER_RESERVE_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Debug, Clone)]
struct AdmissionWorkerPlan {
    endpoint: String,
    free_bytes: u64,
    required_bytes: u64,
}

#[derive(Debug, Clone)]
struct AdmissionPlan {
    controller_memory_probed: bool,
    controller_available: Option<u64>,
    controller_required: u64,
    workers: Vec<AdmissionWorkerPlan>,
}

impl AdmissionPlan {
    fn into_report(self, skipped_by_flag: bool) -> AdmissionReport {
        let workers = self
            .workers
            .iter()
            .map(|worker| AdmissionWorkerReport {
                endpoint: worker.endpoint.clone(),
                free_bytes: worker.free_bytes,
                required_bytes: worker.required_bytes,
                headroom_bytes: worker.free_bytes.saturating_sub(worker.required_bytes),
                fits: worker.required_bytes <= worker.free_bytes,
            })
            .collect();
        let mut notes = vec![
            "Admission upper-bounds each worker shard from the split that is actually executed: ceiling share of per-block weights, proportional KV cache, per-worker scratch and a runtime reserve.".to_owned(),
            "Free memory comes from the read-only RPC probe and is a point-in-time estimate, not a reservation.".to_owned(),
            "Host multiprocess runs share physical RAM; admission does not demonstrate pooled phone capacity.".to_owned(),
        ];
        if skipped_by_flag {
            notes.push(
                "Admission was recorded but not enforced because --skip-admission was passed."
                    .to_owned(),
            );
        }
        AdmissionReport {
            enforced: !skipped_by_flag,
            skipped_by_flag,
            controller_memory_probed: self.controller_memory_probed,
            controller_available_bytes: self.controller_available,
            controller_required_bytes: self.controller_required,
            worker_reserve_bytes: ADMISSION_WORKER_RESERVE_BYTES,
            scratch_bytes: pocketstation_core::plan::DEFAULT_SCRATCH_BYTES,
            workers,
            notes,
        }
    }
}

fn ceil_div(numerator: u128, denominator: u128) -> Result<u128, CommandError> {
    if denominator == 0 {
        return Err(CommandError::runtime(
            "admission share arithmetic divided by zero",
        ));
    }
    Ok(numerator / denominator + u128::from(numerator % denominator != 0))
}

/// Bound each worker's shard for the split the backend will actually use and
/// compare it with the free memory the worker itself reported.
///
/// This is deliberately conservative: every worker is charged the ceiling of
/// its proportional block weights and the ceiling of its proportional layer
/// count, so rounding never hides a shortfall.
fn build_admission(
    summary: &ModelSummary,
    ctx: u32,
    split: &[f32],
    capabilities: &[RpcCapabilities],
) -> Result<AdmissionPlan, CommandError> {
    if summary.block_weight_bytes.len() != summary.block_count as usize {
        return Err(CommandError::model(
            "model summary has no per-block weight bytes; cannot bound admission",
        ));
    }
    if capabilities.len() != split.len() {
        return Err(CommandError::evidence(
            "internal: worker capability count does not match the tensor split",
        ));
    }
    let kv_per_layer = summary
        .kv_bytes_per_layer(u64::from(ctx))
        .map_err(|error| CommandError::model(error.to_string()))?;
    let total_block_weight = summary
        .block_weight_bytes
        .iter()
        .try_fold(0u128, |total, bytes| total.checked_add(u128::from(*bytes)))
        .ok_or_else(|| CommandError::model("block weight total overflows"))?;
    let weights: Vec<u128> = split
        .iter()
        .map(|value| (f64::from(*value) * 1_000_000.0).round() as u128)
        .collect();
    if weights.contains(&0) {
        return Err(CommandError::usage(
            "--tensor-split produced a zero-weight worker; every worker needs a positive share",
        ));
    }
    let total_weight = weights
        .iter()
        .try_fold(0u128, |total, weight| total.checked_add(*weight))
        .ok_or_else(|| CommandError::usage("tensor split weights overflow"))?;
    let scratch = u128::from(pocketstation_core::plan::DEFAULT_SCRATCH_BYTES);
    let reserve = u128::from(ADMISSION_WORKER_RESERVE_BYTES);
    let block_count = u128::from(summary.block_count);
    let mut workers = Vec::with_capacity(capabilities.len());
    for (index, capability) in capabilities.iter().enumerate() {
        let free_bytes = capability.devices.iter().fold(0u64, |total, device| {
            total.saturating_add(device.free_bytes)
        });
        let layers = ceil_div(
            block_count
                .checked_mul(weights[index])
                .ok_or_else(|| CommandError::model("layer share overflows"))?,
            total_weight,
        )?;
        let weight_bytes = ceil_div(
            total_block_weight
                .checked_mul(weights[index])
                .ok_or_else(|| CommandError::model("weight share overflows"))?,
            total_weight,
        )?;
        let mut required = weight_bytes
            .checked_add(
                u128::from(kv_per_layer)
                    .checked_mul(layers)
                    .ok_or_else(|| CommandError::model("KV share overflows"))?,
            )
            .and_then(|total| total.checked_add(scratch))
            .and_then(|total| total.checked_add(reserve))
            .ok_or_else(|| CommandError::model("worker shard requirement overflows"))?;
        if index + 1 == capabilities.len() {
            required = required
                .checked_add(u128::from(summary.output_weight_bytes))
                .ok_or_else(|| CommandError::model("output weight requirement overflows"))?;
        }
        workers.push(AdmissionWorkerPlan {
            endpoint: capability.endpoint.clone(),
            free_bytes,
            required_bytes: u64::try_from(required)
                .map_err(|_| CommandError::model("worker shard requirement exceeds u64"))?,
        });
    }
    let controller_required = summary
        .input_weight_bytes
        .checked_add(pocketstation_core::plan::DEFAULT_CONTROLLER_RESERVE_BYTES)
        .ok_or_else(|| CommandError::model("controller requirement overflows"))?;
    let controller_available = hostinfo::memory_info().map(|info| info.available_bytes);
    Ok(AdmissionPlan {
        controller_memory_probed: controller_available.is_some(),
        controller_available,
        controller_required,
        workers,
    })
}

/// Per-worker free bytes as the probe reported them, summed over devices.
fn worker_capacities(capabilities: &[RpcCapabilities]) -> Vec<u64> {
    capabilities
        .iter()
        .map(|capability| {
            capability.devices.iter().fold(0u64, |total, device| {
                total.saturating_add(device.free_bytes)
            })
        })
        .collect()
}

/// Testing seam: replace probed capacity with a fixed budget so rejection
/// paths can be exercised deterministically on a host with plenty of RAM.
fn apply_free_cap(capabilities: &mut [RpcCapabilities], cap: Option<u64>) {
    let Some(cap) = cap else {
        return;
    };
    for capability in capabilities {
        for (index, device) in capability.devices.iter_mut().enumerate() {
            device.free_bytes = if index == 0 { cap } else { 0 };
        }
    }
}

/// Resolve the executed split after probing: operator-provided or derived from
/// the probed capacities that admission will also use.
fn resolve_split(
    config: &RunConfig,
    explicit: Vec<f32>,
    capabilities: &mut [RpcCapabilities],
) -> Result<Vec<f32>, CommandError> {
    let cap = config
        .assume_free_bytes
        .as_deref()
        .map(parse_size)
        .transpose()?;
    apply_free_cap(capabilities, cap);
    if !config.auto_plan {
        return Ok(explicit);
    }
    if config.tensor_split.is_some() {
        return Err(CommandError::usage(
            "--auto-plan derives the split from probed capacity; do not also pass --tensor-split",
        ));
    }
    auto_split(
        &worker_capacities(capabilities),
        ADMISSION_WORKER_RESERVE_BYTES,
    )
    .map_err(|error| CommandError::usage(format!("auto placement failed: {error}")))
}

/// Resolve the lab impairment profile, refusing impairment without the relay
/// that measures it.
fn link_profile(config: &RunConfig) -> Result<LinkProfile, CommandError> {
    if config.impair_jitter_ms > 5_000 || config.impair_latency_ms > 5_000 {
        return Err(CommandError::usage(
            "impairment delay and jitter must be at most 5000 ms",
        ));
    }
    if let Some(rate) = config.impair_bandwidth_bps {
        if rate < 1024 {
            return Err(CommandError::usage(
                "impairment bandwidth must be at least 1024 bytes per second",
            ));
        }
    }
    let profile = LinkProfile {
        delay_ms: config.impair_latency_ms,
        jitter_ms: config.impair_jitter_ms,
        bandwidth_bytes_per_second: config.impair_bandwidth_bps,
    };
    if !profile.is_identity() && !config.measure_network {
        return Err(CommandError::usage(
            "--impair-* requires --measure-network: the impairment runs inside the byte relay",
        ));
    }
    Ok(profile)
}

fn run_once(options: &CliOptions, config: &RunConfig) -> Result<RunReport, CommandError> {
    let backend = backend(options)?;
    let (summary, model_report) = load_model(&config.model)?;
    let (endpoints, spawned) = resolve_workers(config)?;
    let explicit_split = parse_tensor_split(config.tensor_split.as_deref(), endpoints.len())?;
    let session_id = new_session_id();

    let log_dir = config.worker_logs.clone().unwrap_or_else(temp_log_dir);
    let cache_root = config
        .cache_dir
        .as_deref()
        .map(prepare_cache_root)
        .transpose()?;
    if config.cache_max_bytes.is_some() && cache_root.is_none() {
        return Err(CommandError::usage(
            "--cache-max-bytes requires --cache-dir",
        ));
    }
    let cache_max_bytes = config
        .cache_max_bytes
        .as_deref()
        .map(parse_size)
        .transpose()?;
    if config.cache_live_quota && (cache_root.is_none() || cache_max_bytes.is_none()) {
        return Err(CommandError::usage(
            "--cache-live-quota requires --cache-dir and --cache-max-bytes",
        ));
    }
    let worker_cache = cache_root.as_ref().map(|root| WorkerCache {
        root: root.clone(),
        max_bytes: cache_max_bytes,
    });
    let mut workers = if spawned {
        Some(
            WorkerSet::spawn(
                &endpoints,
                &backend,
                config.threads,
                &log_dir,
                &session_id,
                worker_cache.as_ref(),
            )
            .map_err(map_backend)?,
        )
    } else {
        None
    };
    // Probe read-only protocol/capacity before allocating model buffers. The
    // probe does not prove compute; it rejects an incompatible worker before a
    // potentially large weight transfer begins.
    let probe_timeout = Duration::from_secs(2).min(Duration::from_secs(config.timeout.max(1)));
    let mut capabilities: Vec<RpcCapabilities> = endpoints
        .iter()
        .map(|endpoint| {
            probe_rpc(endpoint, probe_timeout).map_err(|error| {
                CommandError::evidence(format!(
                    "worker {} failed the read-only capability probe: {error}",
                    endpoint
                ))
            })
        })
        .collect::<Result<_, _>>()?;
    let split = resolve_split(config, explicit_split, &mut capabilities)?;
    // Admission runs before any weight transfer: the backend will allocate
    // these shards, so a worker that cannot hold its share must fail now.
    let admission_plan = build_admission(&summary, config.ctx, &split, &capabilities)?;
    if !config.skip_admission {
        if let (true, Some(available)) = (
            admission_plan.controller_memory_probed,
            admission_plan.controller_available,
        ) {
            if available < admission_plan.controller_required {
                return Err(CommandError::evidence(format!(
                    "admission rejected before model loading: controller has {available} B available but needs {} B for input tensors and reserve",
                    admission_plan.controller_required
                )));
            }
        }
        if let Some(worker) = admission_plan
            .workers
            .iter()
            .find(|worker| worker.required_bytes > worker.free_bytes)
        {
            return Err(CommandError::evidence(format!(
                "admission rejected before model loading: worker {} would need at least {} B but its probe reported {} B free; free memory, lower --ctx, adjust --tensor-split, or pass --skip-admission to accept the risk",
                worker.endpoint, worker.required_bytes, worker.free_bytes
            )));
        }
    }
    let admission = admission_plan.into_report(config.skip_admission);
    let profile = link_profile(config)?;
    let proxy_set = if config.measure_network {
        Some(RpcProxySet::start_with_profile(&endpoints, profile).map_err(map_backend)?)
    } else {
        None
    };
    let rpc_endpoints = proxy_set
        .as_ref()
        .map(RpcProxySet::endpoints)
        .unwrap_or_else(|| endpoints.clone());
    let proxy_stats = proxy_set
        .as_ref()
        .map(|set| {
            set.proxies()
                .iter()
                .map(|proxy| proxy.stats.clone())
                .collect()
        })
        .unwrap_or_default();
    let cpu_before = workers.as_ref().map(WorkerSet::cpu_ticks);
    let worker_identities = workers
        .as_ref()
        .map(|set| {
            set.workers()
                .iter()
                .map(|worker| worker.identity())
                .collect()
        })
        .unwrap_or_default();

    let cache_roots: Vec<PathBuf> = workers
        .as_ref()
        .map(|set| {
            set.workers()
                .iter()
                .filter_map(|worker| worker.cache_root.clone())
                .collect()
        })
        .unwrap_or_default();
    let journal = config
        .session_dir
        .as_deref()
        .map(SessionJournal::open)
        .transpose()
        .map_err(map_journal)?;
    let mut session_record = match &journal {
            Some(_) => Some(SessionRecord {
            schema: JOURNAL_SCHEMA,
            session_id: session_id.clone(),
            started_unix_seconds: unix_seconds(),
            finished_unix_seconds: None,
            status: STATUS_STARTED.to_owned(),
            mode: if spawned {
                "multiprocess_host".to_owned()
            } else {
                "manual_workers".to_owned()
            },
            model_sha256: model_report.sha256.clone(),
            model_bytes: model_report.bytes,
            ctx: config.ctx,
            endpoints: endpoints.iter().map(|value| value.to_string()).collect(),
                cache_before: snapshot_cache(&cache_roots).map_err(map_journal)?,
            cache_after: Vec::new(),
            output_sha256: None,
            notes: vec![
                "Cache snapshots cover controller-managed worker caches only; a manual remote worker owns its local cache.".to_owned(),
                "A record left in 'started' means the run never reported success; sessions clean-cache treats cache files that appeared during it as suspect.".to_owned(),
            ],
        }),
        None => None,
    };
    if let (Some(journal), Some(record)) = (&journal, &session_record) {
        journal.write(record).map_err(map_journal)?;
    }

    let request = InferenceRequest {
        session_id: session_id.clone(),
        model: config.model.clone(),
        prompt: config.prompt.clone(),
        ctx: config.ctx,
        max_tokens: config.max_tokens,
        threads: config.threads,
        endpoints: rpc_endpoints.clone(),
        tensor_split: split.clone(),
        timeout: Duration::from_secs(config.timeout.max(1)),
        baseline: false,
        worker_identities,
        cancel: Some(options.cancelled.clone()),
        proxies: proxy_stats,
        phase_sync: config.measure_network,
    };

    let live_quotas: Vec<LiveQuota> = if config.cache_live_quota {
        cache_roots
            .iter()
            .map(|root| {
                LiveQuota::start(
                    root.clone(),
                    cache_max_bytes.unwrap_or(0),
                    Duration::from_millis(200),
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    let output = match run_inference(&backend, &request) {
        Ok(output) => output,
        Err(error) => {
            if let Some(mut workers) = workers.take() {
                workers.terminate_all();
            }
            return Err(map_backend(error));
        }
    };

    validate_executor_metric(&output.metric, &session_id)?;

    if spawned {
        if let Some(set) = workers.as_mut() {
            if !set.all_running() {
                set.terminate_all();
                return Err(CommandError::runtime(
                    "a spawned worker exited during inference; refusing to report a partial result",
                ));
            }
        }
    }

    let logs = workers.as_ref().map(WorkerSet::logs);
    let cpu_after = workers.as_ref().map(WorkerSet::cpu_ticks);
    let worker_rss = workers.as_ref().map(|set| {
        set.workers()
            .iter()
            .map(|worker| hostinfo::process_rss_bytes(worker.pid))
            .collect::<Vec<_>>()
    });

    let mut worker_reports = Vec::with_capacity(endpoints.len());
    for (index, endpoint) in endpoints.iter().enumerate() {
        let needle = rpc_endpoints[index].to_string();
        let allocated_bytes = output
            .evidence
            .model_buffers
            .iter()
            .filter(|(device, _)| device.starts_with("RPC") && device.contains(&needle))
            .map(|(_, bytes)| *bytes)
            .sum();
        let graph_compute_messages = logs.as_ref().map(|logs| {
            logs.get(index)
                .map(|log| log.matches("GRAPH_COMPUTE").count())
                .unwrap_or(0)
        });
        let cpu_time_ms = match (
            cpu_before
                .as_ref()
                .and_then(|before| before.get(index).copied().flatten()),
            cpu_after
                .as_ref()
                .and_then(|after| after.get(index).copied().flatten()),
        ) {
            (Some(before), Some(after)) => {
                Some(hostinfo::ticks_to_millis(after.saturating_sub(before)))
            }
            _ => None,
        };
        worker_reports.push(WorkerReport {
            endpoint: endpoint.to_string(),
            planned_bytes: admission.workers.get(index).map(|plan| plan.required_bytes),
            capability: capabilities.get(index).cloned(),
            rpc_endpoint: if config.measure_network {
                Some(needle.clone())
            } else {
                None
            },
            network: if config.measure_network {
                network_report(&output.phases, index, &output.rpc_setup, &needle)
            } else {
                None
            },
            allocated_bytes,
            graph_compute_messages,
            cpu_time_ms,
            rss_bytes: worker_rss
                .as_ref()
                .and_then(|values| values.get(index).copied().flatten()),
            log_path: if spawned {
                workers.as_ref().map(|workers| {
                    workers.workers()[index]
                        .log_path
                        .to_string_lossy()
                        .into_owned()
                })
            } else {
                None
            },
            cache_root: workers.as_ref().and_then(|workers| {
                workers.workers()[index]
                    .cache_root
                    .as_ref()
                    .map(|path| path.to_string_lossy().into_owned())
            }),
        });
    }

    // Explicitly stop workers before reporting; no background processes remain.
    if let Some(mut workers) = workers.take() {
        workers.terminate_all();
    }
    let live_removed: (u64, u64) = live_quotas.into_iter().fold((0, 0), |total, quota| {
        let (files, bytes) = quota.stop();
        (total.0.saturating_add(files), total.1.saturating_add(bytes))
    });

    if admission.enforced {
        if let Some(worker) = worker_reports
            .iter()
            .zip(admission.workers.iter())
            .find(|(report, plan)| report.allocated_bytes > plan.free_bytes)
        {
            let (report, plan) = worker;
            return Err(CommandError::evidence(format!(
                "effective allocation of {} B on {} exceeds the {} B its probe reported free; refusing to report a possibly unsafe placement",
                report.allocated_bytes, report.endpoint, plan.free_bytes
            )));
        }
    }

    let participating = worker_reports
        .iter()
        .filter(|worker| worker.allocated_bytes > 0)
        .count();
    if participating < 2 {
        return Err(CommandError::evidence(format!(
            "only {participating} worker(s) reported nonzero model allocation; refusing to report distributed success"
        )));
    }

    let compute_verified = if spawned {
        let silent: Vec<&str> = worker_reports
            .iter()
            .filter(|worker| worker.graph_compute_messages.unwrap_or(0) == 0)
            .map(|worker| worker.endpoint.as_str())
            .collect();
        if !silent.is_empty() {
            return Err(CommandError::evidence(format!(
                "worker(s) never received GRAPH_COMPUTE: {}; inference was not distributed across all requested workers",
                silent.join(", ")
            )));
        }
        true
    } else {
        false
    };

    let prompt_hash = hash_bytes(config.prompt.as_bytes());
    let output_hash = hash_bytes(&output.stdout);
    let report = RunReport {
        schema: 2,
        session_id,
        controller_start_ticks: hostinfo::process_start_ticks(std::process::id()),
        mode: if spawned {
            "multiprocess_host".to_owned()
        } else {
            "manual_workers".to_owned()
        },
        model: model_report,
        prompt: PromptReport {
            bytes: config.prompt.len(),
            sha256: prompt_hash,
        },
        ctx: config.ctx,
        max_tokens: config.max_tokens,
        network_measurement: config.measure_network,
        requested_tensor_split: split.clone(),
        controller_rss_bytes: hostinfo::process_rss_bytes(std::process::id()),
        output: OutputReport {
            bytes: output.stdout.len(),
            sha256: output_hash,
            escaped: escape_bytes(&output.stdout),
        },
        metrics: MetricReport::new(&output.metric),
        evidence: output.evidence,
        admission,
        workers: worker_reports,
        verification: VerificationReport {
            status: if compute_verified {
                "allocation_and_compute_verified".to_owned()
            } else {
                "allocation_verified_compute_not_observed".to_owned()
            },
            distributed_allocation_verified: true,
            distributed_compute_verified: compute_verified,
            notes: vec![
                "Multiprocess host runs share physical RAM; this is not pooled phone memory.".to_owned(),
                "Allocations are reported by the pinned llama.cpp loader; they are not RSS measurements.".to_owned(),
                if config.measure_network {
                    "Network bytes are exact payload counts from a loopback relay; phase boundaries are synchronized native markers.".to_owned()
                } else {
                    "Network traffic was not measured; pass --measure-network to count RPC payload bytes.".to_owned()
                },
                if config.cache_live_quota {
                    format!(
                        "A live cache quota removed {} file(s) / {} bytes while the run was active; it is best effort, not an upstream write quota.",
                        live_removed.0, live_removed.1
                    )
                } else {
                    "Cache pruning was preflight only; pass --cache-live-quota to bound worker caches during the run.".to_owned()
                },
                if compute_verified {
                    "Each spawned worker logged at least one GRAPH_COMPUTE command.".to_owned()
                } else {
                    "Remote worker logs were not available; compute participation is not proven by this report.".to_owned()
                },
                "Worker protocol and device memory were probed read-only before inference; that probe is not compute evidence.".to_owned(),
            ],
        },
    };
    if let (Some(journal), Some(record)) = (&journal, &mut session_record) {
        record.status = STATUS_COMPLETED.to_owned();
        record.finished_unix_seconds = Some(unix_seconds());
        record.cache_after = snapshot_cache(&cache_roots).map_err(map_journal)?;
        record.output_sha256 = Some(report.output.sha256.clone());
        journal.write(record).map_err(map_journal)?;
    }
    Ok(report)
}

impl From<&ResidentArgs> for RunConfig {
    fn from(args: &ResidentArgs) -> Self {
        Self {
            model: args.model.clone(),
            prompt: String::new(),
            ctx: args.ctx,
            max_tokens: args.max_tokens,
            threads: args.threads,
            workers: args.workers.clone(),
            spawn_workers: args.spawn_workers,
            base_port: args.base_port,
            tensor_split: args.tensor_split.clone(),
            timeout: args.timeout,
            worker_logs: args.worker_logs.clone(),
            allow_trusted_lan: args.allow_trusted_lan,
            allow_unverified_compute: args.allow_unverified_compute,
            measure_network: args.measure_network,
            skip_admission: args.skip_admission,
            cache_dir: args.cache_dir.clone(),
            cache_max_bytes: args.cache_max_bytes.clone(),
            session_dir: args.session_dir.clone(),
            auto_plan: args.auto_plan,
            assume_free_bytes: args.assume_free_bytes.clone(),
            impair_latency_ms: args.impair_latency_ms,
            impair_jitter_ms: args.impair_jitter_ms,
            impair_bandwidth_bps: args.impair_bandwidth_bps,
            cache_live_quota: false,
        }
    }
}

const RESIDENT_MAX_PROMPT_BYTES: usize = 1024 * 1024;

/// Prompts come from repeated `--prompt` flags or stdin lines, in order. A
/// blank stdin line is not a request; the session never invents a prompt.
fn collect_resident_prompts(args: &ResidentArgs) -> Result<Vec<String>, CommandError> {
    if args.max_turns == 0 {
        return Err(CommandError::usage("--max-turns must be at least 1"));
    }
    let mut prompts = args.prompts.clone();
    if prompts.is_empty() {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let line = line.map_err(|error| {
                CommandError::usage(format!("failed to read a prompt line from stdin: {error}"))
            })?;
            let prompt = line.trim_end_matches('\r').to_owned();
            if prompt.trim().is_empty() {
                continue;
            }
            prompts.push(prompt);
            if prompts.len() >= args.max_turns {
                break;
            }
        }
    }
    if prompts.is_empty() {
        return Err(CommandError::usage(
            "provide at least one --prompt or one non-empty stdin line",
        ));
    }
    prompts.truncate(args.max_turns);
    for prompt in &prompts {
        if prompt.len() > RESIDENT_MAX_PROMPT_BYTES {
            return Err(CommandError::usage(format!(
                "a resident prompt exceeds the {RESIDENT_MAX_PROMPT_BYTES} byte limit"
            )));
        }
    }
    Ok(prompts)
}

/// Serve independent requests from one resident executor.
///
/// Setup mirrors `run_once` deliberately: the same probe, admission and worker
/// lifecycle checks run before any weight transfer, and the same report fields
/// carry the evidence. The difference is lifecycle, not placement: the model
/// and context load once and every request clears KV memory instead of
/// restarting the process.
pub fn resident(options: &CliOptions, args: ResidentArgs) -> Result<(), CommandError> {
    if args.reuse_fault_rollback && !args.reuse_prefix {
        return Err(CommandError::usage(
            "--reuse-fault-rollback requires --reuse-prefix",
        ));
    }
    let prompts = collect_resident_prompts(&args)?;
    let config = RunConfig::from(&args);
    let backend = backend(options)?;
    let (summary, model_report) = load_model(&config.model)?;
    let (endpoints, spawned) = resolve_workers(&config)?;
    let explicit_split = parse_tensor_split(config.tensor_split.as_deref(), endpoints.len())?;
    let session_id = new_session_id();

    let log_dir = config.worker_logs.clone().unwrap_or_else(temp_log_dir);
    let cache_root = config
        .cache_dir
        .as_deref()
        .map(prepare_cache_root)
        .transpose()?;
    if config.cache_max_bytes.is_some() && cache_root.is_none() {
        return Err(CommandError::usage(
            "--cache-max-bytes requires --cache-dir",
        ));
    }
    let cache_max_bytes = config
        .cache_max_bytes
        .as_deref()
        .map(parse_size)
        .transpose()?;
    let worker_cache = cache_root.as_ref().map(|root| WorkerCache {
        root: root.clone(),
        max_bytes: cache_max_bytes,
    });
    let mut workers = if spawned {
        Some(
            WorkerSet::spawn(
                &endpoints,
                &backend,
                config.threads,
                &log_dir,
                &session_id,
                worker_cache.as_ref(),
            )
            .map_err(map_backend)?,
        )
    } else {
        None
    };
    let probe_timeout = Duration::from_secs(2).min(Duration::from_secs(config.timeout.max(1)));
    let mut capabilities: Vec<RpcCapabilities> = endpoints
        .iter()
        .map(|endpoint| {
            probe_rpc(endpoint, probe_timeout).map_err(|error| {
                CommandError::evidence(format!(
                    "worker {} failed the read-only capability probe: {error}",
                    endpoint
                ))
            })
        })
        .collect::<Result<_, _>>()?;
    let split = resolve_split(&config, explicit_split, &mut capabilities)?;
    let admission_plan = build_admission(&summary, config.ctx, &split, &capabilities)?;
    if !config.skip_admission {
        if let (true, Some(available)) = (
            admission_plan.controller_memory_probed,
            admission_plan.controller_available,
        ) {
            if available < admission_plan.controller_required {
                if let Some(mut workers) = workers.take() {
                    workers.terminate_all();
                }
                return Err(CommandError::evidence(format!(
                    "admission rejected before model loading: controller has {available} B available but needs {} B for input tensors and reserve",
                    admission_plan.controller_required
                )));
            }
        }
        if let Some(worker) = admission_plan
            .workers
            .iter()
            .find(|worker| worker.required_bytes > worker.free_bytes)
        {
            if let Some(mut workers) = workers.take() {
                workers.terminate_all();
            }
            return Err(CommandError::evidence(format!(
                "admission rejected before model loading: worker {} would need at least {} B but its probe reported {} B free; free memory, lower --ctx, adjust --tensor-split, or pass --skip-admission to accept the risk",
                worker.endpoint, worker.required_bytes, worker.free_bytes
            )));
        }
    }
    let admission = admission_plan.into_report(config.skip_admission);
    let profile = link_profile(&config)?;
    let proxy_set = if config.measure_network {
        Some(RpcProxySet::start_with_profile(&endpoints, profile).map_err(map_backend)?)
    } else {
        None
    };
    let rpc_endpoints = proxy_set
        .as_ref()
        .map(RpcProxySet::endpoints)
        .unwrap_or_else(|| endpoints.clone());
    let before_process = proxy_set
        .as_ref()
        .map(RpcProxySet::snapshots)
        .unwrap_or_default();
    let cpu_before = workers.as_ref().map(WorkerSet::cpu_ticks);
    let worker_identities = workers
        .as_ref()
        .map(|set| {
            set.workers()
                .iter()
                .map(|worker| worker.identity())
                .collect()
        })
        .unwrap_or_default();
    let cache_roots: Vec<PathBuf> = workers
        .as_ref()
        .map(|set| {
            set.workers()
                .iter()
                .filter_map(|worker| worker.cache_root.clone())
                .collect()
        })
        .unwrap_or_default();
    let journal = config
        .session_dir
        .as_deref()
        .map(SessionJournal::open)
        .transpose()
        .map_err(map_journal)?;
    let mut session_record = match &journal {
        Some(_) => Some(SessionRecord {
            schema: JOURNAL_SCHEMA,
            session_id: session_id.clone(),
            started_unix_seconds: unix_seconds(),
            finished_unix_seconds: None,
            status: STATUS_STARTED.to_owned(),
            mode: "resident".to_owned(),
            model_sha256: model_report.sha256.clone(),
            model_bytes: model_report.bytes,
            ctx: config.ctx,
            endpoints: endpoints.iter().map(|value| value.to_string()).collect(),
            cache_before: snapshot_cache(&cache_roots).map_err(map_journal)?,
            cache_after: Vec::new(),
            output_sha256: None,
            notes: vec![
                "Resident sessions load the model and context once and clear KV memory per request.".to_owned(),
                "A record left in 'started' means the resident session never reported success.".to_owned(),
            ],
        }),
        None => None,
    };
    if let (Some(journal), Some(record)) = (&journal, &session_record) {
        journal.write(record).map_err(map_journal)?;
    }

    let request_timeout = Duration::from_secs(config.timeout.max(1));
    let resident_config = ResidentConfig {
        session_id: session_id.clone(),
        model: config.model.clone(),
        ctx: config.ctx,
        threads: config.threads,
        endpoints: rpc_endpoints.clone(),
        tensor_split: split.clone(),
        baseline: false,
        max_requests: u32::try_from(prompts.len()).unwrap_or(u32::MAX),
        reuse_prefix: args.reuse_prefix,
        reuse_fault_rollback: args.reuse_fault_rollback,
        request_timeout,
        startup_timeout: request_timeout,
        cancel: Some(options.cancelled.clone()),
        workers: worker_identities,
    };
    let mut session = match ResidentSession::start(&backend, resident_config) {
        Ok(session) => session,
        Err(error) => {
            if let Some(mut workers) = workers.take() {
                workers.terminate_all();
            }
            return Err(map_backend(error));
        }
    };
    let ready = session.ready().clone();
    if ready.model_bytes == 0 || ready.params == 0 {
        let _ = session.shutdown();
        if let Some(mut workers) = workers.take() {
            workers.terminate_all();
        }
        return Err(CommandError::evidence(
            "resident executor reported no model identity in READY",
        ));
    }
    if args.reuse_prefix && !ready.reuse_active {
        // A documented safe fallback, not a silent success path: the report
        // records the fallback reason for every request it served.
        eprintln!(
            "resident: prefix reuse requested but not active ({}); serving independent requests",
            ready
                .reuse_fallback
                .as_deref()
                .unwrap_or("unsupported_model")
        );
    }
    let after_ready = proxy_set
        .as_ref()
        .map(RpcProxySet::snapshots)
        .unwrap_or_default();
    let load_tx: Vec<u64> = before_process
        .iter()
        .zip(after_ready.iter())
        .map(|(before, after)| before.delta(*after).tx_bytes)
        .collect();
    let load_rx: Vec<u64> = before_process
        .iter()
        .zip(after_ready.iter())
        .map(|(before, after)| before.delta(*after).rx_bytes)
        .collect();

    let mut requests = Vec::with_capacity(prompts.len());
    let mut outputs = Vec::new();
    let mut before_request = after_ready;
    for (index, prompt) in prompts.iter().enumerate() {
        let reply = match session.generate(prompt, config.max_tokens) {
            Ok(reply) => reply,
            Err(error) => {
                if let Some(mut workers) = workers.take() {
                    workers.terminate_all();
                }
                return Err(map_backend(error));
            }
        };
        let after_request = proxy_set
            .as_ref()
            .map(RpcProxySet::snapshots)
            .unwrap_or_default();
        let delta_tx: Vec<u64> = before_request
            .iter()
            .zip(after_request.iter())
            .map(|(before, after)| before.delta(*after).tx_bytes)
            .collect();
        let delta_rx: Vec<u64> = before_request
            .iter()
            .zip(after_request.iter())
            .map(|(before, after)| before.delta(*after).rx_bytes)
            .collect();
        before_request = after_request;
        let decode_seconds =
            reply.total_us.saturating_sub(reply.ttft_us).max(1) as f64 / 1_000_000.0;
        outputs.extend_from_slice(&reply.text);
        requests.push(ResidentRequestReport {
            index,
            request_id: reply.request_id.clone(),
            prompt_bytes: prompt.len(),
            prompt_sha256: hash_bytes(prompt.as_bytes()),
            output_bytes: reply.text.len(),
            output_sha256: hash_bytes(&reply.text),
            output_escaped: escape_bytes(&reply.text),
            prompt_tokens: reply.prompt_tokens,
            output_tokens: reply.output_tokens,
            matched_prefix_tokens: reply.matched_prefix_tokens,
            reused_prefix_tokens: reply.reused_prefix_tokens,
            evaluated_prompt_tokens: reply.evaluated_prompt_tokens,
            reuse_reason: reply.reuse_reason.clone(),
            prefill_ms: reply.prefill_us as f64 / 1000.0,
            ttft_ms: reply.ttft_us as f64 / 1000.0,
            total_ms: reply.total_us as f64 / 1000.0,
            decode_tokens_per_second: f64::from(reply.output_tokens) / decode_seconds,
            worker_tx_bytes: delta_tx,
            worker_rx_bytes: delta_rx,
        });
    }

    let stderr = match session.shutdown() {
        Ok(stderr) => stderr,
        Err(error) => {
            if let Some(mut workers) = workers.take() {
                workers.terminate_all();
            }
            return Err(map_backend(error));
        }
    };
    let evidence = parse_backend_evidence(&stderr);

    if spawned {
        if let Some(set) = workers.as_mut() {
            if !set.all_running() {
                set.terminate_all();
                return Err(CommandError::runtime(
                    "a spawned worker exited during the resident session; refusing to report a partial result",
                ));
            }
        }
    }
    let logs = workers.as_ref().map(WorkerSet::logs);
    let cpu_after = workers.as_ref().map(WorkerSet::cpu_ticks);
    let worker_rss = workers.as_ref().map(|set| {
        set.workers()
            .iter()
            .map(|worker| hostinfo::process_rss_bytes(worker.pid))
            .collect::<Vec<_>>()
    });

    let mut worker_reports = Vec::with_capacity(endpoints.len());
    for (index, endpoint) in endpoints.iter().enumerate() {
        let needle = rpc_endpoints[index].to_string();
        let allocated_bytes = evidence
            .model_buffers
            .iter()
            .filter(|(device, _)| device.starts_with("RPC") && device.contains(&needle))
            .map(|(_, bytes)| *bytes)
            .sum();
        let graph_compute_messages = logs.as_ref().map(|logs| {
            logs.get(index)
                .map(|log| log.matches("GRAPH_COMPUTE").count())
                .unwrap_or(0)
        });
        let cpu_time_ms = match (
            cpu_before
                .as_ref()
                .and_then(|before| before.get(index).copied().flatten()),
            cpu_after
                .as_ref()
                .and_then(|after| after.get(index).copied().flatten()),
        ) {
            (Some(before), Some(after)) => {
                Some(hostinfo::ticks_to_millis(after.saturating_sub(before)))
            }
            _ => None,
        };
        worker_reports.push(WorkerReport {
            endpoint: endpoint.to_string(),
            planned_bytes: admission.workers.get(index).map(|plan| plan.required_bytes),
            capability: capabilities.get(index).cloned(),
            rpc_endpoint: if config.measure_network {
                Some(needle.clone())
            } else {
                None
            },
            network: None,
            allocated_bytes,
            graph_compute_messages,
            cpu_time_ms,
            rss_bytes: worker_rss
                .as_ref()
                .and_then(|values| values.get(index).copied().flatten()),
            log_path: if spawned {
                workers.as_ref().map(|workers| {
                    workers.workers()[index]
                        .log_path
                        .to_string_lossy()
                        .into_owned()
                })
            } else {
                None
            },
            cache_root: workers.as_ref().and_then(|workers| {
                workers.workers()[index]
                    .cache_root
                    .as_ref()
                    .map(|path| path.to_string_lossy().into_owned())
            }),
        });
    }
    if let Some(mut workers) = workers.take() {
        workers.terminate_all();
    }

    if admission.enforced {
        if let Some((report, plan)) = worker_reports
            .iter()
            .zip(admission.workers.iter())
            .find(|(report, plan)| report.allocated_bytes > plan.free_bytes)
        {
            return Err(CommandError::evidence(format!(
                "effective allocation of {} B on {} exceeds the {} B its probe reported free; refusing to report a possibly unsafe placement",
                report.allocated_bytes, report.endpoint, plan.free_bytes
            )));
        }
    }
    let participating = worker_reports
        .iter()
        .filter(|worker| worker.allocated_bytes > 0)
        .count();
    if participating < 2 {
        return Err(CommandError::evidence(format!(
            "only {participating} worker(s) reported nonzero model allocation; refusing to report distributed success"
        )));
    }
    let compute_verified = if spawned {
        let silent: Vec<&str> = worker_reports
            .iter()
            .filter(|worker| worker.graph_compute_messages.unwrap_or(0) == 0)
            .map(|worker| worker.endpoint.as_str())
            .collect();
        if !silent.is_empty() {
            return Err(CommandError::evidence(format!(
                "worker(s) never received GRAPH_COMPUTE: {}; the resident session was not distributed across all requested workers",
                silent.join(", ")
            )));
        }
        true
    } else {
        false
    };

    let report = ResidentReport {
        schema: 2,
        session_id: session_id.clone(),
        mode: if spawned {
            "multiprocess_host".to_owned()
        } else {
            "manual_workers".to_owned()
        },
        model: model_report,
        ctx: config.ctx,
        threads: config.threads,
        max_tokens: config.max_tokens,
        network_measurement: config.measure_network,
        requested_tensor_split: split,
        admission,
        resident: ResidentLoadReport {
            protocol: ready.protocol,
            backend: "llama.cpp".to_owned(),
            backend_pin: ready.backend_pin.clone(),
            model_loads: 1,
            context_loads: 1,
            model_bytes: ready.model_bytes,
            params: ready.params,
            model_load_ms: ready.load_ms,
            worker_tx_bytes: load_tx,
            worker_rx_bytes: load_rx,
        },
        reuse: ResidentReuseReport {
            requested: args.reuse_prefix,
            active: ready.reuse_active,
            fallback_reason: ready.reuse_fallback.clone(),
            prompt_tokens: requests
                .iter()
                .map(|request| u64::from(request.prompt_tokens))
                .sum(),
            matched_prefix_tokens: requests
                .iter()
                .map(|request| u64::from(request.matched_prefix_tokens))
                .sum(),
            reused_prefix_tokens: requests
                .iter()
                .map(|request| u64::from(request.reused_prefix_tokens))
                .sum(),
            evaluated_prompt_tokens: requests
                .iter()
                .map(|request| u64::from(request.evaluated_prompt_tokens))
                .sum(),
        },
        workers: worker_reports,
        requests,
        verification: VerificationReport {
            status: if compute_verified {
                "allocation_and_compute_verified".to_owned()
            } else {
                "allocation_verified_compute_not_observed".to_owned()
            },
            distributed_allocation_verified: true,
            distributed_compute_verified: compute_verified,
            notes: vec![
                "The model and llama.cpp context were created once for the whole session; requests do not reload weights.".to_owned(),
                if ready.reuse_active {
                    "Requests reuse a matching token-ID prefix from KV memory and evaluate only the differing suffix; every request still carries its full prompt and callers own conversation construction.".to_owned()
                } else if args.reuse_prefix {
                    format!(
                        "Prefix reuse was requested but is inactive ({}); each request clears KV memory and is independent.",
                        ready.reuse_fallback.as_deref().unwrap_or("unsupported_model")
                    )
                } else {
                    "Each request clears KV memory before its prompt, so requests are independent rather than a shared conversation.".to_owned()
                },
                "Allocations are reported by the pinned llama.cpp loader for this one resident process.".to_owned(),
                if config.measure_network {
                    "Network bytes are exact payload counts from the loopback relay; the load window ends at the READY frame.".to_owned()
                } else {
                    "Network traffic was not measured; pass --measure-network to count RPC payload bytes.".to_owned()
                },
            ],
        },
    };
    if let (Some(journal), Some(record)) = (&journal, &mut session_record) {
        record.status = STATUS_COMPLETED.to_owned();
        record.finished_unix_seconds = Some(unix_seconds());
        record.cache_after = snapshot_cache(&cache_roots).map_err(map_journal)?;
        record.output_sha256 = Some(hash_bytes(&outputs));
        record.notes.push(if report.reuse.active {
            format!(
                "Served {} request(s) from one resident executor with token-prefix reuse ({} prompt tokens reused).",
                report.requests.len(),
                report.reuse.reused_prefix_tokens
            )
        } else {
            format!(
                "Served {} independent request(s) from one resident executor.",
                report.requests.len()
            )
        });
        journal.write(record).map_err(map_journal)?;
    }

    if options.json {
        let encoded = serde_json::to_string_pretty(&report).map_err(|error| {
            CommandError::runtime(format!("failed to encode resident report: {error}"))
        })?;
        println!("{encoded}");
        return Ok(());
    }
    println!(
        "session {}  mode {}  model {}",
        report.session_id,
        report.mode,
        short_hash(&report.model.sha256)
    );
    println!(
        "resident: model loaded once in {:.1} ms ({} B, {} params)",
        report.resident.model_load_ms, report.resident.model_bytes, report.resident.params
    );
    println!(
        "reuse: requested={} active={} matched={} reused={} evaluated={} of {} prompt tokens{}",
        report.reuse.requested,
        report.reuse.active,
        report.reuse.matched_prefix_tokens,
        report.reuse.reused_prefix_tokens,
        report.reuse.evaluated_prompt_tokens,
        report.reuse.prompt_tokens,
        report
            .reuse
            .fallback_reason
            .as_ref()
            .map(|reason| format!(" fallback={reason}"))
            .unwrap_or_default()
    );
    for request in &report.requests {
        println!(
            "#{index} {id} prompt={prompt}B prompt_tokens={ptokens} reused={reused} evaluated={evaluated} reason={reason} output={output}B tokens={tokens} prefill={prefill:.1} ms ttft={ttft:.1} ms total={total:.1} ms decode={tps:.1} tok/s sha={sha}",
            index = request.index,
            id = short_hash(&request.request_id),
            prompt = request.prompt_bytes,
            ptokens = request.prompt_tokens,
            reused = request.reused_prefix_tokens,
            evaluated = request.evaluated_prompt_tokens,
            reason = request.reuse_reason,
            output = request.output_bytes,
            tokens = request.output_tokens,
            prefill = request.prefill_ms,
            ttft = request.ttft_ms,
            total = request.total_ms,
            tps = request.decode_tokens_per_second,
            sha = short_hash(&request.output_sha256),
        );
    }
    for worker in &report.workers {
        println!(
            "worker {}  allocated={} B  graph_compute={}  cpu={} ms",
            worker.endpoint,
            worker.allocated_bytes,
            worker
                .graph_compute_messages
                .map(|value| value.to_string())
                .unwrap_or_else(|| "n/a".to_owned()),
            worker
                .cpu_time_ms
                .map(|value| format!("{value:.1}"))
                .unwrap_or_else(|| "n/a".to_owned()),
        );
    }
    println!("verification: {}", report.verification.status);
    Ok(())
}

/// Probe a remote worker through a pinned SSH tunnel.
///
/// The RPC channel has no authentication. The probe is therefore refused
/// unless SSH verified a caller-supplied SHA-256 host key against a
/// caller-supplied known_hosts file with strict checking, and the refusal
/// happens before any connection attempt.
pub fn remote(options: &CliOptions, args: RemoteArgs) -> Result<(), CommandError> {
    let Some(pin) = args.ssh_host_key.as_deref() else {
        return Err(CommandError::usage(
            "refusing an unauthenticated remote probe: pass --ssh-host-key SHA256:<fingerprint> \
             for the worker host",
        ));
    };
    validate_fingerprint(pin).map_err(|error| CommandError::usage(error.to_string()))?;
    let target =
        SshTarget::parse(&args.ssh).map_err(|error| CommandError::usage(error.to_string()))?;
    let mut tunnel_options = TunnelOptions::new(args.known_hosts.clone(), pin);
    tunnel_options.identity_file = args.identity.clone();
    tunnel_options.remote_port = args.remote_port;
    tunnel_options.connect_timeout = Duration::from_millis(args.timeout_ms.clamp(1_000, 30_000));

    let mut tunnel =
        SshTunnel::start(&target, &tunnel_options, &options.cancelled).map_err(map_tunnel)?;
    let local_text = tunnel.local_endpoint();
    let local = match Endpoint::parse(&local_text) {
        Ok(endpoint) => endpoint,
        Err(error) => {
            tunnel.stop();
            return Err(CommandError::evidence(format!(
                "tunnel reported an unusable local endpoint {local_text:?}: {error}"
            )));
        }
    };
    let transport = tunnel.evidence().clone();
    let probe = probe_over_tunnel(
        &local,
        &transport,
        Duration::from_millis(args.timeout_ms.clamp(100, 30_000)),
    );
    tunnel.stop();
    let probe = match probe {
        Ok(probe) => probe,
        Err(error) => return Err(CommandError::evidence(error.to_string())),
    };

    if options.json {
        let payload = serde_json::json!({
            "schema": 1,
            "transport": transport,
            "probe": probe,
            "effective_placement_checked": false,
            "inference_checked": false,
            "note": "SSH authenticated the pinned host key and encrypted the transport; the RPC protocol itself is unauthenticated and this probe does not prove inference capability"
        });
        let encoded = serde_json::to_string_pretty(&payload)
            .map_err(|error| CommandError::runtime(format!("failed to encode report: {error}")))?;
        println!("{encoded}");
        return Ok(());
    }
    println!(
        "remote {} via {} ({})",
        transport.ssh_target, transport.ssh_destination, transport.host_key_fingerprint
    );
    println!(
        "transport: pinned host key, strict checking; local {} -> remote {}",
        transport.local_endpoint, transport.remote_endpoint
    );
    println!(
        "RPC: protocol {} devices={} through {}",
        probe.protocol_version.as_deref().unwrap_or("?"),
        probe.devices,
        probe.local_endpoint
    );
    println!("evidence: {}", probe.evidence_class);
    println!("note: the RPC protocol is unauthenticated; this probe does not prove inference");
    Ok(())
}

/// Measure round-trip latency percentiles with repeated read-only RPC probes.
///
/// Each sample is a complete HELLO + device-memory exchange, so it includes
/// connection setup and protocol work rather than ICMP-like wire time. Values
/// are host measurements against the endpoints given; they are not phone,
/// Wi-Fi or carrier latency.
pub fn link_probe(options: &CliOptions, args: LinkProbeArgs) -> Result<(), CommandError> {
    if args.samples == 0 || args.samples > 1000 {
        return Err(CommandError::usage("--samples must be in 1..=1000"));
    }
    let endpoints = parse_endpoints(&args.workers)?;
    let timeout = Duration::from_millis(args.timeout_ms.clamp(50, 30_000));
    let mut reports = Vec::with_capacity(endpoints.len());
    let mut failed = Vec::new();
    for endpoint in endpoints {
        let mut samples = Vec::with_capacity(args.samples);
        let mut last_error = String::new();
        for _ in 0..args.samples {
            let started = Instant::now();
            match probe_rpc(&endpoint, timeout) {
                Ok(_) => {
                    samples.push(u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX))
                }
                Err(error) => last_error = error.to_string(),
            }
        }
        match summarize(&samples) {
            Some(summary) => reports.push(serde_json::json!({
                "endpoint": endpoint.to_string(),
                "summary": summary,
                "probe": "HELLO + device memory round trip",
                "note": "host measurement; not phone, Wi-Fi or carrier latency",
            })),
            None => {
                failed.push(endpoint.to_string());
                reports.push(serde_json::json!({
                    "endpoint": endpoint.to_string(),
                    "summary": null,
                    "error": last_error,
                }));
            }
        }
    }
    if options.json {
        let encoded = serde_json::to_string_pretty(&reports)
            .map_err(|error| CommandError::runtime(format!("failed to encode report: {error}")))?;
        println!("{encoded}");
    } else {
        for report in &reports {
            if let Some(summary) = report.get("summary").filter(|value| !value.is_null()) {
                println!(
                    "{}: p50={:.2} ms p90={:.2} ms p99={:.2} ms min={:.2} max={:.2} ({} samples)",
                    report["endpoint"].as_str().unwrap_or("?"),
                    summary["p50_us"].as_u64().unwrap_or(0) as f64 / 1000.0,
                    summary["p90_us"].as_u64().unwrap_or(0) as f64 / 1000.0,
                    summary["p99_us"].as_u64().unwrap_or(0) as f64 / 1000.0,
                    summary["min_us"].as_u64().unwrap_or(0) as f64 / 1000.0,
                    summary["max_us"].as_u64().unwrap_or(0) as f64 / 1000.0,
                    summary["samples"].as_u64().unwrap_or(0)
                );
            } else {
                println!(
                    "{}: unreachable ({})",
                    report["endpoint"].as_str().unwrap_or("?"),
                    report["error"].as_str().unwrap_or("probe failed")
                );
            }
        }
        println!("note: host loopback measurements; not phone, Wi-Fi or carrier latency");
    }
    if failed.is_empty() {
        Ok(())
    } else {
        Err(CommandError::runtime(format!(
            "link probe failed for {}",
            failed.join(", ")
        )))
    }
}

pub fn baseline(options: &CliOptions, args: BaselineArgs) -> Result<(), CommandError> {
    let backend = backend(options)?;
    let (_, model_report) = load_model(&args.model)?;
    let session_id = new_session_id();
    let request = InferenceRequest {
        session_id: session_id.clone(),
        model: args.model,
        prompt: args.prompt.clone(),
        ctx: args.ctx,
        max_tokens: args.max_tokens,
        threads: args.threads,
        endpoints: Vec::new(),
        tensor_split: Vec::new(),
        timeout: Duration::from_secs(args.timeout.max(1)),
        baseline: true,
        worker_identities: Vec::new(),
        cancel: Some(options.cancelled.clone()),
        proxies: Vec::new(),
        phase_sync: false,
    };
    let output = run_inference(&backend, &request).map_err(map_backend)?;
    validate_executor_metric(&output.metric, &session_id)?;
    let report = RunReport {
        schema: 2,
        session_id,
        controller_start_ticks: hostinfo::process_start_ticks(std::process::id()),
        mode: "single_device_baseline".to_owned(),
        model: model_report,
        prompt: PromptReport {
            bytes: args.prompt.len(),
            sha256: hash_bytes(args.prompt.as_bytes()),
        },
        ctx: args.ctx,
        max_tokens: args.max_tokens,
        network_measurement: false,
        requested_tensor_split: Vec::new(),
        controller_rss_bytes: hostinfo::process_rss_bytes(std::process::id()),
        output: OutputReport {
            bytes: output.stdout.len(),
            sha256: hash_bytes(&output.stdout),
            escaped: escape_bytes(&output.stdout),
        },
        metrics: MetricReport::new(&output.metric),
        evidence: output.evidence,
        admission: AdmissionReport::not_enforced(
            "Single-device baseline: no worker admission applies.",
        ),
        workers: Vec::new(),
        verification: VerificationReport {
            status: "baseline_only".to_owned(),
            distributed_allocation_verified: false,
            distributed_compute_verified: false,
            notes: vec!["Single-device correctness reference; no distributed claim.".to_owned()],
        },
    };
    print_run(options, &report);
    Ok(())
}

pub fn run(options: &CliOptions, args: RunArgs) -> Result<(), CommandError> {
    let config = RunConfig::from(&args);
    let report = run_once(options, &config)?;
    print_run(options, &report);
    Ok(())
}

pub fn benchmark(options: &CliOptions, args: BenchmarkArgs) -> Result<(), CommandError> {
    if args.runs == 0 {
        return Err(CommandError::usage("--runs must be positive"));
    }
    let config = RunConfig::from(&args);
    let mut reports = Vec::with_capacity(args.runs);
    for _ in 0..args.runs {
        reports.push(run_once(options, &config)?);
    }
    let first = reports
        .first()
        .ok_or_else(|| CommandError::runtime("no benchmark runs completed"))?;
    let outputs_identical = reports
        .iter()
        .all(|report| report.output.sha256 == first.output.sha256);
    let mut ttft: Vec<f64> = reports
        .iter()
        .map(|report| report.metrics.ttft_ms)
        .collect();
    let mut tps: Vec<f64> = reports
        .iter()
        .map(|report| report.metrics.decode_tokens_per_second)
        .collect();
    ttft.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    tps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = |values: &[f64]| values[values.len() / 2];

    let report = BenchmarkReport {
        schema: 2,
        runs: reports.len(),
        model: first.model.clone(),
        prompt: first.prompt.clone(),
        outputs_identical,
        median_ttft_ms: median(&ttft),
        median_decode_tokens_per_second: median(&tps),
        per_run: reports
            .iter()
            .map(|report| report.metrics.clone())
            .collect(),
        verification: first.verification.clone(),
    };

    if options.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        );
    } else {
        println!("mode: {} repeated runs", report.runs);
        for (index, metrics) in report.per_run.iter().enumerate() {
            println!(
                "run {}: ttft {:.2} ms, decode {:.2} tok/s, output tokens {}",
                index + 1,
                metrics.ttft_ms,
                metrics.decode_tokens_per_second,
                metrics.output_tokens
            );
        }
        println!(
            "median: ttft {:.2} ms, decode {:.2} tok/s",
            report.median_ttft_ms, report.median_decode_tokens_per_second
        );
        println!("outputs identical: {}", report.outputs_identical);
        println!("verification: {}", report.verification.status);
    }
    Ok(())
}

fn print_run(options: &CliOptions, report: &RunReport) {
    if options.json {
        println!(
            "{}",
            serde_json::to_string_pretty(report).unwrap_or_default()
        );
        return;
    }
    println!("session: {}", report.session_id);
    println!(
        "controller: pid={} start_ticks={}",
        std::process::id(),
        report
            .controller_start_ticks
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".to_owned())
    );
    println!("mode: {}", report.mode);
    println!(
        "model: {} bytes, sha256 {}, {} layers, precision {}",
        report.model.bytes, report.model.sha256, report.model.block_count, report.model.precision
    );
    println!(
        "output: {} bytes, sha256 {}",
        report.output.bytes, report.output.sha256
    );
    println!("output (escaped): {}", report.output.escaped);
    println!(
        "ttft {:.2} ms, total {:.2} ms, decode {:.2} tok/s ({} tokens)",
        report.metrics.ttft_ms,
        report.metrics.total_ms,
        report.metrics.decode_tokens_per_second,
        report.metrics.output_tokens
    );
    if report.admission.enforced || !report.admission.workers.is_empty() {
        let controller_free = report
            .admission
            .controller_available_bytes
            .map(|value| format!("{value} B"))
            .unwrap_or_else(|| "unprobed".to_owned());
        println!(
            "admission: {} (controller free={controller_free} required={} B worker_reserve={} B)",
            if report.admission.enforced {
                "enforced"
            } else {
                "recorded, not enforced"
            },
            report.admission.controller_required_bytes,
            report.admission.worker_reserve_bytes
        );
        for worker in &report.admission.workers {
            println!(
                "  {} planned={} B free={} B headroom={} B fits={}",
                worker.endpoint,
                worker.required_bytes,
                worker.free_bytes,
                worker.headroom_bytes,
                worker.fits
            );
        }
    }
    if !report.workers.is_empty() {
        println!("workers:");
        for worker in &report.workers {
            println!(
                "  {} planned={} allocated={} B rss={} B graph_compute={} cpu_ms={} log={} cache={}",
                worker.endpoint,
                worker
                    .planned_bytes
                    .map(|value| format!("{value} B"))
                    .unwrap_or_else(|| "unknown".to_owned()),
                worker.allocated_bytes,
                worker
                    .rss_bytes
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "unknown".to_owned()),
                worker
                    .graph_compute_messages
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "unknown".to_owned()),
                worker
                    .cpu_time_ms
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "unknown".to_owned()),
                worker.log_path.as_deref().unwrap_or("remote"),
                worker.cache_root.as_deref().unwrap_or("none")
            );
            if let Some(capability) = &worker.capability {
                let free: u64 = capability
                    .devices
                    .iter()
                    .map(|device| device.free_bytes)
                    .sum();
                let total: u64 = capability
                    .devices
                    .iter()
                    .map(|device| device.total_bytes)
                    .sum();
                println!(
                    "    capability protocol {} devices={} free={} B total={} B probe={:.2} ms",
                    capability.protocol_version,
                    capability.device_count,
                    free,
                    total,
                    capability.probe_ms
                );
            }
            if let Some(network) = &worker.network {
                println!(
                    "    rpc via {}: tx={} B rx={} B total={} B connections={} connect={:.2} ms setup={} errors={}",
                    network.proxy_endpoint,
                    network.tx_bytes,
                    network.rx_bytes,
                    network.total_bytes,
                    network.connections,
                    network.connect_ms,
                    network
                        .rpc_setup_ms
                        .map(|value| format!("{value:.2} ms"))
                        .unwrap_or_else(|| "unknown".to_owned()),
                    network.errors
                );
                for phase in &network.phases {
                    println!(
                        "      {} {:.2} ms tx={} B rx={} B",
                        phase.phase, phase.duration_ms, phase.tx_bytes, phase.rx_bytes
                    );
                }
            }
        }
    }
    println!("verification: {}", report.verification.status);
    println!(
        "controller rss: {} B",
        report
            .controller_rss_bytes
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".to_owned())
    );
    println!("backend pin: {}", EXPECTED_LLAMA_PIN);
    for note in &report.verification.notes {
        println!("note: {note}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    fn temp_cache(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("pocketstation-cache-{}-{name}", std::process::id()))
    }

    #[test]
    fn cache_root_is_passed_through_the_environment_not_argv() {
        let root = temp_cache("argv");
        let _ = std::fs::remove_dir_all(&root);
        let prepared = prepare_cache_root(&root).expect("cache root");
        assert!(root.is_dir());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&root).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700, "cache root must be private");
        }
        let command = build_worker_command(
            Path::new("/tmp/ggml-rpc-server"),
            &"127.0.0.1".parse().unwrap(),
            50052,
            3,
            Some(&prepared),
        );
        let args: Vec<String> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args,
            vec!["-H", "127.0.0.1", "-p", "50052", "-t", "3", "-c"]
        );
        assert!(
            !args.iter().any(|arg| arg == &root.to_string_lossy()),
            "cache path must not be a positional argument: {args:?}"
        );
        let cache_env = command
            .get_envs()
            .find(|(key, _)| *key == OsStr::new("LLAMA_CACHE"))
            .and_then(|(_, value)| value);
        assert_eq!(cache_env, Some(root.as_os_str()));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn worker_without_cache_has_no_cache_flag_or_environment_override() {
        let command = build_worker_command(
            Path::new("/tmp/ggml-rpc-server"),
            &"127.0.0.1".parse().unwrap(),
            50052,
            2,
            None,
        );
        let args: Vec<String> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert!(!args.iter().any(|arg| arg == "-c"));
        assert!(!command
            .get_envs()
            .any(|(key, _)| key == OsStr::new("LLAMA_CACHE")));
    }

    #[test]
    fn cache_root_rejects_a_regular_file() {
        let path = temp_cache("file");
        let _ = std::fs::remove_dir_all(&path);
        std::fs::write(&path, b"not a directory").expect("temp file");
        assert!(prepare_cache_root(&path).is_err());
        let _ = std::fs::remove_file(path);
    }

    fn config() -> RunConfig {
        RunConfig {
            model: PathBuf::from("unused.gguf"),
            prompt: "hello".to_owned(),
            ctx: 64,
            max_tokens: 8,
            threads: 1,
            workers: Vec::new(),
            spawn_workers: None,
            base_port: 50052,
            tensor_split: None,
            timeout: 10,
            worker_logs: None,
            allow_trusted_lan: false,
            allow_unverified_compute: false,
            measure_network: false,
            skip_admission: false,
            cache_dir: None,
            cache_max_bytes: None,
            session_dir: None,
            auto_plan: false,
            assume_free_bytes: None,
            impair_latency_ms: 0,
            impair_jitter_ms: 0,
            impair_bandwidth_bps: None,
            cache_live_quota: false,
        }
    }

    fn metric(session_id: &str) -> ExecutorMetric {
        ExecutorMetric {
            schema: 2,
            session_id: session_id.to_owned(),
            backend: "llama.cpp".to_owned(),
            backend_pin: EXPECTED_LLAMA_PIN.to_owned(),
            ttft_us: 1,
            total_us: 2,
            prompt_eval_us: Some(1),
            prompt_tokens: 1,
            output_tokens: 1,
            ctx: 8,
            max_tokens: 1,
            model_size_bytes: 1,
            model_params: 1,
        }
    }

    #[test]
    fn accepts_metric_from_the_current_session() {
        assert!(validate_executor_metric(&metric("abc"), "abc").is_ok());
    }

    #[test]
    fn rejects_metric_from_another_session_or_schema() {
        assert!(validate_executor_metric(&metric("abc"), "def").is_err());
        let mut old = metric("abc");
        old.schema = 1;
        assert!(validate_executor_metric(&old, "abc").is_err());
        let mut future = metric("abc");
        future.schema = 4;
        assert!(validate_executor_metric(&future, "abc").is_err());
        let mut previous = metric("abc");
        previous.schema = 2;
        previous.prompt_eval_us = None;
        assert!(validate_executor_metric(&previous, "abc").is_ok());
    }

    #[test]
    fn rejects_too_many_spawned_workers() {
        let mut request = config();
        request.spawn_workers = Some(MAX_WORKERS + 1);
        assert!(resolve_workers(&request).is_err());
    }

    #[test]
    fn rejects_too_many_manual_workers() {
        let mut request = config();
        request.workers = (0..=MAX_WORKERS)
            .map(|index| format!("127.0.0.1:{}", 50052 + index))
            .collect();
        assert!(resolve_workers(&request).is_err());
    }

    #[test]
    fn admission_shares_round_up_never_down() {
        assert_eq!(ceil_div(10, 3).unwrap(), 4);
        assert_eq!(ceil_div(9, 3).unwrap(), 3);
        assert_eq!(ceil_div(0, 3).unwrap(), 0);
        assert!(ceil_div(1, 0).is_err());
    }

    #[test]
    fn every_ssh_target_needs_its_own_pinned_fingerprint() {
        let ssh = vec!["u0_a123@192.168.43.21".to_owned()];
        let fingerprint = "SHA256:47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU".to_owned();
        assert!(tunnel_specs(&ssh, &[]).is_err());
        assert!(tunnel_specs(&ssh, &[fingerprint.clone(), fingerprint.clone()]).is_err());
        assert!(tunnel_specs(&ssh, &["not-a-fingerprint".to_owned()]).is_err());
        let specs = tunnel_specs(&ssh, std::slice::from_ref(&fingerprint)).expect("paired target");
        assert_eq!(specs[0].0.port, 22);
        assert_eq!(specs[0].1, fingerprint);

        let duplicated = vec![ssh[0].clone(), ssh[0].clone()];
        assert!(tunnel_specs(&duplicated, &[fingerprint.clone(), fingerprint]).is_err());
    }
}
