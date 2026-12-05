//! Command implementations and evidence checks.

use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use pocketstation_backend::cache::{clear_cache, inspect_cache, prune_cache};
use pocketstation_backend::{
    escape_bytes, hostinfo, new_session_id, probe_rpc, run_inference, sha256_file, BackendError,
    BackendPaths, ExecutorMetric, InferenceRequest, PhaseRecord, RpcCapabilities, RpcProbeError,
    RpcProxySet, RpcSetup, WorkerSet, EXPECTED_LLAMA_PIN,
};
use pocketstation_core::plan::{plan as build_plan, MAX_WORKERS};
use pocketstation_core::{Endpoint, GgufModel, ModelSummary, NodeBudget, PlanConfig, PlanInput};
use sha2::{Digest, Sha256};

use crate::report::{
    BenchmarkReport, MetricReport, ModelReport, NetworkPhaseReport, OutputReport, PromptReport,
    RunReport, VerificationReport, WorkerNetworkReport, WorkerReport,
};
use crate::{
    BaselineArgs, BenchmarkArgs, CacheAction, CacheArgs, CommandError, PlanArgs, RunArgs,
    StatusArgs, WorkerArgs,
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
    if metric.schema != 2 {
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

fn run_once(options: &CliOptions, config: &RunConfig) -> Result<RunReport, CommandError> {
    let backend = backend(options)?;
    let (_summary, model_report) = load_model(&config.model)?;
    let (endpoints, spawned) = resolve_workers(config)?;
    let split = parse_tensor_split(config.tensor_split.as_deref(), endpoints.len())?;
    let session_id = new_session_id();

    let log_dir = config.worker_logs.clone().unwrap_or_else(temp_log_dir);
    let mut workers = if spawned {
        Some(
            WorkerSet::spawn(&endpoints, &backend, config.threads, &log_dir, &session_id)
                .map_err(map_backend)?,
        )
    } else {
        None
    };
    // Probe read-only protocol/capacity before allocating model buffers. The
    // probe does not prove compute; it rejects an incompatible worker before a
    // potentially large weight transfer begins.
    let probe_timeout = Duration::from_secs(2).min(Duration::from_secs(config.timeout.max(1)));
    let capabilities: Vec<RpcCapabilities> = endpoints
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
    let proxy_set = if config.measure_network {
        Some(RpcProxySet::start(&endpoints).map_err(map_backend)?)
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
        });
    }

    // Explicitly stop workers before reporting; no background processes remain.
    if let Some(mut workers) = workers.take() {
        workers.terminate_all();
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
                if compute_verified {
                    "Each spawned worker logged at least one GRAPH_COMPUTE command.".to_owned()
                } else {
                    "Remote worker logs were not available; compute participation is not proven by this report.".to_owned()
                },
                "Worker protocol and device memory were probed read-only before inference; that probe is not compute evidence.".to_owned(),
            ],
        },
    };
    Ok(report)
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
    if !report.workers.is_empty() {
        println!("workers:");
        for worker in &report.workers {
            println!(
                "  {} allocated={} B rss={} B graph_compute={} cpu_ms={} log={}",
                worker.endpoint,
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
                worker.log_path.as_deref().unwrap_or("remote")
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
}
