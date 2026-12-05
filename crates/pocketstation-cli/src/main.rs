mod commands;
mod report;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "pocketstation",
    version,
    about = "Experimental distributed llama.cpp inference across trusted local devices",
    long_about = None
)]
struct Cli {
    /// Directory containing pocketstation-exec and ggml-rpc-server.
    #[arg(long, global = true, value_name = "DIR")]
    backend_dir: Option<PathBuf>,

    /// Skip backend SHA-256 verification (development only).
    #[arg(long, global = true)]
    allow_unverified_backend: bool,

    /// Emit machine-readable JSON.
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run one RPC worker in the foreground.
    Worker(WorkerArgs),
    /// Probe worker RPC protocol, device count and memory (read-only, unauthenticated).
    Status(StatusArgs),
    /// Open pinned, loopback-only SSH tunnels to workers and verify RPC through them.
    Tunnel(TunnelArgs),
    /// Estimate contiguous layer placement for declared worker memory.
    Plan(PlanArgs),
    /// Run the model on the local CPU alone as a correctness baseline.
    Baseline(BaselineArgs),
    /// Run one model across two or more RPC workers.
    Run(RunArgs),
    /// Serve several independent requests from one resident executor process.
    Resident(ResidentArgs),
    /// Probe a remote worker through a pinned, strict SSH tunnel.
    Remote(RemoteArgs),
    /// Measure round-trip latency percentiles against workers.
    LinkProbe(LinkProbeArgs),
    /// Repeat a distributed run and report median timings.
    Benchmark(BenchmarkArgs),
    /// Inspect, prune or clear the pinned RPC server's tensor cache.
    Cache(CacheArgs),
    /// List persisted run sessions and clean cache files from interrupted runs.
    Sessions(SessionsArgs),
}

#[derive(Debug, clap::Args)]
struct WorkerArgs {
    /// Address to bind. Loopback is the default.
    #[arg(long, default_value = "127.0.0.1")]
    bind: String,
    #[arg(long, default_value_t = 50052)]
    port: u16,
    #[arg(long, default_value_t = 2)]
    threads: u32,
    /// Required to bind a non-loopback address. The RPC data plane is unauthenticated.
    #[arg(long)]
    allow_trusted_lan: bool,
    /// Enables the upstream tensor cache under DIR (upstream appends /rpc).
    /// Upstream writes are not atomic and are not authenticated.
    #[arg(long, value_name = "DIR")]
    cache_dir: Option<PathBuf>,
    /// Preflight-prune cache files to this budget before starting. This is not
    /// a live quota; upstream may grow the cache while inference is running.
    #[arg(long, value_name = "SIZE")]
    cache_max_bytes: Option<String>,
}

#[derive(Debug, clap::Args)]
struct CacheArgs {
    #[command(subcommand)]
    action: CacheAction,
}

#[derive(Debug, Subcommand)]
enum CacheAction {
    /// Report recognized upstream cache files under DIR/rpc.
    Status {
        #[arg(long)]
        dir: PathBuf,
    },
    /// Remove recognized upstream cache files under DIR/rpc.
    Clear {
        #[arg(long)]
        dir: PathBuf,
    },
    /// Prune oldest recognized cache files until DIR/rpc fits in SIZE.
    Prune {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long, value_name = "SIZE")]
        max_bytes: String,
    },
}

#[derive(Debug, clap::Args)]
struct SessionsArgs {
    #[command(subcommand)]
    action: SessionsAction,
}

#[derive(Debug, Subcommand)]
enum SessionsAction {
    /// List recorded sessions, newest first.
    List {
        /// Journal directory written by run/benchmark --session-dir.
        #[arg(long, value_name = "DIR")]
        dir: PathBuf,
    },
    /// Show one session record as JSON.
    Inspect {
        #[arg(long, value_name = "DIR")]
        dir: PathBuf,
        id: String,
    },
    /// Remove cache files that appeared during an interrupted session.
    CleanCache {
        #[arg(long, value_name = "DIR")]
        dir: PathBuf,
        id: String,
    },
}

#[derive(Debug, clap::Args)]
struct StatusArgs {
    /// Worker endpoints as HOST:PORT.
    #[arg(long = "worker", required = true)]
    workers: Vec<String>,
    #[arg(long, default_value_t = 500)]
    timeout_ms: u64,
}

#[derive(Debug, clap::Args)]
struct TunnelArgs {
    /// SSH destination USER@HOST[:PORT]. Repeat once per worker.
    #[arg(long = "ssh", required = true, value_name = "USER@HOST[:PORT]")]
    ssh: Vec<String>,
    /// Pinned OpenSSH SHA256 host-key fingerprint, in the same order as --ssh.
    #[arg(long = "ssh-host-key", required = true, value_name = "SHA256:...")]
    ssh_host_key: Vec<String>,
    /// known_hosts file holding the pinned keys. No other trust store is used.
    #[arg(long, value_name = "FILE")]
    known_hosts: PathBuf,
    /// Private key for SSH authentication (must not be group/world accessible).
    #[arg(long, value_name = "FILE")]
    identity: Option<PathBuf>,
    /// RPC port on the worker's loopback interface.
    #[arg(long, default_value_t = 50052)]
    remote_port: u16,
    #[arg(long, default_value_t = 10)]
    connect_timeout: u64,
    /// Read-only RPC capability probe deadline per tunnel.
    #[arg(long, default_value_t = 2000)]
    probe_timeout_ms: u64,
    /// Verify the tunnels and close them instead of holding them open.
    #[arg(long)]
    probe_only: bool,
}

#[derive(Debug, clap::Args)]
struct PlanArgs {
    #[arg(long)]
    model: PathBuf,
    #[arg(long, default_value_t = 512)]
    ctx: u32,
    /// Worker capacity as HOST:PORT=SIZE, e.g. 192.168.1.21:50052=3GiB.
    #[arg(long = "worker", required = true)]
    workers: Vec<String>,
    /// Reserve subtracted from every worker's declared capacity.
    #[arg(long, default_value = "256MiB")]
    worker_reserve: String,
    /// Controller reserve subtracted from observed available memory.
    #[arg(long, default_value = "256MiB")]
    controller_reserve: String,
    /// Per-worker scratch/graph budget included in the estimate.
    #[arg(long, default_value = "32MiB")]
    scratch: String,
    /// Override controller available memory instead of reading /proc/meminfo.
    #[arg(long)]
    controller_memory: Option<String>,
}

#[derive(Debug, clap::Args)]
struct BaselineArgs {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    prompt: String,
    #[arg(long, default_value_t = 512)]
    ctx: u32,
    #[arg(long, default_value_t = 16)]
    max_tokens: u32,
    #[arg(long, default_value_t = 2)]
    threads: u32,
    #[arg(long, default_value_t = 120)]
    timeout: u64,
}

#[derive(Debug, clap::Args)]
struct RunArgs {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    prompt: String,
    #[arg(long, default_value_t = 512)]
    ctx: u32,
    #[arg(long, default_value_t = 16)]
    max_tokens: u32,
    #[arg(long, default_value_t = 2)]
    threads: u32,
    /// Existing worker endpoints as HOST:PORT (repeatable).
    #[arg(long = "worker")]
    workers: Vec<String>,
    /// Spawn this many loopback workers for a host multiprocess run.
    #[arg(long)]
    spawn_workers: Option<usize>,
    #[arg(long, default_value_t = 50052)]
    base_port: u16,
    /// Relative layer split, e.g. 2,1. Defaults to equal weights.
    #[arg(long)]
    tensor_split: Option<String>,
    /// Derive the tensor split from each worker's probed free capacity.
    #[arg(long)]
    auto_plan: bool,
    /// Testing seam: override every worker's probed free bytes with SIZE.
    #[arg(long, value_name = "SIZE")]
    assume_free_bytes: Option<String>,
    /// Prune the worker caches to --cache-max-bytes while the run is active.
    #[arg(long)]
    cache_live_quota: bool,
    /// Lab: add this much delay to every relayed chunk (requires --measure-network).
    #[arg(long, default_value_t = 0)]
    impair_latency_ms: u64,
    /// Lab: deterministic jitter added on top of the delay.
    #[arg(long, default_value_t = 0)]
    impair_jitter_ms: u64,
    /// Lab: throttle each relay direction to this many bytes per second.
    #[arg(long)]
    impair_bandwidth_bps: Option<u64>,

    #[arg(long, default_value_t = 180)]
    timeout: u64,
    /// Directory for spawned worker logs (defaults to a temporary directory).
    #[arg(long)]
    worker_logs: Option<PathBuf>,
    /// Allow connecting to non-loopback endpoints. Raw RPC is unauthenticated.
    #[arg(long)]
    allow_trusted_lan: bool,
    /// Accept allocation evidence without remote compute traces (remote phones).
    #[arg(long)]
    allow_unverified_compute: bool,
    /// Relay each RPC connection through a loopback byte counter and pause the
    /// executor at phase markers so model, prefill and decode traffic are exact.
    #[arg(long)]
    measure_network: bool,
    /// Record admission but do not reject a plan that exceeds probed memory.
    #[arg(long)]
    skip_admission: bool,
    /// Enable the upstream tensor cache under DIR, one private subdirectory per
    /// spawned worker. Writes are not atomic and not authenticated.
    #[arg(long, value_name = "DIR")]
    cache_dir: Option<PathBuf>,
    /// Preflight-prune each worker cache to SIZE before startup (not a live quota).
    #[arg(long, value_name = "SIZE")]
    cache_max_bytes: Option<String>,
    /// Persist a private run journal under DIR for inspection and restart-safe
    /// cache cleanup.
    #[arg(long, value_name = "DIR")]
    session_dir: Option<PathBuf>,
}

#[derive(Debug, clap::Args)]
struct ResidentArgs {
    #[arg(long)]
    model: PathBuf,
    /// One prompt per request (repeatable). Reads stdin lines when omitted.
    #[arg(long = "prompt")]
    prompts: Vec<String>,
    #[arg(long, default_value_t = 512)]
    ctx: u32,
    #[arg(long, default_value_t = 16)]
    max_tokens: u32,
    /// Maximum number of requests served in the session.
    #[arg(long, default_value_t = 8)]
    max_turns: usize,
    /// Opt in to token-prefix KV reuse. Every request still supplies its full
    /// prompt; the executor skips a token-ID prefix it already evaluated.
    #[arg(long)]
    reuse_prefix: bool,
    /// Lab seam: force the native prefix rollback to fail so the documented
    /// fallback path is exercised (requires --reuse-prefix).
    #[arg(long)]
    reuse_fault_rollback: bool,
    #[arg(long, default_value_t = 2)]
    threads: u32,
    /// Existing worker endpoints as HOST:PORT (repeatable).
    #[arg(long = "worker")]
    workers: Vec<String>,
    /// Spawn this many loopback workers for a host multiprocess run.
    #[arg(long)]
    spawn_workers: Option<usize>,
    #[arg(long, default_value_t = 50052)]
    base_port: u16,
    /// Relative layer split, e.g. 2,1. Defaults to equal weights.
    #[arg(long)]
    tensor_split: Option<String>,
    /// Derive the tensor split from each worker's probed free capacity.
    #[arg(long)]
    auto_plan: bool,
    /// Testing seam: override every worker's probed free bytes with SIZE.
    #[arg(long, value_name = "SIZE")]
    assume_free_bytes: Option<String>,
    /// Lab: add this much delay to every relayed chunk (requires --measure-network).
    #[arg(long, default_value_t = 0)]
    impair_latency_ms: u64,
    /// Lab: deterministic jitter added on top of the delay.
    #[arg(long, default_value_t = 0)]
    impair_jitter_ms: u64,
    /// Lab: throttle each relay direction to this many bytes per second.
    #[arg(long)]
    impair_bandwidth_bps: Option<u64>,

    /// Deadline for one request round trip.
    #[arg(long, default_value_t = 180)]
    timeout: u64,
    #[arg(long)]
    worker_logs: Option<PathBuf>,
    #[arg(long)]
    allow_trusted_lan: bool,
    #[arg(long)]
    allow_unverified_compute: bool,
    #[arg(long)]
    measure_network: bool,
    #[arg(long)]
    skip_admission: bool,
    #[arg(long, value_name = "DIR")]
    cache_dir: Option<PathBuf>,
    #[arg(long, value_name = "SIZE")]
    cache_max_bytes: Option<String>,
    #[arg(long, value_name = "DIR")]
    session_dir: Option<PathBuf>,
}

#[derive(Debug, clap::Args)]
struct RemoteArgs {
    /// SSH target as USER@HOST[:PORT]. Never passed through a shell.
    #[arg(long)]
    ssh: String,
    /// Required pinned SHA-256 host-key fingerprint. Without it the probe is refused.
    #[arg(long)]
    ssh_host_key: Option<String>,
    /// The only known_hosts file trusted for this target.
    #[arg(long)]
    known_hosts: PathBuf,
    #[arg(long)]
    identity: Option<PathBuf>,
    /// Worker-loopback RPC port on the remote host.
    #[arg(long, default_value_t = 50052)]
    remote_port: u16,
    #[arg(long, default_value_t = 5000)]
    timeout_ms: u64,
}

#[derive(Debug, clap::Args)]
struct LinkProbeArgs {
    /// Worker endpoint as HOST:PORT (repeatable).
    #[arg(long = "worker")]
    workers: Vec<String>,
    /// Number of read-only RPC probes per worker.
    #[arg(long, default_value_t = 20)]
    samples: usize,
    #[arg(long, default_value_t = 1000)]
    timeout_ms: u64,
}

#[derive(Debug, clap::Args)]
struct BenchmarkArgs {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    prompt: String,
    #[arg(long, default_value_t = 512)]
    ctx: u32,
    #[arg(long, default_value_t = 16)]
    max_tokens: u32,
    #[arg(long, default_value_t = 2)]
    threads: u32,
    #[arg(long = "worker")]
    workers: Vec<String>,
    #[arg(long)]
    spawn_workers: Option<usize>,
    #[arg(long, default_value_t = 50052)]
    base_port: u16,
    #[arg(long)]
    tensor_split: Option<String>,
    #[arg(long, default_value_t = 180)]
    timeout: u64,
    #[arg(long)]
    worker_logs: Option<PathBuf>,
    #[arg(long)]
    allow_trusted_lan: bool,
    #[arg(long)]
    allow_unverified_compute: bool,
    /// Measure exact RPC payload bytes and phase deltas through a loopback relay.
    #[arg(long)]
    measure_network: bool,
    #[arg(long)]
    skip_admission: bool,
    /// Enable the upstream tensor cache under DIR, one private subdirectory per
    /// spawned worker. Writes are not atomic and not authenticated.
    #[arg(long, value_name = "DIR")]
    cache_dir: Option<PathBuf>,
    /// Preflight-prune each worker cache to SIZE before startup (not a live quota).
    #[arg(long, value_name = "SIZE")]
    cache_max_bytes: Option<String>,
    /// Persist a private run journal under DIR for inspection and restart-safe
    /// cache cleanup.
    #[arg(long, value_name = "DIR")]
    session_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 3)]
    runs: usize,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let cancelled = Arc::new(AtomicBool::new(false));
    let handler_flag = cancelled.clone();
    if let Err(error) = ctrlc::set_handler(move || {
        handler_flag.store(true, Ordering::SeqCst);
    }) {
        eprintln!("pocketstation: warning: could not install Ctrl+C handler: {error}");
    }
    let options = cli.options(cancelled);
    let result = match cli.command {
        Command::Worker(args) => commands::worker(&options, args),
        Command::Status(args) => commands::status(&options, args),
        Command::Tunnel(args) => commands::tunnel(&options, args),
        Command::Plan(args) => commands::plan(&options, args),
        Command::Baseline(args) => commands::baseline(&options, args),
        Command::Run(args) => commands::run(&options, args),
        Command::Resident(args) => commands::resident(&options, args),
        Command::Remote(args) => commands::remote(&options, args),
        Command::LinkProbe(args) => commands::link_probe(&options, args),
        Command::Benchmark(args) => commands::benchmark(&options, args),
        Command::Cache(args) => commands::cache(&options, args),
        Command::Sessions(args) => commands::sessions(&options, args),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("pocketstation: {error}");
            ExitCode::from(error.exit_code())
        }
    }
}

#[derive(Debug)]
pub(crate) struct CommandError {
    message: String,
    code: u8,
}

impl CommandError {
    pub fn usage(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: 2,
        }
    }
    pub fn model(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: 3,
        }
    }
    pub fn backend(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: 4,
        }
    }
    pub fn evidence(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: 5,
        }
    }
    pub fn runtime(error: impl std::fmt::Display) -> Self {
        Self {
            message: error.to_string(),
            code: 6,
        }
    }
    pub fn exit_code(&self) -> u8 {
        self.code
    }
}

impl std::fmt::Display for CommandError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

pub(crate) use commands::CliOptions;

impl Cli {
    pub(crate) fn options(&self, cancelled: Arc<AtomicBool>) -> CliOptions {
        CliOptions {
            backend_dir: self.backend_dir.clone(),
            verify_backend: !self.allow_unverified_backend,
            json: self.json,
            cancelled,
        }
    }
}
