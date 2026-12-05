//! Serializable evidence reports. No prompt text is stored in reports.

use pocketstation_backend::RpcCapabilities;
use pocketstation_core::{BackendEvidence, ModelSummary};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct ModelReport {
    pub sha256: String,
    pub bytes: u64,
    pub architecture: String,
    pub block_count: u32,
    pub embedding_length: u64,
    pub head_count: u64,
    pub head_count_kv: u64,
    pub context_length: u64,
    pub weight_bytes: u64,
    pub input_weight_bytes: u64,
    pub output_weight_bytes: u64,
    pub block_weight_bytes: Vec<u64>,
    pub precision: String,
    pub tensor_count: usize,
}

impl ModelReport {
    pub fn from_summary(summary: &ModelSummary, sha256: String) -> Self {
        Self {
            sha256,
            bytes: summary.file_bytes,
            architecture: summary.architecture.clone(),
            block_count: summary.block_count,
            embedding_length: summary.embedding_length,
            head_count: summary.head_count,
            head_count_kv: summary.head_count_kv,
            context_length: summary.context_length,
            weight_bytes: summary.weight_bytes,
            input_weight_bytes: summary.input_weight_bytes,
            output_weight_bytes: summary.output_weight_bytes,
            block_weight_bytes: summary.block_weight_bytes.clone(),
            precision: format!("{:?}", summary.precision.dominant),
            tensor_count: summary.tensor_count,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PromptReport {
    pub bytes: usize,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct OutputReport {
    pub bytes: usize,
    pub sha256: String,
    pub escaped: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct MetricReport {
    pub session_id: String,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub decode_ms: f64,
    /// Prompt evaluation wall time; `None` when the executor did not report it.
    pub prefill_ms: Option<f64>,
    pub prompt_tokens: u32,
    pub output_tokens: u32,
    pub decode_tokens_per_second: f64,
    pub backend: String,
    pub backend_pin: String,
    pub model_size_bytes: u64,
    pub model_params: u64,
}

impl MetricReport {
    pub fn new(metric: &pocketstation_backend::ExecutorMetric) -> Self {
        let decode_us = metric.total_us.saturating_sub(metric.ttft_us);
        // TTFT covers the first generated token, so only the remaining tokens
        // belong to the decode interval.
        let decoded_after_first = metric.output_tokens.saturating_sub(1);
        let decode_tokens_per_second = if decode_us > 0 && decoded_after_first > 0 {
            f64::from(decoded_after_first) * 1_000_000.0 / decode_us as f64
        } else {
            0.0
        };
        Self {
            session_id: metric.session_id.clone(),
            ttft_ms: metric.ttft_us as f64 / 1000.0,
            total_ms: metric.total_us as f64 / 1000.0,
            decode_ms: decode_us as f64 / 1000.0,
            prefill_ms: metric.prompt_eval_us.map(|us| us as f64 / 1000.0),
            prompt_tokens: metric.prompt_tokens,
            output_tokens: metric.output_tokens,
            decode_tokens_per_second,
            backend: metric.backend.clone(),
            backend_pin: metric.backend_pin.clone(),
            model_size_bytes: metric.model_size_bytes,
            model_params: metric.model_params,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct NetworkPhaseReport {
    pub phase: String,
    pub duration_ms: f64,
    pub tx_bytes: u64,
    pub rx_bytes: u64,
    pub total_bytes: u64,
    /// Application-payload rate through the loopback measurement proxy.
    pub tx_bytes_per_second: f64,
    pub rx_bytes_per_second: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkerNetworkReport {
    /// Endpoint the pinned executor registered (loopback measurement proxy).
    pub proxy_endpoint: String,
    pub tx_bytes: u64,
    pub rx_bytes: u64,
    pub total_bytes: u64,
    pub connections: u64,
    pub connect_ms: f64,
    pub errors: u64,
    /// Duration of the native RPC registration/HELLO call for this worker.
    pub rpc_setup_ms: Option<f64>,
    pub phases: Vec<NetworkPhaseReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkerReport {
    pub endpoint: String,
    /// Read-only HELLO/device-memory probe taken before model loading.
    pub capability: Option<RpcCapabilities>,
    /// Loopback proxy endpoint used only when network measurement is enabled.
    pub rpc_endpoint: Option<String>,
    /// Exact byte counts from the loopback relay, including phase deltas.
    pub network: Option<WorkerNetworkReport>,
    /// Admission upper bound for this worker's shard, when admission ran.
    pub planned_bytes: Option<u64>,
    /// Model buffer bytes reported by the backend loader for this endpoint.
    /// This is the effective allocation, which may differ from the request.
    pub allocated_bytes: u64,
    /// `None` when the controller did not have the worker's log.
    pub graph_compute_messages: Option<usize>,
    pub cpu_time_ms: Option<u64>,
    /// Resident set of the worker process, observed before termination.
    pub rss_bytes: Option<u64>,
    pub log_path: Option<String>,
    /// Private per-worker cache root, when the controller manages one.
    pub cache_root: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdmissionWorkerReport {
    pub endpoint: String,
    /// Point-in-time free memory reported by the read-only RPC probe.
    pub free_bytes: u64,
    /// Conservative upper bound for this worker's shard plus reserves.
    pub required_bytes: u64,
    pub headroom_bytes: u64,
    pub fits: bool,
}

/// Controller-side admission decision. This is a preflight comparison against
/// probed free memory, not proof that the backend allocated the same amount.
#[derive(Debug, Clone, Serialize)]
pub struct AdmissionReport {
    pub enforced: bool,
    pub skipped_by_flag: bool,
    pub controller_memory_probed: bool,
    pub controller_available_bytes: Option<u64>,
    pub controller_required_bytes: u64,
    pub worker_reserve_bytes: u64,
    pub scratch_bytes: u64,
    pub workers: Vec<AdmissionWorkerReport>,
    pub notes: Vec<String>,
}

impl AdmissionReport {
    pub fn not_enforced(reason: &str) -> Self {
        Self {
            enforced: false,
            skipped_by_flag: false,
            controller_memory_probed: false,
            controller_available_bytes: None,
            controller_required_bytes: 0,
            worker_reserve_bytes: 0,
            scratch_bytes: 0,
            workers: Vec::new(),
            notes: vec![reason.to_owned()],
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct VerificationReport {
    pub status: String,
    pub distributed_allocation_verified: bool,
    pub distributed_compute_verified: bool,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RunReport {
    pub schema: u32,
    /// Identity for this controller invocation, echoed by the executor metric.
    pub session_id: String,
    /// Controller procfs start time, paired with the PID for local identity.
    pub controller_start_ticks: Option<u64>,
    pub mode: String,
    pub model: ModelReport,
    pub prompt: PromptReport,
    pub ctx: u32,
    pub max_tokens: u32,
    /// True only when every distributed connection went through the byte relay
    /// and phase-synchronized native markers.
    pub network_measurement: bool,
    /// Split requested from the controller; effective placement is reported
    /// per worker through backend allocation evidence.
    pub requested_tensor_split: Vec<f32>,
    /// Controller RSS observed while building the report after inference.
    pub controller_rss_bytes: Option<u64>,
    pub output: OutputReport,
    pub metrics: MetricReport,
    pub evidence: BackendEvidence,
    /// Preflight admission against probed worker memory for the executed split.
    pub admission: AdmissionReport,
    pub workers: Vec<WorkerReport>,
    pub verification: VerificationReport,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResidentLoadReport {
    /// Line protocol version negotiated in READY.
    pub protocol: u32,
    pub backend: String,
    /// Pinned backend revision the executor was built against.
    pub backend_pin: String,
    /// One native Engine per executor process; READY proves a single load.
    pub model_loads: u32,
    pub context_loads: u32,
    /// Model bytes the executor reports loading once for the whole session.
    pub model_bytes: u64,
    pub params: u64,
    pub model_load_ms: f64,
    /// Relay payload per worker observed between process start and READY.
    pub worker_tx_bytes: Vec<u64>,
    pub worker_rx_bytes: Vec<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResidentRequestReport {
    pub index: usize,
    pub request_id: String,
    pub prompt_bytes: usize,
    pub prompt_sha256: String,
    pub output_bytes: usize,
    pub output_sha256: String,
    pub output_escaped: String,
    pub prompt_tokens: u32,
    pub output_tokens: u32,
    /// Longest common token-ID prefix found against the evaluated history.
    pub matched_prefix_tokens: u32,
    /// Prompt tokens kept from KV memory instead of being submitted again.
    pub reused_prefix_tokens: u32,
    /// Prompt tokens submitted to the backend for this request.
    pub evaluated_prompt_tokens: u32,
    /// Fixed executor identifier: independent, cold_start, partial_hit,
    /// full_hit_replay, no_prefix, rollback_failed or encoder_decoder.
    pub reuse_reason: String,
    /// Wall time of the prompt evaluation call, separate from TTFT.
    pub prefill_ms: f64,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub decode_tokens_per_second: f64,
    /// Relay payload per worker for this request only.
    pub worker_tx_bytes: Vec<u64>,
    pub worker_rx_bytes: Vec<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResidentReuseReport {
    /// `--reuse-prefix` was requested for this session.
    pub requested: bool,
    /// READY negotiated the reuse path.
    pub active: bool,
    /// Why reuse is not active although it was requested.
    pub fallback_reason: Option<String>,
    pub prompt_tokens: u64,
    pub matched_prefix_tokens: u64,
    pub reused_prefix_tokens: u64,
    pub evaluated_prompt_tokens: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResidentReport {
    pub schema: u32,
    pub session_id: String,
    pub mode: String,
    pub model: ModelReport,
    pub ctx: u32,
    pub threads: u32,
    pub max_tokens: u32,
    pub network_measurement: bool,
    pub requested_tensor_split: Vec<f32>,
    pub admission: AdmissionReport,
    /// Evidence that the model and context were created once for the session.
    pub resident: ResidentLoadReport,
    /// Token-prefix reuse negotiation and per-session totals.
    pub reuse: ResidentReuseReport,
    pub workers: Vec<WorkerReport>,
    pub requests: Vec<ResidentRequestReport>,
    pub verification: VerificationReport,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkReport {
    pub schema: u32,
    pub runs: usize,
    pub model: ModelReport,
    pub prompt: PromptReport,
    pub outputs_identical: bool,
    pub median_ttft_ms: f64,
    pub median_decode_tokens_per_second: f64,
    pub per_run: Vec<MetricReport>,
    pub verification: VerificationReport,
}

#[cfg(test)]
mod tests {
    use super::*;
    use pocketstation_backend::ExecutorMetric;

    fn metric(ttft_us: u64, total_us: u64, output_tokens: u32) -> ExecutorMetric {
        ExecutorMetric {
            schema: 2,
            session_id: "test".to_owned(),
            backend: "llama.cpp".to_owned(),
            backend_pin: "test".to_owned(),
            ttft_us,
            total_us,
            prompt_eval_us: Some(7_000),
            prompt_tokens: 4,
            output_tokens,
            ctx: 64,
            max_tokens: 8,
            model_size_bytes: 1,
            model_params: 1,
        }
    }

    #[test]
    fn decode_rate_excludes_the_first_token() {
        // 5 generated tokens, first arrives at 10 ms, total 30 ms: four
        // tokens were decoded during the 20 ms decode interval.
        let report = MetricReport::new(&metric(10_000, 30_000, 5));
        assert!((report.decode_tokens_per_second - 200.0).abs() < 1e-9);
    }

    #[test]
    fn decode_rate_is_zero_for_a_single_token() {
        let report = MetricReport::new(&metric(10_000, 10_000, 1));
        assert_eq!(report.decode_tokens_per_second, 0.0);
    }

    #[test]
    fn prefill_is_reported_only_when_the_executor_measured_it() {
        let mut metric = metric(10_000, 30_000, 5);
        assert_eq!(MetricReport::new(&metric).prefill_ms, Some(7.0));
        metric.prompt_eval_us = None;
        assert_eq!(MetricReport::new(&metric).prefill_ms, None);
    }
}
