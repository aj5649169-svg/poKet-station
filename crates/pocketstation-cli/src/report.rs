//! Serializable evidence reports. No prompt text is stored in reports.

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
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub decode_ms: f64,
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
        let decode_tokens_per_second = if decode_us > 0 {
            metric.output_tokens as f64 * 1_000_000.0 / decode_us as f64
        } else {
            0.0
        };
        Self {
            ttft_ms: metric.ttft_us as f64 / 1000.0,
            total_ms: metric.total_us as f64 / 1000.0,
            decode_ms: decode_us as f64 / 1000.0,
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
pub struct WorkerReport {
    pub endpoint: String,
    /// Model buffer bytes reported by the backend loader for this endpoint.
    pub allocated_bytes: u64,
    /// `None` when the controller did not have the worker's log.
    pub graph_compute_messages: Option<usize>,
    pub cpu_time_ms: Option<u64>,
    pub log_path: Option<String>,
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
    pub mode: String,
    pub model: ModelReport,
    pub prompt: PromptReport,
    pub ctx: u32,
    pub max_tokens: u32,
    pub output: OutputReport,
    pub metrics: MetricReport,
    pub evidence: BackendEvidence,
    pub workers: Vec<WorkerReport>,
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
