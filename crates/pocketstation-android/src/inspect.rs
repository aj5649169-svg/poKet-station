//! GGUF inspection and capacity-aware planning for the Android controller.
//!
//! This is the same metadata parser, memory model and admission planner the CLI
//! uses (`pocketstation_core::gguf` and `pocketstation_core::plan`); the SDK
//! only formats the result for the JNI bridge. A plan remains a request, not
//! proof of placement: effective allocation is read back from the backend log
//! after loading.

use std::path::Path;

use pocketstation_core::gguf::{GgufModel, ModelSummary, WeightPrecision};
use pocketstation_core::plan::{
    plan, NodeBudget, PlanConfig, PlanError, PlanInput, DEFAULT_CONTROLLER_RESERVE_BYTES,
    DEFAULT_SCRATCH_BYTES,
};

use crate::events::sanitize;

pub const MAX_PATH_BYTES: usize = 4096;

#[derive(Debug, Clone)]
pub struct ModelReport {
    pub file_bytes: u64,
    pub weight_bytes: u64,
    pub tensor_count: usize,
    pub block_count: u32,
    pub context_length: u64,
    pub kv_bytes_per_layer: u64,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub precision: &'static str,
    pub architecture: String,
    pub summary: ModelSummary,
}

fn precision_name(precision: &WeightPrecision) -> &'static str {
    match precision {
        WeightPrecision::F32 => "f32",
        WeightPrecision::F16 => "f16",
        WeightPrecision::Mixed => "mixed",
        WeightPrecision::Quantized => "quantized",
        WeightPrecision::Other => "other",
    }
}

/// Parse a GGUF file and compute the model facts the SDK reports. The parser
/// is bounded and rejects duplicate keys, unaligned tensors and malformed
/// metadata; this function only adds path validation.
pub fn inspect_model(path: &str, ctx: u64) -> Result<ModelReport, String> {
    validate_path(path)?;
    if ctx == 0 {
        return Err("context size is required".to_owned());
    }
    let model = GgufModel::from_path(Path::new(path)).map_err(|error| error.to_string())?;
    let summary = model.summary().map_err(|error| error.to_string())?;
    let kv_bytes_per_layer = summary
        .kv_bytes_per_layer(ctx)
        .map_err(|error| error.to_string())?;
    let architecture = sanitize(&summary.architecture);
    Ok(ModelReport {
        file_bytes: summary.file_bytes,
        weight_bytes: summary.weight_bytes,
        tensor_count: summary.tensor_count,
        block_count: summary.block_count,
        context_length: summary.context_length,
        kv_bytes_per_layer,
        input_bytes: summary.input_weight_bytes,
        output_bytes: summary.output_weight_bytes,
        precision: precision_name(&summary.precision.dominant),
        architecture,
        summary,
    })
}

fn validate_path(path: &str) -> Result<(), String> {
    if path.is_empty() {
        return Err("model path is empty".to_owned());
    }
    if path.len() > MAX_PATH_BYTES {
        return Err(format!("model path exceeds {MAX_PATH_BYTES} bytes"));
    }
    if !path.starts_with('/') {
        return Err("model path must be absolute".to_owned());
    }
    Ok(())
}

impl ModelReport {
    pub fn encode(&self) -> String {
        format!(
            "ok=1;bytes={};weight_bytes={};tensors={};blocks={};ctx_train={};kv_per_layer={};\
             input_bytes={};output_bytes={};precision={};arch={}",
            self.file_bytes,
            self.weight_bytes,
            self.tensor_count,
            self.block_count,
            self.context_length,
            self.kv_bytes_per_layer,
            self.input_bytes,
            self.output_bytes,
            self.precision,
            self.architecture,
        )
    }
}

#[derive(Debug, Clone)]
pub struct PlannedWorker {
    pub free_bytes: u64,
    pub cap_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct WorkerPlan {
    pub split: Vec<f32>,
    pub required_bytes: u64,
    pub usable_bytes: u64,
    pub controller_available_bytes: u64,
    pub controller_required_bytes: u64,
    /// `(assigned layer range, requirement, usable)` per worker.
    pub nodes: Vec<(String, u64, u64)>,
}

/// Plan contiguous layer ranges from probed free memory and an explicit
/// per-worker budget. `controller_available` of 0 means "read the current
/// MemAvailable from procfs"; it is an observation, not a promise.
pub fn plan_workers(
    summary: &ModelSummary,
    ctx: u64,
    controller_available: u64,
    workers: &[PlannedWorker],
) -> Result<WorkerPlan, PlanError> {
    if workers.is_empty() {
        return Err(PlanError::EmptyNodes);
    }
    let controller_available_bytes = if controller_available > 0 {
        controller_available
    } else {
        pocketstation_backend::hostinfo::memory_info()
            .map(|info| info.available_bytes)
            .unwrap_or(0)
    };
    let nodes: Vec<NodeBudget> = workers
        .iter()
        .enumerate()
        .map(|(index, worker)| NodeBudget {
            endpoint: format!("worker{index}"),
            available_bytes: worker.free_bytes,
            reserve_bytes: DEFAULT_SCRATCH_BYTES,
            cap_bytes: if worker.cap_bytes > 0 {
                Some(worker.cap_bytes)
            } else {
                None
            },
        })
        .collect();
    let plan = plan(&PlanInput {
        model: summary.clone(),
        controller_available_bytes,
        controller_reserve_bytes: DEFAULT_CONTROLLER_RESERVE_BYTES,
        nodes,
        config: PlanConfig {
            ctx_tokens: ctx,
            scratch_bytes_per_node: DEFAULT_SCRATCH_BYTES,
        },
    })?;
    let controller_required_bytes = plan
        .controller_reserve_bytes
        .saturating_add(plan.controller_input_bytes);
    Ok(WorkerPlan {
        split: plan.requested_tensor_split.clone(),
        required_bytes: plan.total_required_bytes,
        usable_bytes: plan.total_usable_bytes,
        controller_available_bytes: plan.controller_available_bytes,
        controller_required_bytes,
        nodes: plan
            .nodes
            .iter()
            .map(|node| {
                (
                    format!(
                        "{}:{}..{}",
                        node.endpoint,
                        node.assigned_layers.start,
                        node.assigned_layers.end_exclusive
                    ),
                    node.total_required_bytes,
                    node.usable_bytes,
                )
            })
            .collect(),
    })
}

impl WorkerPlan {
    pub fn encode(&self) -> String {
        let split = self
            .split
            .iter()
            .map(|value| format!("{value:.6}"))
            .collect::<Vec<_>>()
            .join(",");
        let nodes = self
            .nodes
            .iter()
            .map(|(range, required, usable)| format!("{range}:{required}/{usable}"))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "ok=1;split={split};required={};usable={};controller_available={};\
             controller_required={};nodes={nodes}",
            self.required_bytes,
            self.usable_bytes,
            self.controller_available_bytes,
            self.controller_required_bytes,
        )
    }
}

/// Inspect a model and plan workers in one call, keeping the bridge small.
pub fn inspect_and_plan(
    path: &str,
    ctx: u64,
    controller_available: u64,
    workers: &[PlannedWorker],
) -> Result<(ModelReport, WorkerPlan), String> {
    let report = inspect_model(path, ctx)?;
    if ctx > report.context_length {
        return Err(format!(
            "context {ctx} exceeds the model's trained context {}",
            report.context_length
        ));
    }
    let worker_plan = plan_workers(&report.summary, ctx, controller_available, workers)
        .map_err(|error| error.to_string())?;
    Ok((report, worker_plan))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pocketstation_core::gguf::{PrecisionSummary, WeightPrecision};

    fn summary(blocks: u32) -> ModelSummary {
        let block = 16 * 1024 * 1024;
        ModelSummary {
            architecture: "llama".to_owned(),
            name: Some("test".to_owned()),
            block_count: blocks,
            embedding_length: 512,
            head_count: 8,
            head_count_kv: 8,
            head_dim: 64,
            context_length: 2048,
            rope_dimension_count: None,
            file_type: None,
            tensor_count: blocks as usize + 2,
            weight_bytes: block * u64::from(blocks) + 2 * 1024 * 1024,
            block_weight_bytes: vec![block; blocks as usize],
            input_weight_bytes: 1024 * 1024,
            output_weight_bytes: 1024 * 1024,
            file_bytes: block * u64::from(blocks) + 2 * 1024 * 1024,
            precision: PrecisionSummary {
                f32_tensors: 0,
                f16_tensors: 0,
                quantized_tensors: 0,
                other_tensors: 0,
                dominant: WeightPrecision::F16,
                note: "test",
            },
        }
    }

    #[test]
    fn equal_workers_get_equal_layer_split() {
        let model = summary(8);
        let workers = vec![
            PlannedWorker {
                free_bytes: 4 << 30,
                cap_bytes: 2 << 30,
            },
            PlannedWorker {
                free_bytes: 4 << 30,
                cap_bytes: 2 << 30,
            },
        ];
        let plan = plan_workers(&model, 512, 4 << 30, &workers).expect("plan");
        assert_eq!(plan.split.len(), 2);
        assert!((plan.split[0] - plan.split[1]).abs() < 1e-5);
        assert!(plan.required_bytes > 0);
        assert_eq!(plan.nodes.len(), 2);
    }

    #[test]
    fn refuses_a_cluster_that_cannot_hold_the_layers() {
        let model = summary(8);
        let workers = vec![PlannedWorker {
            free_bytes: 40 * 1024 * 1024,
            cap_bytes: 32 * 1024 * 1024,
        }];
        let error = plan_workers(&model, 512, 4 << 30, &workers).expect_err("must reject");
        let message = error.to_string();
        assert!(
            message.contains("usable") || message.contains("needs"),
            "unexpected message {message}"
        );
    }

    #[test]
    fn refuses_more_workers_than_blocks() {
        let model = summary(1);
        let workers = vec![
            PlannedWorker {
                free_bytes: 4 << 30,
                cap_bytes: 2 << 30,
            },
            PlannedWorker {
                free_bytes: 4 << 30,
                cap_bytes: 2 << 30,
            },
        ];
        let error = plan_workers(&model, 64, 4 << 30, &workers).expect_err("must reject");
        assert!(error.to_string().contains("exceed"), "{error}");
    }

    #[test]
    fn rejects_relative_and_oversized_paths() {
        assert!(inspect_model("model.gguf", 128).is_err());
        assert!(inspect_model("", 128).is_err());
        let long = format!("/{}", "a".repeat(MAX_PATH_BYTES));
        assert!(inspect_model(&long, 128).is_err());
        // A valid absolute path that does not exist must fail cleanly rather
        // than panicking or inventing metadata.
        assert!(inspect_model("/nonexistent/pocketstation-test.gguf", 128).is_err());
    }
}
