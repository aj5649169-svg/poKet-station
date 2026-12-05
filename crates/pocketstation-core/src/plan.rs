//! Memory-aware layer planning with conservative, checked arithmetic.
//!
//! A plan is a *request*, not proof of allocation. llama.cpp decides effective
//! placement from the devices it sees and the free memory each reports. The
//! `run` command reconciles backend evidence against participation rules.

use serde::Serialize;
use thiserror::Error;

use crate::gguf::ModelSummary;

pub const MAX_WORKERS: usize = 16;
pub const DEFAULT_SCRATCH_BYTES: u64 = 32 * 1024 * 1024;
pub const DEFAULT_CONTROLLER_RESERVE_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PlanError {
    #[error("at least one worker is required")]
    EmptyNodes,
    #[error("{0} workers exceed the supported maximum of {1}")]
    TooManyNodes(usize, usize),
    #[error("worker endpoint is invalid: {0}")]
    InvalidNode(String),
    #[error("worker {0} has no usable memory after reserves")]
    ZeroEligibleMemory(String),
    #[error(
        "worker {node} needs {required} bytes but only {usable} are usable ({shortfall} short)"
    )]
    InsufficientMemory {
        node: String,
        required: u64,
        usable: u64,
        shortfall: u64,
    },
    #[error("the cluster can hold {available} bytes but the model needs {required} bytes ({shortfall} short)")]
    AggregateInsufficient {
        required: u64,
        available: u64,
        shortfall: u64,
    },
    #[error("controller has {available} bytes but {reserve} bytes are reserved; reduce the reserve or free memory")]
    ControllerMemory { available: u64, reserve: u64 },
    #[error("controller needs {required} bytes for input tensors and reserve but only {available} are available")]
    ControllerWeights { available: u64, required: u64 },
    #[error("context {ctx} is outside 1..={limit} for this model")]
    InvalidContext { ctx: u64, limit: u64 },
    #[error("arithmetic overflow while computing {0}")]
    Overflow(&'static str),
    #[error("scratch reserve {scratch} exceeds usable memory {usable} on worker {node}")]
    ScratchTooLarge {
        node: String,
        scratch: u64,
        usable: u64,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct NodeBudget {
    pub endpoint: String,
    /// Point-in-time estimate supplied by the operator or measured locally.
    pub available_bytes: u64,
    pub reserve_bytes: u64,
    /// Honoured if lower than `available_bytes`.
    pub cap_bytes: Option<u64>,
}

impl NodeBudget {
    pub fn usable_bytes(&self) -> Result<u64, PlanError> {
        let mut limit = self.available_bytes;
        if let Some(cap) = self.cap_bytes {
            limit = limit.min(cap);
        }
        limit
            .checked_sub(self.reserve_bytes)
            .ok_or_else(|| PlanError::InsufficientMemory {
                node: self.endpoint.clone(),
                required: self.reserve_bytes,
                usable: limit,
                shortfall: self.reserve_bytes - limit,
            })
    }
}

#[derive(Debug, Clone)]
pub struct PlanConfig {
    pub ctx_tokens: u64,
    pub scratch_bytes_per_node: u64,
}

impl Default for PlanConfig {
    fn default() -> Self {
        Self {
            ctx_tokens: 512,
            scratch_bytes_per_node: DEFAULT_SCRATCH_BYTES,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PlanInput {
    pub model: ModelSummary,
    pub controller_available_bytes: u64,
    pub controller_reserve_bytes: u64,
    pub nodes: Vec<NodeBudget>,
    pub config: PlanConfig,
}

#[derive(Debug, Clone, Serialize)]
pub struct LayerRange {
    pub start: u32,
    pub end_exclusive: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct NodePlan {
    pub endpoint: String,
    pub usable_bytes: u64,
    pub capacity_layers: u64,
    pub assigned_layers: LayerRange,
    pub assigned_weight_bytes: u64,
    pub kv_bytes: u64,
    pub scratch_bytes: u64,
    pub total_required_bytes: u64,
    pub headroom_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub model_bytes: u64,
    pub weight_bytes: u64,
    pub block_count: u32,
    pub ctx_tokens: u64,
    pub kv_bytes_per_layer: u64,
    pub weight_bytes_per_layer: u64,
    pub total_required_bytes: u64,
    pub total_usable_bytes: u64,
    /// Input/token-embedding weights retained by the controller, as reported by
    /// upstream `dev_input` placement.
    pub controller_input_bytes: u64,
    pub output_weight_bytes: u64,
    pub requested_tensor_split: Vec<f32>,
    pub controller_available_bytes: u64,
    pub controller_reserve_bytes: u64,
    pub nodes: Vec<NodePlan>,
    pub placement_confidence: &'static str,
    pub notes: Vec<&'static str>,
}

/// Derive relative tensor-split weights from usable per-worker capacity.
///
/// Weights are proportional to each worker's capacity after `reserve_bytes`
/// and normalised so equal capacities produce `1.0` for every worker, which is
/// the same scale the operator-facing `--tensor-split` uses. This turns probed
/// free memory into a requested placement; admission and the loader's own
/// allocation evidence still decide whether that placement is safe.
pub fn auto_split(available_bytes: &[u64], reserve_bytes: u64) -> Result<Vec<f32>, PlanError> {
    if available_bytes.len() < 2 {
        return Err(PlanError::EmptyNodes);
    }
    if available_bytes.len() > MAX_WORKERS {
        return Err(PlanError::TooManyNodes(available_bytes.len(), MAX_WORKERS));
    }
    let mut usable = Vec::with_capacity(available_bytes.len());
    let mut total: u128 = 0;
    for (index, bytes) in available_bytes.iter().enumerate() {
        let value = u128::from(bytes.saturating_sub(reserve_bytes));
        if value == 0 {
            return Err(PlanError::ZeroEligibleMemory(format!(
                "index {index} ({bytes} B reported; the reserve is {reserve_bytes} B)"
            )));
        }
        total = total
            .checked_add(value)
            .ok_or(PlanError::AggregateInsufficient {
                required: u64::MAX,
                available: u64::MAX,
                shortfall: 0,
            })?;
        usable.push(value);
    }
    let workers = available_bytes.len() as f64;
    let mut weights = Vec::with_capacity(usable.len());
    for value in usable {
        let weight = (value as f64 / total as f64) * workers;
        if !weight.is_finite() || weight <= 0.0 {
            return Err(PlanError::ZeroEligibleMemory(
                "auto placement produced a non-positive weight".to_owned(),
            ));
        }
        // Keep every weight representable by the backend's float split.
        weights.push(weight as f32);
    }
    Ok(weights)
}

/// Build a contiguous-layer request proportional to each worker's usable memory.
pub fn plan(input: &PlanInput) -> Result<Plan, PlanError> {
    if input.nodes.is_empty() {
        return Err(PlanError::EmptyNodes);
    }
    if input.nodes.len() > MAX_WORKERS {
        return Err(PlanError::TooManyNodes(input.nodes.len(), MAX_WORKERS));
    }
    if input.config.ctx_tokens == 0 || input.config.ctx_tokens > input.model.context_length {
        return Err(PlanError::InvalidContext {
            ctx: input.config.ctx_tokens,
            limit: input.model.context_length,
        });
    }
    if input.controller_available_bytes < input.controller_reserve_bytes {
        return Err(PlanError::ControllerMemory {
            available: input.controller_available_bytes,
            reserve: input.controller_reserve_bytes,
        });
    }
    if input.nodes.len() > input.model.block_count as usize {
        return Err(PlanError::TooManyNodes(
            input.nodes.len(),
            input.model.block_count as usize,
        ));
    }

    let kv_bytes_per_layer = input
        .model
        .kv_bytes_per_layer(input.config.ctx_tokens)
        .map_err(|_| PlanError::Overflow("KV cache bytes"))?;
    let block_count = u64::from(input.model.block_count);
    let block_weights = if input.model.block_weight_bytes.len() == input.model.block_count as usize
    {
        input.model.block_weight_bytes.clone()
    } else {
        let average = input
            .model
            .weight_bytes
            .checked_add(block_count - 1)
            .ok_or(PlanError::Overflow("per-layer weight estimate"))?
            / block_count;
        vec![average; input.model.block_count as usize]
    };
    let block_weight_total = block_weights
        .iter()
        .try_fold(0u64, |total, bytes| total.checked_add(*bytes))
        .ok_or(PlanError::Overflow("total block weights"))?;
    let weights_per_layer = block_weight_total
        .checked_add(block_count - 1)
        .ok_or(PlanError::Overflow("per-layer weight estimate"))?
        / block_count;
    let bytes_per_layer = weights_per_layer
        .checked_add(kv_bytes_per_layer)
        .ok_or(PlanError::Overflow("per-layer memory estimate"))?;
    let controller_required = input
        .controller_reserve_bytes
        .checked_add(input.model.input_weight_bytes)
        .ok_or(PlanError::Overflow("controller input requirement"))?;
    if input.controller_available_bytes < controller_required {
        return Err(PlanError::ControllerWeights {
            available: input.controller_available_bytes,
            required: controller_required,
        });
    }
    let worker_weight_total = block_weight_total
        .checked_add(input.model.output_weight_bytes)
        .ok_or(PlanError::Overflow("worker weight total"))?;
    if bytes_per_layer == 0 {
        return Err(PlanError::Overflow("per-layer memory estimate"));
    }

    let mut usable = Vec::with_capacity(input.nodes.len());
    let mut capacity = Vec::with_capacity(input.nodes.len());
    for node in &input.nodes {
        let usable_bytes = node.usable_bytes()?;
        if usable_bytes == 0 {
            return Err(PlanError::ZeroEligibleMemory(node.endpoint.clone()));
        }
        if input.config.scratch_bytes_per_node >= usable_bytes {
            return Err(PlanError::ScratchTooLarge {
                node: node.endpoint.clone(),
                scratch: input.config.scratch_bytes_per_node,
                usable: usable_bytes,
            });
        }
        let layer_budget = usable_bytes - input.config.scratch_bytes_per_node;
        let capacity_layers = layer_budget / bytes_per_layer;
        if capacity_layers == 0 {
            return Err(PlanError::InsufficientMemory {
                node: node.endpoint.clone(),
                required: bytes_per_layer
                    .checked_add(input.config.scratch_bytes_per_node)
                    .ok_or(PlanError::Overflow("minimum node requirement"))?,
                usable: usable_bytes,
                shortfall: bytes_per_layer
                    .checked_add(input.config.scratch_bytes_per_node)
                    .ok_or(PlanError::Overflow("minimum node requirement"))?
                    .saturating_sub(usable_bytes),
            });
        }
        usable.push(usable_bytes);
        capacity.push(capacity_layers);
    }

    let total_capacity = capacity
        .iter()
        .try_fold(0u128, |total, value| total.checked_add(u128::from(*value)))
        .ok_or(PlanError::Overflow("cluster layer capacity"))?;
    let block_count_u128 = u128::from(input.model.block_count);
    if total_capacity < block_count_u128 {
        let available = total_capacity
            .checked_mul(u128::from(bytes_per_layer))
            .and_then(|v| {
                v.checked_add(
                    u128::from(input.config.scratch_bytes_per_node) * input.nodes.len() as u128,
                )
            })
            .ok_or(PlanError::Overflow("cluster capacity"))?;
        let required = u128::from(worker_weight_total)
            .checked_add(
                u128::from(kv_bytes_per_layer)
                    .checked_mul(block_count_u128)
                    .ok_or(PlanError::Overflow("cluster KV requirement"))?,
            )
            .ok_or(PlanError::Overflow("cluster requirement"))?;
        return Err(PlanError::AggregateInsufficient {
            required: u64::try_from(required)
                .map_err(|_| PlanError::Overflow("cluster requirement"))?,
            available: u64::try_from(available)
                .map_err(|_| PlanError::Overflow("cluster capacity"))?,
            shortfall: u64::try_from(required.saturating_sub(available))
                .map_err(|_| PlanError::Overflow("cluster shortfall"))?,
        });
    }

    // Largest-remainder apportionment by per-node layer capacity.
    let sum_capacity = total_capacity;
    let mut assigned = Vec::with_capacity(capacity.len());
    let mut remainders = Vec::with_capacity(capacity.len());
    let mut assigned_total = 0u128;
    for &cap in &capacity {
        let numerator = block_count_u128
            .checked_mul(u128::from(cap))
            .ok_or(PlanError::Overflow("layer apportionment"))?;
        let base = numerator / sum_capacity;
        let remainder = numerator % sum_capacity;
        let base = base.min(u128::from(cap));
        assigned.push(u32::try_from(base).map_err(|_| PlanError::Overflow("layer count"))?);
        remainders.push(remainder);
        assigned_total = assigned_total
            .checked_add(base)
            .ok_or(PlanError::Overflow("assigned layer total"))?;
    }
    let mut remaining = block_count_u128
        .checked_sub(assigned_total)
        .ok_or(PlanError::Overflow("apportionment remainder"))?;
    while remaining > 0 {
        let mut best: Option<usize> = None;
        for index in 0..capacity.len() {
            if u128::from(assigned[index]) >= u128::from(capacity[index]) {
                continue;
            }
            best = match best {
                None => Some(index),
                Some(current) => {
                    if remainders[index] > remainders[current] {
                        Some(index)
                    } else {
                        Some(current)
                    }
                }
            };
        }
        let Some(index) = best else {
            return Err(PlanError::Overflow(
                "layer apportionment exhausted capacity",
            ));
        };
        assigned[index] = assigned[index]
            .checked_add(1)
            .ok_or(PlanError::Overflow("layer count increment"))?;
        remainders[index] = 0;
        remaining -= 1;
    }

    let mut start = 0u32;
    let mut nodes = Vec::with_capacity(input.nodes.len());
    let mut total_required_bytes = 0u64;
    let mut total_usable_bytes = 0u64;
    let mut split = Vec::with_capacity(input.nodes.len());
    for (index, node) in input.nodes.iter().enumerate() {
        let layers = assigned[index];
        let end_exclusive = start
            .checked_add(layers)
            .ok_or(PlanError::Overflow("layer range"))?;
        let mut assigned_block_bytes = 0u64;
        for block in start..end_exclusive {
            assigned_block_bytes = assigned_block_bytes
                .checked_add(
                    *block_weights
                        .get(block as usize)
                        .ok_or(PlanError::Overflow("block weight index"))?,
                )
                .ok_or(PlanError::Overflow("assigned weight bytes"))?;
        }
        let assigned_weight_bytes = assigned_block_bytes
            .checked_add(if end_exclusive == input.model.block_count {
                input.model.output_weight_bytes
            } else {
                0
            })
            .ok_or(PlanError::Overflow("assigned output weights"))?;
        let kv_bytes = kv_bytes_per_layer
            .checked_mul(u64::from(layers))
            .ok_or(PlanError::Overflow("assigned KV bytes"))?;
        let total_required = input
            .config
            .scratch_bytes_per_node
            .checked_add(assigned_weight_bytes)
            .and_then(|v| v.checked_add(kv_bytes))
            .ok_or(PlanError::Overflow("node requirement"))?;
        if total_required > usable[index] {
            return Err(PlanError::InsufficientMemory {
                node: node.endpoint.clone(),
                required: total_required,
                usable: usable[index],
                shortfall: total_required - usable[index],
            });
        }
        total_required_bytes = total_required_bytes
            .checked_add(total_required)
            .ok_or(PlanError::Overflow("cluster requirement total"))?;
        total_usable_bytes = total_usable_bytes
            .checked_add(usable[index])
            .ok_or(PlanError::Overflow("cluster usable total"))?;
        split.push(layers as f32 / input.model.block_count as f32);
        nodes.push(NodePlan {
            endpoint: node.endpoint.clone(),
            usable_bytes: usable[index],
            capacity_layers: capacity[index],
            assigned_layers: LayerRange {
                start,
                end_exclusive,
            },
            assigned_weight_bytes,
            kv_bytes,
            scratch_bytes: input.config.scratch_bytes_per_node,
            total_required_bytes: total_required,
            headroom_bytes: usable[index] - total_required,
        });
        start = end_exclusive;
    }
    if start != input.model.block_count {
        return Err(PlanError::Overflow(
            "layer assignment did not cover the model",
        ));
    }

    Ok(Plan {
        model_bytes: input.model.file_bytes,
        weight_bytes: input.model.weight_bytes,
        block_count: input.model.block_count,
        ctx_tokens: input.config.ctx_tokens,
        kv_bytes_per_layer,
        weight_bytes_per_layer: weights_per_layer,
        total_required_bytes,
        total_usable_bytes,
        controller_input_bytes: input.model.input_weight_bytes,
        output_weight_bytes: input.model.output_weight_bytes,
        requested_tensor_split: split,
        controller_available_bytes: input.controller_available_bytes,
        controller_reserve_bytes: input.controller_reserve_bytes,
        nodes,
        placement_confidence: "estimated_request",
        notes: vec![
            "Capacity is a point-in-time estimate after reserves and caps; it is not installed RAM.",
            "Layer ranges are a request. llama.cpp chooses effective placement from worker-reported free memory.",
            "Input/token-embedding weights are assigned to the controller because upstream keeps the input layer on the CPU; output tensors are assigned to the final worker bucket.",
            "A plan is not evidence of allocation. The run command requires backend allocation and compute evidence.",
            "FP16 KV cache is assumed; quantized or sliding-window KV caches are not modelled.",
        ],
    })
}

#[cfg(test)]
mod auto_split_tests {
    use super::*;

    const RESERVE: u64 = 128 * 1024 * 1024;

    #[test]
    fn equal_capacities_give_equal_weights() {
        let weights = auto_split(&[4 << 30, 4 << 30], RESERVE).expect("split");
        assert_eq!(weights.len(), 2);
        for weight in &weights {
            assert!((weight - 1.0).abs() < 1e-4, "unexpected weight {weight}");
        }
    }

    #[test]
    fn weights_are_proportional_to_usable_capacity() {
        let weights = auto_split(&[6 << 30, 2 << 30], RESERVE).expect("split");
        assert!(weights[0] > weights[1]);
        let total: f32 = weights.iter().sum();
        assert!(
            (total - 2.0).abs() < 1e-4,
            "weights not normalised: {total}"
        );
        let ratio = weights[0] / weights[1];
        let expected = (6u64 << 30).saturating_sub(RESERVE) as f32
            / (2u64 << 30).saturating_sub(RESERVE) as f32;
        assert!(
            (ratio - expected).abs() < 0.01,
            "unexpected ratio {ratio}, expected {expected}"
        );
    }

    #[test]
    fn capacity_at_or_below_the_reserve_is_refused() {
        assert!(auto_split(&[RESERVE, 4 << 30], RESERVE).is_err());
        assert!(auto_split(&[0, 4 << 30], RESERVE).is_err());
    }

    #[test]
    fn worker_count_bounds_are_enforced() {
        assert!(auto_split(&[4 << 30], RESERVE).is_err());
        let too_many = vec![4u64 << 30; MAX_WORKERS + 1];
        assert!(auto_split(&too_many, RESERVE).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{PrecisionSummary, WeightPrecision};

    fn model() -> ModelSummary {
        ModelSummary {
            architecture: "llama".into(),
            name: Some("test".into()),
            block_count: 4,
            embedding_length: 64,
            head_count: 4,
            head_count_kv: 2,
            head_dim: 16,
            context_length: 512,
            rope_dimension_count: Some(16),
            file_type: Some(1),
            tensor_count: 20,
            weight_bytes: 4 * 1024 * 1024,
            block_weight_bytes: vec![896 * 1024; 4],
            input_weight_bytes: 256 * 1024,
            output_weight_bytes: 256 * 1024,
            file_bytes: 4 * 1024 * 1024,
            precision: PrecisionSummary {
                f32_tensors: 0,
                f16_tensors: 20,
                quantized_tensors: 0,
                other_tensors: 0,
                dominant: WeightPrecision::F16,
                note: "test",
            },
        }
    }

    fn node(id: &str, bytes: u64) -> NodeBudget {
        NodeBudget {
            endpoint: id.into(),
            available_bytes: bytes,
            reserve_bytes: 0,
            cap_bytes: None,
        }
    }

    fn config() -> PlanConfig {
        PlanConfig {
            ctx_tokens: 128,
            scratch_bytes_per_node: 0,
        }
    }

    #[test]
    fn splits_four_layers_across_two_equal_workers() {
        let input = PlanInput {
            model: model(),
            controller_available_bytes: 1 << 30,
            controller_reserve_bytes: 0,
            nodes: vec![node("a:1", 16 << 20), node("b:2", 16 << 20)],
            config: config(),
        };
        let result = plan(&input).unwrap();
        assert_eq!(result.nodes[0].assigned_layers.start, 0);
        assert_eq!(result.nodes[0].assigned_layers.end_exclusive, 2);
        assert_eq!(result.nodes[1].assigned_layers.start, 2);
        assert_eq!(result.nodes[1].assigned_layers.end_exclusive, 4);
        assert_eq!(result.requested_tensor_split, vec![0.5, 0.5]);
    }

    #[test]
    fn uses_three_workers_and_covers_every_layer() {
        let input = PlanInput {
            model: model(),
            controller_available_bytes: 1 << 30,
            controller_reserve_bytes: 0,
            nodes: vec![
                node("a:1", 16 << 20),
                node("b:2", 16 << 20),
                node("c:3", 16 << 20),
            ],
            config: config(),
        };
        let result = plan(&input).unwrap();
        let total: u32 = result
            .nodes
            .iter()
            .map(|n| n.assigned_layers.end_exclusive - n.assigned_layers.start)
            .sum();
        assert_eq!(total, 4);
        assert!(result
            .nodes
            .iter()
            .all(|n| n.assigned_layers.end_exclusive > 0));
        assert_eq!(result.nodes[2].assigned_layers.end_exclusive, 4);
    }

    #[test]
    fn uses_four_workers_for_four_layers() {
        let input = PlanInput {
            model: model(),
            controller_available_bytes: 1 << 30,
            controller_reserve_bytes: 0,
            nodes: vec![
                node("a:1", 16 << 20),
                node("b:2", 16 << 20),
                node("c:3", 16 << 20),
                node("d:4", 16 << 20),
            ],
            config: config(),
        };
        let result = plan(&input).unwrap();
        assert!(result
            .nodes
            .iter()
            .all(|n| n.assigned_layers.end_exclusive - n.assigned_layers.start == 1));
    }

    #[test]
    fn rejects_cluster_that_cannot_hold_the_model() {
        let input = PlanInput {
            model: model(),
            controller_available_bytes: 1 << 30,
            controller_reserve_bytes: 0,
            nodes: vec![node("a:1", 1 << 20), node("b:2", 1 << 20)],
            config: config(),
        };
        assert!(matches!(
            plan(&input),
            Err(PlanError::AggregateInsufficient { .. })
        ));
    }

    #[test]
    fn rejects_zero_eligible_memory() {
        let input = PlanInput {
            model: model(),
            controller_available_bytes: 1 << 30,
            controller_reserve_bytes: 0,
            nodes: vec![
                NodeBudget {
                    endpoint: "a:1".into(),
                    available_bytes: 1024,
                    reserve_bytes: 2048,
                    cap_bytes: None,
                },
                node("b:2", 16 << 20),
            ],
            config: config(),
        };
        assert!(matches!(
            plan(&input),
            Err(PlanError::InsufficientMemory { .. })
        ));
    }

    #[test]
    fn rejects_overflowing_weight_estimate() {
        let mut huge = model();
        huge.weight_bytes = u64::MAX;
        huge.block_weight_bytes = vec![u64::MAX; 4];
        huge.input_weight_bytes = 0;
        huge.output_weight_bytes = 0;
        let input = PlanInput {
            model: huge,
            controller_available_bytes: 1 << 30,
            controller_reserve_bytes: 0,
            nodes: vec![node("a:1", u64::MAX), node("b:2", u64::MAX)],
            config: config(),
        };
        assert!(matches!(plan(&input), Err(PlanError::Overflow(_))));
    }

    #[test]
    fn rejects_context_larger_than_model_limit() {
        let input = PlanInput {
            model: model(),
            controller_available_bytes: 1 << 30,
            controller_reserve_bytes: 0,
            nodes: vec![node("a:1", 16 << 20), node("b:2", 16 << 20)],
            config: PlanConfig {
                ctx_tokens: 513,
                scratch_bytes_per_node: 0,
            },
        };
        assert!(matches!(
            plan(&input),
            Err(PlanError::InvalidContext { .. })
        ));
    }

    #[test]
    fn uses_exact_block_weights_and_keeps_input_on_controller() {
        let mut model = model();
        model.block_weight_bytes = vec![1 << 20, 1 << 20, 1 << 20, 5 << 20];
        model.input_weight_bytes = 2 << 20;
        model.output_weight_bytes = 1 << 20;
        model.weight_bytes = 10 << 20;
        let input = PlanInput {
            model,
            controller_available_bytes: 8 << 20,
            controller_reserve_bytes: 0,
            nodes: vec![node("a:1", 8 << 20), node("b:2", 8 << 20)],
            config: config(),
        };
        let result = plan(&input).unwrap();
        assert_eq!(result.controller_input_bytes, 2 << 20);
        assert_eq!(result.nodes[0].assigned_weight_bytes, 2 << 20);
        assert_eq!(result.nodes[1].assigned_weight_bytes, 7 << 20);
    }

    #[test]
    fn rejects_controller_without_input_tensor_memory() {
        let input = PlanInput {
            model: model(),
            controller_available_bytes: 64 << 10,
            controller_reserve_bytes: 0,
            nodes: vec![node("a:1", 16 << 20), node("b:2", 16 << 20)],
            config: config(),
        };
        assert!(matches!(
            plan(&input),
            Err(PlanError::ControllerWeights { .. })
        ));
    }

    #[test]
    fn honors_caps_heterogeneous_capacity() {
        let input = PlanInput {
            model: model(),
            controller_available_bytes: 1 << 30,
            controller_reserve_bytes: 0,
            nodes: vec![
                NodeBudget {
                    endpoint: "big:1".into(),
                    available_bytes: 64 << 20,
                    reserve_bytes: 0,
                    cap_bytes: Some(32 << 20),
                },
                node("small:2", 8 << 20),
            ],
            config: config(),
        };
        let result = plan(&input).unwrap();
        let layer_count = |index: usize| {
            result.nodes[index].assigned_layers.end_exclusive
                - result.nodes[index].assigned_layers.start
        };
        assert!(layer_count(0) > layer_count(1));
        assert_eq!(layer_count(0) + layer_count(1), 4);
    }
}
