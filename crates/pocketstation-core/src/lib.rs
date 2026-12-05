//! Backend-independent Pocket Station logic: GGUF metadata, memory planning,
//! endpoint validation and evidence parsing. This crate performs no inference.

pub mod endpoint;
pub mod gguf;
pub mod latency;
pub mod metrics;
pub mod plan;

pub use endpoint::{Endpoint, EndpointError};
pub use gguf::{GgufError, GgufModel, ModelSummary, PrecisionSummary, TensorInfo, Value};
pub use metrics::{parse_backend_evidence, BackendEvidence};
pub use plan::{NodeBudget, NodePlan, Plan, PlanConfig, PlanError, PlanInput};
