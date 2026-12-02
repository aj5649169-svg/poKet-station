//! Parse llama.cpp backend logs into allocation and placement evidence.
//!
//! Only lines emitted by the pinned backend are interpreted. A missing metric
//! stays absent; it is never synthesised.

use std::collections::BTreeMap;

use serde::Serialize;

#[derive(Debug, Clone, Default, Serialize)]
pub struct BackendEvidence {
    /// Device name -> sum of reported model buffer bytes.
    pub model_buffers: BTreeMap<String, u64>,
    /// Device name -> number of layers the loader reported assigning there.
    pub assigned_layers: BTreeMap<String, usize>,
    /// Loader offload summaries, bounded for report size.
    pub offload_summaries: Vec<String>,
}

impl BackendEvidence {
    pub fn rpc_devices(&self) -> impl Iterator<Item = (&String, &u64)> {
        self.model_buffers
            .iter()
            .filter(|(device, _)| is_rpc_device(device))
    }

    pub fn rpc_devices_with_allocation(&self) -> usize {
        self.rpc_devices().filter(|(_, bytes)| **bytes > 0).count()
    }

    pub fn rpc_devices_with_layers(&self) -> usize {
        self.assigned_layers
            .iter()
            .filter(|(device, layers)| is_rpc_device(device) && **layers > 0)
            .count()
    }

    pub fn total_reported_allocation(&self) -> u64 {
        self.model_buffers.values().copied().sum()
    }
}

pub fn is_rpc_device(name: &str) -> bool {
    name.starts_with("RPC")
}

pub fn parse_backend_evidence(log: &str) -> BackendEvidence {
    let mut evidence = BackendEvidence::default();
    for line in log.lines() {
        if let Some(position) = line.find(" model buffer size") {
            let prefix = &line[..position];
            let device = prefix
                .rsplit_once(": ")
                .map(|(_, device)| device)
                .unwrap_or(prefix)
                .trim();
            if !device.is_empty() {
                if let Some(bytes) = parse_size_after_equals(&line[position..]) {
                    let entry = evidence.model_buffers.entry(device.to_owned()).or_insert(0);
                    *entry = entry.saturating_add(bytes);
                }
            }
            continue;
        }
        if let Some(position) = line.find("assigned to device ") {
            let rest = &line[position + "assigned to device ".len()..];
            let device = rest
                .split(|c: char| c == ',' || c.is_whitespace())
                .next()
                .unwrap_or("")
                .trim();
            if !device.is_empty() {
                *evidence
                    .assigned_layers
                    .entry(device.to_owned())
                    .or_insert(0) += 1;
            }
            continue;
        }
        if (line.contains("offloaded") || line.contains("offloading"))
            && evidence.offload_summaries.len() < 32
        {
            evidence.offload_summaries.push(line.trim().to_owned());
        }
    }
    evidence
}

fn parse_size_after_equals(text: &str) -> Option<u64> {
    let (_, value) = text.split_once('=')?;
    let mut parts = value.split_whitespace();
    let number = parts.next()?.parse::<f64>().ok()?;
    let unit = parts.next().unwrap_or("B");
    if !number.is_finite() || number < 0.0 {
        return None;
    }
    let multiplier = match unit {
        "B" | "bytes" => 1.0,
        "KiB" | "KiB." => 1024.0,
        "MiB" | "MiB." => 1024.0 * 1024.0,
        "GiB" | "GiB." => 1024.0 * 1024.0 * 1024.0,
        "TiB" | "TiB." => 1024.0 * 1024.0 * 1024.0 * 1024.0,
        _ => return None,
    };
    let bytes = number * multiplier;
    if bytes > u64::MAX as f64 {
        return None;
    }
    Some(bytes.round() as u64)
}

/// Count worker RPC commands seen in a `GGML_RPC_DEBUG=2` log.
pub fn count_command(log: &str, command: &str) -> usize {
    log.lines().filter(|line| line.contains(command)).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = "\
llama_model_loader: loaded meta data with 21 key-value pairs
llm_load_tensors: offloading 4 repeating layers to GPU
llm_load_tensors: offloading output layer to GPU
llm_load_tensors: offloaded 5/5 layers to GPU
llm_load_tensors: RPC[127.0.0.1:50052] model buffer size =    2.00 MiB
llm_load_tensors: RPC[127.0.0.1:50053] model buffer size =    1.50 MiB
llm_load_tensors:        CPU model buffer size =  512.00 KiB
load_tensors: layer   0 assigned to device RPC0, is_swa = 0
load_tensors: layer   1 assigned to device RPC0, is_swa = 0
load_tensors: layer   2 assigned to device RPC1, is_swa = 0
load_tensors: layer   3 assigned to device RPC1, is_swa = 0
";

    #[test]
    fn extracts_allocation_and_assignments() {
        let evidence = parse_backend_evidence(LOG);
        assert_eq!(
            evidence.model_buffers.get("RPC[127.0.0.1:50052]"),
            Some(&(2 * 1024 * 1024))
        );
        assert_eq!(
            evidence.model_buffers.get("RPC[127.0.0.1:50053]"),
            Some(&(3 * 1024 * 1024 / 2))
        );
        assert_eq!(evidence.model_buffers.get("CPU"), Some(&(512 * 1024)));
        assert_eq!(evidence.assigned_layers.get("RPC0"), Some(&2));
        assert_eq!(evidence.assigned_layers.get("RPC1"), Some(&2));
        assert_eq!(evidence.rpc_devices_with_allocation(), 2);
        assert_eq!(evidence.rpc_devices_with_layers(), 2);
        assert_eq!(evidence.offload_summaries.len(), 3);
    }

    #[test]
    fn ignores_unparseable_sizes_instead_of_inventing_zero() {
        let evidence =
            parse_backend_evidence("llm_load_tensors: RPC[x:1] model buffer size = unknown MiB\n");
        assert!(evidence.model_buffers.is_empty());
    }

    #[test]
    fn counts_worker_commands() {
        let worker_log = "\
[123] rpc_server::graph_compute: received command GRAPH_COMPUTE
[124] rpc_server::graph_compute: received command GRAPH_COMPUTE
[125] rpc_server::get_tensor: received command GET_TENSOR
";
        assert_eq!(count_command(worker_log, "GRAPH_COMPUTE"), 2);
        assert_eq!(count_command(worker_log, "GET_TENSOR"), 1);
    }
}
