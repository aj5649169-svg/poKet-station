//! Wire encoding for session events.
//!
//! Events cross the JNI boundary as one line of `|`-separated fields. The
//! format is deliberately small and self-describing so the Kotlin side can
//! parse it without a JSON dependency and unit-test the parser on the JVM.
//! Token bytes and error messages are base64 so arbitrary bytes cannot break
//! the framing.

use crate::base64;
use crate::engine::{EngineInfo, GenMetrics};

pub const KIND_READY: &str = "READY";
pub const KIND_LOAD_FAILED: &str = "LOAD_FAILED";
pub const KIND_TOKEN: &str = "TOKEN";
pub const KIND_DONE: &str = "DONE";
pub const KIND_CANCELLED: &str = "CANCELLED";
pub const KIND_ERROR: &str = "ERROR";

#[derive(Debug, Clone)]
pub enum Event {
    Ready(EngineInfo),
    LoadFailed {
        message: String,
    },
    Token {
        request_id: u64,
        text: Vec<u8>,
    },
    Done {
        request_id: u64,
        metrics: GenMetrics,
    },
    Cancelled {
        request_id: u64,
        metrics: GenMetrics,
    },
    Error {
        request_id: u64,
        code: i32,
        message: String,
    },
}

impl Event {
    pub fn request_id(&self) -> Option<u64> {
        match self {
            Event::Token { request_id, .. }
            | Event::Done { request_id, .. }
            | Event::Cancelled { request_id, .. }
            | Event::Error { request_id, .. } => Some(*request_id),
            Event::Ready(_) | Event::LoadFailed { .. } => None,
        }
    }
}

pub fn encode(event: &Event) -> String {
    match event {
        Event::Ready(info) => format!(
            "{KIND_READY}|{}|{}|{}|{}|{:.3}|{}|{}",
            info.model_bytes,
            info.params,
            info.context,
            if info.reuse_active { 1 } else { 0 },
            info.load_ms,
            encode_pairs(&info.allocations),
            encode_counts(&info.layers),
        ),
        Event::LoadFailed { message } => {
            format!("{KIND_LOAD_FAILED}|{}", base64::encode(message.as_bytes()))
        }
        Event::Token { request_id, text } => {
            format!("{KIND_TOKEN}|{request_id}|{}", base64::encode(text))
        }
        Event::Done {
            request_id,
            metrics,
        } => format!(
            "{KIND_DONE}|{request_id}|{}",
            encode_metrics(metrics)
        ),
        Event::Cancelled {
            request_id,
            metrics,
        } => format!(
            "{KIND_CANCELLED}|{request_id}|{}",
            encode_metrics(metrics)
        ),
        Event::Error {
            request_id,
            code,
            message,
        } => format!(
            "{KIND_ERROR}|{request_id}|{code}|{}",
            base64::encode(message.as_bytes())
        ),
    }
}

fn encode_metrics(metrics: &GenMetrics) -> String {
    format!(
        "{}|{}|{}|{}|{}|{}|{}|{}|{}",
        metrics.prompt_tokens,
        metrics.output_tokens,
        metrics.ttft_us,
        metrics.total_us,
        metrics.prefill_us,
        metrics.matched_prefix,
        metrics.reused_prefix,
        metrics.evaluated_prompt,
        sanitize(&metrics.reuse_reason),
    )
}

fn encode_pairs(pairs: &[(String, u64)]) -> String {
    let mut text = String::new();
    for (index, (name, value)) in pairs.iter().enumerate() {
        if index > 0 {
            text.push(',');
        }
        text.push_str(&sanitize(name));
        text.push('=');
        text.push_str(&value.to_string());
    }
    text
}

fn encode_counts(pairs: &[(String, usize)]) -> String {
    let mut text = String::new();
    for (index, (name, value)) in pairs.iter().enumerate() {
        if index > 0 {
            text.push(',');
        }
        text.push_str(&sanitize(name));
        text.push('=');
        text.push_str(&value.to_string());
    }
    text
}

/// Keep the delimiters out of backend-provided labels. Device labels come from
/// llama.cpp (for example `RPC[127.0.0.1:50052]`), which uses none of these.
pub fn sanitize(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '|' | ',' | '=' | ';' | '\n' | '\r' | '\0' => '_',
            other => other,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_token_without_breaking_framing() {
        let event = Event::Token {
            request_id: 7,
            text: b"a|b\n\0".to_vec(),
        };
        let encoded = encode(&event);
        assert_eq!(encoded.matches('|').count(), 2);
        let fields: Vec<&str> = encoded.split('|').collect();
        assert_eq!(fields[0], KIND_TOKEN);
        assert_eq!(fields[1], "7");
        assert_eq!(
            base64::decode(fields[2]).unwrap(),
            b"a|b\n\0".to_vec()
        );
    }

    #[test]
    fn encodes_metrics_in_a_fixed_order() {
        let event = Event::Done {
            request_id: 3,
            metrics: GenMetrics {
                prompt_tokens: 11,
                output_tokens: 4,
                ttft_us: 100,
                total_us: 900,
                prefill_us: 50,
                matched_prefix: 8,
                reused_prefix: 8,
                evaluated_prompt: 3,
                reuse_reason: "partial_hit".to_owned(),
            },
        };
        assert_eq!(
            encode(&event),
            "DONE|3|11|4|100|900|50|8|8|3|partial_hit"
        );
    }

    #[test]
    fn sanitizes_backend_labels() {
        let event = Event::Ready(EngineInfo {
            model_bytes: 10,
            params: 20,
            context: 512,
            reuse_active: true,
            load_ms: 12.5,
            allocations: vec![("RPC[127.0.0.1:1]".to_owned(), 4096)],
            layers: vec![("RPC0".to_owned(), 2)],
        });
        assert_eq!(
            encode(&event),
            "READY|10|20|512|1|12.500|RPC[127.0.0.1:1]=4096|RPC0=2"
        );
    }

    #[test]
    fn load_failure_keeps_the_message() {
        let event = Event::LoadFailed {
            message: "no such model".to_owned(),
        };
        let encoded = encode(&event);
        let fields: Vec<&str> = encoded.split('|').collect();
        assert_eq!(fields[0], KIND_LOAD_FAILED);
        assert_eq!(
            base64::decode(fields[1]).unwrap(),
            b"no such model".to_vec()
        );
    }
}
