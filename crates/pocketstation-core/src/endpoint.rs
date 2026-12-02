//! Manual worker endpoints. No discovery, no URLs and no shell syntax.

use std::fmt;
use std::net::IpAddr;

use serde::Serialize;
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum EndpointError {
    #[error("worker endpoint is empty; expected HOST:PORT")]
    Empty,
    #[error("worker endpoint {0:?} contains whitespace or control characters")]
    InvalidCharacters(String),
    #[error("worker endpoint {0:?} must not contain a URL scheme, path or credentials")]
    NotAnEndpoint(String),
    #[error("worker endpoint {0:?} is missing a port; expected HOST:PORT")]
    MissingPort(String),
    #[error("worker endpoint {0:?} has an invalid port {1:?}")]
    InvalidPort(String, String),
    #[error("worker endpoint {0:?} has an empty host")]
    EmptyHost(String),
    #[error("worker endpoint {0:?} uses an unbracketed IPv6 literal; use [ADDRESS]:PORT")]
    UnbracketedIpv6(String),
    #[error("worker endpoint {0:?} is longer than 320 bytes")]
    TooLong(String),
    #[error("worker endpoint {0} is listed more than once")]
    Duplicate(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Endpoint {
    pub host: String,
    pub port: u16,
}

impl Endpoint {
    pub fn parse(input: &str) -> Result<Self, EndpointError> {
        let text = input;
        if text.trim().is_empty() {
            return Err(EndpointError::Empty);
        }
        if text.len() > 320 {
            return Err(EndpointError::TooLong(text.to_owned()));
        }
        if text.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err(EndpointError::InvalidCharacters(text.to_owned()));
        }
        if text.contains('/') || text.contains('\\') || text.contains('@') || text.contains('?') {
            return Err(EndpointError::NotAnEndpoint(text.to_owned()));
        }

        let (host, port_text) = if let Some(rest) = text.strip_prefix('[') {
            let close = rest
                .find(']')
                .ok_or_else(|| EndpointError::InvalidCharacters(text.to_owned()))?;
            let host = &rest[..close];
            let after = &rest[close + 1..];
            let port_text = after
                .strip_prefix(':')
                .ok_or_else(|| EndpointError::MissingPort(text.to_owned()))?;
            (host, port_text)
        } else {
            if text.matches(':').count() > 1 {
                return Err(EndpointError::UnbracketedIpv6(text.to_owned()));
            }
            let (host, port_text) = text
                .rsplit_once(':')
                .ok_or_else(|| EndpointError::MissingPort(text.to_owned()))?;
            (host, port_text)
        };

        if host.is_empty() {
            return Err(EndpointError::EmptyHost(text.to_owned()));
        }
        if port_text.is_empty() {
            return Err(EndpointError::MissingPort(text.to_owned()));
        }
        let port = port_text
            .parse::<u16>()
            .map_err(|_| EndpointError::InvalidPort(text.to_owned(), port_text.to_owned()))?;
        if port == 0 {
            return Err(EndpointError::InvalidPort(
                text.to_owned(),
                port_text.to_owned(),
            ));
        }

        Ok(Self {
            host: host.to_owned(),
            port,
        })
    }

    pub fn parse_all(inputs: &[String]) -> Result<Vec<Self>, EndpointError> {
        let mut endpoints = Vec::with_capacity(inputs.len());
        for input in inputs {
            let endpoint = Self::parse(input)?;
            if endpoints
                .iter()
                .any(|existing: &Endpoint| existing.same_target(&endpoint))
            {
                return Err(EndpointError::Duplicate(endpoint.to_string()));
            }
            endpoints.push(endpoint);
        }
        Ok(endpoints)
    }

    pub fn same_target(&self, other: &Self) -> bool {
        self.host.eq_ignore_ascii_case(&other.host) && self.port == other.port
    }

    pub fn is_loopback(&self) -> bool {
        if self.host.eq_ignore_ascii_case("localhost") {
            return true;
        }
        self.host
            .parse::<IpAddr>()
            .map(|address| address.is_loopback())
            .unwrap_or(false)
    }
}

impl fmt::Display for Endpoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.host.contains(':') {
            write!(formatter, "[{}]:{}", self.host, self.port)
        } else {
            write!(formatter, "{}:{}", self.host, self.port)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ipv4_and_loopback() {
        let endpoint = Endpoint::parse("192.168.1.21:50052").unwrap();
        assert_eq!(endpoint.host, "192.168.1.21");
        assert_eq!(endpoint.port, 50052);
        assert!(!endpoint.is_loopback());
        assert!(Endpoint::parse("127.0.0.1:1").unwrap().is_loopback());
        assert!(Endpoint::parse("LocalHost:50052").unwrap().is_loopback());
    }

    #[test]
    fn parses_bracketed_ipv6() {
        let endpoint = Endpoint::parse("[::1]:50052").unwrap();
        assert_eq!(endpoint.to_string(), "[::1]:50052");
        assert!(endpoint.is_loopback());
    }

    #[test]
    fn rejects_injection_and_unbounded_forms() {
        for bad in [
            "host:0",
            "host",
            "host:70000",
            "http://host:50052",
            "user@host:50052",
            "host:50052/path",
            "host name:50052",
            "host:50052\n",
            "::1:50052",
            "[::1]50052",
        ] {
            assert!(Endpoint::parse(bad).is_err(), "accepted {bad:?}");
        }
    }

    #[test]
    fn rejects_duplicate_targets_case_insensitively() {
        let inputs = vec!["Host:50052".to_owned(), "host:50052".to_owned()];
        assert!(matches!(
            Endpoint::parse_all(&inputs),
            Err(EndpointError::Duplicate(_))
        ));
    }
}
