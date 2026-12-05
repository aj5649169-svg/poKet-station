//! Remote worker probe over a pinned SSH transport.
//!
//! The RPC data plane has no authentication of its own. A remote worker probe
//! is therefore only admitted when the transport carrying it is pinned:
//! OpenSSH verified a caller-supplied SHA-256 host key against a caller-supplied
//! `known_hosts` file with strict checking enabled. That authenticates the SSH
//! *server*, not the RPC peer, and this module says so in its evidence instead
//! of implying more.
//!
//! The check runs before any connection attempt, so an unpinned probe cannot
//! reach a worker even if the endpoint happens to be reachable.

use std::time::Duration;

use pocketstation_core::Endpoint;
use serde::Serialize;

use crate::rpc_probe::{probe_rpc, RpcCapabilities, RpcProbeError};
use crate::tunnel::TunnelEvidence;

/// Evidence label for a remote probe. Deterministic strings, not free text.
pub const CLASS_AUTHENTICATED_TRANSPORT: &str = "authenticated_ssh_transport_unauthenticated_rpc";
pub const CLASS_UNAUTHENTICATED: &str = "unauthenticated_probe_refused";
pub const RPC_AUTHENTICATION: &str = "none";

#[derive(Debug, Clone, Serialize)]
pub struct RemoteProbeEvidence {
    /// True only when the transport was pinned and strict host-key checking
    /// was enabled for this connection.
    pub transport_authenticated: bool,
    pub ssh_destination: Option<String>,
    pub host_key_fingerprint: Option<String>,
    pub known_hosts: Option<String>,
    /// Loopback endpoint the controller actually connected to.
    pub local_endpoint: String,
    pub protocol_version: Option<String>,
    pub devices: usize,
    /// The RPC protocol itself is unauthenticated regardless of transport.
    pub rpc_authentication: &'static str,
    pub evidence_class: &'static str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteProbeError {
    /// Refused before any connection attempt.
    UnauthenticatedTransport(&'static str),
    Probe(String),
}

impl std::fmt::Display for RemoteProbeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnauthenticatedTransport(reason) => {
                write!(formatter, "remote probe refused: {reason}")
            }
            Self::Probe(message) => write!(formatter, "remote RPC probe failed: {message}"),
        }
    }
}

impl std::error::Error for RemoteProbeError {}

/// Require a pinned, strict transport for a remote probe.
///
/// The fingerprint is checked for shape as well as for the pin flags so a
/// synthetic or partially constructed evidence record cannot pass.
pub fn require_pinned_transport(evidence: &TunnelEvidence) -> Result<(), RemoteProbeError> {
    if !evidence.host_key_pinned {
        return Err(RemoteProbeError::UnauthenticatedTransport(
            "the host key was not pinned; pass the expected SHA-256 fingerprint",
        ));
    }
    if !evidence.strict_host_key_checking {
        return Err(RemoteProbeError::UnauthenticatedTransport(
            "strict host-key checking was not enabled",
        ));
    }
    if !evidence.host_key_fingerprint.starts_with("SHA256:")
        || evidence.host_key_fingerprint.len() < "SHA256:".len() + 16
    {
        return Err(RemoteProbeError::UnauthenticatedTransport(
            "the pinned host-key fingerprint is missing or malformed",
        ));
    }
    Ok(())
}

/// Probe RPC through an already-established pinned tunnel.
///
/// The read-only probe reports protocol compatibility and coarse device
/// capacity. It does not prove inference capability, and the RPC channel it
/// uses is unauthenticated even though SSH carried it.
pub fn probe_over_tunnel(
    local: &Endpoint,
    tunnel: &TunnelEvidence,
    timeout: Duration,
) -> Result<RemoteProbeEvidence, RemoteProbeError> {
    require_pinned_transport(tunnel)?;
    let capability: RpcCapabilities = probe_rpc(local, timeout)
        .map_err(|error| RemoteProbeError::Probe(describe_probe_error(&error)))?;
    Ok(RemoteProbeEvidence {
        transport_authenticated: true,
        ssh_destination: Some(tunnel.ssh_destination.clone()),
        host_key_fingerprint: Some(tunnel.host_key_fingerprint.clone()),
        known_hosts: Some(tunnel.known_hosts.clone()),
        local_endpoint: local.to_string(),
        protocol_version: Some(capability.protocol_version.clone()),
        devices: capability.devices.len(),
        rpc_authentication: RPC_AUTHENTICATION,
        evidence_class: class_for_transport(true),
    })
}

/// Classification is derived only from verified transport facts.
pub fn class_for_transport(transport_authenticated: bool) -> &'static str {
    if transport_authenticated {
        CLASS_AUTHENTICATED_TRANSPORT
    } else {
        CLASS_UNAUTHENTICATED
    }
}

fn describe_probe_error(error: &RpcProbeError) -> String {
    format!("{error}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn evidence(host_key_pinned: bool, strict: bool, fingerprint: &str) -> TunnelEvidence {
        TunnelEvidence {
            ssh_target: "phone@example.invalid".to_owned(),
            ssh_destination: "phone@example.invalid".to_owned(),
            ssh_port: 22,
            local_endpoint: "127.0.0.1:50052".to_owned(),
            remote_endpoint: "127.0.0.1:50052".to_owned(),
            known_hosts: PathBuf::from("/tmp/known_hosts").display().to_string(),
            host_key_fingerprint: fingerprint.to_owned(),
            host_key_pinned,
            strict_host_key_checking: strict,
            ssh_binary: "ssh".to_owned(),
            startup_ms: 1.0,
        }
    }

    const PIN: &str = "SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";

    #[test]
    fn pinned_transport_is_accepted() {
        assert!(require_pinned_transport(&evidence(true, true, PIN)).is_ok());
    }

    #[test]
    fn unpinned_transport_is_refused_before_connecting() {
        // The endpoint is deliberately unreachable: an authentication refusal
        // must win over a connection error.
        let unreachable = Endpoint::parse("127.0.0.1:1").expect("endpoint");
        let error = probe_over_tunnel(
            &unreachable,
            &evidence(false, true, PIN),
            Duration::from_millis(50),
        )
        .expect_err("unpinned probe must be refused");
        assert!(matches!(
            error,
            RemoteProbeError::UnauthenticatedTransport(_)
        ));

        let error = probe_over_tunnel(
            &unreachable,
            &evidence(true, false, PIN),
            Duration::from_millis(50),
        )
        .expect_err("lax host-key checking must be refused");
        assert!(matches!(
            error,
            RemoteProbeError::UnauthenticatedTransport(_)
        ));

        for bad in ["", "MD5:abcd", "SHA256:", "SHA256:short"] {
            let error = probe_over_tunnel(
                &unreachable,
                &evidence(true, true, bad),
                Duration::from_millis(50),
            )
            .expect_err("malformed fingerprint must be refused");
            assert!(
                matches!(error, RemoteProbeError::UnauthenticatedTransport(_)),
                "accepted {bad:?}"
            );
        }
    }

    #[test]
    fn classification_never_claims_rpc_authentication() {
        assert_eq!(class_for_transport(true), CLASS_AUTHENTICATED_TRANSPORT);
        assert_eq!(class_for_transport(false), CLASS_UNAUTHENTICATED);
        assert_eq!(RPC_AUTHENTICATION, "none");
    }
}
