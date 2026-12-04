//! Bounded, read-only capability probe for the pinned ggml RPC server.
//!
//! This speaks only the upstream HELLO handshake plus the read-only
//! `DEVICE_COUNT` and `GET_DEVICE_MEMORY` commands. It never allocates a
//! buffer, transfers tensor data or submits graph work. It therefore verifies
//! protocol compatibility and coarse worker capacity without loading a model
//! or proving inference capability.
//!
//! The wire format is the pinned llama.cpp RPC protocol: native-endian
//! command byte, 64-bit request/response length, then the fixed message body.
//! Both supported Android and host targets are little-endian; this probe does
//! not claim cross-endian interoperability.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

use pocketstation_core::Endpoint;
use serde::Serialize;
use thiserror::Error;

/// Protocol constants from the pinned llama.cpp `ggml-rpc.h`.
pub const RPC_PROTO_MAJOR: u8 = 10;
pub const RPC_PROTO_MINOR: u8 = 0;
pub const RPC_PROTO_PATCH: u8 = 2;

const RPC_CMD_GET_DEVICE_MEMORY: u8 = 11;
const RPC_CMD_HELLO: u8 = 14;
const RPC_CMD_DEVICE_COUNT: u8 = 15;
const CONN_CAPS_SIZE: usize = 24;
const HELLO_RESPONSE_SIZE: u64 = 4 + CONN_CAPS_SIZE as u64;
const DEVICE_COUNT_RESPONSE_SIZE: u64 = 4;
const DEVICE_MEMORY_RESPONSE_SIZE: u64 = 16;
const MAX_DEVICES: u32 = 64;
const MAX_RESPONSE_BYTES: u64 = 64 * 1024;

#[derive(Debug, Error)]
pub enum RpcProbeError {
    #[error("worker endpoint {endpoint} did not resolve to an address")]
    Resolve { endpoint: String },
    #[error("cannot connect to worker {endpoint}: {source}")]
    Connect {
        endpoint: String,
        #[source]
        source: std::io::Error,
    },
    #[error("worker probe I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("worker probe timed out after {millis} ms")]
    Timeout { millis: u64 },
    #[error("worker protocol error: {0}")]
    Protocol(String),
    #[error(
        "worker protocol {major}.{minor}.{patch} is incompatible with controller {expected_major}.{expected_minor}.x"
    )]
    Incompatible {
        major: u8,
        minor: u8,
        patch: u8,
        expected_major: u8,
        expected_minor: u8,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RpcDevice {
    pub index: u32,
    pub free_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RpcCapabilities {
    pub endpoint: String,
    pub protocol_major: u8,
    pub protocol_minor: u8,
    pub protocol_patch: u8,
    pub protocol_version: String,
    /// Server dispatcher flags from HELLO (bit 0: SET_TENSOR_HASH available).
    pub server_flags: u8,
    /// Opaque transport capabilities advertised by the worker.
    pub transport_caps_hex: String,
    pub device_count: u32,
    pub devices: Vec<RpcDevice>,
    pub probe_ms: f64,
}

/// Probe one worker without loading a model or submitting graph work.
///
/// The whole exchange shares one deadline, including DNS resolution and each
/// read/write. Response lengths are checked against the exact expected size
/// and an absolute cap before any body is read.
pub fn probe_rpc(endpoint: &Endpoint, timeout: Duration) -> Result<RpcCapabilities, RpcProbeError> {
    if timeout.is_zero() {
        return Err(RpcProbeError::Timeout { millis: 0 });
    }
    let started = Instant::now();
    let deadline = started.checked_add(timeout).unwrap_or(started);
    let addresses: Vec<_> = (endpoint.host.as_str(), endpoint.port)
        .to_socket_addrs()
        .map_err(|_| RpcProbeError::Resolve {
            endpoint: endpoint.to_string(),
        })?
        .collect();
    if addresses.is_empty() {
        return Err(RpcProbeError::Resolve {
            endpoint: endpoint.to_string(),
        });
    }
    // A hostname may resolve to IPv6 first while the worker binds IPv4 (for
    // example `localhost`). Try every resolved address within the deadline.
    let mut connected = None;
    let mut last_error = None;
    for address in addresses {
        let timeout = remaining(deadline)?;
        match TcpStream::connect_timeout(&address, timeout) {
            Ok(stream) => {
                connected = Some(stream);
                break;
            }
            Err(error) => last_error = Some(error),
        }
    }
    let mut stream = connected.ok_or_else(|| RpcProbeError::Connect {
        endpoint: endpoint.to_string(),
        source: last_error.unwrap_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::NotFound, "no resolved address")
        }),
    })?;
    stream.set_nodelay(true)?;

    let mut hello = vec![0u8; CONN_CAPS_SIZE];
    send_command(&mut stream, &mut hello, RPC_CMD_HELLO, deadline)?;
    let response = read_response(&mut stream, HELLO_RESPONSE_SIZE, deadline)?;
    let major = response[0];
    let minor = response[1];
    let patch = response[2];
    let flags = response[3];
    let caps = &response[4..];
    if major != RPC_PROTO_MAJOR || minor > RPC_PROTO_MINOR {
        return Err(RpcProbeError::Incompatible {
            major,
            minor,
            patch,
            expected_major: RPC_PROTO_MAJOR,
            expected_minor: RPC_PROTO_MINOR,
        });
    }

    send_command(&mut stream, &mut [], RPC_CMD_DEVICE_COUNT, deadline)?;
    let count_response = read_response(&mut stream, DEVICE_COUNT_RESPONSE_SIZE, deadline)?;
    let device_count = u32::from_ne_bytes(
        count_response
            .as_slice()
            .try_into()
            .map_err(|_| RpcProbeError::Protocol("truncated device count response".to_owned()))?,
    );
    if device_count > MAX_DEVICES {
        return Err(RpcProbeError::Protocol(format!(
            "worker reported {device_count} devices; limit is {MAX_DEVICES}"
        )));
    }

    let mut devices = Vec::with_capacity(device_count as usize);
    for index in 0..device_count {
        let mut request = index.to_ne_bytes().to_vec();
        send_command(
            &mut stream,
            &mut request,
            RPC_CMD_GET_DEVICE_MEMORY,
            deadline,
        )?;
        let memory = read_response(&mut stream, DEVICE_MEMORY_RESPONSE_SIZE, deadline)?;
        let free_bytes = u64::from_ne_bytes(
            memory[0..8]
                .try_into()
                .map_err(|_| RpcProbeError::Protocol("truncated free memory".to_owned()))?,
        );
        let total_bytes = u64::from_ne_bytes(
            memory[8..16]
                .try_into()
                .map_err(|_| RpcProbeError::Protocol("truncated total memory".to_owned()))?,
        );
        if free_bytes > total_bytes {
            return Err(RpcProbeError::Protocol(format!(
                "worker device {index} reports free memory {free_bytes} above total {total_bytes}"
            )));
        }
        devices.push(RpcDevice {
            index,
            free_bytes,
            total_bytes,
        });
    }

    Ok(RpcCapabilities {
        endpoint: endpoint.to_string(),
        protocol_major: major,
        protocol_minor: minor,
        protocol_patch: patch,
        protocol_version: format!("{major}.{minor}.{patch}"),
        server_flags: flags,
        transport_caps_hex: caps.iter().map(|byte| format!("{byte:02x}")).collect(),
        device_count,
        devices,
        probe_ms: started.elapsed().as_secs_f64() * 1000.0,
    })
}

fn send_command(
    stream: &mut TcpStream,
    body: &mut [u8],
    command: u8,
    deadline: Instant,
) -> Result<(), RpcProbeError> {
    let timeout = remaining(deadline)?;
    stream.set_write_timeout(Some(timeout))?;
    stream.write_all(&[command])?;
    stream.write_all(&(body.len() as u64).to_ne_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

fn read_response(
    stream: &mut TcpStream,
    expected: u64,
    deadline: Instant,
) -> Result<Vec<u8>, RpcProbeError> {
    let timeout = remaining(deadline)?;
    stream.set_read_timeout(Some(timeout))?;
    let mut length = [0u8; 8];
    stream.read_exact(&mut length)?;
    let length = u64::from_ne_bytes(length);
    if length > MAX_RESPONSE_BYTES {
        return Err(RpcProbeError::Protocol(format!(
            "worker response length {length} exceeds {MAX_RESPONSE_BYTES} bytes"
        )));
    }
    if length != expected {
        return Err(RpcProbeError::Protocol(format!(
            "worker response length {length} does not match expected {expected}"
        )));
    }
    let timeout = remaining(deadline)?;
    stream.set_read_timeout(Some(timeout))?;
    let mut body = vec![0u8; length as usize];
    stream.read_exact(&mut body)?;
    Ok(body)
}

fn remaining(deadline: Instant) -> Result<Duration, RpcProbeError> {
    let now = Instant::now();
    if now >= deadline {
        return Err(RpcProbeError::Timeout { millis: 0 });
    }
    Ok(deadline.saturating_duration_since(now))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    enum Script {
        Good,
        IncompatibleMajor,
        OversizedResponse,
    }

    fn fake_worker(script: Script) -> (Endpoint, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake worker");
        let address = listener.local_addr().expect("fake worker address");
        let endpoint = Endpoint {
            host: address.ip().to_string(),
            port: address.port(),
        };
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept probe");
            let mut header = [0u8; 9];
            stream.read_exact(&mut header).expect("command header");
            assert_eq!(header[0], RPC_CMD_HELLO);
            assert_eq!(u64::from_ne_bytes(header[1..9].try_into().unwrap()), 24);
            let mut hello_body = [0u8; 24];
            stream.read_exact(&mut hello_body).expect("hello body");

            let (major, response_length) = match script {
                Script::Good => (RPC_PROTO_MAJOR, HELLO_RESPONSE_SIZE),
                Script::IncompatibleMajor => (RPC_PROTO_MAJOR - 1, HELLO_RESPONSE_SIZE),
                Script::OversizedResponse => (RPC_PROTO_MAJOR, MAX_RESPONSE_BYTES + 1),
            };
            stream
                .write_all(&response_length.to_ne_bytes())
                .expect("hello response length");
            let mut response = [0u8; 4 + CONN_CAPS_SIZE];
            response[0] = major;
            response[1] = RPC_PROTO_MINOR;
            response[2] = RPC_PROTO_PATCH;
            stream.write_all(&response).expect("hello response");

            if !matches!(script, Script::Good) {
                return;
            }

            let mut command = [0u8; 9];
            stream
                .read_exact(&mut command)
                .expect("device count command");
            assert_eq!(command[0], RPC_CMD_DEVICE_COUNT);
            assert_eq!(u64::from_ne_bytes(command[1..9].try_into().unwrap()), 0);
            stream
                .write_all(&4u64.to_ne_bytes())
                .expect("device count length");
            stream.write_all(&1u32.to_ne_bytes()).expect("device count");

            stream.read_exact(&mut command).expect("memory command");
            assert_eq!(command[0], RPC_CMD_GET_DEVICE_MEMORY);
            assert_eq!(u64::from_ne_bytes(command[1..9].try_into().unwrap()), 4);
            let mut device = [0u8; 4];
            stream.read_exact(&mut device).expect("device index");
            assert_eq!(u32::from_ne_bytes(device), 0);
            stream
                .write_all(&16u64.to_ne_bytes())
                .expect("memory length");
            stream
                .write_all(&(3u64 * 1024 * 1024).to_ne_bytes())
                .expect("free memory");
            stream
                .write_all(&(8u64 * 1024 * 1024).to_ne_bytes())
                .expect("total memory");
        });
        (endpoint, handle)
    }

    #[test]
    fn reports_protocol_and_read_only_capacity() {
        let (endpoint, server) = fake_worker(Script::Good);
        let capabilities = probe_rpc(&endpoint, Duration::from_secs(2)).expect("probe");
        assert_eq!(capabilities.protocol_version, "10.0.2");
        assert_eq!(capabilities.device_count, 1);
        assert_eq!(capabilities.devices[0].free_bytes, 3 * 1024 * 1024);
        assert_eq!(capabilities.devices[0].total_bytes, 8 * 1024 * 1024);
        server.join().expect("fake worker");
    }

    #[test]
    fn rejects_incompatible_protocol_major() {
        let (endpoint, server) = fake_worker(Script::IncompatibleMajor);
        let error = probe_rpc(&endpoint, Duration::from_secs(2)).expect_err("must reject");
        assert!(matches!(
            error,
            RpcProbeError::Incompatible { major: 9, .. }
        ));
        server.join().expect("fake worker");
    }

    #[test]
    fn rejects_unbounded_response_before_reading_a_body() {
        let (endpoint, server) = fake_worker(Script::OversizedResponse);
        let error = probe_rpc(&endpoint, Duration::from_secs(2)).expect_err("must reject");
        assert!(matches!(error, RpcProbeError::Protocol(_)));
        server.join().expect("fake worker");
    }

    #[test]
    fn zero_timeout_is_rejected() {
        let endpoint = Endpoint::parse("127.0.0.1:1").unwrap();
        assert!(matches!(
            probe_rpc(&endpoint, Duration::ZERO),
            Err(RpcProbeError::Timeout { .. })
        ));
    }
}
