//! Bounded loopback measurement proxy for the pinned RPC data plane.
//!
//! The proxy is a byte-transparent TCP relay. It does not parse, modify or
//! authenticate RPC messages; it only forwards bytes and records exact counts
//! in each direction. The executor is pointed at the proxy's loopback listener,
//! so the counts cover that executor's RPC connection including model transfer,
//! prefill and decode.
//!
//! Phase snapshots are taken by the executor monitor when the native executor
//! reaches a phase marker. With `--phase-sync` the executor waits for the
//! controller to acknowledge that marker, so bytes cannot leak across the
//! model-load, context, prefill and decode boundaries.

use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use pocketstation_core::Endpoint;
use serde::Serialize;

use crate::paths::BackendError;

const ACCEPT_POLL: Duration = Duration::from_millis(2);
const IO_POLL: Duration = Duration::from_millis(50);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const COPY_BUFFER_BYTES: usize = 16 * 1024;
const MAX_CONNECTIONS: u64 = 64;

/// Cumulative counters for one RPC worker proxy.
#[derive(Debug, Default)]
pub struct ProxyStats {
    tx_bytes: AtomicU64,
    rx_bytes: AtomicU64,
    connections: AtomicU64,
    connect_us: AtomicU64,
    errors: AtomicU64,
}

impl ProxyStats {
    pub fn snapshot(&self) -> ProxySnapshot {
        ProxySnapshot {
            tx_bytes: self.tx_bytes.load(Ordering::Relaxed),
            rx_bytes: self.rx_bytes.load(Ordering::Relaxed),
            connections: self.connections.load(Ordering::Relaxed),
            connect_us: self.connect_us.load(Ordering::Relaxed),
            errors: self.errors.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct ProxySnapshot {
    /// Bytes sent by the controller/executor towards the worker.
    pub tx_bytes: u64,
    /// Bytes received from the worker.
    pub rx_bytes: u64,
    pub connections: u64,
    /// Cumulative time spent establishing upstream TCP connections.
    pub connect_us: u64,
    pub errors: u64,
}

impl ProxySnapshot {
    pub fn total_bytes(self) -> u64 {
        self.tx_bytes.saturating_add(self.rx_bytes)
    }

    pub fn delta(self, later: Self) -> Self {
        Self {
            tx_bytes: later.tx_bytes.saturating_sub(self.tx_bytes),
            rx_bytes: later.rx_bytes.saturating_sub(self.rx_bytes),
            connections: later.connections.saturating_sub(self.connections),
            connect_us: later.connect_us.saturating_sub(self.connect_us),
            errors: later.errors.saturating_sub(self.errors),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RpcProxy {
    /// Endpoint the executor registers. Always loopback.
    pub listen: Endpoint,
    /// Real worker endpoint.
    pub target: Endpoint,
    pub stats: Arc<ProxyStats>,
}

impl RpcProxy {
    pub fn endpoint(&self) -> &Endpoint {
        &self.listen
    }

    pub fn snapshot(&self) -> ProxySnapshot {
        self.stats.snapshot()
    }
}

/// Deterministic link impairment for the loopback relay.
///
/// This is a lab instrument: it adds a fixed per-chunk delay, a bounded
/// deterministic jitter and optional bandwidth throttling so RPC behaviour can
/// be observed under conditions worse than loopback. It is not a network
/// emulator, it does not touch other traffic, and its measurements are host
/// loopback results, not Wi-Fi or phone results.
#[derive(Debug, Clone, Default, Serialize)]
pub struct LinkProfile {
    pub delay_ms: u64,
    pub jitter_ms: u64,
    pub bandwidth_bytes_per_second: Option<u64>,
}

impl LinkProfile {
    pub fn is_identity(&self) -> bool {
        self.delay_ms == 0 && self.jitter_ms == 0 && self.bandwidth_bytes_per_second.is_none()
    }
}

/// All proxies belong to one inference run. Dropping the set stops the accept
/// loops and shuts down active relay sockets so threads cannot outlive it.
pub struct RpcProxySet {
    proxies: Vec<RpcProxy>,
    shared: Vec<Arc<ProxyShared>>,
    accept_threads: Vec<JoinHandle<()>>,
}

struct ProxyShared {
    target: Endpoint,
    profile: LinkProfile,
    stats: Arc<ProxyStats>,
    stop: Arc<AtomicBool>,
    connections: Mutex<Vec<JoinHandle<()>>>,
    streams: Mutex<Vec<TcpStream>>,
    active_connections: AtomicU64,
}

impl RpcProxySet {
    pub fn start(targets: &[Endpoint]) -> Result<Self, BackendError> {
        Self::start_with_profile(targets, LinkProfile::default())
    }

    /// Start byte-counting relays with an optional bounded impairment.
    pub fn start_with_profile(
        targets: &[Endpoint],
        profile: LinkProfile,
    ) -> Result<Self, BackendError> {
        let mut set = Self {
            proxies: Vec::with_capacity(targets.len()),
            shared: Vec::with_capacity(targets.len()),
            accept_threads: Vec::with_capacity(targets.len()),
        };
        for target in targets {
            match start_proxy(target, profile.clone()) {
                Ok((proxy, shared, thread)) => {
                    set.proxies.push(proxy);
                    set.shared.push(shared);
                    set.accept_threads.push(thread);
                }
                Err(error) => {
                    set.stop();
                    return Err(error);
                }
            }
        }
        Ok(set)
    }

    fn stop(&mut self) {
        for shared in &self.shared {
            shared.stop.store(true, Ordering::SeqCst);
            if let Ok(streams) = shared.streams.lock() {
                for stream in streams.iter() {
                    let _ = stream.shutdown(Shutdown::Both);
                }
            }
        }
        for handle in self.accept_threads.drain(..) {
            let _ = handle.join();
        }
        for shared in &self.shared {
            let handles = shared
                .connections
                .lock()
                .map(|mut handles| std::mem::take(&mut *handles))
                .unwrap_or_default();
            for handle in handles {
                let _ = handle.join();
            }
        }
    }

    pub fn proxies(&self) -> &[RpcProxy] {
        &self.proxies
    }

    pub fn endpoints(&self) -> Vec<Endpoint> {
        self.proxies
            .iter()
            .map(|proxy| proxy.listen.clone())
            .collect()
    }

    pub fn snapshots(&self) -> Vec<ProxySnapshot> {
        self.proxies.iter().map(RpcProxy::snapshot).collect()
    }
}

impl Drop for RpcProxySet {
    fn drop(&mut self) {
        self.stop();
    }
}

fn start_proxy(
    target: &Endpoint,
    profile: LinkProfile,
) -> Result<(RpcProxy, Arc<ProxyShared>, JoinHandle<()>), BackendError> {
    let listener = TcpListener::bind(("127.0.0.1", 0)).map_err(|source| BackendError::Io {
        path: PathBuf::from("127.0.0.1:0"),
        source,
    })?;
    listener
        .set_nonblocking(true)
        .map_err(|source| BackendError::Io {
            path: PathBuf::from("127.0.0.1:0"),
            source,
        })?;
    let port = listener
        .local_addr()
        .map_err(|source| BackendError::Io {
            path: PathBuf::from("127.0.0.1:0"),
            source,
        })?
        .port();
    let listen = Endpoint {
        host: "127.0.0.1".to_owned(),
        port,
    };
    let stats = Arc::new(ProxyStats::default());
    let shared = Arc::new(ProxyShared {
        target: target.clone(),
        profile,
        stats: stats.clone(),
        stop: Arc::new(AtomicBool::new(false)),
        connections: Mutex::new(Vec::new()),
        streams: Mutex::new(Vec::new()),
        active_connections: AtomicU64::new(0),
    });
    let thread = spawn_accept_loop(listener, shared.clone());
    Ok((
        RpcProxy {
            listen,
            target: target.clone(),
            stats,
        },
        shared,
        thread,
    ))
}

fn spawn_accept_loop(listener: TcpListener, shared: Arc<ProxyShared>) -> JoinHandle<()> {
    thread::spawn(move || {
        while !shared.stop.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((downstream, _)) => {
                    let active = shared.active_connections.fetch_add(1, Ordering::Relaxed) + 1;
                    if active > MAX_CONNECTIONS {
                        shared.active_connections.fetch_sub(1, Ordering::Relaxed);
                        shared.stats.errors.fetch_add(1, Ordering::Relaxed);
                        let _ = downstream.shutdown(Shutdown::Both);
                        continue;
                    }
                    shared.stats.connections.fetch_add(1, Ordering::Relaxed);
                    let connection_shared = shared.clone();
                    let handle =
                        thread::spawn(move || relay_connection(downstream, connection_shared));
                    if let Ok(mut connections) = shared.connections.lock() {
                        connections.push(handle);
                    }
                }
                Err(error) if error.kind() == ErrorKind::WouldBlock => thread::sleep(ACCEPT_POLL),
                Err(_) => {
                    shared.stats.errors.fetch_add(1, Ordering::Relaxed);
                    thread::sleep(IO_POLL);
                }
            }
        }
    })
}

fn relay_connection(downstream: TcpStream, shared: Arc<ProxyShared>) {
    let _active = ActiveConnection(&shared.active_connections);
    let started = Instant::now();
    let upstream = match connect_upstream(&shared.target) {
        Ok(stream) => stream,
        Err(_) => {
            shared.stats.errors.fetch_add(1, Ordering::Relaxed);
            let _ = downstream.shutdown(Shutdown::Both);
            return;
        }
    };
    shared
        .stats
        .connect_us
        .fetch_add(elapsed_us(started), Ordering::Relaxed);
    let _ = downstream.set_nodelay(true);
    let _ = upstream.set_nodelay(true);
    let _ = downstream.set_read_timeout(Some(IO_POLL));
    let _ = upstream.set_read_timeout(Some(IO_POLL));
    if let Ok(mut streams) = shared.streams.lock() {
        if let Ok(clone) = downstream.try_clone() {
            streams.push(clone);
        }
        if let Ok(clone) = upstream.try_clone() {
            streams.push(clone);
        }
    }

    let (Ok(down_read), Ok(up_write)) = (downstream.try_clone(), upstream.try_clone()) else {
        shared.stats.errors.fetch_add(1, Ordering::Relaxed);
        return;
    };
    let tx_stats = shared.stats.clone();
    let tx_stop = shared.stop.clone();
    let tx_profile = shared.profile.clone();
    let tx_jitter = Arc::new(AtomicU64::new(0));
    let rx_jitter = tx_jitter.clone();
    let tx = thread::spawn(move || {
        copy_direction(
            down_read,
            up_write,
            &tx_stats.tx_bytes,
            &tx_stop,
            &tx_profile,
            &tx_jitter,
        );
    });
    copy_direction(
        upstream,
        downstream,
        &shared.stats.rx_bytes,
        &shared.stop,
        &shared.profile,
        &rx_jitter,
    );
    let _ = tx.join();
}

struct ActiveConnection<'a>(&'a AtomicU64);

impl Drop for ActiveConnection<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

fn connect_upstream(target: &Endpoint) -> std::io::Result<TcpStream> {
    let address = (target.host.as_str(), target.port)
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| std::io::Error::new(ErrorKind::AddrNotAvailable, "no address"))?;
    TcpStream::connect_timeout(&address, CONNECT_TIMEOUT)
}

/// Relay until EOF, an unrecoverable error or proxy shutdown. Read timeouts are
/// idle polls only; they never terminate a healthy connection.
fn copy_direction(
    mut reader: TcpStream,
    mut writer: TcpStream,
    counter: &AtomicU64,
    stop: &AtomicBool,
    profile: &LinkProfile,
    jitter: &AtomicU64,
) {
    let mut buffer = vec![0u8; COPY_BUFFER_BYTES];
    let started = Instant::now();
    let mut forwarded = 0u64;
    while !stop.load(Ordering::Relaxed) {
        match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => {
                if profile.delay_ms > 0 || profile.jitter_ms > 0 {
                    let spread = profile.jitter_ms.saturating_mul(2).saturating_add(1);
                    let extra = if profile.jitter_ms > 0 {
                        jitter.fetch_add(1, Ordering::Relaxed) % spread
                    } else {
                        0
                    };
                    if let Some(delay) = Duration::from_millis(profile.delay_ms)
                        .checked_add(Duration::from_millis(extra))
                    {
                        thread::sleep(delay);
                    }
                }
                // Count the bytes before forwarding them: a peer that has
                // already received the data must never observe a stale counter.
                counter.fetch_add(read as u64, Ordering::Relaxed);
                if writer.write_all(&buffer[..read]).is_err() {
                    break;
                }
                forwarded = forwarded.saturating_add(read as u64);
                if let Some(rate) = profile.bandwidth_bytes_per_second.filter(|rate| *rate > 0) {
                    let expected = Duration::from_secs_f64(forwarded as f64 / rate as f64);
                    if let Some(remaining) = expected.checked_sub(started.elapsed()) {
                        thread::sleep(remaining);
                    }
                }
            }
            Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    let _ = writer.shutdown(Shutdown::Both);
    let _ = reader.shutdown(Shutdown::Both);
}

fn elapsed_us(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn echo_server() -> (Endpoint, JoinHandle<()>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("echo listener");
        let endpoint = Endpoint {
            host: "127.0.0.1".to_owned(),
            port: listener.local_addr().expect("addr").port(),
        };
        let handle = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buffer = [0u8; 64];
                if let Ok(read) = stream.read(&mut buffer) {
                    let _ = stream.write_all(&buffer[..read]);
                }
            }
        });
        (endpoint, handle)
    }

    #[test]
    fn impaired_relay_delays_without_changing_bytes() {
        let (target, _echo) = echo_server();
        let profile = LinkProfile {
            delay_ms: 25,
            jitter_ms: 0,
            bandwidth_bytes_per_second: None,
        };
        let proxies =
            RpcProxySet::start_with_profile(std::slice::from_ref(&target), profile).expect("proxy");
        let local = proxies.endpoints().remove(0);
        let started = Instant::now();
        let mut stream = TcpStream::connect((local.host.as_str(), local.port)).expect("connect");
        stream.write_all(b"ping").expect("write");
        let mut buffer = [0u8; 4];
        stream.read_exact(&mut buffer).expect("read");
        assert_eq!(&buffer, b"ping");
        // Delay applies in each direction, so a round trip pays it twice.
        assert!(
            started.elapsed() >= Duration::from_millis(40),
            "impairment delay not applied: {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn proxy_forwards_and_counts_exact_bytes() {
        let (target, echo) = echo_server();
        let proxies = RpcProxySet::start(std::slice::from_ref(&target)).expect("proxy");
        let local = proxies.endpoints().remove(0);
        let address = (local.host.as_str(), local.port)
            .to_socket_addrs()
            .expect("resolve")
            .next()
            .expect("address");
        let mut client =
            TcpStream::connect_timeout(&address, Duration::from_secs(1)).expect("connect proxy");
        client.write_all(b"hello").expect("write");
        let mut response = [0u8; 5];
        client.read_exact(&mut response).expect("read");
        assert_eq!(&response, b"hello");
        let snapshot = proxies.proxies()[0].snapshot();
        assert_eq!(snapshot.tx_bytes, 5);
        assert_eq!(snapshot.rx_bytes, 5);
        assert_eq!(snapshot.connections, 1);
        assert_eq!(snapshot.errors, 0);
        drop(client);
        drop(proxies);
        echo.join().expect("echo thread");
    }

    #[test]
    fn snapshots_subtract_saturating_counters() {
        let first = ProxySnapshot {
            tx_bytes: 10,
            rx_bytes: 20,
            connections: 1,
            connect_us: 5,
            errors: 0,
        };
        let second = ProxySnapshot {
            tx_bytes: 4,
            rx_bytes: 7,
            connections: 3,
            connect_us: 2,
            errors: 1,
        };
        let delta = first.delta(second);
        assert_eq!(delta.tx_bytes, 0);
        assert_eq!(delta.rx_bytes, 0);
        assert_eq!(delta.connections, 2);
        assert_eq!(delta.connect_us, 0);
        assert_eq!(delta.errors, 1);
    }
}
