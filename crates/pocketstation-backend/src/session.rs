//! Per-invocation identity.
//!
//! A session ID distinguishes this controller invocation from a previous one
//! even when the process ID and host are reused. It is not an authentication
//! token: the raw RPC data plane remains unauthenticated. The ID is propagated
//! to the native executor so its metrics cannot be mistaken for another run.

use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

static FALLBACK_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Return 128 random bits as lowercase hexadecimal.
///
/// `/dev/urandom` is available on Linux and Termux. If it cannot be read, a
/// SHA-256 over time, PID and a process-local counter still gives a distinct
/// run label, but the caller must not treat it as a cryptographic secret.
pub fn new_session_id() -> String {
    let mut bytes = [0u8; 16];
    if std::fs::File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut bytes))
        .is_ok()
    {
        return hex(&bytes);
    }

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let counter = FALLBACK_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut hasher = Sha256::new();
    hasher.update(now.to_le_bytes());
    hasher.update(std::process::id().to_le_bytes());
    hasher.update(counter.to_le_bytes());
    hex(&hasher.finalize()[..16])
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_ids_are_hex_and_distinct() {
        let first = new_session_id();
        let second = new_session_id();
        assert_eq!(first.len(), 32);
        assert!(first.chars().all(|character| character.is_ascii_hexdigit()));
        assert_ne!(first, second);
    }
}
