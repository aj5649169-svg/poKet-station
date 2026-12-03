//! Point-in-time host memory and CPU accounting from procfs.
//!
//! These are observations, not promises. Android/Termux exposes the same
//! interfaces, but OEM kernels and cgroup limits can differ.

use std::path::Path;

pub const CLOCK_TICKS_PER_SECOND: u64 = 100;

#[derive(Debug, Clone, Copy)]
pub struct MemoryInfo {
    pub available_bytes: u64,
    pub total_bytes: u64,
}

pub fn memory_info() -> Option<MemoryInfo> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut available_kib = None;
    let mut total_kib = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            available_kib = rest.split_whitespace().next()?.parse::<u64>().ok();
        } else if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    Some(MemoryInfo {
        available_bytes: available_kib?.checked_mul(1024)?,
        total_bytes: total_kib?.checked_mul(1024)?,
    })
}

/// Sum of user and system CPU time for a process, in clock ticks.
pub fn process_cpu_ticks(pid: u32) -> Option<u64> {
    let text =
        std::fs::read_to_string(Path::new("/proc").join(pid.to_string()).join("stat")).ok()?;
    // The comm field may contain spaces and parentheses; fields resume after
    // the final ')'. utime and stime are fields 14 and 15 overall.
    let close = text.rfind(')')?;
    let fields: Vec<&str> = text[close + 1..].split_whitespace().collect();
    let utime = fields.get(11)?.parse::<u64>().ok()?;
    let stime = fields.get(12)?.parse::<u64>().ok()?;
    utime.checked_add(stime)
}

/// Kernel start time of a process in clock ticks since boot.
///
/// Combined with the PID this distinguishes a live worker from an unrelated
/// process that later reused the same PID.
pub fn process_start_ticks(pid: u32) -> Option<u64> {
    let text =
        std::fs::read_to_string(Path::new("/proc").join(pid.to_string()).join("stat")).ok()?;
    let close = text.rfind(')')?;
    let fields: Vec<&str> = text[close + 1..].split_whitespace().collect();
    // starttime is field 22 overall, index 19 after the comm field.
    fields.get(19)?.parse::<u64>().ok()
}

/// Resident set size from procfs, a point-in-time observation.
pub fn process_rss_bytes(pid: u32) -> Option<u64> {
    let text =
        std::fs::read_to_string(Path::new("/proc").join(pid.to_string()).join("status")).ok()?;
    let kib = text
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    kib.checked_mul(1024)
}

pub fn ticks_to_millis(ticks: u64) -> u64 {
    ticks.saturating_mul(1000) / CLOCK_TICKS_PER_SECOND
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_own_cpu_time() {
        let ticks = process_cpu_ticks(std::process::id());
        assert!(ticks.is_some(), "procfs stat should be readable on Linux");
    }

    #[test]
    fn reads_own_resident_memory() {
        assert!(process_rss_bytes(std::process::id()).is_some());
    }

    #[test]
    fn reads_own_start_time() {
        let ticks = process_start_ticks(std::process::id());
        assert!(
            ticks.is_some(),
            "procfs starttime should be readable on Linux"
        );
    }

    #[test]
    fn reads_plausible_memory() {
        if let Some(info) = memory_info() {
            assert!(info.total_bytes > 0);
            assert!(info.available_bytes <= info.total_bytes);
        }
    }
}
