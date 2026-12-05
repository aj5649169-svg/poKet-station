//! Latency sample summarisation for the link lab.
//!
//! Percentiles are nearest-rank over the observed samples; no distribution is
//! assumed and no sample is extrapolated. Timings are informational: they are
//! host loopback measurements, not phone or Wi-Fi results.

use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct LatencySummary {
    pub samples: usize,
    pub min_us: u64,
    pub p50_us: u64,
    pub p90_us: u64,
    pub p99_us: u64,
    pub max_us: u64,
    pub mean_us: u64,
}

impl LatencySummary {
    pub fn p50_ms(&self) -> f64 {
        self.p50_us as f64 / 1000.0
    }

    pub fn p99_ms(&self) -> f64 {
        self.p99_us as f64 / 1000.0
    }
}

/// Summarise observed round-trip samples. An empty sample set is an error
/// rather than a fabricated zero.
pub fn summarize(samples: &[u64]) -> Option<LatencySummary> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let total: u128 = sorted.iter().map(|value| u128::from(*value)).sum();
    let mean = u64::try_from(total / sorted.len() as u128).unwrap_or(u64::MAX);
    Some(LatencySummary {
        samples: sorted.len(),
        min_us: sorted[0],
        p50_us: percentile(&sorted, 50),
        p90_us: percentile(&sorted, 90),
        p99_us: percentile(&sorted, 99),
        max_us: sorted[sorted.len() - 1],
        mean_us: mean,
    })
}

/// Nearest-rank percentile: the smallest value whose rank covers `percent`.
fn percentile(sorted: &[u64], percent: usize) -> u64 {
    debug_assert!(!sorted.is_empty());
    let rank = (percent * sorted.len()).div_ceil(100).max(1);
    sorted[rank.min(sorted.len()) - 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_percentiles_are_exact() {
        let samples: Vec<u64> = (1..=100).collect();
        let summary = summarize(&samples).expect("summary");
        assert_eq!(summary.min_us, 1);
        assert_eq!(summary.max_us, 100);
        assert_eq!(summary.p50_us, 50);
        assert_eq!(summary.p90_us, 90);
        assert_eq!(summary.p99_us, 99);
        assert_eq!(summary.mean_us, 50);
        assert_eq!(summary.samples, 100);
    }

    #[test]
    fn small_samples_use_the_observed_values() {
        let summary = summarize(&[7, 3, 11]).expect("summary");
        assert_eq!((summary.min_us, summary.p50_us, summary.p99_us), (3, 7, 11));
        assert_eq!(summary.mean_us, 7);
    }

    #[test]
    fn empty_samples_are_not_summarised() {
        assert!(summarize(&[]).is_none());
    }
}
