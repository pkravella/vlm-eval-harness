//! Tells a real latency change from normal variation between runs.

use serde::Serialize;

/// Fewer runs than this on either side can't show how much a setup varies.
pub const MIN_RUNS: usize = 3;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Noise {
    /// Changes up to about this size, in percent, can be chance.
    pub margin_pct: f64,
    pub within_noise: bool,
}

/// One-sided 95% critical values of Student's t for 1 to 30 degrees of freedom.
const T_95: [f64; 30] = [
    6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812, 1.796, 1.782, 1.771,
    1.761, 1.753, 1.746, 1.740, 1.734, 1.729, 1.725, 1.721, 1.717, 1.714, 1.711, 1.708, 1.706,
    1.703, 1.701, 1.699, 1.697,
];

/// Geometric mean, so the ratio of two means matches the test in `compare`.
pub fn mean(runs: &[f64]) -> Option<f64> {
    match runs {
        [] => None,
        [only] => Some(*only),
        _ => Some(log_stats(runs).0.exp()),
    }
}

/// Welch's t-test on log latency, one value per run. `None` with too few runs.
pub fn compare(baseline: &[f64], candidate: &[f64]) -> Option<Noise> {
    if baseline.len().min(candidate.len()) < MIN_RUNS {
        return None;
    }
    let (b_mean, b_var) = log_stats(baseline);
    let (c_mean, c_var) = log_stats(candidate);
    let (b_n, c_n) = (baseline.len() as f64, candidate.len() as f64);
    let (b_err, c_err) = (b_var / b_n, c_var / c_n);
    let err = b_err + c_err;
    let margin = if err > 0.0 {
        let df = err * err / (b_err * b_err / (b_n - 1.0) + c_err * c_err / (c_n - 1.0));
        // Rounding down is the cautious direction. The nudge absorbs float error on whole values.
        let df = ((df + 1e-9).floor() as usize).clamp(1, T_95.len());
        T_95[df - 1] * err.sqrt()
    } else {
        0.0
    };
    Some(Noise {
        margin_pct: (margin.exp() - 1.0) * 100.0,
        within_noise: (c_mean - b_mean).abs() <= margin,
    })
}

/// Mean and sample variance of the logs.
fn log_stats(runs: &[f64]) -> (f64, f64) {
    let logs: Vec<f64> = runs.iter().map(|v| v.max(1e-6).ln()).collect();
    let n = logs.len() as f64;
    let mean = logs.iter().sum::<f64>() / n;
    let var = logs.iter().map(|l| (l - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (mean, var)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_is_exact_for_one_run_and_geometric_for_more() {
        assert_eq!(mean(&[]), None);
        assert_eq!(mean(&[12.3]), Some(12.3));
        assert!((mean(&[10.0, 40.0]).unwrap() - 20.0).abs() < 1e-9);
    }

    #[test]
    fn noise_needs_three_runs_on_each_side() {
        assert!(compare(&[10.0, 11.0], &[10.0, 11.0, 12.0]).is_none());
        assert!(compare(&[10.0, 11.0, 12.0], &[10.0]).is_none());
        assert!(compare(&[10.0, 11.0, 12.0], &[10.0, 11.0, 12.0]).is_some());
    }

    #[test]
    fn a_change_smaller_than_the_spread_is_noise() {
        // Averages 10% apart, but single runs vary by 40%.
        let n = compare(&[100.0, 140.0, 110.0], &[110.0, 154.0, 121.0]).unwrap();
        assert!(n.within_noise && n.margin_pct > 10.0, "{n:?}");
    }

    #[test]
    fn a_change_larger_than_the_spread_is_real_in_both_directions() {
        let (slow, fast) = ([120.0, 121.0, 119.0], [100.0, 101.0, 99.0]);
        for (b, c) in [(slow, fast), (fast, slow)] {
            let n = compare(&b, &c).unwrap();
            assert!(!n.within_noise && n.margin_pct < 5.0, "{n:?}");
        }
    }

    #[test]
    fn matches_a_hand_computed_welch_margin() {
        // ln values: baseline 0, 0.1, 0.2 and candidate 0.3, 0.4, 0.5. Both have variance 0.01,
        // so the standard error is sqrt(0.02 / 3), with 4 degrees of freedom and t = 2.132.
        let exp = |v: [f64; 3]| v.map(f64::exp);
        let n = compare(&exp([0.0, 0.1, 0.2]), &exp([0.3, 0.4, 0.5])).unwrap();
        let expected = ((2.132 * (0.02_f64 / 3.0).sqrt()).exp() - 1.0) * 100.0;
        assert!((n.margin_pct - expected).abs() < 1e-6, "{n:?} {expected}");
        assert!(!n.within_noise);
    }

    #[test]
    fn identical_runs_have_no_noise() {
        let n = compare(&[10.0; 3], &[10.0; 3]).unwrap();
        assert_eq!(n.margin_pct, 0.0);
        assert!(n.within_noise);
        assert!(!compare(&[10.0; 3], &[11.0; 3]).unwrap().within_noise);
    }
}
