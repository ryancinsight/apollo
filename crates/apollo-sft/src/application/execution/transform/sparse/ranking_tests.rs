//! Regression tests for overflow/underflow-safe top-K ranking and checked
//! capacity arithmetic in [`SparseFftPlan`] (#885).

use super::plan::select_top_k;
use super::SparseFftPlan;
use eunomia::Complex64;

#[test]
fn select_top_k_retains_stronger_tone_past_norm_sqr_overflow() {
    let candidates = [
        (0, Complex64::new(1.0e200, 0.0)),
        (1, Complex64::new(1.0e250, 0.0)),
    ];
    let top = select_top_k(&candidates, 1);
    assert_eq!(top, vec![(1, Complex64::new(1.0e250, 0.0))]);
}

#[test]
fn select_top_k_retains_stronger_tone_below_norm_sqr_underflow() {
    let candidates = [
        (0, Complex64::new(1.0e-170, 0.0)),
        (1, Complex64::new(1.0e-165, 0.0)),
    ];
    let top = select_top_k(&candidates, 1);
    assert_eq!(top, vec![(1, Complex64::new(1.0e-165, 0.0))]);
}

#[test]
fn forward_retains_stronger_overflow_magnitude_bin() {
    // Construct a 2-point signal whose DFT bins both overflow `norm_sqr()`
    // (> 1.34e154) with bin 1 strictly stronger than bin 0:
    // X[0] = x[0] + x[1] = 0.5e250, X[1] = x[0] - x[1] = 1.5e250.
    let signal = [Complex64::new(1.0e250, 0.0), Complex64::new(-0.5e250, 0.0)];
    let plan = SparseFftPlan::new(2, 1).expect("plan");
    let spectrum = plan.forward(&signal).expect("forward");
    assert_eq!(spectrum.frequencies, vec![1]);
}

#[test]
fn forward_retains_stronger_underflow_magnitude_bin() {
    // Construct a 2-point signal whose DFT bins both flush `norm_sqr()` to 0.0
    // (< 2.22e-162) with bin 0 = 1e-170 and bin 1 = 1e-165.
    let weaker = 1.0e-170;
    let stronger = 1.0e-165;
    let signal = [
        Complex64::new(0.5 * (weaker + stronger), 0.0),
        Complex64::new(0.5 * (weaker - stronger), 0.0),
    ];
    let plan = SparseFftPlan::new(2, 1).expect("plan");
    let spectrum = plan.forward(&signal).expect("forward");
    assert_eq!(spectrum.frequencies, vec![1]);
}

#[test]
fn forward_handles_usize_max_sparsity_without_capacity_overflow() {
    let signal = [Complex64::new(1.0, 0.0); 16];
    let plan = SparseFftPlan::new(16, usize::MAX).expect("plan");
    assert_eq!(plan.bucket_count(), 16);
    let spectrum = plan.forward(&signal).expect("forward");
    assert_eq!(spectrum.frequencies, vec![0]);
}
