//! Every size in the ShortWinograd catalog builds a plan that transforms.
//!
//! `FftPlan1D::new` initializes its three executor pointers to the identity
//! and the ShortWinograd arm overwrites them through a macro chain keyed on
//! `n`. The catalog ([`SHORT_WINOGRAD_SIZES`]), the per-scalar codelet lists,
//! and that chain are three separately maintained lists; if they drift, a
//! size can select the ShortWinograd route while keeping identity
//! executors, and the plan then returns its input unchanged in every
//! direction. The construction-time assertion in `FftPlan1D::new` is the
//! primary guard; this sweep is the regression net behind it: a plan at
//! every catalog size, for both scalars, its forward output checked against
//! a naive DFT computed here and checked to differ from the input, so a
//! size dropping out of the assign chain fails the suite even if the
//! assertion is ever lost.
//!
//! Tolerances are the awkward-length sweep's: `5e-9 * n` at f64 (the naive
//! oracle's own accumulation bound at these lengths is ~`n^2 * eps`, two
//! orders below it) and the f32 spot check's `2e-3` (the largest length here
//! is 400, below the 1023 that bound already covers). An identity plan errs
//! by the size of the spectrum itself, orders of magnitude above both.

#![cfg_attr(
    test,
    expect(
        clippy::unwrap_used,
        reason = "ratchet APOLLO-UNWRAP-1: pre-existing debt"
    )
)]

use crate::application::execution::kernel::mixed_radix::traits::SHORT_WINOGRAD_SIZES;
use crate::*;
use eunomia::{Complex32, Complex64};

/// Deterministic pseudo-random input (LCG), reproducible across runs.
/// The same generator as the awkward-length sweep.
fn test_signal(n: usize) -> Vec<Complex64> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (n as u64).wrapping_mul(0x2545_F491_4F6C_DD1D);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let re = ((state >> 33) as f64) / (u32::MAX as f64) - 0.5;
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let im = ((state >> 33) as f64) / (u32::MAX as f64) - 0.5;
            Complex64::new(re, im)
        })
        .collect()
}

/// Naive forward DFT, the independent reference.
fn naive_dft(x: &[Complex64]) -> Vec<Complex64> {
    let n = x.len();
    let mut out = vec![Complex64::new(0.0, 0.0); n];
    for (k, o) in out.iter_mut().enumerate() {
        let mut acc = Complex64::new(0.0, 0.0);
        for (j, &xj) in x.iter().enumerate() {
            let ang = -2.0 * std::f64::consts::PI * ((j * k) % n) as f64 / n as f64;
            acc += xj * Complex64::new(ang.cos(), ang.sin());
        }
        *o = acc;
    }
    out
}

#[test]
fn winograd_catalog_plans_match_naive_dft_f64() {
    for &n in SHORT_WINOGRAD_SIZES {
        let x = test_signal(n);
        let expected = naive_dft(&x);
        let plan = FftPlan1D::<f64>::new(Shape1D::new(n).unwrap());
        let mut buf = x.clone();
        plan.forward_complex_slice_inplace(&mut buf);
        let tol = 5e-9 * n as f64;
        let mut max_err = 0.0f64;
        let mut max_move = 0.0f64;
        for ((a, b), x0) in buf.iter().zip(&expected).zip(&x) {
            max_err = max_err.max((a - b).norm());
            max_move = max_move.max((a - x0).norm());
        }
        assert!(
            max_err <= tol,
            "n={n}: plan forward differs from naive DFT by {max_err:.3e} (tol {tol:.3e})"
        );
        assert!(
            max_move > 10.0 * tol,
            "n={n}: plan forward returned its input unchanged"
        );
    }
}

#[test]
fn winograd_catalog_plans_match_naive_dft_f32() {
    for &n in SHORT_WINOGRAD_SIZES {
        let x = test_signal(n);
        let expected = naive_dft(&x);
        let plan = FftPlan1D::<f32>::new(Shape1D::new(n).unwrap());
        let mut buf: Vec<Complex32> = x
            .iter()
            .map(|c| Complex32::new(c.re as f32, c.im as f32))
            .collect();
        let input = buf.clone();
        plan.forward_complex_slice_inplace(&mut buf);
        let mut max_err = 0.0f64;
        let mut max_move = 0.0f64;
        for ((a, b), x0) in buf.iter().zip(&expected).zip(&input) {
            max_err = max_err.max((f64::from(a.re) - b.re).hypot(f64::from(a.im) - b.im));
            max_move = max_move.max(
                (f64::from(a.re) - f64::from(x0.re)).hypot(f64::from(a.im) - f64::from(x0.im)),
            );
        }
        assert!(
            max_err < 2e-3,
            "n={n}: f32 plan forward differs from naive DFT by {max_err:.3e}"
        );
        assert!(
            max_move > 2e-2,
            "n={n}: f32 plan forward returned its input unchanged"
        );
    }
}
