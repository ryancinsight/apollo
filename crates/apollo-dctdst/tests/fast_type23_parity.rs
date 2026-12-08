//! The Type-II and Type-III fast paths must compute what the direct kernels do.
//!
//! The direct kernels are the specification: each evaluates its defining sum
//! term by term. The fast paths reach the same values through an FFT of a
//! symmetric or half-shifted extension, which shares no code with them. That
//! makes the direct kernel a genuine oracle rather than a second opinion from
//! the same source.
//!
//! A roundtrip cannot substitute for this differential. DCT-III is the
//! inverse of DCT-II (and DST-III of DST-II) up to scale, so a convention
//! error *shared* by the paired fast kernels — the same wrong extension sign
//! or index offset in both — cancels under III∘II and the roundtrip returns
//! the input while both kernels are wrong. Only comparing each kernel
//! against its own defining sum pins it individually.
//!
//! One asymmetry is inherited from the crate's layout: the `direct` module
//! carries no DCT-III, whose direct form lives in `apollo_dctdst_core` (the
//! same oracle the boundary-impulse unit test uses). The other three
//! differentials use the `direct` kernels, as in the Type-I/IV parity file.
//!
//! # Tolerance
//!
//! Derived from the accumulation, not fitted to the observed error — the
//! same derivation as the Type-I/IV parity file, whose bound this file
//! reuses verbatim.
//!
//! The direct kernel is the weaker of the two paths and sets the bound. It
//! sums `N` terms sequentially, each at most `2 * max|x|`, so its partial
//! sums reach `O(N * max|x|)` and sequential accumulation of `N` such terms
//! carries relative error `O(N * eps)`. The absolute bound is therefore
//! `O(N^2 * eps * max|x|)`. The FFT path is the stronger one —
//! `O(log M * eps)` over `M ~ 2N` — so it does not enter.
//!
//! The bound separates cleanly from what the test exists to catch. A sign or
//! index error in an extension puts the error at the scale of the output
//! itself — `O(N * max|x|)`, order 1e2 at these lengths — which is ten or more
//! orders above `N^2 * eps * max|x|`.

use apollo_dctdst::infrastructure::kernel::{direct, fast};

/// `N^2 * eps * max|x|`, with a small constant for the sum of both paths.
fn tolerance(n: usize, signal: &[f64]) -> f64 {
    let peak = signal.iter().fold(0.0f64, |acc, x| acc.max(x.abs()));
    4.0 * (n * n) as f64 * f64::EPSILON * peak
}

/// Deterministic and asymmetric: a symmetric signal can mask a sign error in
/// an odd extension, and a constant one masks index shifts entirely.
fn signal(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t = i as f64 / n as f64;
            (5.0 * t).sin() + 0.4 * (17.0 * t).cos() - 0.3 * t + 0.1
        })
        .collect()
}

/// Lengths spanning the routing families: powers of two, smooth composites,
/// primes, and `361 = 19²` with its neighbours — the same set as the
/// Type-I/IV parity file. Every length is at or above `FAST_THRESHOLD`, so
/// every call below exercises the fast kernels rather than a direct fallback.
const LENGTHS: [usize; 12] = [16, 17, 24, 31, 32, 48, 64, 100, 127, 360, 361, 362];

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f64, f64::max)
}

#[test]
fn dct2_fast_matches_the_direct_kernel() {
    for n in LENGTHS {
        let x = signal(n);
        let (mut fast_out, mut direct_out) = (vec![0.0; n], vec![0.0; n]);
        fast::dct2_fast(&x, &mut fast_out);
        direct::dct2(&x, &mut direct_out);
        let err = max_abs_diff(&fast_out, &direct_out);
        assert!(
            err <= tolerance(n, &x),
            "DCT-II at n = {n}: fast path differs from direct by {err:e}, bound {:e}",
            tolerance(n, &x)
        );
    }
}

#[test]
fn dst2_fast_matches_the_direct_kernel() {
    for n in LENGTHS {
        let x = signal(n);
        let (mut fast_out, mut direct_out) = (vec![0.0; n], vec![0.0; n]);
        fast::dst2_fast(&x, &mut fast_out);
        direct::dst2(&x, &mut direct_out);
        let err = max_abs_diff(&fast_out, &direct_out);
        assert!(
            err <= tolerance(n, &x),
            "DST-II at n = {n}: fast path differs from direct by {err:e}, bound {:e}",
            tolerance(n, &x)
        );
    }
}

#[test]
fn dct3_fast_matches_the_direct_kernel() {
    for n in LENGTHS {
        let x = signal(n);
        let (mut fast_out, mut direct_out) = (vec![0.0; n], vec![0.0; n]);
        fast::dct3_fast(&x, &mut fast_out);
        // The `direct` module has no DCT-III; the core crate's function is
        // the defining-sum oracle, as in the boundary-impulse unit test.
        apollo_dctdst_core::dct3(&x, &mut direct_out);
        let err = max_abs_diff(&fast_out, &direct_out);
        assert!(
            err <= tolerance(n, &x),
            "DCT-III at n = {n}: fast path differs from direct by {err:e}, bound {:e}",
            tolerance(n, &x)
        );
    }
}

#[test]
fn dst3_fast_matches_the_direct_kernel() {
    for n in LENGTHS {
        let x = signal(n);
        let (mut fast_out, mut direct_out) = (vec![0.0; n], vec![0.0; n]);
        fast::dst3_fast(&x, &mut fast_out);
        direct::dst3(&x, &mut direct_out);
        let err = max_abs_diff(&fast_out, &direct_out);
        assert!(
            err <= tolerance(n, &x),
            "DST-III at n = {n}: fast path differs from direct by {err:e}, bound {:e}",
            tolerance(n, &x)
        );
    }
}

/// The shared kernel must agree with the two single-output kernels exactly.
///
/// It runs the same FFT and reads both projections from one post-twiddled
/// value, so any difference means the pair and the singles have drifted apart
/// — the failure mode a shared kernel exists to prevent and can also cause.
#[test]
fn dct2_dst2_pair_matches_the_single_output_kernels() {
    for n in LENGTHS {
        let x = signal(n);
        let (mut pair_dct, mut pair_dst) = (vec![0.0; n], vec![0.0; n]);
        fast::dct2_dst2_fast(&x, &mut pair_dct, &mut pair_dst);

        let (mut single_dct, mut single_dst) = (vec![0.0; n], vec![0.0; n]);
        fast::dct2_fast(&x, &mut single_dct);
        fast::dst2_fast(&x, &mut single_dst);

        assert_eq!(pair_dct, single_dct, "DCT-II pair vs single at n = {n}");
        assert_eq!(pair_dst, single_dst, "DST-II pair vs single at n = {n}");
    }
}
