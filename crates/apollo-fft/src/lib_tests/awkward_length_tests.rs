//! Correctness sweep over awkward lengths: primes, prime powers, lengths
//! with prime factors above the supported radix set {2,3,5,7,11,13,17,23}
//! (19, 29, 31, 37, ...), and their neighbours — the class of lengths the
//! KW-SOL-002 report found panicking at n = 380 (= 2^2 * 5 * 19) through the
//! kwavers PSTD route.
//!
//! Every length is checked against a naive O(n^2) DFT computed in the test,
//! plus a forward/inverse roundtrip and Parseval's identity. Each length is
//! exercised inside `catch_unwind` so a single run reports a verdict for
//! every length even if some route panics.

#![cfg_attr(
    test,
    expect(
        clippy::unwrap_used,
        reason = "ratchet APOLLO-UNWRAP-1: pre-existing debt"
    )
)]

use crate::application::execution::plan::fft::dimension_1d::strategy::PlanStrategy;
use crate::*;
use eunomia::Complex64;
use leto::{Array1, Array2};

/// Deterministic pseudo-random input (LCG), reproducible across runs.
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

fn strategy_name(n: usize) -> String {
    let plan = FftPlan1D::<f64>::new(Shape1D::new(n).unwrap());
    match &plan.strategy {
        PlanStrategy::Identity => "Identity".to_string(),
        PlanStrategy::ShortWinograd => "ShortWinograd".to_string(),
        PlanStrategy::FourStep => "FourStep".to_string(),
        PlanStrategy::PowerOfTwo { .. } => "PowerOfTwo".to_string(),
        PlanStrategy::GoodThomas { n1, n2 } => format!("GoodThomas({n1}x{n2})"),
        PlanStrategy::Composite { radices } => format!("Composite({radices:?})"),
        PlanStrategy::Rader => "Rader".to_string(),
        PlanStrategy::Bluestein => "Bluestein".to_string(),
    }
}

/// One length's verdict: max abs error of the plan forward transform against
/// the naive DFT, plus roundtrip error. Panics are captured by the caller.
fn check_length(n: usize) -> (f64, f64) {
    let x = test_signal(n);
    let expected = naive_dft(&x);
    let xmax = x.iter().map(|c| c.norm()).fold(0.0f64, f64::max);

    // Plan route on slices.
    let plan = FftPlan1D::<f64>::new(Shape1D::new(n).unwrap());
    let mut buf = x.clone();
    plan.forward_complex_slice_inplace(&mut buf);
    let fwd_err = buf
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max);

    // One-shot route must agree with the plan route.
    let arr = Array1::from_shape_fn([n], |[i]| x[i]);
    let oneshot = fft_1d_complex(&arr);
    for (a, b) in oneshot.iter().zip(&buf) {
        assert!(
            (a - b).norm() <= 1e-9 * xmax.max(1.0),
            "n={n}: one-shot and plan routes disagree"
        );
    }

    // Roundtrip through the normalized inverse.
    let mut rt = buf.clone();
    plan.inverse_complex_slice_inplace(&mut rt);
    let rt_err = rt
        .iter()
        .zip(&x)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max);

    // Parseval: sum |X|^2 == n * sum |x|^2.
    let lhs: f64 = buf.iter().map(|c| c.norm_sqr()).sum();
    let rhs: f64 = n as f64 * x.iter().map(|c| c.norm_sqr()).sum::<f64>();
    assert!(
        (lhs - rhs).abs() <= 1e-6 * rhs,
        "n={n}: Parseval violated ({lhs} vs {rhs})"
    );

    (fwd_err, rt_err)
}

fn sweep_lengths() -> Vec<usize> {
    let mut v: Vec<usize> = (2..=130).collect();
    v.extend([
        // neighbours of 380 and the length itself
        376, 377, 378, 379, 380, 381, 382, 383, 384, // primes
        131, 191, 251, 389, 1009, 1013, 2053, // prime powers incl. unsupported primes
        169, 289, 361, 529, 841, 961, 2197, // awkward composites with a prime factor > 23
        57, 76, 95, 133, 202, 404, 437, 570, 760, 999, 1023, 1025, 1140, 2047,
        // smooth controls
        192, 360, 720, 1000, 1024, 2048, 4096,
    ]);
    v.sort_unstable();
    v.dedup();
    v
}

#[test]
fn awkward_length_sweep_matches_naive_dft() {
    let mut failures: Vec<String> = Vec::new();
    let mut table: Vec<String> = Vec::new();
    for n in sweep_lengths() {
        let route = strategy_name(n);
        let verdict = std::panic::catch_unwind(|| check_length(n));
        match verdict {
            Ok((fwd_err, rt_err)) => {
                let tol = 5e-9 * (n as f64) * 1.0;
                table.push(format!(
                    "n={n:5} route={route:24} fwd_err={fwd_err:.3e} rt_err={rt_err:.3e}"
                ));
                if fwd_err > tol || rt_err > tol {
                    failures.push(format!(
                        "n={n} route={route}: fwd_err={fwd_err:.3e} rt_err={rt_err:.3e} tol={tol:.3e}"
                    ));
                }
            }
            Err(_) => {
                table.push(format!("n={n:5} route={route:24} PANIC"));
                failures.push(format!("n={n} route={route}: PANICKED"));
            }
        }
    }
    for line in &table {
        println!("{line}");
    }
    assert!(
        failures.is_empty(),
        "awkward-length sweep failures:\n{}",
        failures.join("\n")
    );
}

/// The same awkward lengths at f32, through the plan route.
#[test]
fn awkward_lengths_at_f32_match_naive_dft() {
    use eunomia::Complex32;
    for &n in &[19usize, 57, 361, 379, 380, 381, 570, 1023] {
        let x = test_signal(n);
        let expected = naive_dft(&x);
        let plan = FftPlan1D::<f32>::new(Shape1D::new(n).unwrap());
        let mut buf: Vec<Complex32> = x
            .iter()
            .map(|c| Complex32::new(c.re as f32, c.im as f32))
            .collect();
        plan.forward_complex_slice_inplace(&mut buf);
        let mut max_err = 0.0f64;
        for (a, b) in buf.iter().zip(&expected) {
            max_err = max_err.max((a.re as f64 - b.re).hypot(a.im as f64 - b.im));
        }
        assert!(
            max_err < 2e-3,
            "f32 n={n}: max_err {max_err:.3e} against naive DFT"
        );
    }
}

/// The real-input route at awkward lengths: full-spectrum output must
/// match the naive DFT of the real signal, and the half-spectrum entry
/// points kwavers uses must agree with it.
#[test]
fn real_fft_at_awkward_lengths_matches_naive() {
    for &n in &[361usize, 379, 380, 570, 1023] {
        let x: Vec<f64> = test_signal(n).iter().map(|c| c.re).collect();
        let xc: Vec<Complex64> = x.iter().map(|&r| Complex64::new(r, 0.0)).collect();
        let expected = naive_dft(&xc);
        let full = fft_1d_slice(&x);
        assert_eq!(full.len(), n);
        let mut max_err = 0.0f64;
        for (a, b) in full.iter().zip(&expected) {
            max_err = max_err.max((a - b).norm());
        }
        assert!(max_err < 1e-9, "rfft n={n}: max_err {max_err:.3e}");
        let half = fft_1d_slice_half(&x);
        assert_eq!(half.len(), n / 2 + 1);
        for (a, b) in half.iter().zip(&expected) {
            assert!(
                (a - b).norm() < 1e-9,
                "rfft half n={n}: disagreement with full spectrum"
            );
        }
    }
}

/// A 3-D grid with a 380 axis (the general PSTD shape) transforms
/// correctly and roundtrips.
#[test]
fn three_dimensional_grid_with_380_axis_roundtrips() {
    use leto::Array3;
    let (nx, ny, nz) = (8usize, 380usize, 8usize);
    let data = Array3::from_shape_fn([nx, ny, nz], |[i, j, k]| {
        let t = (i * ny * nz + j * nz + k) as f64;
        Complex64::new((0.05 * t).sin(), (0.03 * t).cos())
    });
    let spectrum = fft_3d_complex(&data);
    // Verified by Parseval on the full spectrum plus the roundtrip below
    // (a per-line naive check is not separable across the other two axes).
    let lhs: f64 = spectrum.iter().map(|c| c.norm_sqr()).sum();
    let rhs: f64 = (nx * ny * nz) as f64 * data.iter().map(|c| c.norm_sqr()).sum::<f64>();
    assert!(
        (lhs - rhs).abs() <= 1e-6 * rhs,
        "3D Parseval violated ({lhs} vs {rhs})"
    );
    let back = ifft_3d_complex(&spectrum);
    let mut max_err = 0.0f64;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                max_err = max_err.max((back[[i, j, k]] - data[[i, j, k]]).norm());
            }
        }
    }
    assert!(max_err < 1e-9, "3D roundtrip max_err {max_err:.3e}");
}

/// The 2-D route kwavers' PSTD takes: a grid axis of length 380 must
/// transform correctly in both orientations.
#[test]
fn two_dimensional_grid_with_380_axis_matches_naive() {
    for (nx, ny) in [(16usize, 380usize), (380, 16), (24, 380)] {
        let data = Array2::from_shape_fn([nx, ny], |[i, j]| {
            let t = (i * ny + j) as f64;
            Complex64::new((0.11 * t).sin(), (0.07 * t).cos())
        });
        // Reference: naive DFT along each axis, separably.
        let mut expected: Vec<Vec<Complex64>> = (0..nx)
            .map(|i| (0..ny).map(|j| data[[i, j]]).collect())
            .collect();
        for row in expected.iter_mut() {
            *row = naive_dft(row);
        }
        let mut expected2: Vec<Vec<Complex64>> = vec![vec![Complex64::new(0.0, 0.0); ny]; nx];
        for j in 0..ny {
            let col: Vec<Complex64> = (0..nx).map(|i| expected[i][j]).collect();
            let tcol = naive_dft(&col);
            for i in 0..nx {
                expected2[i][j] = tcol[i];
            }
        }
        let actual = fft_2d_complex(&data);
        let mut max_err = 0.0f64;
        for i in 0..nx {
            for j in 0..ny {
                max_err = max_err.max((actual[[i, j]] - expected2[i][j]).norm());
            }
        }
        assert!(
            max_err < 1e-6,
            "2D ({nx}x{ny}): max_err {max_err:.3e} against naive separable DFT"
        );
        // Roundtrip.
        let back = ifft_2d_complex(&actual);
        for i in 0..nx {
            for j in 0..ny {
                assert!(
                    (back[[i, j]] - data[[i, j]]).norm() < 1e-9,
                    "2D ({nx}x{ny}) roundtrip drift at ({i},{j})"
                );
            }
        }
    }
}

/// The route advisory records the efficiency class of the selected route:
/// shaped routes need no warning, primes report `Prime`, and lengths that
/// fall to the general chirp-Z route — or factor through a prime outside
/// the shaped radix set — report `General`.
#[test]
fn route_advisory_classifies_representative_lengths() {
    let cases: [(usize, RouteAdvisory); 10] = [
        (168, RouteAdvisory::Shaped),   // 2^3 x 3 x 7 composite
        (1024, RouteAdvisory::Shaped),  // power of two
        (167, RouteAdvisory::Prime),    // prime -> Rader
        (379, RouteAdvisory::Prime),    // prime -> Rader
        (380, RouteAdvisory::General),  // Good-Thomas 19 x 20 (19 unshaped)
        (999, RouteAdvisory::General),  // Good-Thomas 37 x 27 (37 unshaped)
        (2047, RouteAdvisory::General), // Good-Thomas 89 x 23 (89 unshaped)
        (361, RouteAdvisory::General),  // 19^2 -> Bluestein
        (841, RouteAdvisory::General),  // 29^2 -> Bluestein
        (570, RouteAdvisory::General),  // Good-Thomas 19 x 30 (19 unshaped)
    ];
    for (n, expected) in cases {
        let plan = FftPlan1D::<f64>::new(Shape1D::new(n).unwrap());
        assert_eq!(
            plan.route_advisory(),
            expected,
            "n={n}: advisory should be {expected:?}"
        );
    }
}
