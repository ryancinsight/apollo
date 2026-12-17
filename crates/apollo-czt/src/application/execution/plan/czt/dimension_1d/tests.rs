//! Unit tests for 1D Chirp Z-Transform.

use super::plan::CztPlan;
use super::workspace::{forward_workspace_capacity, release_scratch, typed_scratch_capacities};
use crate::domain::contracts::error::CztError;
use apollo_fft::{PrecisionProfile, F16};
use eunomia::{assert_abs_diff_eq, assert_relative_eq};
use eunomia::{Complex32, Complex64};
use leto::Array1;

fn contiguous_array<T>(values: Vec<T>) -> Array1<T> {
    Array1::from_shape_vec([values.len()], values).expect("contiguous test input")
}

mod spiral_collapse_tests {
    use super::*;

    /// CZT with A=1, W=exp(-2pi*i/N), M=N equals the N-point DFT (spiral-collapse theorem).
    #[test]
    fn czt_with_dft_parameters_equals_dft() {
        let n = 8usize;
        let a = Complex64::new(1.0, 0.0);
        let w = Complex64::from_polar(1.0, -std::f64::consts::TAU / n as f64);
        let input = Array1::from_shape_fn([n], |[i]| {
            Complex64::new((i as f64 * 0.7).sin(), (i as f64 * 0.3).cos())
        });
        let plan = CztPlan::new(n, n, a, w).expect("valid DFT plan");
        let fast = plan.forward(&input).expect("fast");
        let direct = plan.forward_direct(&input).expect("direct");
        for (k, (cv, dv)) in fast.iter().zip(direct.iter()).enumerate() {
            let err = (cv - dv).norm();
            assert!(err < 1e-10, "CZT != DFT at k={k}: err={err}");
        }
    }

    /// Bluestein fast path matches direct for multiple non-trivial (N, M) pairs.
    #[test]
    fn czt_bluestein_equals_direct_for_fixed_inputs() {
        for (n, m) in [(3usize, 3usize), (5, 7), (11, 11), (13, 8)] {
            let a = Complex64::from_polar(0.9, 0.3);
            let w = Complex64::from_polar(1.0, -std::f64::consts::TAU / n as f64 * 0.8);
            let inp = Array1::from_shape_fn([n], |[i]| {
                Complex64::new((i as f64 * 0.31).sin(), -(i as f64 * 0.19).cos())
            });
            let plan = CztPlan::new(n, m, a, w).expect("valid");
            let fast = plan.forward(&inp).expect("fast");
            let direct = plan.forward_direct(&inp).expect("direct");
            for (k, (f, d)) in fast.iter().zip(direct.iter()).enumerate() {
                let err = (f - d).norm();
                assert!(err < 1e-9, "n={n} m={m} k={k} err={err}");
            }
        }
    }

    /// Theorem (Spiral-Collapse, independent cross-check): CZT(x, N, exp(-2πi/N), 1)
    /// equals the N-point DFT, verified here against `apollo_fft::fft_1d_complex`
    /// which is entirely independent of the CZT implementation path.
    #[test]
    fn czt_dft_parameters_match_independent_fft_implementation() {
        let n = 8usize;
        let a = Complex64::new(1.0, 0.0);
        let w = Complex64::from_polar(1.0, -std::f64::consts::TAU / n as f64);
        let input = Array1::from_shape_fn([n], |[i]| {
            Complex64::new((i as f64 * 0.7).sin(), (i as f64 * 0.3).cos())
        });
        let plan = CztPlan::new(n, n, a, w).expect("valid DFT plan");
        let czt_output = plan.forward(&input).expect("CZT forward");
        let fft_output = apollo_fft::fft_1d_complex(&input);
        for (k, (cv, fv)) in czt_output.iter().zip(fft_output.iter()).enumerate() {
            let err = (cv - fv).norm();
            assert!(
                err < 1e-9,
                "CZT does not match independent FFT at k={k}: czt={cv:?}, fft={fv:?}, err={err:.3e}"
            );
        }
    }

    #[test]
    fn rejects_zero_length() {
        let a = Complex64::new(1.0, 0.0);
        let w = Complex64::new(0.9, 0.1);
        assert!(matches!(
            CztPlan::new(0, 5, a, w),
            Err(CztError::EmptyLength)
        ));
        assert!(matches!(
            CztPlan::new(5, 0, a, w),
            Err(CztError::EmptyLength)
        ));
    }

    #[test]
    fn rejects_zero_a() {
        let a = Complex64::new(0.0, 0.0);
        let w = Complex64::new(0.9, 0.1);
        assert!(matches!(
            CztPlan::new(4, 4, a, w),
            Err(CztError::InvalidParameters)
        ));
    }
}

mod general_czt_tests {
    use super::*;

    #[test]
    fn direct_matches_reference_for_small_sequence() {
        let input = contiguous_array(vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(2.0, -1.0),
            Complex64::new(0.5, 0.25),
            Complex64::new(-0.75, 0.5),
        ]);
        let a = Complex64::new(1.0, 0.0);
        let w = Complex64::from_polar(1.0, -std::f64::consts::TAU / 8.0);
        let plan = CztPlan::new(input.size(), 4, a, w).expect("valid plan");
        let direct = plan.forward_direct(&input).expect("direct");
        let fast = plan.forward(&input).expect("fast");
        for (lhs, rhs) in direct.iter().zip(fast.iter()) {
            assert_relative_eq!(lhs.re, rhs.re, epsilon = 1.0e-9);
            assert_relative_eq!(lhs.im, rhs.im, epsilon = 1.0e-9);
        }
    }

    #[test]
    fn rejects_invalid_lengths() {
        assert!(matches!(
            CztPlan::new(0, 4, Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)),
            Err(CztError::EmptyLength)
        ));
        assert!(matches!(
            CztPlan::new(4, 0, Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)),
            Err(CztError::EmptyLength)
        ));
    }

    #[test]
    fn length_mismatch_is_rejected() {
        let plan = CztPlan::new(
            4,
            4,
            Complex64::new(1.0, 0.0),
            Complex64::from_polar(1.0, -std::f64::consts::TAU / 8.0),
        )
        .expect("valid plan");
        let bad = contiguous_array(vec![Complex64::new(0.0, 0.0); 3]);
        assert!(matches!(plan.forward(&bad), Err(CztError::LengthMismatch)));
        let good = contiguous_array(vec![Complex64::new(0.0, 0.0); 4]);
        let mut bad_output = contiguous_array(vec![Complex64::new(0.0, 0.0); 3]);
        assert!(matches!(
            plan.forward_into(&good, &mut bad_output),
            Err(CztError::LengthMismatch)
        ));
    }

    #[test]
    fn forward_into_matches_allocating_fast_path() {
        let input = contiguous_array(vec![
            Complex64::new(0.25, 0.5),
            Complex64::new(-0.75, 1.0),
            Complex64::new(1.25, -0.25),
            Complex64::new(0.5, 0.125),
            Complex64::new(-0.375, -0.75),
        ]);
        let plan = CztPlan::new(
            input.size(),
            7,
            Complex64::from_polar(1.0, 0.125),
            Complex64::from_polar(1.0, -std::f64::consts::TAU / 11.0),
        )
        .expect("valid plan");

        let expected = plan.forward(&input).expect("allocating fast path");
        let mut actual = Array1::<Complex64>::zeros([plan.output_len()]);
        plan.forward_into(&input, &mut actual)
            .expect("caller-owned fast path");

        for (lhs, rhs) in expected.iter().zip(actual.iter()) {
            assert_relative_eq!(lhs.re, rhs.re, epsilon = 1.0e-12);
            assert_relative_eq!(lhs.im, rhs.im, epsilon = 1.0e-12);
        }
    }

    #[test]
    fn forward_into_reuses_plan_convolution_workspace() {
        let input = contiguous_array(vec![
            Complex64::new(0.25, -0.5),
            Complex64::new(-0.75, 1.0),
            Complex64::new(1.25, 0.25),
            Complex64::new(0.5, -0.125),
            Complex64::new(-0.375, 0.75),
        ]);
        let plan = CztPlan::new(
            input.size(),
            7,
            Complex64::from_polar(1.0, 0.125),
            Complex64::from_polar(1.0, -std::f64::consts::TAU / 11.0),
        )
        .expect("valid plan");
        let mut first = Array1::<Complex64>::zeros([plan.output_len()]);
        let mut second = Array1::<Complex64>::zeros([plan.output_len()]);

        plan.forward_into(&input, &mut first)
            .expect("first caller-owned fast path");
        let capacity_after_first = forward_workspace_capacity();
        assert!(capacity_after_first >= plan.convolution_len());

        plan.forward_into(&input, &mut second)
            .expect("second caller-owned fast path");
        assert_eq!(forward_workspace_capacity(), capacity_after_first);
        release_scratch();
        assert_eq!(
            (typed_scratch_capacities(), forward_workspace_capacity()),
            ((0, 0), 0),
            "release must return every CZT pool to baseline"
        );
        plan.forward_into(&input, &mut second)
            .expect("caller-owned fast path after release");
        assert_eq!(
            forward_workspace_capacity(),
            capacity_after_first,
            "the pools must serve after release"
        );
        for (actual, expected) in second.iter().zip(first.iter()) {
            assert_relative_eq!(actual.re, expected.re, epsilon = 1.0e-12);
            assert_relative_eq!(actual.im, expected.im, epsilon = 1.0e-12);
        }
    }

    #[test]
    fn typed_paths_support_complex64_complex32_and_mixed_f16_storage() {
        let input64 = contiguous_array(vec![
            Complex64::new(0.25, 0.5),
            Complex64::new(-0.75, 1.0),
            Complex64::new(1.25, -0.25),
            Complex64::new(0.5, 0.125),
            Complex64::new(-0.375, -0.75),
        ]);
        let plan = CztPlan::new(
            input64.size(),
            7,
            Complex64::from_polar(1.0, 0.125),
            Complex64::from_polar(1.0, -std::f64::consts::TAU / 11.0),
        )
        .expect("valid plan");
        let expected = plan.forward(&input64).expect("reference");

        let mut out64 = Array1::<Complex64>::zeros([plan.output_len()]);
        plan.forward_typed_into(&input64, &mut out64, PrecisionProfile::HIGH_ACCURACY_F64)
            .expect("complex64 typed");
        for (actual, expected) in out64.iter().zip(expected.iter()) {
            assert_relative_eq!(actual.re, expected.re, epsilon = 1.0e-12);
            assert_relative_eq!(actual.im, expected.im, epsilon = 1.0e-12);
        }

        let input32 = input64.mapv(|value| Complex32::new(value.re as f32, value.im as f32));
        let mut out32 = Array1::<Complex32>::zeros([plan.output_len()]);
        plan.forward_typed_into(&input32, &mut out32, PrecisionProfile::LOW_PRECISION_F32)
            .expect("complex32 typed");
        for (actual, expected) in out32.iter().zip(expected.iter()) {
            assert!((f64::from(actual.re) - expected.re).abs() < 1.0e-5);
            assert!((f64::from(actual.im) - expected.im).abs() < 1.0e-5);
        }

        let input16 = input64.mapv(|value| {
            [
                F16::from_f32(value.re as f32),
                F16::from_f32(value.im as f32),
            ]
        });
        let mut out16 = Array1::from_elem([plan.output_len()], [F16::from_f32(0.0); 2]);
        plan.forward_typed_into(
            &input16,
            &mut out16,
            PrecisionProfile::MIXED_PRECISION_F16_F32,
        )
        .expect("mixed F16 typed");
        for (actual, expected) in out16.iter().zip(expected.iter()) {
            let re_bound = expected.re.abs() * 2.0_f64.powi(-10) + 2.0_f64.powi(-14);
            let im_bound = expected.im.abs() * 2.0_f64.powi(-10) + 2.0_f64.powi(-14);
            assert!((f64::from(actual[0].to_f32()) - expected.re).abs() <= re_bound);
            assert!((f64::from(actual[1].to_f32()) - expected.im).abs() <= im_bound);
        }
    }

    #[test]
    fn typed_path_rejects_profile_storage_mismatch() {
        let plan = CztPlan::new(
            4,
            4,
            Complex64::new(1.0, 0.0),
            Complex64::from_polar(1.0, -std::f64::consts::TAU / 8.0),
        )
        .expect("valid plan");
        let input = contiguous_array(vec![Complex32::new(1.0, 0.0); 4]);
        let mut output = Array1::<Complex32>::zeros([4]);
        assert!(matches!(
            plan.forward_typed_into(&input, &mut output, PrecisionProfile::HIGH_ACCURACY_F64),
            Err(CztError::PrecisionMismatch)
        ));
    }

    #[test]
    fn typed_complex32_forward_and_inverse_reuse_complex64_workspaces() {
        let n = 5usize;
        let input64 = Array1::from_shape_fn([n], |[i]| {
            Complex64::new((i as f64 * 0.23).sin(), (i as f64 * 0.41).cos())
        });
        let input32 = input64.mapv(|value| Complex32::new(value.re as f32, value.im as f32));
        let plan = CztPlan::new(
            n,
            n,
            Complex64::new(1.0, 0.0),
            Complex64::from_polar(1.0, -std::f64::consts::TAU / n as f64),
        )
        .expect("valid DFT-equivalent CZT plan");
        let mut first_spectrum = Array1::<Complex32>::zeros([n]);
        let mut second_spectrum = Array1::<Complex32>::zeros([n]);
        let mut first_recovered = Array1::<Complex32>::zeros([n]);
        let mut second_recovered = Array1::<Complex32>::zeros([n]);

        plan.forward_typed_into(
            &input32,
            &mut first_spectrum,
            PrecisionProfile::LOW_PRECISION_F32,
        )
        .expect("first typed forward");
        let forward_caps = typed_scratch_capacities();
        plan.forward_typed_into(
            &input32,
            &mut second_spectrum,
            PrecisionProfile::LOW_PRECISION_F32,
        )
        .expect("second typed forward");
        assert_eq!(typed_scratch_capacities(), forward_caps);

        plan.inverse_typed_into(
            &first_spectrum,
            &mut first_recovered,
            PrecisionProfile::LOW_PRECISION_F32,
        )
        .expect("first typed inverse");
        let inverse_caps = typed_scratch_capacities();
        plan.inverse_typed_into(
            &first_spectrum,
            &mut second_recovered,
            PrecisionProfile::LOW_PRECISION_F32,
        )
        .expect("second typed inverse");
        assert_eq!(typed_scratch_capacities(), inverse_caps);
        assert!(inverse_caps.0 >= n);
        assert!(inverse_caps.1 >= n);

        for ((first, second), original) in first_recovered
            .iter()
            .zip(second_recovered.iter())
            .zip(input32.iter())
        {
            assert!((first.re - second.re).abs() < 1.0e-7);
            assert!((first.im - second.im).abs() < 1.0e-7);
            assert!((first.re - original.re).abs() < 1.0e-4);
            assert!((first.im - original.im).abs() < 1.0e-4);
        }
    }
}

mod inverse_tests {
    use super::*;

    /// Theorem (exact ICZT roundtrip, DFT case):
    /// For A=1, W=exp(-2πi/N), the CZT is the N-point DFT.
    /// `inverse(forward(x)) == x` must hold to machine precision.
    #[test]
    fn inverse_roundtrip_dft_parameters() {
        for n in [2usize, 3, 4, 5, 7, 8, 11, 13, 16] {
            let a = Complex64::new(1.0, 0.0);
            let w = Complex64::from_polar(1.0, -std::f64::consts::TAU / n as f64);
            let input: Array1<Complex64> = Array1::from_shape_fn([n], |[i]| {
                Complex64::new((i as f64 * 0.31 + 0.7).sin(), (i as f64 * 0.17).cos())
            });
            let plan = CztPlan::new(n, n, a, w).expect("DFT plan");
            let spectrum = plan.forward(&input).expect("forward");
            let recovered = plan.inverse(&spectrum).expect("inverse");
            for i in 0..n {
                let err = (recovered[[i]] - input[[i]]).norm();
                assert!(err < 1e-10, "n={n} i={i} err={err:.3e}");
            }
        }
    }

    /// Theorem (exact ICZT roundtrip, general A≠1):
    /// For |A|=1 and W=exp(-2πi*θ) with θ irrational, the Vandermonde nodes
    /// z_k = W^k are distinct and Björck-Pereyra gives the exact inverse.
    #[test]
    fn inverse_roundtrip_general_a_parameter() {
        let n = 6usize;
        let a = Complex64::from_polar(1.0, 0.5);
        let w = Complex64::from_polar(1.0, -std::f64::consts::TAU / n as f64);
        let input: Array1<Complex64> = Array1::from_shape_fn([n], |[i]| {
            Complex64::new((i as f64 * 0.53 + 1.1).sin(), (i as f64 * 0.37 - 0.5).cos())
        });
        let plan = CztPlan::new(n, n, a, w).expect("plan");
        let spectrum = plan.forward(&input).expect("forward");
        let recovered = plan.inverse(&spectrum).expect("inverse");
        for i in 0..n {
            assert_abs_diff_eq!(recovered[[i]].re, input[[i]].re, epsilon = 1e-9);
            assert_abs_diff_eq!(recovered[[i]].im, input[[i]].im, epsilon = 1e-9);
        }
    }

    /// Theorem (exact ICZT roundtrip, |W|≠1):
    /// When |W| > 1 the spiral points z_k = W^k diverge; they are always
    /// distinct since |z_j - z_k| = |W|^k * |W^{j-k} - 1| > 0 for j≠k.
    #[test]
    fn inverse_roundtrip_non_unit_w() {
        let n = 5usize;
        let a = Complex64::new(1.0, 0.0);
        let w = Complex64::from_polar(1.1, -0.9);
        let input: Array1<Complex64> = Array1::from_shape_fn([n], |[i]| {
            Complex64::new((i as f64 * 0.7).cos(), (i as f64 * 0.4 + 0.3).sin())
        });
        let plan = CztPlan::new(n, n, a, w).expect("plan");
        let spectrum = plan.forward(&input).expect("forward");
        let recovered = plan.inverse(&spectrum).expect("inverse");
        for i in 0..n {
            assert_abs_diff_eq!(recovered[[i]].re, input[[i]].re, epsilon = 1e-8);
            assert_abs_diff_eq!(recovered[[i]].im, input[[i]].im, epsilon = 1e-8);
        }
    }

    /// Rectangular CZT (M ≠ N) must return NotInvertible.
    #[test]
    fn rectangular_czt_is_not_invertible() {
        let plan = CztPlan::new(
            4,
            6,
            Complex64::new(1.0, 0.0),
            Complex64::from_polar(1.0, -0.7),
        )
        .expect("plan");
        let spectrum = Array1::zeros([6]);
        assert!(matches!(
            plan.inverse(&spectrum),
            Err(CztError::NotInvertible { .. })
        ));
    }

    /// Spectrum length mismatch must return LengthMismatch.
    #[test]
    fn inverse_rejects_wrong_spectrum_length() {
        let n = 4usize;
        let plan = CztPlan::new(
            n,
            n,
            Complex64::new(1.0, 0.0),
            Complex64::from_polar(1.0, -std::f64::consts::TAU / n as f64),
        )
        .expect("plan");
        let bad_spectrum = Array1::zeros([n + 1]);
        assert!(matches!(
            plan.inverse(&bad_spectrum),
            Err(CztError::LengthMismatch)
        ));
    }
}

// Generated exact binary64 reference fixtures; keep one reference per line.
#[rustfmt::skip]
#[test]
fn czt_758_independent_mp_oracles() {
    {
        let mut x = vec![Complex64::new(0.0, 0.0); 512];
        x[0] = Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000));
        let plan = CztPlan::new(512, 512, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000)), Complex64::new(f64::from_bits(0x3fefae147ae147ae), f64::from_bits(0x0000000000000000))).expect("CZT regression");
        let input = contiguous_array(x);
        let actual = plan.forward(&input).expect("CZT regression");
        for (k, expected) in [
            (0, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (15, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (31, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (47, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (63, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (79, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (95, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (111, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (127, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (143, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (159, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (175, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (191, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (207, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (223, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (239, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (255, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (271, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (287, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (303, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (319, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (335, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (351, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (367, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (383, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (399, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (415, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (431, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (447, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (463, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (479, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (495, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (511, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
        ] {
            let got = actual[[k]];
            assert!(got.re.is_finite() && got.im.is_finite(), "nonfinite at {k}");
            let err = (got.re - expected.re).abs().max((got.im - expected.im).abs());
            assert!(err <= 5e-12 * expected.re.abs().max(expected.im.abs()).max(1.0), "k={k}, error={err}");
        }
    }
    {
        let mut x = vec![Complex64::new(0.0, 0.0); 512];
        x[0] = Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000));
        let plan = CztPlan::new(512, 512, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000)), Complex64::new(f64::from_bits(0x3ff028f5c28f5c29), f64::from_bits(0x0000000000000000))).expect("CZT regression");
        let input = contiguous_array(x);
        let actual = plan.forward(&input).expect("CZT regression");
        for (k, expected) in [
            (0, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (15, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (31, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (47, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (63, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (79, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (95, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (111, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (127, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (143, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (159, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (175, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (191, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (207, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (223, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (239, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (255, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (271, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (287, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (303, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (319, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (335, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (351, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (367, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (383, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (399, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (415, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (431, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (447, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (463, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (479, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (495, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (511, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
        ] {
            let got = actual[[k]];
            assert!(got.re.is_finite() && got.im.is_finite(), "nonfinite at {k}");
            let err = (got.re - expected.re).abs().max((got.im - expected.im).abs());
            assert!(err <= 5e-12 * expected.re.abs().max(expected.im.abs()).max(1.0), "k={k}, error={err}");
        }
    }
    {
        let mut x = vec![Complex64::new(0.0, 0.0); 512];
        x[0] = Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000));
        x[170] = Complex64::new(f64::from_bits(0x3fd3333333333333), f64::from_bits(0x3fc999999999999a));
        x[511] = Complex64::new(f64::from_bits(0xbfb999999999999a), f64::from_bits(0x3fb999999999999a));
        let plan = CztPlan::new(512, 512, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000)), Complex64::new(f64::from_bits(0x3feffbe76c8b4396), f64::from_bits(0x0000000000000000))).expect("CZT regression");
        let input = contiguous_array(x);
        let actual = plan.forward(&input).expect("CZT regression");
        for (k, expected) in [
            (0, Complex64::new(f64::from_bits(0x3ff3333333333333), f64::from_bits(0x3fd3333333333334))),
            (15, Complex64::new(f64::from_bits(0x3ff14e64ccba2582), f64::from_bits(0x3fadb659895b5360))),
            (31, Complex64::new(f64::from_bits(0x3ff057ebf6c40803), f64::from_bits(0x3f8d6e549e892869))),
            (47, Complex64::new(f64::from_bits(0x3ff016981012198e), f64::from_bits(0x3f6e2234ea1e3acf))),
            (63, Complex64::new(f64::from_bits(0x3ff005cc30a127e0), f64::from_bits(0x3f4eebd2732c0e6f))),
            (79, Complex64::new(f64::from_bits(0x3ff0017cce6e2f44), f64::from_bits(0x3f2fbbe0f4ec6dda))),
            (95, Complex64::new(f64::from_bits(0x3ff00061b4720842), f64::from_bits(0x3f1048bdc0fc9f83))),
            (111, Complex64::new(f64::from_bits(0x3ff000191187e2cd), f64::from_bits(0x3ef0b65a989ac80b))),
            (127, Complex64::new(f64::from_bits(0x3ff000066e917e19), f64::from_bits(0x3ed126d950599104))),
            (143, Complex64::new(f64::from_bits(0x3ff00001a6773e6d), f64::from_bits(0x3eb19a4d44901f6c))),
            (159, Complex64::new(f64::from_bits(0x3ff000006c64be32), f64::from_bits(0x3e9210ca5db229f6))),
            (175, Complex64::new(f64::from_bits(0x3ff000001bcf9790), f64::from_bits(0x3e728a650adcecd8))),
            (191, Complex64::new(f64::from_bits(0x3ff000000722b2da), f64::from_bits(0x3e53073244c4e641))),
            (207, Complex64::new(f64::from_bits(0x3ff0000001d4aeb6), f64::from_bits(0x3e33874791497e90))),
            (223, Complex64::new(f64::from_bits(0x3ff0000000784062), f64::from_bits(0x3e140abb072a9097))),
            (239, Complex64::new(f64::from_bits(0x3ff00000001eda75), f64::from_bits(0x3df491a351d7919d))),
            (255, Complex64::new(f64::from_bits(0x3ff000000007ea89), f64::from_bits(0x3dd51c17b558689f))),
            (271, Complex64::new(f64::from_bits(0x3ff00000000207f5), f64::from_bits(0x3db5aa3012509746))),
            (287, Complex64::new(f64::from_bits(0x3ff0000000008568), f64::from_bits(0x3d963c04ea1d64fd))),
            (303, Complex64::new(f64::from_bits(0x3ff000000000223b), f64::from_bits(0x3d76d1af630fc1ee))),
            (319, Complex64::new(f64::from_bits(0x3ff00000000008c8), f64::from_bits(0x3d576b494cc29c6a))),
            (335, Complex64::new(f64::from_bits(0x3ff0000000000241), f64::from_bits(0x3d3808ed248e6854))),
            (351, Complex64::new(f64::from_bits(0x3ff0000000000094), f64::from_bits(0x3d18aab61a1a9cf5))),
            (367, Complex64::new(f64::from_bits(0x3ff0000000000026), f64::from_bits(0x3cf950c0140df2ff))),
            (383, Complex64::new(f64::from_bits(0x3ff000000000000a), f64::from_bits(0x3cd9fb27b4de31b4))),
            (399, Complex64::new(f64::from_bits(0x3ff0000000000002), f64::from_bits(0x3cbaaa0a5fc05fa0))),
            (415, Complex64::new(f64::from_bits(0x3ff0000000000001), f64::from_bits(0x3c9b5d863dba30ec))),
            (431, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x3c7c15ba42d5930b))),
            (447, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x3c5cd2c633773b5e))),
            (463, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x3c3d94caa9d92487))),
            (479, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x3c1e5be91ba9ec3f))),
            (495, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x3bff2843dfd209e7))),
            (511, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x3bdff9fe345fdca5))),
        ] {
            let got = actual[[k]];
            assert!(got.re.is_finite() && got.im.is_finite(), "nonfinite at {k}");
            let err = (got.re - expected.re).abs().max((got.im - expected.im).abs());
            assert!(err <= 5e-12 * expected.re.abs().max(expected.im.abs()).max(1.0), "k={k}, error={err}");
        }
    }
    {
        let mut x = vec![Complex64::new(0.0, 0.0); 512];
        x[0] = Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000));
        x[170] = Complex64::new(f64::from_bits(0x3fd3333333333333), f64::from_bits(0x3fc999999999999a));
        x[511] = Complex64::new(f64::from_bits(0xbfb999999999999a), f64::from_bits(0x3fb999999999999a));
        let plan = CztPlan::new(512, 512, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000)), Complex64::new(f64::from_bits(0x3fefffeb074a771d), f64::from_bits(0x0000000000000000))).expect("CZT regression");
        let input = contiguous_array(x);
        let actual = plan.forward(&input).expect("CZT regression");
        for (k, expected) in [
            (0, Complex64::new(f64::from_bits(0x3ff3333333333333), f64::from_bits(0x3fd3333333333334))),
            (15, Complex64::new(f64::from_bits(0x3ff3327c077a58a6), f64::from_bits(0x3fd267ce52fe6318))),
            (31, Complex64::new(f64::from_bits(0x3ff330201fbe1678), f64::from_bits(0x3fd19af4c741bf4f))),
            (47, Complex64::new(f64::from_bits(0x3ff32c4a6db041d7), f64::from_bits(0x3fd0d9c267e9507a))),
            (63, Complex64::new(f64::from_bits(0x3ff3272402f776d0), f64::from_bits(0x3fd0236b6e8855d8))),
            (79, Complex64::new(f64::from_bits(0x3ff320d26973c768), f64::from_bits(0x3fceee6686447631))),
            (95, Complex64::new(f64::from_bits(0x3ff31977ec4d18b1), f64::from_bits(0x3fcda8d6a1527559))),
            (111, Complex64::new(f64::from_bits(0x3ff31133db36c7b6), f64::from_bits(0x3fcc74e3e1b3c8c8))),
            (127, Complex64::new(f64::from_bits(0x3ff30822c85d611d), f64::from_bits(0x3fcb5162db3e0bac))),
            (143, Complex64::new(f64::from_bits(0x3ff2fe5ec16a082e), f64::from_bits(0x3fca3d3e2c9c65fa))),
            (159, Complex64::new(f64::from_bits(0x3ff2f3ff83feb4bf), f64::from_bits(0x3fc93774ce5e17f3))),
            (175, Complex64::new(f64::from_bits(0x3ff2e91aae06a421), f64::from_bits(0x3fc83f1883bd2596))),
            (191, Complex64::new(f64::from_bits(0x3ff2ddc3ea2f2a8b), f64::from_bits(0x3fc7534c6a794d8d))),
            (207, Complex64::new(f64::from_bits(0x3ff2d20d18d6746f), f64::from_bits(0x3fc67343a75878f4))),
            (223, Complex64::new(f64::from_bits(0x3ff2c60675b7adde), f64::from_bits(0x3fc59e402d0eaa7a))),
            (239, Complex64::new(f64::from_bits(0x3ff2b9beba9667ce), f64::from_bits(0x3fc4d3919b7c76ef))),
            (255, Complex64::new(f64::from_bits(0x3ff2ad433f25e56d), f64::from_bits(0x3fc41294355c8c8c))),
            (271, Complex64::new(f64::from_bits(0x3ff2a0a016643668), f64::from_bits(0x3fc35aafea9f081b))),
            (287, Complex64::new(f64::from_bits(0x3ff293e0299c9d93), f64::from_bits(0x3fc2ab5775d4911e))),
            (303, Complex64::new(f64::from_bits(0x3ff2870d5140b652), f64::from_bits(0x3fc204078b2bac44))),
            (319, Complex64::new(f64::from_bits(0x3ff27a306bc40fa3), f64::from_bits(0x3fc1644617a09d99))),
            (335, Complex64::new(f64::from_bits(0x3ff26d5172a28323), f64::from_bits(0x3fc0cba18f1bc513))),
            (351, Complex64::new(f64::from_bits(0x3ff260778db66317), f64::from_bits(0x3fc039b04853c784))),
            (367, Complex64::new(f64::from_bits(0x3ff253a92500af02), f64::from_bits(0x3fbf5c1fcac07e2f))),
            (383, Complex64::new(f64::from_bits(0x3ff246ebf102cd61), f64::from_bits(0x3fbe50c98ffe82b8))),
            (399, Complex64::new(f64::from_bits(0x3ff23a4509c6ce99), f64::from_bits(0x3fbd50b32147d4da))),
            (415, Complex64::new(f64::from_bits(0x3ff22db8f4b0f41e), f64::from_bits(0x3fbc5b3d4eecde11))),
            (431, Complex64::new(f64::from_bits(0x3ff2214bb1331c33), f64::from_bits(0x3fbb6fd39cfe3326))),
            (447, Complex64::new(f64::from_bits(0x3ff21500c478c1f1), f64::from_bits(0x3fba8deb788a4a70))),
            (463, Complex64::new(f64::from_bits(0x3ff208db442077d6), f64::from_bits(0x3fb9b5037c718212))),
            (479, Complex64::new(f64::from_bits(0x3ff1fcdde0161da1), f64::from_bits(0x3fb8e4a2c4997748))),
            (495, Complex64::new(f64::from_bits(0x3ff1f10aeb9f8db7), f64::from_bits(0x3fb81c584e610aac))),
            (511, Complex64::new(f64::from_bits(0x3ff1e56465ac188e), f64::from_bits(0x3fb75bba654cdf01))),
        ] {
            let got = actual[[k]];
            assert!(got.re.is_finite() && got.im.is_finite(), "nonfinite at {k}");
            let err = (got.re - expected.re).abs().max((got.im - expected.im).abs());
            assert!(err <= 5e-12 * expected.re.abs().max(expected.im.abs()).max(1.0), "k={k}, error={err}");
        }
    }
    {
        let mut x = vec![Complex64::new(0.0, 0.0); 4096];
        x[0] = Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000));
        x[1365] = Complex64::new(f64::from_bits(0x3fd3333333333333), f64::from_bits(0x3fc999999999999a));
        x[4095] = Complex64::new(f64::from_bits(0xbfb999999999999a), f64::from_bits(0x3fb999999999999a));
        let plan = CztPlan::new(4096, 4096, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000)), Complex64::new(f64::from_bits(0x3feffffd88586ee6), f64::from_bits(0xbf5921faaee6472d))).expect("CZT regression");
        let input = contiguous_array(x);
        let actual = plan.forward(&input).expect("CZT regression");
        for (k, expected) in [
            (0, Complex64::new(f64::from_bits(0x3ff3333333333333), f64::from_bits(0x3fd3333333333334))),
            (127, Complex64::new(f64::from_bits(0x3fedbaae60b544c2), f64::from_bits(0xbfd1d7c123383d8b))),
            (255, Complex64::new(f64::from_bits(0x3ff24107b04bb011), f64::from_bits(0x3fd2aa089efea23e))),
            (383, Complex64::new(f64::from_bits(0x3fe06c41532ed862), f64::from_bits(0x3fbf255655c78f7c))),
            (511, Complex64::new(f64::from_bits(0x3fef2a8bc8bce1fc), f64::from_bits(0xbfd5d93ad2636242))),
            (639, Complex64::new(f64::from_bits(0x3ff14c8f0f3b220b), f64::from_bits(0x3fd0887373375c20))),
            (767, Complex64::new(f64::from_bits(0x3fe04df21540778a), f64::from_bits(0xbf9e7df83212d3e4))),
            (895, Complex64::new(f64::from_bits(0x3ff0fe4ade2c1470), f64::from_bits(0xbfd904d26471b6e4))),
            (1023, Complex64::new(f64::from_bits(0x3ff0f5056121ba7e), f64::from_bits(0x3fcc9455e364f4cb))),
            (1151, Complex64::new(f64::from_bits(0x3fe209e2e99312db), f64::from_bits(0xbfc4fd0907649664))),
            (1279, Complex64::new(f64::from_bits(0x3ff2ed84eba41df2), f64::from_bits(0xbfd9babd82902cd5))),
            (1407, Complex64::new(f64::from_bits(0x3ff10e92f6138fc3), f64::from_bits(0x3fcacfa8c837cb17))),
            (1535, Complex64::new(f64::from_bits(0x3fe50fd4afe25ac1), f64::from_bits(0xbfd06f2e7e1c754b))),
            (1663, Complex64::new(f64::from_bits(0x3ff50262e0ef0e75), f64::from_bits(0xbfd6f4ab3fd09e7d))),
            (1791, Complex64::new(f64::from_bits(0x3ff13fbcb781a83b), f64::from_bits(0x3fcd50188580aa7c))),
            (1919, Complex64::new(f64::from_bits(0x3fe881ea35f83e05), f64::from_bits(0xbfd30a3949ca7a18))),
            (2047, Complex64::new(f64::from_bits(0x3ff6c47bfd82b9da), f64::from_bits(0xbfd0a5e8205a5545))),
            (2175, Complex64::new(f64::from_bits(0x3ff122a8cfa38fb5), f64::from_bits(0x3fd1d7c123356571))),
            (2303, Complex64::new(f64::from_bits(0x3feb7df09f673783), f64::from_bits(0xbfd2aa089ef5310e))),
            (2431, Complex64::new(f64::from_bits(0x3ff7c9df56641383), f64::from_bits(0xbfbf255655b6b104))),
            (2559, Complex64::new(f64::from_bits(0x3ff06aba1b9fbbdc), f64::from_bits(0x3fd5d93ad25b5c8f))),
            (2687, Complex64::new(f64::from_bits(0x3fed66e1e1876cde), f64::from_bits(0xbfd0887373328d06))),
            (2815, Complex64::new(f64::from_bits(0x3ff7d906f55b5540), f64::from_bits(0x3f9e7df831df85a2))),
            (2943, Complex64::new(f64::from_bits(0x3fee036a43a5c895), f64::from_bits(0x3fd904d26464cfb6))),
            (3071, Complex64::new(f64::from_bits(0x3fee15f53dbae33d), f64::from_bits(0xbfcc9455e363d489))),
            (3199, Complex64::new(f64::from_bits(0x3ff6fb0e8b32f566), f64::from_bits(0x3fc4fd090751d6be))),
            (3327, Complex64::new(f64::from_bits(0x3fea24f628b8a036), f64::from_bits(0x3fd9babd8280899b))),
            (3455, Complex64::new(f64::from_bits(0x3fede2da13d8ff96), f64::from_bits(0xbfcacfa8c83afe73))),
            (3583, Complex64::new(f64::from_bits(0x3ff57815a80ccc85), f64::from_bits(0x3fd06f2e7e0fc0fa))),
            (3711, Complex64::new(f64::from_bits(0x3fe5fb3a3e2634fa), f64::from_bits(0x3fd6f4ab3fc19a69))),
            (3839, Complex64::new(f64::from_bits(0x3fed808690fee049), f64::from_bits(0xbfcd50188582372f))),
            (3967, Complex64::new(f64::from_bits(0x3ff3bf0ae5036a90), f64::from_bits(0x3fd30a3949bdeae6))),
            (4095, Complex64::new(f64::from_bits(0x3fe277080501e042), f64::from_bits(0x3fd0a5e8204f728d))),
        ] {
            let got = actual[[k]];
            assert!(got.re.is_finite() && got.im.is_finite(), "nonfinite at {k}");
            let err = (got.re - expected.re).abs().max((got.im - expected.im).abs());
            assert!(err <= 5e-12 * expected.re.abs().max(expected.im.abs()).max(1.0), "k={k}, error={err}");
        }
    }
    {
        let mut x = vec![Complex64::new(0.0, 0.0); 16384];
        x[0] = Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000));
        x[5461] = Complex64::new(f64::from_bits(0x3fd3333333333333), f64::from_bits(0x3fc999999999999a));
        x[16383] = Complex64::new(f64::from_bits(0xbfb999999999999a), f64::from_bits(0x3fb999999999999a));
        let plan = CztPlan::new(16384, 8192, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000)), Complex64::new(f64::from_bits(0x3fedd1f66aec19ec), f64::from_bits(0xbfd7378fa11c706f))).expect("CZT regression");
        let input = contiguous_array(x);
        let actual = plan.forward(&input).expect("CZT regression");
        for (k, expected) in [
            (0, Complex64::new(f64::from_bits(0x3ff3333333333333), f64::from_bits(0x3fd3333333333334))),
            (255, Complex64::new(f64::from_bits(0x3fec926c9bd873c2), f64::from_bits(0xbfd1c0e3b743d56d))),
            (511, Complex64::new(f64::from_bits(0x3fe12e9e0392f910), f64::from_bits(0xbfbdcb360d8b7c11))),
            (767, Complex64::new(f64::from_bits(0x3fe6ffb77fcba073), f64::from_bits(0x3fd7ff47bb631376))),
            (1023, Complex64::new(f64::from_bits(0x3ff12d00b3c02f3c), f64::from_bits(0x3fd166270888d18c))),
            (1279, Complex64::new(f64::from_bits(0x3ff149faeb7cd2ed), f64::from_bits(0x3fd07e6c4c369458))),
            (1535, Complex64::new(f64::from_bits(0x3ff6c97f0231df85), f64::from_bits(0x3fc725e73994c70a))),
            (1791, Complex64::new(f64::from_bits(0x3ff58ec7d968b233), f64::from_bits(0xbfd582e894fe908e))),
            (2047, Complex64::new(f64::from_bits(0x3fee28383bbeffd4), f64::from_bits(0xbfd37e3994c69d4e))),
            (2303, Complex64::new(f64::from_bits(0x3fedeac37b58fa42), f64::from_bits(0xbfce6d215a8238aa))),
            (2559, Complex64::new(f64::from_bits(0x3fe40189b59607d9), f64::from_bits(0xbfcdc6965ce7f047))),
            (2815, Complex64::new(f64::from_bits(0x3fe30786ea37881d), f64::from_bits(0x3fd20f1b4f9a0304))),
            (3071, Complex64::new(f64::from_bits(0x3ff079192b6637f1), f64::from_bits(0x3fd5a3e923d97a0d))),
            (3327, Complex64::new(f64::from_bits(0x3ff0f3e034bf1335), f64::from_bits(0x3fcc4ebc785d2091))),
            (3583, Complex64::new(f64::from_bits(0x3ff51acc785d3841), f64::from_bits(0x3fd1455f5848eb4a))),
            (3839, Complex64::new(f64::from_bits(0x3ff7385768204ef5), f64::from_bits(0xbfcb98d9271cdf6d))),
            (4095, Complex64::new(f64::from_bits(0x3ff02d11361faef3), f64::from_bits(0xbfd793d6077132d3))),
            (4351, Complex64::new(f64::from_bits(0x3fee078195190735), f64::from_bits(0xbfcb093d2b625bbf))),
            (4607, Complex64::new(f64::from_bits(0x3fe7a3636b216490), f64::from_bits(0xbfd2b07af65832d7))),
            (4863, Complex64::new(f64::from_bits(0x3fe092fb7324bd72), f64::from_bits(0x3fc1e9cd4c2dbb87))),
            (5119, Complex64::new(f64::from_bits(0x3fedfa437c7c3e12), f64::from_bits(0x3fd90a91f8935400))),
            (5375, Complex64::new(f64::from_bits(0x3ff1169946eaa225), f64::from_bits(0x3fcae50c2b64c9c1))),
            (5631, Complex64::new(f64::from_bits(0x3ff34b586b2abf4b), f64::from_bits(0x3fd331f442bdc679))),
            (5887, Complex64::new(f64::from_bits(0x3ff7eee57447d772), f64::from_bits(0xbfae77898deb537d))),
            (6143, Complex64::new(f64::from_bits(0x3ff1ff5ca9302d1a), f64::from_bits(0xbfd9cb660d326fd9))),
            (6399, Complex64::new(f64::from_bits(0x3fed98d4b7363569), f64::from_bits(0xbfcc03e97c112b23))),
            (6655, Complex64::new(f64::from_bits(0x3feafd504a0de239), f64::from_bits(0xbfd2eb58a4717be9))),
            (6911, Complex64::new(f64::from_bits(0x3fe041c26979a0b5), f64::from_bits(0xbf958fd2d02a3840))),
            (7167, Complex64::new(f64::from_bits(0x3fe9d5b6db789bb0), f64::from_bits(0x3fd9a67f7811df3f))),
            (7423, Complex64::new(f64::from_bits(0x3ff14346e3642aff), f64::from_bits(0x3fce5d4efa2ca928))),
            (7679, Complex64::new(f64::from_bits(0x3ff1dc20f2bccdd0), f64::from_bits(0x3fd20ea7ba4d8678))),
            (7935, Complex64::new(f64::from_bits(0x3ff78a746c787374), f64::from_bits(0x3fb8dcffc7babae5))),
            (8191, Complex64::new(f64::from_bits(0x3ff4338684fc7f81), f64::from_bits(0xbfd87de872404ff8))),
        ] {
            let got = actual[[k]];
            assert!(got.re.is_finite() && got.im.is_finite(), "nonfinite at {k}");
            let err = (got.re - expected.re).abs().max((got.im - expected.im).abs());
            assert!(err <= 5e-12 * expected.re.abs().max(expected.im.abs()).max(1.0), "k={k}, error={err}");
        }
    }
    {
        let mut x = vec![Complex64::new(0.0, 0.0); 37];
        x[0] = Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000));
        x[17] = Complex64::new(f64::from_bits(0x3fd3333333333333), f64::from_bits(0x3fc999999999999a));
        x[36] = Complex64::new(f64::from_bits(0xbfb999999999999a), f64::from_bits(0x3fb999999999999a));
        let plan = CztPlan::new(37, 53, Complex64::new(f64::from_bits(0x3feccccccccccccd), f64::from_bits(0x3fc999999999999a)), Complex64::new(f64::from_bits(0xbfe999999999999a), f64::from_bits(0x3fe3333333333333))).expect("CZT regression");
        let input = contiguous_array(x);
        let actual = plan.forward(&input).expect("CZT regression");
        for (k, expected) in [
            (0, Complex64::new(f64::from_bits(0x3ff76600edd7df95), f64::from_bits(0x3ffcffe25605d4e1))),
            (1, Complex64::new(f64::from_bits(0xbff84a42dc08d117), f64::from_bits(0x4003d08e34ca1da5))),
            (3, Complex64::new(f64::from_bits(0x400d9c9cacf82997), f64::from_bits(0xbfdb1f3ec08e8e39))),
            (4, Complex64::new(f64::from_bits(0xc001fee41dae2262), f64::from_bits(0x3ff89a52aa10a52c))),
            (6, Complex64::new(f64::from_bits(0x4013f0b51e142206), f64::from_bits(0x3fdf90174f4f9044))),
            (8, Complex64::new(f64::from_bits(0xc001158c64e7eaab), f64::from_bits(0xc00420ef391a36c3))),
            (9, Complex64::new(f64::from_bits(0x4005e5bfa048316d), f64::from_bits(0x3fd0f9c9137d1039))),
            (11, Complex64::new(f64::from_bits(0xbfe25b5a12cb9b5c), f64::from_bits(0xc001b068a92d1799))),
            (13, Complex64::new(f64::from_bits(0x3fef6fbf3cc9ba99), f64::from_bits(0x400c23ef3c6d7230))),
            (14, Complex64::new(f64::from_bits(0xbfe43b4630a14e73), f64::from_bits(0x3fee971cca31046c))),
            (16, Complex64::new(f64::from_bits(0x3ffeb582a0c7472e), f64::from_bits(0x3fe95ce0ea4ec8fc))),
            (17, Complex64::new(f64::from_bits(0xc005345053f0aa97), f64::from_bits(0x3ffbc8e6e1ef54cc))),
            (19, Complex64::new(f64::from_bits(0x40129dbb59dbd91c), f64::from_bits(0x3fdba9d2726e1f59))),
            (21, Complex64::new(f64::from_bits(0xbff3846839473021), f64::from_bits(0xbfff2ae8ddbdd536))),
            (22, Complex64::new(f64::from_bits(0x40105d7edb47d717), f64::from_bits(0x3ff7f80474d4f823))),
            (24, Complex64::new(f64::from_bits(0xbff0e10ac1bd1af2), f64::from_bits(0xc00afc3057191413))),
            (26, Complex64::new(f64::from_bits(0x3fef22d0cb6ade0e), f64::from_bits(0x40103bd43c133bc8))),
            (27, Complex64::new(f64::from_bits(0x3fb2ac53b42709ac), f64::from_bits(0xbff3cdbf532ca947))),
            (29, Complex64::new(f64::from_bits(0x3fd913fd9086457c), f64::from_bits(0x4003439b14a78dda))),
            (30, Complex64::new(f64::from_bits(0xbffcdea57049a98d), f64::from_bits(0x3ff37fe1bad7f488))),
            (32, Complex64::new(f64::from_bits(0x400846c73f4caeda), f64::from_bits(0x3fe3cf1d037c7f21))),
            (34, Complex64::new(f64::from_bits(0x3fe8068e37af943e), f64::from_bits(0xbff469a3f5abff22))),
            (35, Complex64::new(f64::from_bits(0x4012998c149db429), f64::from_bits(0x3ffcbeafc728849e))),
            (37, Complex64::new(f64::from_bits(0xbff020e37cad8240), f64::from_bits(0xc009dafdccab82bf))),
            (39, Complex64::new(f64::from_bits(0x3fecc251f67ec2de), f64::from_bits(0x400940dbeccac44c))),
            (40, Complex64::new(f64::from_bits(0x3fd08d447662dc89), f64::from_bits(0xc0095cd0d5c34b8c))),
            (42, Complex64::new(f64::from_bits(0xbfd53ccfed9f33ef), f64::from_bits(0x400cfb02299cdfe9))),
            (43, Complex64::new(f64::from_bits(0xbfd68bfd4153065d), f64::from_bits(0xbfcb36e444e6df74))),
            (45, Complex64::new(f64::from_bits(0x3fec06ead3fad5aa), f64::from_bits(0x3ff5d3a72888291c))),
            (47, Complex64::new(f64::from_bits(0x400806ec1aaf9dac), f64::from_bits(0xbff04879128bba70))),
            (48, Complex64::new(f64::from_bits(0x400f269c7e77b9be), f64::from_bits(0x3ff7d568dcea3fbe))),
            (50, Complex64::new(f64::from_bits(0x3f8d33d84c4f7e1e), f64::from_bits(0xc00131698e474953))),
            (52, Complex64::new(f64::from_bits(0x3fd219713b83146d), f64::from_bits(0x3ff43155a4c2f856))),
        ] {
            let got = actual[[k]];
            assert!(got.re.is_finite() && got.im.is_finite(), "nonfinite at {k}");
            let err = (got.re - expected.re).abs().max((got.im - expected.im).abs());
            assert!(err <= 5e-12 * expected.re.abs().max(expected.im.abs()).max(1.0), "k={k}, error={err}");
        }
    }
    {
        let mut x = vec![Complex64::new(0.0, 0.0); 512];
        x[0] = Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000));
        x[511] = Complex64::new(f64::from_bits(0x01a56e1fc2f8f359), f64::from_bits(0x0000000000000000));
        let plan = CztPlan::new(512, 512, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000)), Complex64::new(f64::from_bits(0x3ff010624dd2f1aa), f64::from_bits(0x0000000000000000))).expect("CZT regression");
        let input = contiguous_array(x);
        let actual = plan.forward(&input).expect("CZT regression");
        for (k, expected) in [
            (0, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (15, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (31, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (47, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (63, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (79, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (95, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (111, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (127, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (143, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (159, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (175, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (191, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (207, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (223, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (239, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (255, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (271, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (287, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (303, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (319, Complex64::new(f64::from_bits(0x3ff0000000000000), f64::from_bits(0x0000000000000000))),
            (335, Complex64::new(f64::from_bits(0x3ff0028011c9af2e), f64::from_bits(0x0000000000000000))),
            (351, Complex64::new(f64::from_bits(0x423541ceed29e8f7), f64::from_bits(0x0000000000000000))),
            (367, Complex64::new(f64::from_bits(0x45269737257b1363), f64::from_bits(0x0000000000000000))),
            (383, Complex64::new(f64::from_bits(0x4818020aaa156556), f64::from_bits(0x0000000000000000))),
            (399, Complex64::new(f64::from_bits(0x4b0983a17d8c7c9c), f64::from_bits(0x0000000000000000))),
            (415, Complex64::new(f64::from_bits(0x4dfb1d69378f94f8), f64::from_bits(0x0000000000000000))),
            (431, Complex64::new(f64::from_bits(0x50ecd0e65f8a8dad), f64::from_bits(0x0000000000000000))),
            (447, Complex64::new(f64::from_bits(0x53de9fb5dd07298e), f64::from_bits(0x0000000000000000))),
            (463, Complex64::new(f64::from_bits(0x56d045c73f956818), f64::from_bits(0x0000000000000000))),
            (479, Complex64::new(f64::from_bits(0x59c14b214e620043), f64::from_bits(0x0000000000000000))),
            (495, Complex64::new(f64::from_bits(0x5cb260e0e738f757), f64::from_bits(0x0000000000000000))),
            (511, Complex64::new(f64::from_bits(0x5fa3880d6244c34b), f64::from_bits(0x0000000000000000))),
        ] {
            let got = actual[[k]];
            assert!(got.re.is_finite() && got.im.is_finite(), "nonfinite at {k}");
            let err = (got.re - expected.re).abs().max((got.im - expected.im).abs());
            assert!(err <= 5e-12 * expected.re.abs().max(expected.im.abs()).max(1.0), "k={k}, error={err}");
        }
    }
    {
        let input = contiguous_array((0..256).map(|j| Complex64::new(((j % 17) as f64 - 8.0) / 16.0, ((j % 13) as f64 - 6.0) / 16.0)).collect());
        let plan = CztPlan::new(256, 193, Complex64::new(f64::from_bits(0x3fefae147ae147ae), f64::from_bits(0x3f847ae147ae147b)), Complex64::new(f64::from_bits(0x3fedd1f66aec19ec), f64::from_bits(0xbfd7378fa11c706f))).expect("CZT regression");
        let actual = plan.forward(&input).expect("CZT regression");
        for (k, expected) in [
            (0, Complex64::new(f64::from_bits(0xc02bcf9ea3d4aa91), f64::from_bits(0xc014f0ffb06bbabf))),
            (12, Complex64::new(f64::from_bits(0xc032cfefeea091ca), f64::from_bits(0xbfeacc86b84b56f2))),
            (24, Complex64::new(f64::from_bits(0xc01ed659951a2ea3), f64::from_bits(0xc00d7d61d56decf8))),
            (36, Complex64::new(f64::from_bits(0xc01a62804e886f24), f64::from_bits(0xc03a5672dbb6192b))),
            (48, Complex64::new(f64::from_bits(0x4023f78039f6b7c3), f64::from_bits(0xc01ae03098210dc8))),
            (60, Complex64::new(f64::from_bits(0x40244da63902c19f), f64::from_bits(0x3ffd8cbc0952b631))),
            (72, Complex64::new(f64::from_bits(0xc01cac83e66359b8), f64::from_bits(0x401bcc7b6a9c0738))),
            (84, Complex64::new(f64::from_bits(0x402d9a88ac3b54ec), f64::from_bits(0xc01c55d07f64ac00))),
            (96, Complex64::new(f64::from_bits(0xc009f126fbcac939), f64::from_bits(0xbffa22844057b2ea))),
            (108, Complex64::new(f64::from_bits(0x404083ba763f11aa), f64::from_bits(0x400d5ab91047d37c))),
            (120, Complex64::new(f64::from_bits(0x40362d13a11e30c8), f64::from_bits(0x40110728f73099aa))),
            (132, Complex64::new(f64::from_bits(0x3fd73fee88effea3), f64::from_bits(0x4025e20ce29301ae))),
            (144, Complex64::new(f64::from_bits(0xc018c28cb4a90546), f64::from_bits(0xbff425af96665746))),
            (156, Complex64::new(f64::from_bits(0xc029a33d325e8cb4), f64::from_bits(0xbff6d109d1cfc0d4))),
            (168, Complex64::new(f64::from_bits(0x40514f999dca0cc0), f64::from_bits(0xc03008e55c5bb6b8))),
            (180, Complex64::new(f64::from_bits(0x4021121bb9abb513), f64::from_bits(0x3fd24202d05d9149))),
            (192, Complex64::new(f64::from_bits(0x40138c67ad72e0d3), f64::from_bits(0x40271bec89031241))),
        ] {
            let got = actual[[k]];
            assert!((got.re - expected.re).abs().max((got.im - expected.im).abs()) <= 5e-12 * expected.re.abs().max(expected.im.abs()).max(1.0));
        }
    }
    {
        let input = contiguous_array((0..256).map(|j| Complex64::new(((j % 17) as f64 - 8.0) / 16.0, ((j % 13) as f64 - 6.0) / 16.0)).collect());
        let plan = CztPlan::new(256, 193, Complex64::new(f64::from_bits(0x3fefae147ae147ae), f64::from_bits(0x3f847ae147ae147b)), Complex64::new(f64::from_bits(0x3feffbe76c8b4396), f64::from_bits(0x0000000000000000))).expect("CZT regression");
        let actual = plan.forward(&input).expect("CZT regression");
        for (k, expected) in [
            (0, Complex64::new(f64::from_bits(0xc02bcf9ea3d4aa91), f64::from_bits(0xc014f0ffb06bbabf))),
            (12, Complex64::new(f64::from_bits(0xc010cdfd1b35fc1b), f64::from_bits(0xbffd16ed95c87119))),
            (24, Complex64::new(f64::from_bits(0xc000b491c7a56507), f64::from_bits(0xbff15a964983fd87))),
            (36, Complex64::new(f64::from_bits(0xbffa17efba786f8e), f64::from_bits(0xbfedb3f75b7f510d))),
            (48, Complex64::new(f64::from_bits(0xbff88bae65511bad), f64::from_bits(0xbfeca9b6cb803bfb))),
            (60, Complex64::new(f64::from_bits(0xbff83f9a281619a5), f64::from_bits(0xbfec7852adabca2b))),
            (72, Complex64::new(f64::from_bits(0xbff837959b82a2a6), f64::from_bits(0xbfec74592980701e))),
            (84, Complex64::new(f64::from_bits(0xbff83cb6d766cbc6), f64::from_bits(0xbfec78ff42216a4c))),
            (96, Complex64::new(f64::from_bits(0xbff8430b8b98271f), f64::from_bits(0xbfec7e644bd45c9e))),
            (108, Complex64::new(f64::from_bits(0xbff847fdb48435f7), f64::from_bits(0xbfec82dc6bb4f783))),
            (120, Complex64::new(f64::from_bits(0xbff84b01fd7c3b8c), f64::from_bits(0xbfec8610d6dd9095))),
            (132, Complex64::new(f64::from_bits(0xbff84bffe698ac73), f64::from_bits(0xbfec87f42b33011d))),
            (144, Complex64::new(f64::from_bits(0xbff84af8fd6ac503), f64::from_bits(0xbfec888908672d17))),
            (156, Complex64::new(f64::from_bits(0xbff847f57fdb9a18), f64::from_bits(0xbfec87d5bbc1a38d))),
            (168, Complex64::new(f64::from_bits(0xbff8430015c55bc2), f64::from_bits(0xbfec85e19429bd35))),
            (180, Complex64::new(f64::from_bits(0xbff83c24d0ce6d2d), f64::from_bits(0xbfec82b447d50665))),
            (192, Complex64::new(f64::from_bits(0xbff83370e154bcf2), f64::from_bits(0xbfec7e55cbb0f953))),
        ] {
            let got = actual[[k]];
            assert!((got.re - expected.re).abs().max((got.im - expected.im).abs()) <= 5e-12 * expected.re.abs().max(expected.im.abs()).max(1.0));
        }
    }
    {
        let input = contiguous_array((0..256).map(|j| Complex64::new(((j % 17) as f64 - 8.0) / 16.0, ((j % 13) as f64 - 6.0) / 16.0)).collect());
        let plan = CztPlan::new(256, 193, Complex64::new(f64::from_bits(0x3fefae147ae147ae), f64::from_bits(0x3f847ae147ae147b)), Complex64::new(f64::from_bits(0x3ff0020c49ba5e35), f64::from_bits(0x0000000000000000))).expect("CZT regression");
        let actual = plan.forward(&input).expect("CZT regression");
        for (k, expected) in [
            (0, Complex64::new(f64::from_bits(0xc02bcf9ea3d4aa91), f64::from_bits(0xc014f0ffb06bbabf))),
            (12, Complex64::new(f64::from_bits(0xc04d2c7f59af7b3f), f64::from_bits(0xc0351b847a49aaed))),
            (24, Complex64::new(f64::from_bits(0xc0705bd9deeaf2e0), f64::from_bits(0xc057b15ca99333d5))),
            (36, Complex64::new(f64::from_bits(0xc0929fff2f3b2bb0), f64::from_bits(0xc07b466be19f10bb))),
            (48, Complex64::new(f64::from_bits(0xc0b54449ea721916), f64::from_bits(0xc09f8eeb424b546c))),
            (60, Complex64::new(f64::from_bits(0xc0d849c16faa144c), f64::from_bits(0xc0c24497335c83a7))),
            (72, Complex64::new(f64::from_bits(0xc0fbba59a3965dec), f64::from_bits(0xc0e5243ffc50a2b7))),
            (84, Complex64::new(f64::from_bits(0xc11fa37a9d8e5e1d), f64::from_bits(0xc108741d15e6b445))),
            (96, Complex64::new(f64::from_bits(0xc1420a65400df82d), f64::from_bits(0xc12c447a6dd6591c))),
            (108, Complex64::new(f64::from_bits(0xc1649005a56b0b5f), f64::from_bits(0xc150541167c97224))),
            (120, Complex64::new(f64::from_bits(0xc1876ca131804d89), f64::from_bits(0xc172da4d00025bb6))),
            (132, Complex64::new(f64::from_bits(0xc1aaab7c03c5d040), f64::from_bits(0xc195c13b3a370fd5))),
            (144, Complex64::new(f64::from_bits(0xc1ce594174d94c0a), f64::from_bits(0xc1b916e6aa303f91))),
            (156, Complex64::new(f64::from_bits(0xc1f142176a7890a6), f64::from_bits(0xc1dceb577259da06))),
            (168, Complex64::new(f64::from_bits(0xc2139e219a2a0703), f64::from_bits(0xc200a86d214a736c))),
            (180, Complex64::new(f64::from_bits(0xc23649ba5261233c), f64::from_bits(0xc2232e28997c6745))),
            (192, Complex64::new(f64::from_bits(0xc2594ef5c1480af5), f64::from_bits(0xc24612c7e6798b36))),
        ] {
            let got = actual[[k]];
            assert!((got.re - expected.re).abs().max((got.im - expected.im).abs()) <= 5e-12 * expected.re.abs().max(expected.im.abs()).max(1.0));
        }
    }
}

#[test]
fn czt_758_extreme_start_parameter() {
    for a in [1e-300, 1e300, f64::from_bits(1)] {
        let input = contiguous_array(vec![Complex64::new(0.0, 0.0), Complex64::new(a, 0.0)]);
        let plan = CztPlan::new(2, 3, Complex64::new(a, 0.0), Complex64::new(1.0, 0.0))
            .expect("CZT regression");
        let out = plan.forward(&input).expect("CZT regression");
        assert!(out
            .iter()
            .all(|v| (v.re - 1.0).abs() <= 1e-14 && v.im == 0.0));
    }
}

#[test]
fn czt_758_delta_all_bins_and_reuse() {
    for w in [0.99, 1.01] {
        let plan = CztPlan::new(512, 512, Complex64::new(1.0, 0.0), Complex64::new(w, 0.0))
            .expect("CZT regression");
        let mut x = vec![Complex64::new(0.0, 0.0); 512];
        x[0] = Complex64::new(1.0, 0.0);
        let x = contiguous_array(x);
        let mut y = Array1::zeros([512]);
        for _ in 0..2 {
            plan.forward_into(&x, &mut y).expect("CZT regression");
            assert!(y.iter().all(|v| *v == Complex64::new(1.0, 0.0)));
        }
        assert!(plan
            .forward_direct(&x)
            .expect("CZT regression")
            .iter()
            .all(|v| *v == Complex64::new(1.0, 0.0)));
    }
}

#[test]
fn czt_758_range_scaled_typed_and_workspace_contract() {
    release_scratch();
    let n = 512;
    let plan = CztPlan::new(n, n, Complex64::new(1.0, 0.0), Complex64::new(0.99, 0.0))
        .expect("spiral plan");
    let input = Array1::from_shape_fn([n], |[j]| {
        Complex32::new(if j == 0 { 1.0 } else { 0.0 }, 0.0)
    });
    let mut output = Array1::<Complex32>::zeros([n]);
    for _ in 0..2 {
        plan.forward_typed_into(&input, &mut output, PrecisionProfile::LOW_PRECISION_F32)
            .expect("range-scaled typed forward");
        assert!(output.iter().all(|v| *v == Complex32::new(1.0, 0.0)));
        assert_eq!(forward_workspace_capacity(), 0);
    }
    let caps = typed_scratch_capacities();
    assert!(caps.0 >= n && caps.1 >= n);
    release_scratch();
    assert_eq!(typed_scratch_capacities(), (0, 0));
}
