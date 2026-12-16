//! Host coefficients for range-reduced integer powers in the CZT shader.
//!
//! `z^e = exp(e · Log z)`. The shader multiplies the integer exponent by
//! `arg(z) / τ` in 0.64 fixed point and keeps only the fraction, so `sin` and
//! `cos` receive an angle in `[-π, π]`. Forming `f32(n · k) * atan2(z)` first
//! drops the fraction once `n · k` exceeds the `f32` mantissa, and the `u32`
//! product wraps past `2^32`.

/// Polar coefficients of one `f32` spiral parameter.
#[derive(Clone, Copy, Debug)]
pub(super) struct SpiralPower {
    log_radius: f32,
    turns: u64,
}

impl SpiralPower {
    /// Coefficients of the complex value `real + i · imag`.
    ///
    /// A zero vector yields a zero turn count and a negatively infinite
    /// logarithm. Plan validation rejects that vector before dispatch.
    #[must_use]
    pub(super) fn from_components(real: f32, imag: f32) -> Self {
        let real = f64::from(real);
        let imag = f64::from(imag);
        let radius = real.hypot(imag);
        if radius == 0.0 {
            return Self {
                log_radius: f32::NEG_INFINITY,
                turns: 0,
            };
        }
        let fraction = (imag.atan2(real) / std::f64::consts::TAU).rem_euclid(1.0);
        Self {
            log_radius: radius.ln() as f32,
            turns: round_fraction_q64(fraction),
        }
    }

    #[must_use]
    pub(super) const fn log_radius(self) -> f32 {
        self.log_radius
    }

    #[must_use]
    pub(super) const fn turns_lo(self) -> u32 {
        self.turns as u32
    }

    #[must_use]
    pub(super) const fn turns_hi(self) -> u32 {
        (self.turns >> 32) as u32
    }
}

/// Round `fraction` in `[0, 1)` to the nearest multiple of `2^-64`.
///
/// Ties round to even. Values outside `[0, 1)`, including NaN, become zero,
/// which is the same residue as `1`.
const fn round_fraction_q64(fraction: f64) -> u64 {
    if !(fraction > 0.0 && fraction < 1.0) {
        return 0;
    }
    let bits = fraction.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    // Subnormals sit far below `2^-64`, and a non-finite argument is rejected.
    if exponent == 0 || exponent == 0x7ff {
        return 0;
    }
    let mantissa = (bits & ((1_u64 << 52) - 1)) | (1_u64 << 52);
    // `fraction * 2^64 = mantissa * 2^(exponent - 1011)`.
    let shift = exponent - 1011;
    if shift >= 64 {
        return 0;
    }
    if shift >= 0 {
        return mantissa << shift;
    }
    let right = -shift;
    if right >= 53 {
        return if right == 53 && mantissa > (1_u64 << 52) {
            1
        } else {
            0
        };
    }
    let base = mantissa >> right;
    let remainder = mantissa & ((1_u64 << right) - 1);
    let half = 1_u64 << (right - 1);
    let round_up = remainder > half || (remainder == half && (base & 1) == 1);
    if round_up {
        base + 1
    } else {
        base
    }
}

#[cfg(test)]
mod spec {
    //! Executable specification of the reduction implemented in `czt.wgsl`.

    use eunomia::{Complex32, Complex64};

    use super::SpiralPower;

    /// `τ / 2^32` split into an `f32` head and the residual, matching `czt.wgsl`.
    const TURN_SCALE_HI: f32 = f32::from_bits(0x30c9_0fdb);
    const TURN_SCALE_LO: f32 = f32::from_bits(0xa43b_bd2e);

    fn mul_wide(left: u32, right: u32) -> (u32, u32) {
        let left_lo = left & 0xffff;
        let left_hi = left >> 16;
        let right_lo = right & 0xffff;
        let right_hi = right >> 16;
        let p00 = left_lo * right_lo;
        let p01 = left_lo * right_hi;
        let p10 = left_hi * right_lo;
        let p11 = left_hi * right_hi;
        let mid = (p00 >> 16) + (p01 & 0xffff) + (p10 & 0xffff);
        let lo = (p00 & 0xffff) | ((mid & 0xffff) << 16);
        let hi = p11 + (p01 >> 16) + (p10 >> 16) + (mid >> 16);
        (hi, lo)
    }

    fn mul_frac(fraction: u64, exponent: u32) -> u64 {
        let (low_hi, low_lo) = mul_wide(fraction as u32, exponent);
        let (_high_hi, high_lo) = mul_wide((fraction >> 32) as u32, exponent);
        let result_hi = low_hi.wrapping_add(high_lo);
        (u64::from(result_hi) << 32) | u64::from(low_lo)
    }

    fn neg_frac(fraction: u64) -> u64 {
        let lo = fraction as u32;
        let hi = (fraction >> 32) as u32;
        if lo == 0 && hi == 0 {
            return 0;
        }
        let negated_lo = lo.wrapping_neg();
        let mut negated_hi = hi.wrapping_neg();
        if lo != 0 {
            negated_hi = negated_hi.wrapping_sub(1);
        }
        (u64::from(negated_hi) << 32) | u64::from(negated_lo)
    }

    fn mul_u32_f32(exponent: u32, factor: f32) -> f32 {
        let high = (exponent & 0xffff_0000) as f32;
        let low = (exponent & 0x0000_ffff) as f32;
        high * factor + low * factor
    }

    fn cis_reduced(fraction: u64) -> (f32, f32) {
        let (magnitude_bits, negative) = if fraction >= (1_u64 << 63) {
            ((neg_frac(fraction) >> 32) as u32, true)
        } else {
            ((fraction >> 32) as u32, false)
        };
        let magnitude_hi = (magnitude_bits & 0xffff_0000) as f32;
        let magnitude_lo = (magnitude_bits & 0x0000_ffff) as f32;
        let angle_pair_hi = magnitude_hi * TURN_SCALE_HI + magnitude_hi * TURN_SCALE_LO;
        let angle_pair_lo = magnitude_lo * TURN_SCALE_HI + magnitude_lo * TURN_SCALE_LO;
        let angle_unsigned = angle_pair_hi + angle_pair_lo;
        let angle = if negative {
            -angle_unsigned
        } else {
            angle_unsigned
        };
        (angle.cos(), angle.sin())
    }

    fn radius_power(log_radius: f32, sample: u32, bin: u32, negate: bool) -> f32 {
        let (product_hi, product_lo) = mul_wide(sample, bin);
        let scaled_log = log_radius * 4_294_967_296.0_f32;
        let mut logarithm =
            mul_u32_f32(product_lo, log_radius) + mul_u32_f32(product_hi, scaled_log);
        if negate {
            logarithm = -logarithm;
        }
        logarithm.exp()
    }

    fn pow_product(power: SpiralPower, sample: u32, bin: u32, negate: bool) -> Complex32 {
        if sample == 0 || bin == 0 {
            return Complex32::new(1.0, 0.0);
        }
        let mut fraction = mul_frac(power.turns, bin);
        fraction = mul_frac(fraction, sample);
        if negate {
            fraction = neg_frac(fraction);
        }
        let (cosine, sine) = cis_reduced(fraction);
        let radius = radius_power(power.log_radius, sample, bin, negate);
        Complex32::new(radius * cosine, radius * sine)
    }

    fn reference(real: f32, imag: f32, exponent: i64) -> Complex64 {
        Complex64::new(f64::from(real), f64::from(imag)).powf(exponent as f64)
    }

    fn discrepancy(actual: Complex32, expected: Complex64) -> f64 {
        let real = f64::from(actual.re) - expected.re;
        let imag = f64::from(actual.im) - expected.im;
        let scale = expected.re.hypot(expected.im).max(1.0);
        real.hypot(imag) / scale
    }

    fn assert_near(actual: Complex32, expected: Complex64, bound: f64) {
        let error = discrepancy(actual, expected);
        assert!(
            error <= bound,
            "error {error:.3e} exceeds {bound:.3e}: got ({}, {}) expected ({}, {})",
            actual.re,
            actual.im,
            expected.re,
            expected.im
        );
    }

    #[test]
    fn turn_scale_is_tau_over_two_pow_32() {
        let exact = std::f64::consts::TAU / 2.0_f64.powi(32);
        let hi = exact as f32;
        let lo = (exact - f64::from(hi)) as f32;
        assert_eq!(hi.to_bits(), TURN_SCALE_HI.to_bits());
        assert_eq!(lo.to_bits(), TURN_SCALE_LO.to_bits());
        let shader = include_str!("shaders/czt.wgsl");
        assert!(shader.contains("1.462918119976564e-9"));
        assert!(shader.contains("-4.070940267922164e-17"));
        assert!(shader.contains("fn integer_power("));
        assert!(!shader.contains("complex_pow_real"));
    }

    #[test]
    fn fixed_point_product_matches_wrapping_arithmetic() {
        let mut state = 0x1234_5678_u32;
        for _ in 0..256 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let left = state;
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let right = state;
            let (hi, lo) = mul_wide(left, right);
            let wide = (u64::from(hi) << 32) | u64::from(lo);
            assert_eq!(wide, u64::from(left).wrapping_mul(u64::from(right)));
            let fraction = u64::from(left) << 16 | u64::from(right);
            assert_eq!(
                mul_frac(fraction, left),
                fraction.wrapping_mul(u64::from(left))
            );
            assert_eq!(neg_frac(fraction), fraction.wrapping_neg());
        }
        assert_eq!(neg_frac(0), 0);
        assert_eq!(neg_frac(1_u64 << 63), 1_u64 << 63);
        assert_eq!(
            mul_wide(u32::MAX, u32::MAX).0,
            ((u64::from(u32::MAX).pow(2)) >> 32) as u32
        );
    }

    #[test]
    fn axis_coefficients_are_exact_quarters() {
        let positive = SpiralPower::from_components(1.0, 0.0);
        assert_eq!(positive.log_radius(), 0.0);
        assert_eq!(positive.turns_lo(), 0);
        assert_eq!(positive.turns_hi(), 0);

        let negative = SpiralPower::from_components(-1.0, 0.0);
        assert_eq!(negative.log_radius(), 0.0);
        assert_eq!(negative.turns_lo(), 0);
        assert_eq!(negative.turns_hi(), 0x8000_0000);

        let imaginary = SpiralPower::from_components(0.0, 1.0);
        assert_eq!(imaginary.log_radius(), 0.0);
        assert_eq!(imaginary.turns_lo(), 0);
        assert_eq!(imaginary.turns_hi(), 0x4000_0000);

        let negative_imaginary = SpiralPower::from_components(0.0, -1.0);
        assert_eq!(negative_imaginary.turns_lo(), 0);
        assert_eq!(negative_imaginary.turns_hi(), 0xc000_0000);
    }

    #[test]
    fn powers_of_i_keep_exponents_f32_and_u32_cannot_represent() {
        let imaginary = SpiralPower::from_components(0.0, 1.0);
        // `2^24 + 1` is odd, but `f32` rounds it to `2^24` (even).
        let past_f32 = pow_product(imaginary, 1, (1_u32 << 24) + 1, false);
        assert!(past_f32.re.abs() < 1.0e-6, "{}", past_f32.re);
        assert!((past_f32.im - 1.0).abs() < 1.0e-6, "{}", past_f32.im);
        // `65537^2 = 2^32 + 2^17 + 1` wraps in `u32` and is not an `f32` integer.
        let past_u32 = pow_product(imaginary, 65_537, 65_537, false);
        assert!(past_u32.re.abs() < 1.0e-6, "{}", past_u32.re);
        assert!((past_u32.im - 1.0).abs() < 1.0e-6, "{}", past_u32.im);
        let negative = pow_product(imaginary, 65_537, 65_537, true);
        assert!(negative.re.abs() < 1.0e-6, "{}", negative.re);
        assert!((negative.im + 1.0).abs() < 1.0e-6, "{}", negative.im);
    }

    #[test]
    fn q64_fraction_rounds_known_dyadics() {
        assert_eq!(super::round_fraction_q64(0.0), 0);
        assert_eq!(super::round_fraction_q64(0.5), 1_u64 << 63);
        assert_eq!(super::round_fraction_q64(0.25), 1_u64 << 62);
        assert_eq!(super::round_fraction_q64(0.75), 3_u64 << 62);
        assert_eq!(super::round_fraction_q64(2.0_f64.powi(-6)), 1_u64 << 58);
        assert_eq!(super::round_fraction_q64(2.0_f64.powi(-64)), 1);
        assert_eq!(super::round_fraction_q64(2.0_f64.powi(-65)), 0);
        assert_eq!(super::round_fraction_q64(f64::NAN), 0);
    }

    #[test]
    fn reduced_powers_match_f64_on_dft_and_spiral_contours() {
        let bound = 1.0e-5;
        for output_len in [8_u32, 64, 256] {
            let angle = -std::f32::consts::TAU / output_len as f32;
            let twiddle = Complex32::from_polar(1.0, angle);
            let ratio = SpiralPower::from_components(twiddle.re, twiddle.im);
            let stride = (output_len / 16).max(1);
            for bin in (0..output_len).step_by(stride as usize) {
                for sample in (0..output_len).step_by(stride as usize) {
                    let actual = pow_product(ratio, sample, bin, false);
                    let expected =
                        reference(twiddle.re, twiddle.im, i64::from(sample) * i64::from(bin));
                    assert_near(actual, expected, bound);
                    let inverse = pow_product(ratio, sample, bin, true);
                    let expected_inverse = reference(
                        twiddle.re,
                        twiddle.im,
                        -(i64::from(sample) * i64::from(bin)),
                    );
                    assert_near(inverse, expected_inverse, bound);
                }
            }
        }

        let rectangular = Complex32::from_polar(1.0, -std::f32::consts::TAU / 64.0);
        let ratio = SpiralPower::from_components(rectangular.re, rectangular.im);
        let actual = pow_product(ratio, 1023, 63, false);
        assert_near(
            actual,
            reference(rectangular.re, rectangular.im, 1023_i64 * 63),
            bound,
        );

        let spiral_real = 0.99_f32;
        let spiral = SpiralPower::from_components(spiral_real, 0.0);
        for sample in [0_u32, 1, 17, 63] {
            for bin in [0_u32, 1, 8, 63] {
                let actual = pow_product(spiral, sample, bin, false);
                assert_near(
                    actual,
                    reference(spiral_real, 0.0, i64::from(sample) * i64::from(bin)),
                    bound,
                );
            }
        }

        let start = Complex32::new(0.95, 0.1);
        let start_power = SpiralPower::from_components(start.re, start.im);
        for sample in [0_u32, 1, 7, 31, 64] {
            let actual = pow_product(start_power, sample, 1, true);
            assert_near(
                actual,
                reference(start.re, start.im, -i64::from(sample)),
                bound,
            );
        }

        let arc_angle = -0.9 * std::f32::consts::TAU / 8.0;
        let arc = Complex32::from_polar(1.0, arc_angle);
        let arc_power = SpiralPower::from_components(arc.re, arc.im);
        for sample in 0..8_u32 {
            for bin in 0..8_u32 {
                let actual = pow_product(arc_power, sample, bin, false);
                assert_near(
                    actual,
                    reference(arc.re, arc.im, i64::from(sample) * i64::from(bin)),
                    bound,
                );
            }
        }
    }

    #[test]
    fn reduced_length_64_dft_sum_matches_the_f64_definition() {
        let len = 64_u32;
        let angle = -std::f32::consts::TAU / len as f32;
        let twiddle = Complex32::from_polar(1.0, angle);
        let ratio = SpiralPower::from_components(twiddle.re, twiddle.im);
        let start = SpiralPower::from_components(1.0, 0.0);
        let mut worst = 0.0_f64;
        for bin in 0..len {
            let mut actual_re = 0.0_f64;
            let mut actual_im = 0.0_f64;
            let mut expected_re = 0.0_f64;
            let mut expected_im = 0.0_f64;
            for sample in 0..len {
                let signal_re = f64::from((sample as f32 * 0.7).sin());
                let signal_im = f64::from((sample as f32 * 0.31).cos());
                let ratio_weight = pow_product(ratio, sample, bin, false);
                let start_weight = pow_product(start, sample, 1, true);
                let weight_re = f64::from(start_weight.re) * f64::from(ratio_weight.re)
                    - f64::from(start_weight.im) * f64::from(ratio_weight.im);
                let weight_im = f64::from(start_weight.re) * f64::from(ratio_weight.im)
                    + f64::from(start_weight.im) * f64::from(ratio_weight.re);
                actual_re += signal_re * weight_re - signal_im * weight_im;
                actual_im += signal_re * weight_im + signal_im * weight_re;
                let expected_ratio =
                    reference(twiddle.re, twiddle.im, i64::from(sample) * i64::from(bin));
                let expected_start = reference(1.0, 0.0, -i64::from(sample));
                let expected_weight_re =
                    expected_start.re * expected_ratio.re - expected_start.im * expected_ratio.im;
                let expected_weight_im =
                    expected_start.re * expected_ratio.im + expected_start.im * expected_ratio.re;
                expected_re += signal_re * expected_weight_re - signal_im * expected_weight_im;
                expected_im += signal_re * expected_weight_im + signal_im * expected_weight_re;
            }
            let scale = expected_re.hypot(expected_im).max(1.0);
            let error = (actual_re - expected_re).hypot(actual_im - expected_im) / scale;
            worst = worst.max(error);
        }
        assert!(
            worst <= 5.0e-6,
            "length-64 DFT sum error {worst:.3e} exceeds 5e-6"
        );
    }
}
