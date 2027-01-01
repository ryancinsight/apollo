//! Per-scale FFT cross-correlation kernel for the continuous wavelet transform.
//!
//! # Theorem: the CWT scale row is one circular cross-correlation
//!
//! The real-valued CWT coefficient produced by
//! [`coefficient`](crate::infrastructure::kernel::continuous::coefficient)
//! is, for scale `s > 0` and shift
//! `τ ∈ [0, n)`,
//!
//! ```text
//! C_s[τ] = Σ_{i=0}^{n-1} x[i] · s^{-1/2} ψ((i - τ)/s).
//! ```
//!
//! The weight depends on `i - τ` alone, so with the *lag kernel*
//!
//! ```text
//! w_s[k] = s^{-1/2} ψ(k/s),   k ∈ [-(n-1), n-1]   (2n-1 values)
//! ```
//!
//! the row is the cross-correlation `C_s[τ] = Σ_i x[i] w_s[i - τ]`. Note the
//! sign: this is a correlation, not a convolution — the kernel is indexed by
//! `i - τ`, not `τ - i`.
//!
//! ## Circular embedding
//!
//! Pick a transform length `L ≥ 2n - 1` and define the *periodized reflected*
//! kernel on `Z_L`
//!
//! ```text
//! h_s[j] = w_s[(-j) mod L]   i.e.   h_s[0]     = w_s[0],
//!                                   h_s[j]     = w_s[-j]   for 1 ≤ j ≤ n-1,
//!                                   h_s[L - j] = w_s[j]    for 1 ≤ j ≤ n-1,
//!                                   h_s[j]     = 0         otherwise.
//! ```
//!
//! The reflection is what turns the correlation into a convolution; the
//! negative lags occupy the top of the ring. `L ≥ 2n - 1` guarantees the two
//! written index ranges `[0, n-1]` and `[L-n+1, L-1]` are disjoint, so the
//! periodization does not self-overlap.
//!
//! Let `x̃` be `x` zero-padded to `L`. Then for `τ, i ∈ [0, n)`,
//! `τ - i ∈ [-(n-1), n-1]`, and by construction
//! `h_s[(τ - i) mod L] = w_s[i - τ]`, hence
//!
//! ```text
//! (x̃ ⊛_L h_s)[τ] = Σ_{i=0}^{n-1} x[i] h_s[(τ - i) mod L]
//!                 = Σ_{i=0}^{n-1} x[i] w_s[i - τ] = C_s[τ]   for τ ∈ [0, n). ∎
//! ```
//!
//! No aliasing correction is needed: every lag the direct sum uses is a
//! genuine entry of `h_s`, and every entry of `h_s` is a genuine lag.
//!
//! ## Boundary behaviour is preserved exactly
//!
//! The direct sum ranges over `i ∈ [0, n)` only, i.e. it treats the signal as
//! zero outside its support. Zero-padding `x` to `L` reproduces that same
//! implicit zero extension — the circular embedding wraps the *kernel*, never
//! the signal, so the edge coefficients are the identical truncated sums.
//!
//! ## Cost
//!
//! `DFT_L(x̃)` is scale-independent and is computed once for the whole plan, so
//! a transform over `S` scales costs `1 + 2S` transforms of length `L ≈ 2n`
//! and `S · (2n - 1)` mother-wavelet evaluations, against `S · n²` evaluations
//! for the direct kernel: `O(S · n log n)` against `O(S · n²)`.
//!
//! # References
//!
//! - Torrence, C. & Compo, G. P. (1998). A practical guide to wavelet
//!   analysis. *Bull. Amer. Meteor. Soc.*, 79(1), 61–78 — §3.d derives the CWT
//!   as a convolution evaluated through the DFT.
//! - Oppenheim, A. V. & Schafer, R. W. (2010). *Discrete-Time Signal
//!   Processing*, 3rd ed., §8.7 — circular convolution length conditions for
//!   aliasing-free linear convolution.

use super::mother_wavelet;
use crate::domain::metadata::wavelet::ContinuousWavelet;
use apollo_fft::{Complex64, PlanCacheProvider, Shape1D};
use apollo_fft::{CpuElement, CpuStorage};
use mnemosyne::scratch::AlignedVec;

/// Signal length at or above which `CwtPlan::transform` uses the FFT
/// cross-correlation instead of the direct per-coefficient kernel.
///
/// # Derivation
///
/// The asymptotics never favour the direct kernel — per scale row it performs
/// `n²` mother-wavelet evaluations against `2n - 1` here — so the threshold
/// exists only for the fixed costs the convolution adds: spectrum
/// preparation, plan-cache lookups, and scratch acquisition. Those are
/// paid in full by a *single-scale* transform, where the signal spectrum is
/// built and used once instead of being amortized across the scale rows, so
/// that is the case the threshold is measured against.
///
/// Measured with the `cwt_scale_rows` benchmark, single-scale case, pinned to
/// the performance cores of an Intel Core Ultra 9 285K (median of 100 samples;
/// confidence intervals within 0.1%):
///
/// ```text
/// n        direct        single-scale convolution     ratio
/// 4          94.7 ns              105.4 ns            0.90x
/// 8         383.0 ns              174.2 ns            2.20x
/// 16      1 586.4 ns              349.0 ns            4.55x
/// 32      6 783.8 ns              655.1 ns           10.4x
/// ```
///
/// The crossover therefore sits between `n = 4` and `n = 8`: `n = 4` is the
/// only measured size where the convolution loses, and it loses by 11%.
/// Eight is that crossover, not a rounded guess. With more than one scale the
/// spectrum amortizes and the convolution wins at every measured size
/// including `n = 4`, so the threshold is conservative by construction.
pub const FFT_CWT_LEN_THRESHOLD: usize = 8;

/// Transform length for a signal of length `n`: the smallest power of two at
/// or above the `2n - 1` aliasing-free bound.
///
/// # Panics
///
/// Panics for zero or when the embedding cannot fit in a power of two.
/// For a W-bit usize, 2n - 1 ≤ 2^(W-1) exactly when n ≤ 2^(W-2).
#[must_use]
pub fn transform_len(n: usize) -> usize {
    assert!(n > 0, "CWT transform length requires a non-empty signal");
    assert!(
        n <= 1usize << (usize::BITS - 2),
        "CWT transform length exceeds the largest representable power of two"
    );
    (2 * n - 1).next_power_of_two()
}

/// Scale-independent spectrum of the zero-padded analysis signal.
///
/// This standalone owner retains aligned Mnemosyne storage for repeated
/// row requests. A CWT plan instead borrows scratch for one transform and
/// shares the prepared bins across every scale.
#[derive(Debug, Clone)]
pub struct CwtSpectrum {
    signal_len: usize,
    spectrum: AlignedVec<Complex64>,
}

impl CwtSpectrum {
    /// Transform `signal` zero-padded to [`transform_len`].
    ///
    /// # Panics
    ///
    /// Panics when `signal` is empty.
    #[must_use]
    pub fn new(signal: &[f64]) -> Self {
        let signal_len = signal.len();
        let len = transform_len(signal_len);
        let mut spectrum = AlignedVec::zeroed(len);
        prepare(signal.iter().copied(), &mut spectrum);
        Self {
            signal_len,
            spectrum,
        }
    }

    /// Signal length this spectrum was built for.
    #[must_use]
    pub const fn signal_len(&self) -> usize {
        self.signal_len
    }

    /// Fill one scale row with `row[τ] = Σ_i signal[i] · s^{-1/2} ψ((i - τ)/s)`.
    ///
    /// # Panics
    ///
    /// Panics when `row.len()` differs from the signal length this spectrum
    /// was built for.
    pub fn row_into(&self, wavelet: ContinuousWavelet, scale: f64, row: &mut [f64]) {
        assert_eq!(
            row.len(),
            self.signal_len,
            "CWT scale row length must match the analysed signal"
        );
        write_row(
            &self.spectrum,
            self.signal_len,
            wavelet,
            scale,
            row.iter_mut(),
        );
    }
}

/// The zero tail is part of the linear convolution contract. A reused
/// buffer can contain the previous call's transformed samples at every bin.
fn prepare<T: CpuStorage>(input: impl Iterator<Item = T>, bins: &mut [Complex64]) {
    let mut slots = bins.iter_mut();
    for (sample, slot) in input.zip(&mut slots) {
        *slot = Complex64::new(sample.to_cpu(), 0.0);
    }
    for slot in slots {
        *slot = Complex64::default();
    }
    let plan = f64::get_1d_plan(Shape1D::new(bins.len()).expect("nonempty transform"));
    plan.forward_complex_slice_inplace(bins);
}

pub(crate) fn with_spectrum<T: CpuStorage>(
    n: usize,
    input: impl Iterator<Item = T>,
    run: impl FnOnce(&[Complex64]),
) {
    Complex64::with_input_scratch(transform_len(n), |bins| {
        prepare(input, bins);
        run(bins);
    });
}

pub(crate) fn write_row<'a, T: CpuStorage>(
    bins: &[Complex64],
    n: usize,
    wavelet: ContinuousWavelet,
    scale: f64,
    row: impl Iterator<Item = &'a mut T>,
) {
    let len = bins.len();
    Complex64::with_output_scratch(len, |buffer| {
        fill_reflected_kernel(buffer, wavelet, scale, n);
        let plan = f64::get_1d_plan(Shape1D::new(len).expect("nonempty transform"));
        plan.forward_complex_slice_inplace(buffer);
        for (slot, &signal_bin) in buffer.iter_mut().zip(bins) {
            *slot *= signal_bin;
        }
        plan.inverse_complex_slice_inplace(buffer);
        // The imaginary part is rounding noise for two real inputs.
        for (coefficient, bin) in row.zip(buffer.iter()) {
            *coefficient = T::from_cpu(bin.re);
        }
    });
}

/// Write the periodized reflected lag kernel `h_s` of the module theorem into
/// `buffer`, zeroing the unused interior.
fn fill_reflected_kernel(
    buffer: &mut [Complex64],
    wavelet: ContinuousWavelet,
    scale: f64,
    signal_len: usize,
) {
    let len = buffer.len();
    debug_assert!(
        len >= 2 * signal_len - 1,
        "reflected kernel needs an aliasing-free transform length"
    );
    buffer.fill(Complex64::new(0.0, 0.0));

    let inv_sqrt_scale = 1.0 / scale.sqrt();
    let weight =
        |lag: f64| Complex64::new(inv_sqrt_scale * mother_wavelet(wavelet, lag / scale), 0.0);

    buffer[0] = weight(0.0);
    for lag in 1..signal_len {
        // Negative lags at the head, positive lags wrapped to the tail.
        buffer[lag] = weight(-(lag as f64));
        buffer[len - lag] = weight(lag as f64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::kernel::continuous::coefficient;

    /// Difference bound between the FFT row and the direct sum.
    ///
    /// The direct naive sum over `n` terms carries `|error| ≤ n · ε · Σ|x_i w_i|
    /// ≤ n · ε · ‖x‖₂ ‖w‖₂` (Cauchy–Schwarz on the standard recursive-summation
    /// bound). The three-transform FFT convolution carries the classical
    /// `O(log₂ L · ε)` growth, `|error| ≤ c · log₂ L · ε · ‖x‖₂ ‖w‖₂`; `c = 8`
    /// is a conservative constant for a radix-2 kernel with accurate twiddles.
    /// The two computed results therefore differ by at most the sum of both
    /// bounds. Nothing here is fitted: the shape is `(n + 8 log₂ L) · ε` and
    /// the norms are measured from the actual inputs.
    fn difference_bound(signal: &[f64], wavelet: ContinuousWavelet, scale: f64) -> f64 {
        let n = signal.len();
        let transform_len = transform_len(n);
        let signal_norm = signal.iter().map(|value| value * value).sum::<f64>().sqrt();
        let inv_sqrt_scale = 1.0 / scale.sqrt();
        let kernel_norm = (-(n as isize - 1)..n as isize)
            .map(|lag| {
                let weight = inv_sqrt_scale * mother_wavelet(wavelet, lag as f64 / scale);
                weight * weight
            })
            .sum::<f64>()
            .sqrt();
        let growth = n as f64 + 8.0 * (transform_len as f64).log2();
        growth * f64::EPSILON * signal_norm * kernel_norm
    }

    fn direct_row(signal: &[f64], wavelet: ContinuousWavelet, scale: f64) -> Vec<f64> {
        (0..signal.len())
            .map(|shift| coefficient(signal, wavelet, scale, shift))
            .collect()
    }

    fn ramped_sine(len: usize) -> Vec<f64> {
        (0..len)
            .map(|index| (index as f64 * 0.37).sin() + (index % 5) as f64 * 0.25 - 0.5)
            .collect()
    }

    #[test]
    fn fft_rows_match_the_direct_kernel_across_sizes_scales_and_wavelets() {
        let wavelets = [
            ContinuousWavelet::Ricker,
            ContinuousWavelet::Morlet {
                omega0: crate::morlet_carrier(5.0),
            },
            ContinuousWavelet::Morlet {
                omega0: crate::morlet_carrier(6.0),
            },
        ];
        // Powers of two, odd, prime, and the degenerate single sample.
        for len in [1_usize, 2, 3, 7, 8, 13, 31, 64, 100, 128, 257] {
            let signal = ramped_sine(len);
            let spectrum = CwtSpectrum::new(&signal);
            for wavelet in wavelets {
                for scale in [0.5_f64, 1.0, 2.5, 7.0, 40.0] {
                    let expected = direct_row(&signal, wavelet, scale);
                    let mut actual = vec![0.0; len];
                    spectrum.row_into(wavelet, scale, &mut actual);
                    let bound = difference_bound(&signal, wavelet, scale);
                    for (shift, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                        assert!(
                            (actual - expected).abs() <= bound,
                            "len {len} scale {scale} shift {shift}: \
                             |{actual} - {expected}| exceeds derived bound {bound}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fft_rows_stay_well_inside_the_derived_bound() {
        // Guards the bound against being a fitted tolerance: the observed
        // error must sit at least an order of magnitude below it.
        let signal = ramped_sine(512);
        let wavelet = ContinuousWavelet::Morlet {
            omega0: crate::morlet_carrier(5.0),
        };
        let scale = 4.0;
        let expected = direct_row(&signal, wavelet, scale);
        let mut actual = vec![0.0; signal.len()];
        let spectrum = CwtSpectrum::new(&signal);
        spectrum.row_into(wavelet, scale, &mut actual);

        let observed = actual
            .iter()
            .zip(&expected)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        let bound = difference_bound(&signal, wavelet, scale);
        assert!(
            observed * 10.0 < bound,
            "observed error {observed} is not comfortably inside bound {bound}"
        );
    }

    #[test]
    fn cwt_rows_are_linear_in_the_signal() {
        // Independent algebraic property: the CWT is a linear operator, which
        // the direct kernel is never consulted to establish.
        let wavelet = ContinuousWavelet::Ricker;
        let scale = 3.0;
        let len = 96;
        let first = ramped_sine(len);
        let second: Vec<f64> = (0..len)
            .map(|index| (index as f64 * 0.11).cos() * 2.0)
            .collect();
        let alpha = -1.75_f64;
        let combined: Vec<f64> = first
            .iter()
            .zip(&second)
            .map(|(first, second)| first + alpha * second)
            .collect();

        let mut row_first = vec![0.0; len];
        let mut row_second = vec![0.0; len];
        let mut row_combined = vec![0.0; len];
        CwtSpectrum::new(&first).row_into(wavelet, scale, &mut row_first);
        CwtSpectrum::new(&second).row_into(wavelet, scale, &mut row_second);
        CwtSpectrum::new(&combined).row_into(wavelet, scale, &mut row_combined);

        let magnitude = row_first
            .iter()
            .chain(&row_second)
            .fold(0.0_f64, |peak, value| peak.max(value.abs()));
        let transform_len = transform_len(len);
        // Linearity holds exactly in exact arithmetic; the computed residual is
        // bounded by the three transforms' rounding, `O(log₂ L · ε)` scaled by
        // the coefficient magnitude and the combination weight.
        let bound = 8.0
            * (transform_len as f64).log2()
            * f64::EPSILON
            * magnitude
            * (1.0 + alpha.abs())
            * len as f64;
        for ((combined, first), second) in row_combined.iter().zip(&row_first).zip(&row_second) {
            assert!(
                (combined - (first + alpha * second)).abs() <= bound,
                "linearity residual exceeds {bound}"
            );
        }
    }

    #[test]
    fn ricker_row_matches_the_analytic_gaussian_pairing() {
        // Independent analytic oracle. For a unit impulse at index p the row
        // reduces to a single kernel sample, so the coefficient is the closed
        // form s^{-1/2} ψ((p - τ)/s) with no summation at all.
        let len = 129;
        let impulse_at = 40_usize;
        let mut signal = vec![0.0; len];
        signal[impulse_at] = 1.0;
        let wavelet = ContinuousWavelet::Ricker;
        let scale = 5.0;

        let mut row = vec![0.0; len];
        CwtSpectrum::new(&signal).row_into(wavelet, scale, &mut row);

        let transform_len = transform_len(len);
        let peak = 1.0 / scale.sqrt() * mother_wavelet(wavelet, 0.0);
        let bound = 8.0 * (transform_len as f64).log2() * f64::EPSILON * peak.abs() * len as f64;
        for (shift, value) in row.iter().enumerate() {
            let normalized_time = (impulse_at as f64 - shift as f64) / scale;
            let analytic = mother_wavelet(wavelet, normalized_time) / scale.sqrt();
            assert!(
                (value - analytic).abs() <= bound,
                "shift {shift}: {value} vs analytic {analytic}, bound {bound}"
            );
        }
    }

    #[test]
    fn transform_len_clears_the_aliasing_free_bound() {
        for n in [1_usize, 2, 3, 4, 5, 17, 64, 1000, 4096] {
            let len = transform_len(n);
            assert!(len >= 2 * n - 1, "n {n}: {len} below the 2n-1 bound");
            assert!(len.is_power_of_two(), "n {n}: {len} is not a power of two");
        }
    }
}
