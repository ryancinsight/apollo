//! Analysis and synthesis windows for the STFT.
//!
//! Every window here is symmetric over the frame, `w[i] = w[N - 1 - i]`
//! exactly, with the phase `x = i / (N - 1)`; a one-sample frame is `[1]`. The plan
//! uses one window for both analysis and synthesis, so its weighted
//! overlap-add inverse divides by the per-sample sum of `w²`.

use crate::domain::contracts::error::{StftError, StftResult};
use leto::Array1;
use leto_ops::application::signal;

/// A named window family.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Window {
    /// `0.5 - 0.5 cos(2πx)`.
    Hann,
    /// `0.54 - 0.46 cos(2πx)`.
    Hamming,
    /// `0.42 - 0.5 cos(2πx) + 0.08 cos(4πx)`.
    Blackman,
    /// A flat top over `1 - α` of the frame with raised-cosine tapers over
    /// the remaining `α`, `0 ≤ α ≤ 1`: `α = 0` is rectangular and `α = 1`
    /// is Hann (Harris, "On the use of windows for harmonic analysis with
    /// the discrete Fourier transform", Proc. IEEE 66(1), 1978).
    Tukey {
        /// The tapered fraction of the frame.
        alpha: f64,
    },
}

impl Window {
    /// The window's `n` coefficients.
    ///
    /// # Errors
    ///
    /// [`StftError::InvalidWindowParameter`] for a Tukey `alpha` outside
    /// `[0, 1]` or not finite. Otherwise a zero length returns
    /// [`StftError::EmptyFrameLength`].
    pub fn coefficients(self, n: usize) -> StftResult<Array1<f64>> {
        Ok(Array1::from_shape_fn([n], self.generator(n)?))
    }

    // Validate before either storage backend allocates. Both constructors
    // supply indices from the same contiguous one-dimensional shape.
    fn generator(self, n: usize) -> StftResult<impl Fn([usize; 1]) -> f64> {
        if let Self::Tukey { alpha } = self {
            if !(0.0..=1.0).contains(&alpha) {
                return Err(StftError::InvalidWindowParameter);
            }
        }
        let n = crate::FrameLength::new(n)?.samples();
        let span = (n - 1) as f64;
        // Evaluate at the nearer end for bitwise symmetry.
        Ok(move |[i]: [usize; 1]| {
            if n == 1 {
                return 1.0;
            }
            let edge = i.min(n - 1 - i);
            let x = edge as f64 / span;
            match self {
                Self::Hann => signal::hann(x),
                Self::Hamming => signal::hamming(x),
                Self::Blackman => signal::blackman(x),
                // Leto 0.56 can underflow alpha/2 or overflow 2π/alpha.
                // At these widths only the endpoint is inside the taper
                // for any addressable frame. Preserve its exact zero.
                Self::Tukey { alpha } if edge == 0 && alpha > 0.0 => 0.0,
                Self::Tukey { alpha } => signal::tukey(x, alpha),
            }
        })
    }
}

/// Evaluate the same coefficients as the public constructor in transient
/// Mnemosyne storage. Only the admission decision survives the first call.
#[cfg(feature = "wgpu")]
pub(crate) fn hann_admission(n: usize, hop: usize, len: usize) -> StftResult<bool> {
    let window = leto::Array::<f64, leto::MnemosyneStorage<f64>, 1>::from_mnemosyne_shape_fn(
        [n],
        Window::Hann.generator(n)?,
    );
    Ok(wola_weights_defined(
        window.as_slice().expect("contiguous Hann window"),
        hop,
        len,
    ))
}

/// Whether the weighted overlap-add inverse of a `signal_len`-sample signal
/// reconstructs every sample: the `Σ w²` it divides by must exceed `ε` times
/// the largest such weight.
///
/// A frame's transform carries error relative to that frame's own largest
/// magnitude, `|w|max |x|max`, not relative to the sample being recovered.
/// So a sample covered only by small window values collects absolute error
/// `γ |w|max |x|max w_small` and is divided by a weight of order `w_small²`,
/// leaving a relative error bounded by `γ √(largest / weight)` with
/// `γ = 16 ⌈log₂ N⌉ ε` (Higham Thm 24.2). The amplification is the square
/// root of the weight ratio, not its reciprocal: the error reaches the
/// sample's own magnitude only near `weight / largest ≈ γ²`, which is
/// `1.1e-28` at `N = 8` and `1.3e-27` at `N = 1024`.
///
/// The floor is `ε` rather than that crossing, deliberately: at `ε largest`
/// the bound is `γ / √ε`, about `7e-7` at `N = 8` and `2.4e-6` at
/// `N = 1024`, so an accepted configuration still reconstructs to roughly
/// six significant digits, while below it the analysis stops promising even
/// half the mantissa.
///
/// The bound is an estimate validated by measurement, not a proof: it takes a
/// frame's transform error as `γ |w|max |x|max`, which asserts
/// `‖wx‖₂ ≤ |w|max |x|max` and is false by up to `√N` (the reconstruction
/// test's sibling bound carries that `√N`). It survives because
/// `γ = 16 ⌈log₂ N⌉ ε` overestimates the real round-trip error by more than
/// `√N` does; measured margin is flat in `N`, about 48x at `N = 8` and 35x at
/// `N = 8192`, rather than shrinking as `1/√N`. The family
/// `[t, 1, 1, 1, t, 1, 1, 1]` at `hop = 4` puts the weight ratio at `t²`, so
/// `t` from 1 down to just above `√ε` sweeps fifteen decades of ratio within
/// the accepted range; `a_plan_at_the_floor_holds_the_square_root_law`
/// measures across it.
///
/// Frame `m` starts at `m hop - N / 2` for `m ≤ ⌈L / hop⌉`, the framing the
/// forward and inverse share. From `N / 2` to `L - N / 2` every covering
/// frame exists, so the weight is periodic in `hop` there; the samples within
/// `N / 2 + hop` of either end hold one full period and every partially
/// covered sample, and the interior's largest weight is the global one. The
/// check therefore reads only those samples.
#[must_use]
pub(crate) fn wola_weights_defined(window: &[f64], hop: usize, signal_len: usize) -> bool {
    let n = window.len();
    let half = n / 2;
    let last_frame = signal_len.div_ceil(hop);
    let weight = |i: usize| -> f64 {
        // Frames covering `i`: `m hop - half ≤ i < m hop - half + n`.
        let highest = ((i + half) / hop).min(last_frame);
        let lowest = (i + half + 1).saturating_sub(n).div_ceil(hop);
        (lowest..=highest)
            .map(|m| window[i + half - m * hop])
            .map(|w| w * w)
            .sum()
    };
    let reach = (half + hop + 1).min(signal_len);
    // The two edge ranges can overlap. Their union has the same extrema
    // with each sample visited once. For finite coefficients each weight
    // is a sum of nonnegative squares (possibly +∞ on overflow), so
    // ∀w, w > ε max(w) iff min(w) > ε max(w). This strict test also
    // rejects an overflowing maximum. No per-sample storage is needed.
    let right = (signal_len - reach).max(reach);
    let (smallest, largest) = (0..reach)
        .chain(right..signal_len)
        .map(weight)
        .fold((f64::INFINITY, 0.0_f64), |(low, high), w| {
            (low.min(w), high.max(w))
        });
    largest > 0.0 && smallest > f64::EPSILON * largest
}

#[cfg(test)]
mod tests {
    use super::{wola_weights_defined, Window};
    use crate::domain::contracts::error::StftError;

    /// The closed forms at the ends and the middle of an odd frame, where
    /// `x = 0, 1/2, 1` and the cosines are exactly `1, -1, 1`.
    #[test]
    fn coefficients_match_the_closed_forms() {
        let at = |window: Window| {
            let w = window.coefficients(9).expect("valid window");
            (w[0], w[4], w[8])
        };
        assert_eq!(at(Window::Hann), (0.0, 1.0, 0.0));
        assert_eq!(
            at(Window::Hamming),
            (0.08000000000000002, 1.0, 0.08000000000000002)
        );
        let (b0, b4, b8) = at(Window::Blackman);
        assert!(b0.abs() < 1e-16 && (b4 - 1.0).abs() < 1e-15 && b8.abs() < 1e-16);
        assert_eq!(at(Window::Tukey { alpha: 0.0 }), (1.0, 1.0, 1.0));
        assert_eq!(at(Window::Tukey { alpha: 1.0 }), at(Window::Hann));
        let (t0, t4, t8) = at(Window::Tukey { alpha: 0.5 });
        assert_eq!((t0, t4, t8), (0.0, 1.0, 0.0));
    }

    #[test]
    fn every_window_is_symmetric() {
        for window in [
            Window::Hann,
            Window::Hamming,
            Window::Blackman,
            Window::Tukey { alpha: 0.3 },
        ] {
            for n in [2usize, 7, 16] {
                let w = window.coefficients(n).expect("valid window");
                for i in 0..n {
                    assert_eq!(w[i], w[n - 1 - i], "{window:?} n={n} i={i}");
                }
            }
        }
    }

    #[test]
    fn tukey_rejects_alpha_outside_the_unit_interval() {
        for alpha in [-0.1, 1.5, f64::NAN] {
            assert_eq!(
                Window::Tukey { alpha }.coefficients(8),
                Err(StftError::InvalidWindowParameter)
            );
        }
    }

    /// A symmetric Hann is zero at both ends, so a hop of the whole frame
    /// leaves some samples with no energy; half and quarter hops cover them.
    #[test]
    fn weights_follow_the_hop() {
        let hann = Window::Hann.coefficients(16).expect("valid");
        let hann = hann.as_slice().expect("contiguous");
        assert!(!wola_weights_defined(hann, 16, 64));
        assert!(wola_weights_defined(hann, 8, 64));
        assert!(wola_weights_defined(hann, 4, 64));
    }

    /// Windows whose residues all carry energy in the interior yet leave the
    /// signal's first or last samples uncovered (the review's reproductions),
    /// and a residue with energy far below `ε` of the rest.
    #[test]
    fn edges_and_negligible_energy_are_refused() {
        let late = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
        let early = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(!wola_weights_defined(&late, 2, 16));
        assert!(!wola_weights_defined(&early, 2, 16));
        let mut faint = [1.0; 8];
        faint[3] = 1e-160;
        faint[7] = 1e-160;
        assert!(!wola_weights_defined(&faint, 4, 32));
        assert!(wola_weights_defined(&[1.0; 8], 4, 32));
    }

    /// The Tukey taper at a subnormal `alpha` still starts at zero.
    #[test]
    fn tukey_at_subnormal_alpha_tapers() {
        let w = Window::Tukey { alpha: 5e-324 }
            .coefficients(9)
            .expect("valid");
        assert_eq!((w[0], w[4], w[8]), (0.0, 1.0, 0.0));
    }
}
