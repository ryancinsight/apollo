//! Projection-domain filters for filtered backprojection.

use crate::domain::geometry::parallel_beam::full_turn_radians;
use aequitas::systems::si::quantities::Length;
use apollo_fft::{fft_1d_array, ifft_1d_array};
use eunomia::Complex64;
use leto::Array1;

/// Apply the unwindowed ramp filter `|omega|` to one projection.
#[must_use]
pub fn ramp_filter_projection(projection: &[f64], detector_spacing: Length<f64>) -> Vec<f64> {
    let mut output = vec![0.0; projection.len()];
    ramp_filter_projection_into(projection, detector_spacing, &mut output);
    output
}

/// Apply the unwindowed ramp filter into caller-owned storage.
///
/// This avoids per-angle output allocation in filtered backprojection while
/// preserving the same direct DFT mathematical contract as
/// `ramp_filter_projection`.
///
/// # Algorithm
///
/// The ramp filter is applied in the frequency domain:
/// 1. Forward FFT of the projection via `apollo_fft::fft_1d_array` (O(N log N)).
/// 2. Multiply each complex coefficient by `|omega_k|`, the ramp frequency for bin k.
/// 3. Inverse FFT via `apollo_fft::ifft_1d_array`, returning the real-valued filtered
///    projection.
///
/// Using `apollo_fft` as the single source of truth for DFT arithmetic removes the
/// previously duplicated O(N²) private `forward_dft_real` kernel that was also present
/// in `apollo-hilbert`. Both crates now share the same authoritative O(N log N) path.
pub fn ramp_filter_projection_into(
    projection: &[f64],
    detector_spacing: Length<f64>,
    output: &mut [f64],
) {
    assert_eq!(
        projection.len(),
        output.len(),
        "ramp filter output length mismatch"
    );
    if projection.is_empty() {
        return;
    }

    let arr = Array1::from(projection.to_vec());
    let mut spectrum: Vec<Complex64> = fft_1d_array(&arr).into_vec();

    for (k, coefficient) in spectrum.iter_mut().enumerate() {
        *coefficient *= ramp_frequency(k, projection.len(), detector_spacing);
    }

    let spectrum_arr = Array1::from(spectrum);
    let result = ifft_1d_array::<f64>(&spectrum_arr);

    output
        .iter_mut()
        .zip(result.iter())
        .for_each(|(dst, src)| *dst = *src);
}

fn ramp_frequency(k: usize, len: usize, detector_spacing: Length<f64>) -> f64 {
    let signed_bin = if k <= len / 2 {
        k as f64
    } else {
        k as f64 - len as f64
    };
    // `|ω| = τ |k| / (N Δs)`, with τ from aequitas and the historical
    // left-to-right association `τ * |k| / (N Δs)`.
    full_turn_radians() * signed_bin.abs() / (len as f64 * detector_spacing.into_base())
}
