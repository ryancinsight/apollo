//! Exact direct and fast 1D NUFFT executions.

use super::super::phase::{synthesis, Phase};
use super::{array1_from_vec, NufftComplexStorage, NufftPlan1D, DIRECT_PAR_OP_THRESHOLD};
use crate::domain::metadata::base_view::metre_values;
use crate::domain::metadata::grid::UniformDomain1D;
use crate::infrastructure::kernel::kaiser_bessel::fft_signed_index;
use crate::DEFAULT_NUFFT_OVERSAMPLING;
use aequitas::systems::si::quantities::Length;
use eunomia::Complex64;
use leto::Array1;
use mnemosyne::scratch::ScratchPool;
use moirai::ParallelSliceMut;

thread_local! {
    static DIRECT_WEIGHT_LANE_SCRATCH: ScratchPool<f64> = const { ScratchPool::new() };
}

pub(super) fn release_direct_weight_lane_scratch() {
    DIRECT_WEIGHT_LANE_SCRATCH.with(|pool| pool.release());
}

#[cfg(test)]
pub(super) fn direct_weight_lane_scratch_capacity() -> usize {
    DIRECT_WEIGHT_LANE_SCRATCH.with(|pool| pool.capacity())
}

pub(crate) fn write_typed_output<T: NufftComplexStorage>(source: &[Complex64], target: &mut [T]) {
    for (slot, value) in target.iter_mut().zip(source.iter().copied()) {
        *slot = T::from_cpu(value);
    }
}

/// Exact direct 1D type-1 NUFFT.
#[must_use]
pub fn nufft_type1_1d(
    positions: &[Length<f64>],
    values: &[Complex64],
    domain: UniformDomain1D,
) -> Array1<Complex64> {
    nufft_type1_1d_metres(metre_values(positions), values, domain)
}

pub(crate) fn nufft_type1_1d_metres(
    positions: &[f64],
    values: &[Complex64],
    domain: UniformDomain1D,
) -> Array1<Complex64> {
    assert_eq!(
        positions.len(),
        values.len(),
        "positions/value length mismatch"
    );
    let phase = Phase::new(domain.length_base());
    super::super::workspace::check_grid(domain.n);
    let mut output = vec![Complex64::new(0.0, 0.0); domain.n];
    let work_items = domain.n.saturating_mul(positions.len());
    if work_items >= DIRECT_PAR_OP_THRESHOLD {
        let value_lanes = interleaved_lanes(values);
        output.par_mut().enumerate(|k, value| {
            *value = nufft_type1_coefficient_hermes(k, positions, value_lanes, domain.n, phase);
        });
    } else {
        output.iter_mut().enumerate().for_each(|(k, value)| {
            *value = nufft_type1_coefficient(k, positions, values, domain.n, phase);
        });
    }
    array1_from_vec(output)
}

pub(super) fn nufft_type1_coefficient(
    k: usize,
    positions: &[f64],
    values: &[Complex64],
    n_out: usize,
    phase: Phase,
) -> Complex64 {
    let k_signed = fft_signed_index(k, n_out);
    positions
        .iter()
        .zip(values.iter())
        .fold(Complex64::new(0.0, 0.0), |acc, (&x, &value)| {
            let angle = -phase.angle(k_signed, x);
            acc + value * Complex64::new(angle.cos(), angle.sin())
        })
}

pub(super) fn nufft_type1_coefficient_hermes(
    k: usize,
    positions: &[f64],
    value_lanes: &[f64],
    n_out: usize,
    phase: Phase,
) -> Complex64 {
    let k_signed = fft_signed_index(k, n_out);
    DIRECT_WEIGHT_LANE_SCRATCH.with(|pool| {
        pool.with_scratch(value_lanes.len(), |weight_lanes| {
            fill_type1_weight_lanes(weight_lanes, positions, k_signed, phase);
            let (re, im) = hermes_simd::interleaved_complex_dot_runtime::<f64, false>(
                value_lanes,
                weight_lanes,
            )
            .expect("NUFFT type-1 Hermes dot uses equal-length interleaved lanes");
            Complex64::new(re, im)
        })
    })
}

pub(crate) fn nufft_type2_sample(
    x: f64,
    fourier_coeffs: &Array1<Complex64>,
    domain: UniformDomain1D,
) -> Complex64 {
    fourier_coeffs
        .iter()
        .enumerate()
        .fold(Complex64::new(0.0, 0.0), |acc, (k, &value)| {
            let k_signed = fft_signed_index(k, domain.n);
            let angle = synthesis(k_signed, x, domain.length_base());
            acc + value * Complex64::new(angle.cos(), angle.sin())
        })
}

/// Exact direct 1D type-2 NUFFT over the logical Leto coefficients.
///
/// # Panics
///
/// Panics if the coefficient count differs from the domain size.
#[must_use]
pub fn nufft_type2_1d(
    fourier_coeffs: &Array1<Complex64>,
    positions: &[Length<f64>],
    domain: UniformDomain1D,
) -> Vec<Complex64> {
    nufft_type2_1d_metres(fourier_coeffs, metre_values(positions), domain)
}

pub(crate) fn nufft_type2_1d_metres(
    fourier_coeffs: &Array1<Complex64>,
    positions: &[f64],
    domain: UniformDomain1D,
) -> Vec<Complex64> {
    assert_eq!(
        fourier_coeffs.size(),
        domain.n,
        "NUFFT coefficient count must match domain size"
    );
    let mut output = vec![Complex64::new(0.0, 0.0); positions.len()];
    let work_items = positions.len().saturating_mul(fourier_coeffs.size());
    if work_items >= DIRECT_PAR_OP_THRESHOLD {
        super::scratch::with_coefficients(fourier_coeffs, |coeffs| {
            let coeff_lanes = interleaved_lanes(coeffs);
            output.par_mut().enumerate(|index, value| {
                *value = nufft_type2_sample_hermes(positions[index], coeff_lanes, domain);
            });
        });
    } else {
        output.iter_mut().enumerate().for_each(|(index, value)| {
            *value = nufft_type2_sample(positions[index], fourier_coeffs, domain);
        });
    }
    output
}

pub(crate) fn nufft_type2_sample_hermes(
    x: f64,
    coeff_lanes: &[f64],
    domain: UniformDomain1D,
) -> Complex64 {
    DIRECT_WEIGHT_LANE_SCRATCH.with(|pool| {
        pool.with_scratch(coeff_lanes.len(), |weight_lanes| {
            fill_type2_weight_lanes(weight_lanes, x, domain);
            let (re, im) = hermes_simd::interleaved_complex_dot_runtime::<f64, false>(
                coeff_lanes,
                weight_lanes,
            )
            .expect("NUFFT type-2 Hermes dot uses equal-length interleaved lanes");
            Complex64::new(re, im)
        })
    })
}

#[inline]
pub(crate) fn interleaved_lanes(values: &[Complex64]) -> &[f64] {
    eunomia::layout::cast_slice(values)
}

pub(super) fn fill_type1_weight_lanes(
    lanes: &mut [f64],
    positions: &[f64],
    k_signed: i64,
    phase: Phase,
) {
    for (&x, lane_pair) in positions.iter().zip(lanes.chunks_exact_mut(2)) {
        let angle = -phase.angle(k_signed, x);
        lane_pair[0] = angle.cos();
        lane_pair[1] = angle.sin();
    }
}

pub(crate) fn fill_type2_weight_lanes(lanes: &mut [f64], x: f64, domain: UniformDomain1D) {
    let phase = Phase::new(domain.length_base());
    for (k, lane_pair) in lanes.chunks_exact_mut(2).enumerate() {
        let k_signed = fft_signed_index(k, domain.n);
        let angle = phase.angle(k_signed, x);
        lane_pair[0] = angle.cos();
        lane_pair[1] = angle.sin();
    }
}

/// Fast 1D type-1 NUFFT convenience wrapper.
#[must_use]
pub fn nufft_type1_1d_fast(
    positions: &[Length<f64>],
    values: &[Complex64],
    domain: UniformDomain1D,
    kernel_width: usize,
) -> Array1<Complex64> {
    NufftPlan1D::new(domain, DEFAULT_NUFFT_OVERSAMPLING, kernel_width).type1(positions, values)
}

/// Fast 1D type-2 NUFFT convenience wrapper.
#[must_use]
pub fn nufft_type2_1d_fast(
    fourier_coeffs: &Array1<Complex64>,
    positions: &[Length<f64>],
    domain: UniformDomain1D,
    kernel_width: usize,
) -> Vec<Complex64> {
    NufftPlan1D::new(domain, DEFAULT_NUFFT_OVERSAMPLING, kernel_width)
        .type2(fourier_coeffs, positions)
}
