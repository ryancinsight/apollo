//! GPU CZT phase-reduction contracts.
//!
//! An unreduced `f32(n·k) · arg(W)` is already ~1e-4 relative to the f64
//! direct sum on a length-64 DFT contour. Range reduction keeps that
//! comparison under `REDUCED_PHASE_BOUND`.

use crate::CztPlan;
use eunomia::Complex64;
use leto::Array1;

use super::support::{backend, dft_input, dft_parameters};
use crate::infrastructure::transport::gpu::ChirpPlan;

const REDUCED_PHASE_BOUND: f64 = 2.0e-5;

fn relative_error(actual_re: f32, actual_im: f32, expected: Complex64) -> f64 {
    let real = f64::from(actual_re) - expected.re;
    let imag = f64::from(actual_im) - expected.im;
    let scale = expected.re.hypot(expected.im).max(1.0);
    real.hypot(imag) / scale
}

fn assert_matches_cpu_direct(len: usize, a: eunomia::Complex32, w: eunomia::Complex32) {
    let Some(backend) = backend() else {
        return;
    };
    let input = dft_input(len);
    let gpu_plan = backend.plan(ChirpPlan::new(len, len, a, w));
    let gpu = backend
        .execute_forward(&gpu_plan, &input)
        .expect("WGPU forward execution");
    let cpu_plan = CztPlan::new(
        len,
        len,
        Complex64::new(f64::from(a.re), f64::from(a.im)),
        Complex64::new(f64::from(w.re), f64::from(w.im)),
    )
    .expect("CPU plan");
    let cpu_values = input
        .iter()
        .map(|value| Complex64::new(f64::from(value.re), f64::from(value.im)))
        .collect::<Vec<_>>();
    let cpu_input = Array1::from_shape_vec([len], cpu_values).expect("CPU input");
    let cpu = cpu_plan.forward_direct(&cpu_input).expect("CPU direct");
    assert_eq!(gpu.len(), cpu.size());
    for (index, (actual, expected)) in gpu.iter().zip(cpu.iter()).enumerate() {
        let error = relative_error(actual.re, actual.im, *expected);
        assert!(
            error <= REDUCED_PHASE_BOUND,
            "bin {index} relative error {error:.3e} exceeds {REDUCED_PHASE_BOUND:.3e}"
        );
    }
}

#[test]
fn dft_contour_at_length_64_matches_cpu_direct_when_device_exists() {
    let len = 64;
    let (start, ratio) = dft_parameters(len);
    assert_matches_cpu_direct(len, start, ratio);
}

#[test]
fn partial_arc_at_length_48_matches_cpu_direct_when_device_exists() {
    let len = 48;
    let ratio = eunomia::Complex32::from_polar(1.0, -0.9 * std::f32::consts::TAU / len as f32);
    let start = eunomia::Complex32::new(1.0, 0.0);
    assert_matches_cpu_direct(len, start, ratio);
}
