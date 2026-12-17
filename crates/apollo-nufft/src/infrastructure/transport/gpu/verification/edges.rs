//! Exhaustive cell oracle for the nearest-image convention and open support.

use super::{local::trace, support::backend};
use crate::{NufftGpuBuffers1D, UniformDomain1D};
use eunomia::{Complex32, Complex64};
use std::f64::consts::{PI, TAU};
use tracing::info_span;

/// Uniform angular quadrature for I0(z) = mean(exp(z cos θ)). With 128
/// angles every Taylor term of degree < 128 integrates exactly. Both
/// remainders are bounded by exp(15) 15^128 / 128!, since z <= 4.5π.
fn angular_mean(z: f64) -> f64 {
    (0..128)
        .map(|j| (z * (TAU * f64::from(j) / 128.0).cos()).exp())
        .sum::<f64>()
        / 128.0
}

/// Fourier atom at +1. For spacing 2 and oversampling 2, x is already in
/// grid units. The reciprocal kernel transform cancels the I0(β) denominator.
/// Unlike an unwrapped stencil, the exhaustive sum counts each residue once.
fn atom(x: f32, cells: usize, width: usize) -> (Complex64, f64) {
    let period = cells as f64;
    let radius = width as f64;
    let beta = 1.5 * PI * radius;
    let root = (beta * beta - (TAU * radius / period).powi(2)).sqrt();
    let mut value = Complex64::default();
    let mut mass = 0.0;
    for i in 0..cells {
        let distance = i as f64 - f64::from(x);
        let nearest = distance - (distance / period).round() * period;
        if nearest.abs() < radius {
            let argument = beta * (1.0 - (nearest / radius).powi(2)).sqrt();
            let weight = angular_mean(argument) * root / (2.0 * radius * root.sinh());
            let (sin, cos) = (TAU * i as f64 / period).sin_cos();
            value += Complex64::new(cos, sin) * weight;
            mass += weight;
        }
    }
    (value, mass)
}

#[test]
fn nearest_images_and_open_edges_match_exhaustive_cells() {
    let _trace = trace();
    let Some(gpu) = backend() else { return };
    // m=4 is shorter than the stencil, m=6 exactly fills it and m=10
    // ends in a one-cell bin. With w=2, dropping one inside endpoint
    // loses at least 1/I0(3π) of a raw weight, above the rounding budget.
    for (n, w) in [(2, 3), (3, 3), (5, 3), (4, 2), (11, 2)] {
        let arrange = info_span!("arrange", n, w).entered();
        let m = 2 * n;
        let plan = gpu.plan_1d(
            UniformDomain1D::new(n, aequitas::systems::si::quantities::Length::from_base(2.0))
                .expect("positive line spacing"),
            2,
            w,
        );
        // Half an ulp below 1 in the fractional part rounds to 1. Likewise,
        // 2 - ε rounds to 2, although the final tap is inside the support.
        let epsilon = 2.0_f32.powi(-25);
        // At m=22, (15/22)*22 falls just below 15 in f64. Both
        // endpoints at x=15 must still be excluded.
        let x = [epsilon, -epsilon, 0.0, -0.375, m as f32 - 0.125, 2.5, 15.0];
        let mut buffers =
            NufftGpuBuffers1D::new(gpu.device(), &plan, x.len()).expect("prepare NUFFT workspace");
        let c = [
            Complex32::new(1.0, 0.5),
            Complex32::new(0.5, -0.25),
            Complex32::new(0.125, 0.25),
            Complex32::new(-0.25, 0.125),
            Complex32::new(0.25, 0.375),
            Complex32::new(0.125, -0.5),
            Complex32::new(0.75, -0.375),
        ];
        let mut f = vec![Complex32::default(); n];
        f[1] = Complex32::new(0.75, -0.25);
        let mut modes = vec![Complex64::default(); n];
        let mut samples = [Complex64::default(); 7];
        drop(arrange);

        let act = info_span!("act", n, w).entered();
        gpu.execute_fast_type1_1d_with_buffers(&mut buffers, &x, &c, &mut modes)
            .expect("gridded Type-1");
        gpu.execute_fast_type2_1d_with_buffers(&mut buffers, &f, &x, &mut samples)
            .expect("gridded Type-2");
        drop(act);

        let _check = info_span!("assert", n, w).entered();
        // Use an absolute condition-scaled acceptance budget. Charge four
        // operations for each of 128 possible Bessel terms and, for m<=22,
        // three FFTs of at most six stages (Bluestein length <=64), each
        // with a complex product and butterfly, plus both local reductions.
        let operations = 4 * 128 + 3 * 6 * 8 + 2 * (x.len() + m);
        let nu = operations as f64 * f64::from(f32::EPSILON) / 2.0;
        let gamma = nu / (1.0 - nu);
        let widen = |v: Complex32| Complex64::new(f64::from(v.re), f64::from(v.im));
        let mut expected = Complex64::default();
        let mut scale = 0.0;
        for ((point, value), observed) in x.into_iter().zip(c).zip(samples) {
            let (wave, mass) = atom(point, m, w);
            expected += wave.conj() * widen(value);
            scale += mass * widen(value).norm();
            let reference = wave * widen(f[1]);
            assert!(
                (observed - reference).norm() <= gamma * mass * widen(f[1]).norm(),
                "m={m}, w={w}, x={point}, observed={observed:?}, expected={reference:?}"
            );
        }
        assert!(
            (modes[1] - expected).norm() <= gamma * scale,
            "m={m}, w={w}, observed={:?}, expected={expected:?}",
            modes[1]
        );
    }
}
