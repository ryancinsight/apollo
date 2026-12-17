//! Public dispatch against independent Fourier sums, including moving coordinates.

use super::support::backend;
use crate::{NufftGpuBuffers1D, NufftGpuBuffers3D, NufftWgpuError, UniformDomain1D, UniformGrid3D};
use eunomia::{Complex32, Complex64};
use leto::Array3;
use tracing::info_span;

pub(crate) fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

fn signed(i: usize, n: usize) -> f64 {
    if i > n / 2 {
        i as f64 - n as f64
    } else {
        i as f64
    }
}

fn signal(i: usize) -> Complex32 {
    Complex32::new((0.31 * i as f32).cos(), (0.57 * i as f32).sin())
}

fn check_pair(
    amplitudes: &[Complex32],
    coefficients: &[Complex32],
    spectrum: &[Complex64],
    interpolated: &[Complex64],
    rank: i32,
    turns: impl Fn(usize, usize) -> f64,
) {
    let _span = info_span!("assert", rank).entered();
    let widen = |v: &Complex32| Complex64::new(f64::from(v.re), f64::from(v.im));
    let norm = |v: &[Complex32]| v.iter().map(widen).map(|x| x.norm()).sum::<f64>();
    let mut expected_b = vec![Complex64::default(); amplitudes.len()];
    let mut left = Complex64::default();
    let mut right = Complex64::default();
    // Absolute, input-scaled acceptance budget. One 12-tap stencil per axis,
    // the documented per-axis alias allowance and a full serial dot-product
    // rounding budget for the longest local reduction in either direction.
    let operations = 2.0 * (12_f64.powi(rank)).max(amplitudes.len() as f64);
    let nu = operations * f64::from(f32::EPSILON) / 2.0;
    let budget = (1.0 + 1e-6_f64).powi(rank) - 1.0 + nu / (1.0 - nu);
    let (nc, nf) = (norm(amplitudes), norm(coefficients));
    for (k, mode) in coefficients.iter().map(widen).enumerate() {
        let mut expected_a = Complex64::default();
        for (j, value) in amplitudes.iter().map(widen).enumerate() {
            let (sin, cos) = (std::f64::consts::TAU * turns(k, j)).sin_cos();
            let wave = Complex64::new(cos, sin);
            expected_a += wave.conj() * value;
            expected_b[j] += wave * mode;
        }
        assert!(
            (spectrum[k] - expected_a).norm() <= budget * nc,
            "mode {k}: {:?} vs {expected_a:?}",
            spectrum[k]
        );
        left += spectrum[k].conj() * mode;
    }
    for (j, value) in amplitudes.iter().map(widen).enumerate() {
        assert!(
            (interpolated[j] - expected_b[j]).norm() <= budget * nf,
            "point {j}: {:?} vs {:?}",
            interpolated[j],
            expected_b[j]
        );
        right += value.conj() * interpolated[j];
    }
    // Apply the triangle inequality to the two independently bounded sums.
    assert!(
        (left - right).norm() <= 2.0 * budget * nc * nf,
        "{left:?} vs {right:?}"
    );
}

#[test]
fn periodic_line_and_moving_plan() {
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    let Some(gpu) = backend() else { return };
    let domain = UniformDomain1D::new(
        16,
        aequitas::systems::si::quantities::Length::from_base(0.1875),
    )
    .expect("positive line spacing");
    let plan = gpu.plan_1d(domain, 2, 6);
    let mut x = [
        268435456.0_f32,
        -3.0,
        3.0,
        3.0_f32.next_down(),
        3.0_f32.next_up(),
        -0.25,
        -0.25,
        1.5,
        0.125,
    ];
    let mut workspace =
        NufftGpuBuffers1D::new(gpu.device(), &plan, x.len()).expect("prepare NUFFT workspace");
    let mut amplitudes: Vec<_> = (0..x.len()).map(signal).collect();
    let coefficients: Vec<_> = (0..domain.n).map(|i| signal(i + 3)).collect();
    let mut spectrum = vec![Complex64::default(); domain.n];
    let mut interpolated = vec![Complex64::default(); x.len()];
    drop(arrange);
    for step in 0..3 {
        let _act = info_span!("act", step).entered();
        if step == 1 {
            amplitudes[1] = signal(19);
        }
        if step == 2 {
            x[0] = -1.125;
        }
        gpu.execute_fast_type1_1d_with_buffers(&mut workspace, &x, &amplitudes, &mut spectrum)
            .expect("gridded Type-1");
        gpu.execute_fast_type2_1d_with_buffers(
            &mut workspace,
            &coefficients,
            &x,
            &mut interpolated,
        )
        .expect("gridded Type-2");
        check_pair(
            &amplitudes,
            &coefficients,
            &spectrum,
            &interpolated,
            1,
            |k, j| signed(k, 16) * f64::from(x[j]).rem_euclid(3.0) / 3.0,
        );
        let saved = spectrum.clone();
        let old = x[1];
        x[1] = f32::NAN;
        assert!(matches!(
            gpu.execute_fast_type1_1d_with_buffers(&mut workspace, &x, &amplitudes, &mut spectrum),
            Err(NufftWgpuError::InvalidPlan { .. })
        ));
        assert_eq!(spectrum, saved);
        x[1] = old;
        gpu.execute_fast_type1_1d_with_buffers(&mut workspace, &x, &amplitudes, &mut spectrum)
            .expect("gridded Type-1");
        assert_eq!(spectrum, saved);
    }
    gpu.execute_fast_type1_1d_with_buffers(&mut workspace, &[], &[], &mut spectrum)
        .expect("gridded Type-1");
    assert!(spectrum.iter().all(|v| *v == Complex64::default()));
}

#[test]
fn periodic_volume_matches_signed_modes_and_adjoint() {
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    let Some(gpu) = backend() else { return };
    let grid = UniformGrid3D::new(
        crate::GridShape { x: 9, y: 5, z: 3 },
        crate::AxisSpacing {
            x: aequitas::systems::si::quantities::Length::from_base(0.25),
            y: aequitas::systems::si::quantities::Length::from_base(0.5),
            z: aequitas::systems::si::quantities::Length::from_base(1.0),
        },
    )
    .expect("positive grid spacing");
    let plan = gpu.plan_3d(grid, 2, 6);
    let mut x = [
        (0.0, -0.75, 1.5),
        (2.25, 2.5, 3.0),
        (-0.5, 0.125, -0.25),
        (2.25_f32.next_down(), -2.5_f32, 3.0_f32.next_up()),
        (-0.5, 0.125, -0.25),
        (1.25, 0.25, 268435456.0),
    ];
    let mut workspace =
        NufftGpuBuffers3D::new(gpu.device(), &plan, x.len()).expect("prepare NUFFT workspace");
    let amplitudes: Vec<_> = (0..x.len()).map(signal).collect();
    let mut coefficients =
        Array3::from_shape_fn([9, 5, 3], |[i, j, k]| signal((i * 5 + j) * 3 + k + 1));
    let mut spectrum = vec![Complex64::default(); coefficients.len()];
    let mut interpolated = vec![Complex64::default(); x.len()];
    drop(arrange);
    for step in 0..3 {
        let _act = info_span!("act", step).entered();
        if step == 1 {
            coefficients
                .as_slice_mut()
                .expect("contiguous mode storage")[4] = signal(27);
        }
        if step == 2 {
            x[3].1 = 0.0625;
        }
        gpu.execute_fast_type2_3d_with_buffers(
            &mut workspace,
            &coefficients,
            &x,
            &mut interpolated,
        )
        .expect("gridded Type-2");
        gpu.execute_fast_type1_3d_with_buffers(&mut workspace, &x, &amplitudes, &mut spectrum)
            .expect("gridded Type-1");
        check_pair(
            &amplitudes,
            coefficients.as_slice().expect("contiguous mode storage"),
            &spectrum,
            &interpolated,
            3,
            |k, j| {
                signed(k / 15, 9) * f64::from(x[j].0).rem_euclid(2.25) / 2.25
                    + signed((k / 3) % 5, 5) * f64::from(x[j].1).rem_euclid(2.5) / 2.5
                    + signed(k % 3, 3) * f64::from(x[j].2).rem_euclid(3.0) / 3.0
            },
        );
        let saved = interpolated.clone();
        gpu.execute_fast_type2_3d_with_buffers(
            &mut workspace,
            &coefficients,
            &x,
            &mut interpolated,
        )
        .expect("gridded Type-2");
        assert_eq!(interpolated, saved);
    }
}
