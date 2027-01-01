#![cfg_attr(
    test,
    expect(
        clippy::unwrap_used,
        reason = "ratchet APOLLO-UNWRAP-1: pre-existing debt"
    )
)]
use super::*;
use crate::DEFAULT_NUFFT_KERNEL_WIDTH;
use crate::DEFAULT_NUFFT_OVERSAMPLING;

#[test]
fn release_scratch_returns_grid_pool_to_baseline_and_serves_again() {
    use apollo_fft::PrecisionProfile;
    use eunomia::Complex32;
    use leto::Array3;
    let grid = UniformGrid3D::new(
        crate::GridShape { x: 4, y: 4, z: 4 },
        crate::AxisSpacing {
            x: aequitas::systems::si::quantities::Length::from_base(0.1),
            y: aequitas::systems::si::quantities::Length::from_base(0.1),
            z: aequitas::systems::si::quantities::Length::from_base(0.1),
        },
    )
    .unwrap();
    let plan = NufftPlan3D::new(grid, DEFAULT_NUFFT_OVERSAMPLING, DEFAULT_NUFFT_KERNEL_WIDTH);
    let positions = vec![(0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (0.25, 0.15, 0.05)];
    let values = vec![
        Complex32::new(1.0, 0.0),
        Complex32::new(0.5, -0.25),
        Complex32::new(-0.2, 0.75),
    ];
    let mut scratch_grid = Array3::<Complex64>::zeros([plan.mx, plan.my, plan.mz]);
    let mut scratch_wx = vec![0.0_f64; 2 * plan.w + 1];
    let mut scratch_wy = vec![0.0_f64; 2 * plan.w + 1];
    let mut scratch_wz = vec![0.0_f64; 2 * plan.w + 1];
    let mut first = Array3::<Complex32>::zeros([4, 4, 4]);
    plan.type1_typed_into(
        crate::position3_from_metres(&positions),
        &values,
        &mut scratch_grid,
        &mut scratch_wx,
        &mut scratch_wy,
        &mut scratch_wz,
        &mut first,
        PrecisionProfile::LOW_PRECISION_F32,
    )
    .expect("typed type-1 grows the pools");
    assert!(
        super::dimension_3d_scratch_capacities().1 > 0,
        "the typed 3-D type-1 must retain a workspace"
    );
    super::release_scratch();
    assert_eq!(
        super::dimension_3d_scratch_capacities(),
        (0, 0),
        "release must return the pools to baseline"
    );
    let mut second = Array3::<Complex32>::zeros([4, 4, 4]);
    plan.type1_typed_into(
        crate::position3_from_metres(&positions),
        &values,
        &mut scratch_grid,
        &mut scratch_wx,
        &mut scratch_wy,
        &mut scratch_wz,
        &mut second,
        PrecisionProfile::LOW_PRECISION_F32,
    )
    .expect("typed type-1 after release");
    assert!(
        super::dimension_3d_scratch_capacities().1 > 0,
        "the pools must serve after release"
    );
    assert_eq!(first.shape(), second.shape());
    for (actual, expected) in second.iter().zip(first.iter()) {
        assert_eq!(actual, expected, "post-release output must match");
    }
}

/// DC mode invariant: f_{0,0,0} = sum(c_j) because exp(0) = 1 for all points.
///
/// With values [1.0, 0.5-0.25i, -0.2+0.75i]: sum = 1.3 + 0.5i
#[test]
fn type1_3d_dc_mode_equals_sum_of_values() {
    let grid = UniformGrid3D::new(
        crate::GridShape { x: 4, y: 4, z: 4 },
        crate::AxisSpacing {
            x: aequitas::systems::si::quantities::Length::from_base(0.1),
            y: aequitas::systems::si::quantities::Length::from_base(0.1),
            z: aequitas::systems::si::quantities::Length::from_base(0.1),
        },
    )
    .unwrap();
    let positions = vec![(0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (0.25, 0.15, 0.05)];
    let values = vec![
        Complex64::new(1.0, 0.0),
        Complex64::new(0.5, -0.25),
        Complex64::new(-0.2, 0.75),
    ];
    let output = nufft_type1_3d(crate::position3_from_metres(&positions), &values, grid);
    assert_eq!(output.shape(), [4, 4, 4]);
    // DC mode: sum of all sample values (analytical)
    let expected_dc = Complex64::new(1.3, 0.5);
    let err = (output[[0, 0, 0]] - expected_dc).norm();
    assert!(
        err < 1e-12,
        "DC mode err={err}: got {:?}, expected {:?}",
        output[[0, 0, 0]],
        expected_dc
    );
    // Verify all outputs are finite
    for v in output.iter() {
        assert!(v.norm().is_finite(), "non-finite output: {v:?}");
    }
}

/// Type-2 zero-position invariant:
/// g(0,0,0) = sum_{kx,ky,kz} f_{kx,ky,kz} because every phase is exp(0).
#[test]
fn type2_3d_origin_equals_sum_of_modes() {
    let grid = UniformGrid3D::new(
        crate::GridShape { x: 3, y: 2, z: 2 },
        crate::AxisSpacing {
            x: aequitas::systems::si::quantities::Length::from_base(0.5),
            y: aequitas::systems::si::quantities::Length::from_base(0.75),
            z: aequitas::systems::si::quantities::Length::from_base(1.0),
        },
    )
    .unwrap();
    let modes = Array3::from_shape_fn([grid.nx, grid.ny, grid.nz], |[kx, ky, kz]| {
        Complex64::new(
            0.25 + 0.1 * kx as f64 - 0.05 * ky as f64 + 0.03 * kz as f64,
            -0.4 + 0.07 * kx as f64 + 0.11 * ky as f64 - 0.02 * kz as f64,
        )
    });
    let output = nufft_type2_3d(
        crate::position3_from_metres(&[(0.0, 0.0, 0.0)][..]),
        &modes,
        grid,
    );
    let expected: Complex64 = modes.iter().copied().sum();
    assert_eq!(output.len(), 1);
    let err = (output[0] - expected).norm();
    assert!(
        err < 1e-12,
        "origin type-2 err={err}: got {:?}, expected {expected:?}",
        output[0]
    );
}

#[test]
fn fast_3d_tracks_exact() {
    let grid = UniformGrid3D::new(
        crate::GridShape { x: 4, y: 4, z: 4 },
        crate::AxisSpacing {
            x: aequitas::systems::si::quantities::Length::from_base(0.1),
            y: aequitas::systems::si::quantities::Length::from_base(0.1),
            z: aequitas::systems::si::quantities::Length::from_base(0.1),
        },
    )
    .unwrap();
    let positions = vec![(0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (0.25, 0.15, 0.05)];
    let values = vec![
        Complex64::new(1.0, 0.0),
        Complex64::new(0.5, -0.25),
        Complex64::new(-0.2, 0.75),
    ];
    let exact = nufft_type1_3d(crate::position3_from_metres(&positions), &values, grid);
    let fast = nufft_type1_3d_fast(
        crate::position3_from_metres(&positions),
        &values,
        grid,
        DEFAULT_NUFFT_KERNEL_WIDTH,
    );
    let scale = exact.iter().map(|value| value.norm()).fold(1.0, f64::max);
    let max_err = exact
        .iter()
        .zip(fast.iter())
        .map(|(lhs, rhs)| (lhs - rhs).norm())
        .fold(0.0, f64::max);
    assert!(max_err / scale < 1e-6);
}

#[test]
fn typed_3d_paths_support_complex32_storage() {
    let grid = UniformGrid3D::new(
        crate::GridShape { x: 4, y: 4, z: 4 },
        crate::AxisSpacing {
            x: aequitas::systems::si::quantities::Length::from_base(0.1),
            y: aequitas::systems::si::quantities::Length::from_base(0.1),
            z: aequitas::systems::si::quantities::Length::from_base(0.1),
        },
    )
    .unwrap();
    let plan = NufftPlan3D::new(grid, DEFAULT_NUFFT_OVERSAMPLING, DEFAULT_NUFFT_KERNEL_WIDTH);
    let positions = vec![(0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (0.25, 0.15, 0.05)];
    let values64 = [
        Complex64::new(1.0, 0.0),
        Complex64::new(0.5, -0.25),
        Complex64::new(-0.2, 0.75),
    ];
    let values32: Vec<eunomia::Complex32> = values64
        .iter()
        .map(|value| eunomia::Complex32::new(value.re as f32, value.im as f32))
        .collect();
    let represented32: Vec<Complex64> = values32.iter().copied().map(CpuStorage::to_cpu).collect();
    let expected = plan.type1(crate::position3_from_metres(&positions), &represented32);

    let mut scratch_grid = Array3::<Complex64>::zeros([plan.mx, plan.my, plan.mz]);
    let mut wx = vec![0.0_f64; 2 * plan.w + 1];
    let mut wy = vec![0.0_f64; 2 * plan.w + 1];
    let mut wz = vec![0.0_f64; 2 * plan.w + 1];
    let mut output = Array3::<eunomia::Complex32>::zeros([grid.nx, grid.ny, grid.nz]);
    plan.type1_typed_into(
        crate::position3_from_metres(&positions),
        &values32,
        &mut scratch_grid,
        &mut wx,
        &mut wy,
        &mut wz,
        &mut output,
        PrecisionProfile::LOW_PRECISION_F32,
    )
    .expect("typed 3d type1");
    for (actual, expected) in output.iter().zip(expected.iter()) {
        assert!((f64::from(actual.re) - expected.re).abs() < 1.0e-5);
        assert!((f64::from(actual.im) - expected.im).abs() < 1.0e-5);
    }

    let mut type2_output = vec![eunomia::Complex32::new(0.0, 0.0); positions.len()];
    plan.type2_typed_into(
        crate::position3_from_metres(&positions),
        &output,
        &mut type2_output,
        PrecisionProfile::LOW_PRECISION_F32,
    )
    .expect("typed 3d type2");
    let expected_type2 = plan.type2(crate::position3_from_metres(&positions), &expected);
    for (actual, expected) in type2_output.iter().zip(expected_type2.iter()) {
        assert!((f64::from(actual.re) - expected.re).abs() < 1.0e-3);
        assert!((f64::from(actual.im) - expected.im).abs() < 1.0e-3);
    }
}

#[test]
fn typed_3d_paths_reject_profile_mismatch() {
    let grid = UniformGrid3D::new(
        crate::GridShape { x: 2, y: 2, z: 2 },
        crate::AxisSpacing {
            x: aequitas::systems::si::quantities::Length::from_base(0.25),
            y: aequitas::systems::si::quantities::Length::from_base(0.25),
            z: aequitas::systems::si::quantities::Length::from_base(0.25),
        },
    )
    .unwrap();
    let plan = NufftPlan3D::new(grid, DEFAULT_NUFFT_OVERSAMPLING, DEFAULT_NUFFT_KERNEL_WIDTH);
    let positions = vec![(0.0, 0.0, 0.0)];
    let values = vec![eunomia::Complex32::new(1.0, 0.0)];
    let mut scratch_grid = Array3::<Complex64>::zeros([plan.mx, plan.my, plan.mz]);
    let mut wx = vec![0.0_f64; 2 * plan.w + 1];
    let mut wy = vec![0.0_f64; 2 * plan.w + 1];
    let mut wz = vec![0.0_f64; 2 * plan.w + 1];
    let mut output = Array3::<eunomia::Complex32>::zeros([grid.nx, grid.ny, grid.nz]);
    let err = plan
        .type1_typed_into(
            crate::position3_from_metres(&positions),
            &values,
            &mut scratch_grid,
            &mut wx,
            &mut wy,
            &mut wz,
            &mut output,
            PrecisionProfile::HIGH_ACCURACY_F64,
        )
        .expect_err("profile mismatch");
    assert!(matches!(
        err,
        ApolloError::Validation { field, .. } if field == "precision_profile"
    ));
}

#[test]
fn plan_3d_type2_into_matches_type2_allocating() {
    let grid = UniformGrid3D::new(
        crate::GridShape { x: 4, y: 4, z: 4 },
        crate::AxisSpacing {
            x: aequitas::systems::si::quantities::Length::from_base(0.1),
            y: aequitas::systems::si::quantities::Length::from_base(0.1),
            z: aequitas::systems::si::quantities::Length::from_base(0.1),
        },
    )
    .unwrap();
    let plan = NufftPlan3D::new(grid, DEFAULT_NUFFT_OVERSAMPLING, DEFAULT_NUFFT_KERNEL_WIDTH);
    let modes = Array3::from_shape_fn([4, 4, 4], |[kx, ky, kz]| {
        Complex64::new(
            0.25 + 0.1 * kx as f64 - 0.05 * ky as f64 + 0.03 * kz as f64,
            -0.4 + 0.07 * kx as f64 + 0.11 * ky as f64 - 0.02 * kz as f64,
        )
    });
    let positions = vec![
        (0.01, 0.02, 0.03),
        (0.05, 0.06, 0.07),
        (0.025, 0.015, 0.005),
    ];
    let expected = plan.type2(crate::position3_from_metres(&positions), &modes);
    let mut scratch_grid = Array3::<Complex64>::zeros([plan.mx, plan.my, plan.mz]);
    let mut wx = vec![0.0; 2 * plan.w + 1];
    let mut wy = vec![0.0; 2 * plan.w + 1];
    let mut wz = vec![0.0; 2 * plan.w + 1];
    let mut output = vec![Complex64::new(0.0, 0.0); positions.len()];
    plan.type2_into(
        crate::position3_from_metres(&positions),
        &modes,
        &mut scratch_grid,
        &mut wx,
        &mut wy,
        &mut wz,
        &mut output,
    );
    for (actual, expected) in output.iter().zip(expected.iter()) {
        assert!(
            (actual - expected).norm() < 1e-14,
            "type2_into mismatch: got {actual:?}, expected {expected:?}"
        );
    }
}
/// The fast Type-2 approximates the direct sum, whatever the grid shape,
/// oversampling factor and kernel width. The oracle is the crate's
/// documented gridding accuracy (`kaiser_bessel::kb_kernel`): relative
/// error `‖g_fast − g‖ / ‖g‖ < 10⁻⁶` at width 6 with `σ = 2`, `< 10⁻⁸`
/// with `σ = 4`, and smaller for wider kernels — so `10⁻⁶` covers every
/// case below, which spans unequal oversampled axes (4x16x2 oversamples
/// to 16x32x16 at `σ = 2`) so that a scale built from the wrong axis, or
/// the old one of `1 / (mx my mz)`, cannot pass on any of them.
#[test]
fn fast_type2_3d_tracks_the_direct_sum() {
    let positions = vec![
        (0.01, 0.02, 0.03),
        (0.05, 0.06, 0.07),
        (0.025, 0.015, 0.005),
        (0.37, 0.11, 0.29),
        (0.19, 0.83, 0.07),
    ];
    for (nx, ny, nz) in [(4, 4, 4), (4, 16, 2), (8, 4, 2)] {
        let grid = UniformGrid3D::new(
            crate::GridShape {
                x: nx,
                y: ny,
                z: nz,
            },
            crate::AxisSpacing {
                x: aequitas::systems::si::quantities::Length::from_base(0.1),
                y: aequitas::systems::si::quantities::Length::from_base(0.1),
                z: aequitas::systems::si::quantities::Length::from_base(0.1),
            },
        )
        .unwrap();
        let modes = Array3::from_shape_fn([nx, ny, nz], |[kx, ky, kz]| {
            Complex64::new(
                0.25 + 0.1 * kx as f64 - 0.05 * ky as f64 + 0.03 * kz as f64,
                -0.4 + 0.07 * kx as f64 + 0.11 * ky as f64 - 0.02 * kz as f64,
            )
        });
        let direct = nufft_type2_3d(crate::position3_from_metres(&positions), &modes, grid);
        let norm: f64 = direct
            .iter()
            .map(|value| value.norm_sqr())
            .sum::<f64>()
            .sqrt();
        for (sigma, width) in [(2, 6), (2, 10), (4, 6)] {
            let fast = NufftPlan3D::new(grid, sigma, width)
                .type2(crate::position3_from_metres(&positions), &modes);
            let error: f64 = fast
                .iter()
                .zip(direct.iter())
                .map(|(fast, direct)| (fast - direct).norm_sqr())
                .sum::<f64>()
                .sqrt();
            assert!(
                error <= 1.0e-6 * norm,
                "{nx}x{ny}x{nz} sigma={sigma} w={width}: relative error {:e}",
                error / norm
            );
        }
    }
}
