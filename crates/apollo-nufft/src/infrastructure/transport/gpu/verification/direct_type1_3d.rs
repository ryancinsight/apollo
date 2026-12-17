//! Direct three-dimensional Type-1 CPU, Leto, and typed-storage contracts.

use apollo_fft::{PrecisionProfile, F16};
use eunomia::{Complex32, Complex64};
use leto::{Array3, Storage};

use crate::{infrastructure::transport::gpu::NufftWgpuPlan3D, nufft_type1_3d};

use super::support::{assert_complex64_close, backend, grid3d, positions3d, type1_values3d};

#[test]
fn type1_matches_cpu_exact_reference() {
    let Some(backend) = backend() else {
        return;
    };
    let grid = grid3d();
    let plan = NufftWgpuPlan3D::new(grid, 2, 6);
    let positions = positions3d();
    let values = type1_values3d();
    let expected_positions = positions
        .iter()
        .map(|(x, y, z)| (*x as f64, *y as f64, *z as f64))
        .collect::<Vec<_>>();
    let expected_values = values
        .iter()
        .map(|value| Complex64::new(value.re as f64, value.im as f64))
        .collect::<Vec<_>>();
    let expected = nufft_type1_3d(
        crate::position3_from_metres(&expected_positions),
        &expected_values,
        grid,
    );
    let actual = backend
        .execute_type1_3d(&plan, &positions, &values)
        .expect("GPU type1 3D");
    assert_eq!(actual.shape(), expected.shape());
    for (actual, expected) in actual.iter().zip(expected.iter()) {
        assert_complex64_close(*actual, *expected, 8.0e-5);
    }
}

#[test]
fn type1_leto_matches_slice_path() {
    let Some(backend) = backend() else {
        return;
    };
    let grid = grid3d();
    let plan = NufftWgpuPlan3D::new(grid, 2, 6);
    let positions = positions3d();
    let values = type1_values3d();
    let expected = backend
        .execute_type1_3d(&plan, &positions, &values)
        .expect("slice type1 3D");
    let leto_positions = leto::Array2::from_shape_vec(
        [positions.len(), 3],
        positions
            .iter()
            .flat_map(|(x, y, z)| [*x, *y, *z])
            .collect(),
    )
    .expect("positions");
    let leto_values =
        leto::Array1::from_shape_vec([values.len()], values.to_vec()).expect("values");
    let actual = backend
        .execute_type1_3d_leto(&plan, leto_positions.view(), leto_values.view())
        .expect("leto type1 3D");
    assert_eq!(actual.shape(), [grid.nx, grid.ny, grid.nz]);
    for (actual, expected) in actual.storage().as_slice().iter().zip(expected.iter()) {
        assert_complex64_close(*actual, *expected, 1.0e-6);
    }
}

#[test]
fn type1_typed_storage_matches_represented_input() {
    let Some(backend) = backend() else {
        return;
    };
    let grid = grid3d();
    let plan = NufftWgpuPlan3D::new(grid, 2, 6);
    let positions = positions3d();
    let values = [
        [F16::from_f32(1.0), F16::from_f32(0.0)],
        [F16::from_f32(-0.25), F16::from_f32(0.5)],
        [F16::from_f32(0.75), F16::from_f32(-0.5)],
    ];
    let represented = values
        .iter()
        .map(|value| Complex32::new(value[0].to_f32(), value[1].to_f32()))
        .collect::<Vec<_>>();
    let expected = backend
        .execute_type1_3d(&plan, &positions, &represented)
        .expect("represented type1 3D");
    let mut actual = Array3::from_elem(
        [grid.nx, grid.ny, grid.nz],
        [F16::from_f32(0.0), F16::from_f32(0.0)],
    );
    backend
        .execute_type1_3d_typed_into(
            &plan,
            PrecisionProfile::MIXED_PRECISION_F16_F32,
            &positions,
            &values,
            &mut actual,
        )
        .expect("mixed type1 3D");
    assert_eq!(actual.shape(), expected.shape());
    for (actual, expected) in actual.iter().zip(expected.iter()) {
        assert_eq!(
            actual[0].to_bits(),
            F16::from_f32(expected.re as f32).to_bits()
        );
        assert_eq!(
            actual[1].to_bits(),
            F16::from_f32(expected.im as f32).to_bits()
        );
    }
}
