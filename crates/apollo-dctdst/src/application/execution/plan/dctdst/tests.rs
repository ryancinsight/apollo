use super::DctDstPlan;
use crate::domain::contracts::error::DctDstError;
use crate::domain::metadata::kind::RealTransformKind;
use apollo_fft::{PrecisionProfile, F16};
use eunomia::assert_abs_diff_eq;
use leto::{Array2, Array3};
use leto::{SliceArg, Storage};

#[test]
fn typed_paths_support_f64_f32_and_mixed_f16_storage() {
    let plan = DctDstPlan::new(8, RealTransformKind::DctII).expect("valid plan");
    let signal64 = [1.0_f64, -2.0, 0.5, 2.25, -4.0, 1.5, 0.0, -0.75];
    let expected = plan.forward(&signal64).expect("forward");

    let mut out64 = [0.0_f64; 8];
    plan.forward_typed_into(&signal64, &mut out64, PrecisionProfile::HIGH_ACCURACY_F64)
        .expect("typed f64 forward");
    for (actual, expected) in out64.iter().zip(expected.iter()) {
        assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
    }

    let signal32 = signal64.map(|value| value as f32);
    let mut out32 = [0.0_f32; 8];
    plan.forward_typed_into(&signal32, &mut out32, PrecisionProfile::LOW_PRECISION_F32)
        .expect("typed f32 forward");
    for (actual, expected) in out32.iter().zip(expected.iter()) {
        assert!((f64::from(*actual) - *expected).abs() < 1.0e-5);
    }

    let signal16 = signal64.map(|value| F16::from_f32(value as f32));
    let mut out16 = [F16::from_f32(0.0); 8];
    plan.forward_typed_into(
        &signal16,
        &mut out16,
        PrecisionProfile::MIXED_PRECISION_F16_F32,
    )
    .expect("typed mixed F16 forward");
    for (actual, expected) in out16.iter().zip(expected.iter()) {
        assert!((f64::from(actual.to_f32()) - *expected).abs() < 2.0e-3);
    }
}

#[test]
fn release_scratch_returns_typed_pools_to_baseline_and_serves_again() {
    use super::typed::{release_scratch, typed_scratch_capacities};
    let plan = DctDstPlan::new(8, RealTransformKind::DctII).expect("valid plan");
    let signal32 = [1.0_f32, -2.0, 0.5, 2.25, -4.0, 1.5, 0.0, -0.75];
    let mut output = [0.0_f32; 8];
    plan.forward_typed_into(&signal32, &mut output, PrecisionProfile::LOW_PRECISION_F32)
        .expect("typed forward grows the workspaces");
    assert!(
        typed_scratch_capacities().0 >= plan.len(),
        "the typed forward must retain its workspace"
    );
    release_scratch();
    assert_eq!(
        typed_scratch_capacities(),
        (0, 0),
        "release must return every typed pool to baseline"
    );
    plan.forward_typed_into(&signal32, &mut output, PrecisionProfile::LOW_PRECISION_F32)
        .expect("typed forward after release");
    assert!(
        typed_scratch_capacities().0 >= plan.len(),
        "the pools must serve after release"
    );
}

#[test]
fn typed_path_rejects_profile_storage_mismatch() {
    let plan = DctDstPlan::new(4, RealTransformKind::DstII).expect("valid plan");
    let signal = [1.0_f32, 2.0, 3.0, 4.0];
    let mut output = [0.0_f32; 4];
    assert!(matches!(
        plan.forward_typed_into(&signal, &mut output, PrecisionProfile::HIGH_ACCURACY_F64),
        Err(DctDstError::PrecisionMismatch)
    ));
}

#[test]
fn leto_1d_forward_and_inverse_match_slice_reference() {
    let plan = DctDstPlan::new(8, RealTransformKind::DctII).expect("valid plan");
    let signal = vec![1.0_f64, -2.0, 0.5, 2.25, -4.0, 1.5, 0.0, -0.75];
    let expected_forward = plan.forward(&signal).expect("slice forward");
    let expected_inverse = plan.inverse(&expected_forward).expect("slice inverse");
    let leto_signal = leto::Array1::from_shape_vec([signal.len()], signal).expect("leto input");

    let actual_forward = plan.forward_leto(leto_signal.view()).expect("leto forward");
    let actual_inverse = plan
        .inverse_leto(actual_forward.view())
        .expect("leto inverse");

    for (actual, expected) in actual_forward
        .storage()
        .as_slice()
        .iter()
        .zip(expected_forward.iter())
    {
        assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
    }
    for (actual, expected) in actual_inverse
        .storage()
        .as_slice()
        .iter()
        .zip(expected_inverse.iter())
    {
        assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
    }
}

#[test]
fn leto_strided_1d_forward_matches_slice_reference() {
    let plan = DctDstPlan::new(4, RealTransformKind::DstII).expect("valid plan");
    let signal = [1.0_f64, -2.0, 0.5, 2.25];
    let expected = plan.forward(&signal).expect("slice forward");
    let interleaved = vec![1.0, -999.0, -2.0, -999.0, 0.5, -999.0, 2.25, -999.0];
    let leto_signal =
        leto::Array1::from_shape_vec([interleaved.len()], interleaved).expect("leto input");
    let strided = leto_signal
        .view()
        .slice_with::<1>(&[SliceArg::range(Some(0), Some(8), 2)])
        .expect("strided input");

    let actual = plan.forward_leto(strided).expect("leto forward");

    for (actual, expected) in actual.storage().as_slice().iter().zip(expected.iter()) {
        assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
    }
}

#[test]
fn leto_typed_forward_matches_typed_slice_reference() {
    let plan = DctDstPlan::new(8, RealTransformKind::DctII).expect("valid plan");
    let signal = vec![1.0_f32, -2.0, 0.5, 2.25, -4.0, 1.5, 0.0, -0.75];
    let mut expected = vec![0.0_f32; signal.len()];
    plan.forward_typed_into(&signal, &mut expected, PrecisionProfile::LOW_PRECISION_F32)
        .expect("typed slice forward");
    let leto_signal =
        leto::Array1::from_shape_vec([signal.len()], signal).expect("typed leto input");

    let actual = plan
        .forward_leto_typed(leto_signal.view(), PrecisionProfile::LOW_PRECISION_F32)
        .expect("typed leto forward");

    for (actual, expected) in actual.storage().as_slice().iter().zip(expected.iter()) {
        assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-6);
    }
}

#[test]
fn leto_2d_forward_matches_leto_reference() {
    let plan = DctDstPlan::new(3, RealTransformKind::DctII).expect("valid plan");
    let input = Array2::from_shape_vec(
        [3, 3],
        vec![1.0, -2.0, 0.5, 4.0, 0.25, -1.5, 2.0, 3.0, -0.75],
    )
    .expect("leto input");
    let expected = plan.forward_2d(&input).expect("leto forward");
    let leto_input =
        leto::Array2::from_shape_vec([3, 3], input.iter().copied().collect()).expect("leto input");

    let actual = plan
        .forward_2d_leto(leto_input.view())
        .expect("leto forward");

    assert_eq!(actual.shape(), [3, 3]);
    for (actual, expected) in actual.storage().as_slice().iter().zip(expected.iter()) {
        assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
    }
}

#[test]
fn leto_2d_strided_inverse_matches_leto_reference() {
    let plan = DctDstPlan::new(3, RealTransformKind::DstII).expect("valid plan");
    let input = Array2::from_shape_vec(
        [3, 3],
        vec![1.0, -2.0, 0.5, 4.0, 0.25, -1.5, 2.0, 3.0, -0.75],
    )
    .expect("leto input");
    let spectrum = plan.forward_2d(&input).expect("leto forward");
    let expected = plan.inverse_2d(&spectrum).expect("leto inverse");
    let mut interleaved = Vec::with_capacity(18);
    for value in spectrum.iter() {
        interleaved.push(*value);
        interleaved.push(-999.0);
    }
    let leto_input = leto::Array2::from_shape_vec([3, 6], interleaved).expect("leto interleaved");
    let strided = leto_input
        .view()
        .slice_with::<2>(&[
            SliceArg::range(Some(0), Some(3), 1),
            SliceArg::range(Some(0), Some(6), 2),
        ])
        .expect("strided spectrum");

    let actual = plan.inverse_2d_leto(strided).expect("leto inverse");

    assert_eq!(actual.shape(), [3, 3]);
    for (actual, expected) in actual.storage().as_slice().iter().zip(expected.iter()) {
        assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
    }
}

#[test]
fn leto_3d_forward_and_inverse_match_leto_reference() {
    let plan = DctDstPlan::new(2, RealTransformKind::DctIV).expect("valid plan");
    let input = Array3::from_shape_vec([2, 2, 2], vec![1.0, -2.0, 0.5, 4.0, 0.25, -1.5, 2.0, 3.0])
        .expect("leto input");
    let expected_forward = plan.forward_3d(&input).expect("leto forward");
    let expected_inverse = plan.inverse_3d(&expected_forward).expect("leto inverse");
    let leto_input = leto::Array3::from_shape_vec([2, 2, 2], input.iter().copied().collect())
        .expect("leto input");

    let actual_forward = plan
        .forward_3d_leto(leto_input.view())
        .expect("leto forward");
    let actual_inverse = plan
        .inverse_3d_leto(actual_forward.view())
        .expect("leto inverse");

    assert_eq!(actual_forward.shape(), [2, 2, 2]);
    assert_eq!(actual_inverse.shape(), [2, 2, 2]);
    for (actual, expected) in actual_forward
        .storage()
        .as_slice()
        .iter()
        .zip(expected_forward.iter())
    {
        assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
    }
    for (actual, expected) in actual_inverse
        .storage()
        .as_slice()
        .iter()
        .zip(expected_inverse.iter())
    {
        assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
    }
}

#[test]
fn leto_2d_and_3d_reject_mismatched_shapes_before_allocation() {
    use super::separable::separable_scratch_capacities;
    use super::typed::release_scratch;

    release_scratch();
    let plan = DctDstPlan::new(512, RealTransformKind::DctII).expect("valid plan");

    let input_2d = leto::Array2::from_shape_vec([4, 4], vec![0.0_f64; 16]).expect("2d input");
    assert!(matches!(
        plan.forward_2d_leto(input_2d.view()),
        Err(DctDstError::LengthMismatch)
    ));
    assert!(matches!(
        plan.inverse_2d_leto(input_2d.view()),
        Err(DctDstError::LengthMismatch)
    ));

    let input_3d = leto::Array3::from_shape_vec([4, 4, 4], vec![0.0_f64; 64]).expect("3d input");
    assert!(matches!(
        plan.forward_3d_leto(input_3d.view()),
        Err(DctDstError::LengthMismatch)
    ));
    assert!(matches!(
        plan.inverse_3d_leto(input_3d.view()),
        Err(DctDstError::LengthMismatch)
    ));

    assert_eq!(
        separable_scratch_capacities(),
        (0, 0, 0),
        "shape mismatch must fail before borrowing or growing separable scratch"
    );
}

#[test]
fn separable_3d_reuses_and_releases_mnemosyne_scratch() {
    use super::separable::separable_scratch_capacities;
    use super::typed::release_scratch;

    release_scratch();
    let n = 4;
    let plan = DctDstPlan::new(n, RealTransformKind::DctII).expect("valid plan");
    let data: Vec<f64> = (0..(n * n * n))
        .map(|idx| (idx as f64 * 0.37).sin())
        .collect();
    let input = leto::Array3::from_shape_vec([n, n, n], data.clone()).expect("3d input");

    let spectrum = plan.forward_3d_leto(input.view()).expect("forward 3d");
    let after_first = separable_scratch_capacities();
    assert!(after_first.0 >= n * n * n);
    assert!(after_first.1 >= n);
    assert!(after_first.2 >= n);

    let roundtrip = plan.inverse_3d_leto(spectrum.view()).expect("inverse 3d");
    assert_eq!(separable_scratch_capacities(), after_first);
    for (actual, expected) in roundtrip.storage().as_slice().iter().zip(data.iter()) {
        assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
    }

    release_scratch();
    assert_eq!(separable_scratch_capacities(), (0, 0, 0));
}

#[test]
fn leto_2d_and_3d_fast_roundtrip_matches_input() {
    let n = 16;
    let plan = DctDstPlan::new(n, RealTransformKind::DstII).expect("valid plan");

    let data_2d: Vec<f64> = (0..(n * n)).map(|idx| (idx as f64 * 0.19).cos()).collect();
    let input_2d = leto::Array2::from_shape_vec([n, n], data_2d.clone()).expect("2d input");
    let fwd_2d = plan.forward_2d_leto(input_2d.view()).expect("forward 2d");
    let inv_2d = plan.inverse_2d_leto(fwd_2d.view()).expect("inverse 2d");
    for (actual, expected) in inv_2d.storage().as_slice().iter().zip(data_2d.iter()) {
        assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-11);
    }

    let data_3d: Vec<f64> = (0..(n * n * n))
        .map(|idx| (idx as f64 * 0.13).sin())
        .collect();
    let input_3d = leto::Array3::from_shape_vec([n, n, n], data_3d.clone()).expect("3d input");
    let fwd_3d = plan.forward_3d_leto(input_3d.view()).expect("forward 3d");
    let inv_3d = plan.inverse_3d_leto(fwd_3d.view()).expect("inverse 3d");
    for (actual, expected) in inv_3d.storage().as_slice().iter().zip(data_3d.iter()) {
        assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-11);
    }
}

#[test]
fn leto_3d_strided_forward_matches_contiguous_reference() {
    let n = 3;
    let plan = DctDstPlan::new(n, RealTransformKind::DstIII).expect("valid plan");
    let values: Vec<f64> = (0..(n * n * n))
        .map(|idx| (idx as f64 * 0.51).sin())
        .collect();
    let dense = leto::Array3::from_shape_vec([n, n, n], values.clone()).expect("dense 3d");
    let expected = plan
        .forward_3d_leto(dense.view())
        .expect("dense forward 3d");

    let mut interleaved = Vec::with_capacity(values.len() * 2);
    for value in values {
        interleaved.push(value);
        interleaved.push(-777.0);
    }
    let backing =
        leto::Array3::from_shape_vec([n, n, n * 2], interleaved).expect("interleaved backing");
    let strided = backing
        .view()
        .slice_with::<3>(&[
            SliceArg::range(Some(0), Some(n as isize), 1),
            SliceArg::range(Some(0), Some(n as isize), 1),
            SliceArg::range(Some(0), Some((n * 2) as isize), 2),
        ])
        .expect("strided 3d view");

    let actual = plan.forward_3d_leto(strided).expect("strided forward 3d");
    for (actual, expected) in actual
        .storage()
        .as_slice()
        .iter()
        .zip(expected.storage().as_slice().iter())
    {
        assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
    }
}
