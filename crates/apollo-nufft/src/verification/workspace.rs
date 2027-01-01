//! Verify repeated public calls on owned_forward warm worker without including tracing in counts.
mod direct_line;
use super::allocations::count_allocations;
use crate::{NufftPlan1D, UniformDomain1D};
use aequitas::systems::si::quantities::Length;
use eunomia::Complex64;
use tracing::info_span;

#[test]
fn warm_uniform_line_reuses_transient_storage() {
    let _trace = trace();
    let (plan, positions, values) = info_span!("arrange").in_scope(|| {
        let domain = UniformDomain1D::new(8, Length::from_base(0.25)).expect("positive domain");
        let plan = NufftPlan1D::new(domain, 2, 4);
        let positions = [-0.375, 0.25, 1.125, 2.625].map(Length::from_base);
        let values = [(1., -0.75), (-2., 0.5), (0.25, 0.125), (3., -2.)]
            .map(|(owned_forward, owned_inverse)| Complex64::new(owned_forward, owned_inverse));
        (plan, positions, values)
    });
    let act = info_span!("act").entered();
    let mut scratch = [Complex64::default(); 16];
    let mut bins = [Complex64::default(); 8];
    let mut samples = [Complex64::default(); 4];
    plan.type1_into(&positions, &values, &mut scratch, &mut bins);
    plan.type2_into(&bins, &positions, &mut scratch, &mut samples);
    let warm = plan.type1(&positions, &values);
    drop(plan.type2(&warm, &positions));
    let (owned, owned_forward) = count_allocations(|| plan.type1(&positions, &values));
    let (actual, owned_inverse) = count_allocations(|| plan.type2(&owned, &positions));
    let ((), into_forward) =
        count_allocations(|| plan.type1_into(&positions, &values, &mut scratch, &mut bins));
    let ((), into_inverse) =
        count_allocations(|| plan.type2_into(&bins, &positions, &mut scratch, &mut samples));
    drop(act);
    let _assert = info_span!("assert").entered();
    assert_eq!(owned.as_slice(), Some(bins.as_slice()));
    assert_eq!(actual, samples);
    assert_ne!(samples[0], samples[1]);
    assert_eq!(
        [owned_forward, owned_inverse, into_forward, into_inverse],
        [1, 1, 0, 0]
    );
}

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}
use crate::{AxisSpacing, GridShape, NufftPlan3D, UniformGrid3D};
fn grid() -> UniformGrid3D {
    UniformGrid3D::new(
        GridShape { x: 3, y: 4, z: 5 },
        AxisSpacing {
            x: Length::from_base(0.25),
            y: Length::from_base(0.5),
            z: Length::from_base(0.125),
        },
    )
    .expect("valid grid")
}
#[test]
fn warm_volume_reuses_transient_storage() {
    let _trace = trace();
    let plan = info_span!("arrange").in_scope(|| NufftPlan3D::new(grid(), 2, 3));
    let positions = crate::position3_from_metres(&[
        (-0.125, 0.25, 0.375),
        (0.5, -0.125, 0.25),
        (0.25, 0.75, 0.),
    ]);
    let values = [
        Complex64::new(1., -0.5),
        Complex64::new(-2., 1.),
        Complex64::new(0.125, 0.25),
    ];
    let act = info_span!("act").entered();
    let warm = plan.type1(positions, &values);
    drop(plan.type2(positions, &warm));
    let (bins, owned_forward) = count_allocations(|| plan.type1(positions, &values));
    let (samples, owned_inverse) = count_allocations(|| plan.type2(positions, &bins));
    let mut scratch = leto::Array3::from_shape_fn([8, 8, 16], |_| Complex64::new(f64::NAN, 0.));
    let mut modes = leto::Array3::zeros([3, 4, 5]);
    let mut out = [Complex64::default(); 3];
    let [mut x, mut y, mut z] = [[f64::NAN; 7]; 3];
    let ((), into_forward) = count_allocations(|| {
        plan.type1_into(
            positions,
            &values,
            &mut scratch,
            &mut x,
            &mut y,
            &mut z,
            &mut modes,
        )
    });
    let ((), into_inverse) = count_allocations(|| {
        plan.type2_into(
            positions,
            &modes,
            &mut scratch,
            &mut x,
            &mut y,
            &mut z,
            &mut out,
        )
    });
    drop(act);
    let _assert = info_span!("assert").entered();
    assert_eq!(bins.as_slice(), modes.as_slice());
    assert_eq!(samples, out);
    assert_ne!(out[0], out[2]);
    assert_eq!(
        [owned_forward, owned_inverse, into_forward, into_inverse],
        [1, 1, 0, 0]
    );
}
#[test]
#[should_panic(expected = "NUFFT radix length overflow")]
fn rejects_unrepresentable_radix() {
    let _trace = trace();
    let _ = NufftPlan3D::new(grid(), usize::MAX / 5, 2);
}

#[test]
fn strided_views_preserve_logical_order_and_reject_bad_coefficients() {
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    let plan = NufftPlan1D::new(
        UniformDomain1D::new(8, Length::from_base(0.25)).expect("valid line"),
        2,
        3,
    );
    let positions = leto::Array1::from_shape_fn([6], |[i]| {
        [-0.125, f64::NAN, 0.25, f64::NAN, 0.5, f64::NAN][i]
    });
    let values = leto::Array1::from_shape_fn([3], |[i]| Complex64::new([1., -2., 3.][i], 0.25));
    let view = || {
        positions
            .slice_with::<1>(&[leto::SliceArg::range(Some(0), None, 2)])
            .expect("stride two")
    };
    let expected = plan.type1(
        &[-0.125, 0.25, 0.5].map(Length::from_base),
        values.as_slice().expect("contiguous"),
    );
    drop(arrange);
    let act = info_span!("act").entered();
    let bins = plan
        .type1_leto(view(), values.view())
        .expect("strided forward");
    let result = plan
        .type2_leto(bins.view(), view())
        .expect("strided inverse");
    let bad = plan.type2_leto(values.view(), view());
    let empty = leto::Array1::<f64>::zeros([0]);
    let no_samples = plan
        .type2_leto(bins.view(), empty.view())
        .expect("empty output");
    drop(act);
    let _assert = info_span!("assert").entered();
    assert_eq!(bins.as_slice(), expected.as_slice());
    assert_eq!(
        result.as_slice(),
        Some(
            plan.type2(&expected, &[-0.125, 0.25, 0.5].map(Length::from_base))
                .as_slice()
        )
    );
    assert!(
        matches!(bad,Err(apollo_fft::ApolloError::ShapeMismatch{expected,actual}) if expected=="8" && actual=="3")
    );
    assert_eq!(no_samples.shape(), [0]);
}

#[test]
#[should_panic(expected = "NUFFT volume overflow")]
fn rejects_expanded_product_before_planning() {
    let _trace = trace();
    let _ = NufftPlan3D::new(grid(), 1 << (usize::BITS / 3), 2);
}
#[test]
#[should_panic(expected = "NUFFT kernel diameter overflow")]
fn rejects_unrepresentable_support() {
    let _trace = trace();
    let _ = NufftPlan1D::new(
        UniformDomain1D::new(8, Length::from_base(0.25)).expect("valid line"),
        2,
        usize::MAX,
    );
}

#[test]
fn shared_plan_survives_worker_release_and_refill() {
    let _trace = trace();
    let plan = info_span!("arrange").in_scope(|| {
        NufftPlan1D::new(
            UniformDomain1D::new(8, Length::from_base(0.25)).expect("valid line"),
            2,
            4,
        )
    });
    let positions = [-0.125, 0.375, 1.125].map(Length::from_base);
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for sign in [-1., 1.] {
            let worker = &plan;
            let sync = &barrier;
            scope.spawn(move || {
                let _trace = trace();
                let values = info_span!("arrange")
                    .in_scope(|| [1., -0.5, 0.25].map(|x| Complex64::new(sign * x, x)));
                let act = info_span!("act").entered();
                let first = worker.type1(&positions, &values);
                sync.wait();
                crate::application::execution::transform::dimension_3d::release_scratch();
                let second = worker.type1(&positions, &values);
                drop(act);
                let _assert = info_span!("assert").entered();
                assert_eq!(first.as_slice(), second.as_slice());
                assert!(first.get([0]).expect("DC").re * sign > 0.);
            });
        }
    });
}
#[test]
#[should_panic(expected = "NUFFT grid exceeds layout limit")]
fn rejects_expanded_bytes_before_planning() {
    let _trace = trace();
    let _ = NufftPlan1D::new(
        UniformDomain1D::new(1, Length::from_base(0.25)).expect("valid line"),
        (isize::MAX as usize) / size_of::<Complex64>() + 1,
        2,
    );
}

#[test]
#[should_panic(expected = "NUFFT oversampled length overflow")]
fn rejects_expanded_length_before_planning() {
    let _trace = trace();
    let _ = NufftPlan1D::new(
        UniformDomain1D::new(2, Length::from_base(0.25)).expect("valid line"),
        usize::MAX,
        2,
    );
}

#[test]
fn dense_offset_volume() {
    check_volume_layout(1);
}
#[test]
fn strided_volume() {
    check_volume_layout(2);
}
fn check_volume_layout(step: usize) {
    use apollo_fft::CpuStorage;
    use leto::Storage;
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    let plan = NufftPlan3D::new(grid(), 2, 3);
    let positions = crate::position3_from_metres(&[(-0.125, 0.25, 0.375), (0.5, -0.125, 0.25)]);
    let values = [Complex64::new(1., -0.5), Complex64::new(-2., 1.)];
    let expected = plan.type1(positions, &values);
    let reference = plan.type2(positions, &expected);
    let marker = Complex64::new(123., -456.);
    let stride = isize::try_from(step).expect("small");
    let layout = leto::Layout::try_new([3, 4, 5], [20 * stride, 5 * stride, stride], 1)
        .expect("legal layout");
    let mut output = leto::Array3::new(layout, leto::VecStorage::new(vec![marker; 60 * step + 2]))
        .expect("padded volume");
    let mut scratch = leto::Array3::zeros([8, 8, 16]);
    let [mut wx, mut wy, mut wz] = [[0.; 7]; 3];
    let profile = <Complex64 as CpuStorage<Complex64>>::PROFILE;
    drop(arrange);
    let act = info_span!("act").entered();
    let overlap = leto::Layout::try_new([3, 4, 5], [0, 5, 1], 0).expect("broadcast layout");
    let mut invalid = leto::Array3::new(overlap, leto::VecStorage::new(vec![marker; 20]))
        .expect("broadcast volume");
    let rejected = plan.type1_typed_into(
        positions,
        &values,
        &mut scratch,
        &mut wx,
        &mut wy,
        &mut wz,
        &mut invalid,
        profile,
    );
    plan.type1_typed_into(
        positions,
        &values,
        &mut scratch,
        &mut wx,
        &mut wy,
        &mut wz,
        &mut output,
        profile,
    )
    .expect("forward");
    let mut samples = [marker; 2];
    plan.type2_typed_into(positions, &output, &mut samples, profile)
        .expect("inverse");
    drop(act);
    let _assert = info_span!("assert").entered();
    assert!(rejected.is_err());
    assert_eq!(invalid.storage().as_slice(), [marker; 20]);
    assert_eq!(samples, reference.as_slice());
    let mut backing = vec![marker; 60 * step + 2];
    for (i, &v) in expected.iter().enumerate() {
        backing[1 + i * step] = v;
    }
    assert_eq!(output.storage().as_slice(), backing);
}

#[test]
fn overlapping_volumes_are_rejected_before_writes() {
    use apollo_fft::CpuStorage;
    use leto::Storage;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    let plan = NufftPlan3D::new(grid(), 2, 3);
    let positions = crate::position3_from_metres(&[(0.125, -0.25, 0.375)]);
    let values = [Complex64::new(1., -0.5)];
    let marker = Complex64::new(123., -456.);
    let mut samples = [marker];
    let mut modes = leto::Array3::from_shape_fn([3, 4, 5], |_| marker);
    let mut scratch = leto::Array3::new(
        leto::Layout::try_new([8, 8, 16], [0, 16, 1], 0).expect("broadcast"),
        leto::VecStorage::new(vec![marker; 128]),
    )
    .expect("valid storage");
    let mut output = leto::Array3::new(
        leto::Layout::try_new([3, 4, 5], [0, 5, 1], 0).expect("broadcast"),
        leto::VecStorage::new(vec![marker; 20]),
    )
    .expect("valid storage");
    let mut dense = leto::Array3::from_shape_fn([8, 8, 16], |_| marker);
    let [mut wx, mut wy, mut wz] = [[1.; 7]; 3];
    drop(arrange);
    let act = info_span!("act").entered();
    let typed = plan.type1_typed_into(
        positions,
        &values,
        &mut scratch,
        &mut wx,
        &mut wy,
        &mut wz,
        &mut modes,
        <Complex64 as CpuStorage<Complex64>>::PROFILE,
    );
    let forward = catch_unwind(AssertUnwindSafe(|| {
        plan.type1_into(
            positions,
            &values,
            &mut scratch,
            &mut wx,
            &mut wy,
            &mut wz,
            &mut modes,
        )
    }));
    let inverse = catch_unwind(AssertUnwindSafe(|| {
        plan.type2_into(
            positions,
            &modes,
            &mut scratch,
            &mut wx,
            &mut wy,
            &mut wz,
            &mut samples,
        )
    }));
    let destination = catch_unwind(AssertUnwindSafe(|| {
        plan.type1_into(
            positions,
            &values,
            &mut dense,
            &mut wx,
            &mut wy,
            &mut wz,
            &mut output,
        )
    }));
    drop(act);
    let _assert = info_span!("assert").entered();
    assert!(typed.is_err());
    assert!(forward.is_err() && inverse.is_err() && destination.is_err());
    assert_eq!(scratch.storage().as_slice(), [marker; 128]);
    assert_eq!(output.storage().as_slice(), [marker; 20]);
    assert_eq!(samples, [marker]);
    assert_eq!([wx, wy, wz], [[1.; 7]; 3]);
    assert!(modes.iter().chain(dense.iter()).all(|&x| x == marker));
}
