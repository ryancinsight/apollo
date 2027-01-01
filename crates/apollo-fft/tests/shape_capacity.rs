//! Allocation-free shape admission at the public boundary.
use apollo_fft::{Shape2D, Shape3D};
use tracing::info_span;

#[test]
fn every_shape_has_a_representable_element_count() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let half = info_span!("arrange").in_scope(|| usize::MAX / 2 + 1);
    for axes in [
        [half, 2, 1],
        [half, 1, 2],
        [1, half, 2],
        [usize::MAX, usize::MAX, 0],
        [usize::MAX, 1, 1],
        [half - 1, 1, 2],
        [3, 5, 7],
    ] {
        let [nx, ny, nz] = axes;
        let (shape, decoded) = info_span!("act", ?axes).in_scope(|| {
            (
                Shape3D::new(nx, ny, nz),
                serde_json::from_value::<Shape3D>(serde_json::json!({ "nx":nx,"ny":ny,"nz":nz })),
            )
        });
        info_span!("assert", ?axes).in_scope(|| {
            let product = axes.map(|axis| axis as u128).into_iter().product::<u128>();
            let legal = product != 0 && product <= usize::MAX as u128;
            assert_eq!(shape.is_ok(), legal);
            assert_eq!(decoded.is_ok(), legal);
            if let Ok(shape) = shape {
                assert_eq!(shape.volume() as u128, product);
                assert_eq!(decoded.expect("valid shape"), shape);
            }
        });
    }
    assert!(Shape2D::new(half, 2).is_err());
    assert!(Shape2D::new(half - 1, 2).is_ok());
    assert!(serde_json::from_value::<Shape2D>(serde_json::json!({"nx":half,"ny":2})).is_err());
}

#[test]
fn static_plan_checks_the_actual_storage_width() {
    use apollo_fft::StaticFftPlan3D;
    use std::mem::size_of;
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let arrange = info_span!("arrange").entered();
    const FIRST: usize = isize::MAX as usize / size_of::<apollo_fft::Complex64>() + 1;
    type Wide = StaticFftPlan3D<f64, 1, 1, FIRST>;
    type Narrow = StaticFftPlan3D<f32, 1, 1, FIRST>;
    drop(arrange);
    let (new, default, compact) = info_span!("act").in_scope(|| {
        (
            std::panic::catch_unwind(Wide::new),
            std::panic::catch_unwind(Wide::default),
            Narrow::new(),
        )
    });
    let _assert = info_span!("assert").entered();
    assert_eq!(compact.shape(), (1, 1, FIRST));
    assert_eq!(size_of::<Narrow>(), 0);
    assert!(new.is_err() && default.is_err());
    assert!(apollo_fft::StaticFftPlan1D::<f64, 0>::default().is_empty());
    let boundary = apollo_fft::StaticFftPlan2D::<f64, 1, { FIRST - 1 }>::new();
    assert_eq!(boundary.shape(), (1, FIRST - 1));
    assert!(std::panic::catch_unwind(
        apollo_fft::StaticFftPlan2D::<f64, 2, { usize::MAX }>::default
    )
    .is_err());
    let volume = Shape3D::new(1, 1, FIRST).expect("element count fits");
    assert!(std::panic::catch_unwind(|| apollo_fft::FftPlan3D::<f64>::new(volume)).is_err());
}
