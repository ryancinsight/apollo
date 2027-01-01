//! Constructor and wire admission must agree, even without materializing a grid.
use aequitas::systems::si::quantities::Length;
use apollo_nufft::{AxisSpacing, GridShape, UniformDomain1D, UniformGrid3D};
use tracing::info_span;

#[test]
fn checked_grid_admission() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let (shape, spacing) = info_span!("arrange").in_scope(|| {
        (
            GridShape { x: 3, y: 5, z: 7 },
            AxisSpacing {
                x: Length::from_base(0.5),
                y: Length::from_base(2.),
                z: Length::from_base(0.25),
            },
        )
    });
    let act = info_span!("act").entered();
    let grid = UniformGrid3D::new(shape, spacing).expect("positive dimensions and spacing");
    let wire = serde_json::to_value(grid).expect("grid encoding");
    let domain = UniformDomain1D::new(7, spacing.z).expect("positive period");
    let period = serde_json::to_value(domain).expect("domain encoding");
    let half = usize::MAX / 2 + 1;
    drop(act);
    let _assert = info_span!("assert").entered();
    assert_eq!(
        serde_json::from_value::<UniformGrid3D>(wire.clone()).expect("grid"),
        grid
    );
    assert_eq!(
        serde_json::from_value::<UniformDomain1D>(period.clone()).expect("domain"),
        domain
    );
    for step in [0.0, -0.25] {
        let bad = serde_json::to_value(Length::from_base(step))
            .expect("invalid physical spacing is serializable");
        let mut invalid = period.clone();
        invalid["dx"] = bad.clone();
        assert!(serde_json::from_value::<UniformDomain1D>(invalid).is_err());
        for field in ["dx", "dy", "dz"] {
            let mut invalid = wire.clone();
            invalid[field] = bad.clone();
            assert!(serde_json::from_value::<UniformGrid3D>(invalid).is_err());
        }
    }
    for axis in ["nx", "ny", "nz"] {
        let mut invalid = wire.clone();
        invalid[axis] = 0.into();
        assert!(serde_json::from_value::<UniformGrid3D>(invalid).is_err());
    }
    let mut invalid = period.clone();
    invalid["n"] = 0.into();
    assert!(serde_json::from_value::<UniformDomain1D>(invalid).is_err());
    for (x, y, z) in [(half, 2, 1), (1, half, 2), (half, 1, 2)] {
        let mut invalid = wire.clone();
        invalid["nx"] = x.into();
        invalid["ny"] = y.into();
        invalid["nz"] = z.into();
        assert!(UniformGrid3D::new(GridShape { x, y, z }, spacing).is_err());
        assert!(serde_json::from_value::<UniformGrid3D>(invalid).is_err());
    }
}
