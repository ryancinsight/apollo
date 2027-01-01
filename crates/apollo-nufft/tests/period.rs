//! Independent axis period, DC and quarter-turn oracles.
use aequitas::systems::si::quantities::Length;
use apollo_nufft::{
    nufft_type1_1d, nufft_type1_3d, nufft_type2_1d, nufft_type2_3d, position3_from_metres,
    AxisSpacing, GridShape, UniformDomain1D, UniformGrid3D,
};
use eunomia::Complex64;
use leto::{Array1, Array3};
use tracing::info_span;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}
#[test]
fn reject_infinite_period() {
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    let shape = GridShape { x: 3, y: 1, z: 1 };
    let one = Length::from_base(1.);
    let dx = Length::from_base(f64::MAX / 3.);
    let good = Length::from_base((f64::MAX / 3.).next_down());
    let spacing = AxisSpacing {
        x: good,
        y: one,
        z: one,
    };
    let grid = UniformGrid3D::new(shape, spacing).expect("preceding spacing fits");
    let mut wire = serde_json::to_value(grid).expect("finite grid");
    wire["dx"] = serde_json::to_value(dx).expect("finite step");
    drop(arrange);
    let act = info_span!("act").entered();
    let invalid = UniformGrid3D::new(shape, AxisSpacing { x: dx, ..spacing });
    let line = UniformDomain1D::new(3, dx);
    let decoded = serde_json::from_value::<UniformGrid3D>(wire);
    drop(act);
    let _assert = info_span!("assert").entered();
    assert!(grid.lengths()[0].as_base().is_finite());
    assert!(invalid.is_err());
    assert!(line.is_err());
    assert!(decoded.is_err());
}
#[test]
fn singleton_dc() {
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    let step = Length::from_base(f64::from_bits(1));
    let grid = UniformGrid3D::new(
        GridShape { x: 1, y: 1, z: 1 },
        AxisSpacing {
            x: step,
            y: step,
            z: step,
        },
    )
    .expect("positive period");
    let value = Complex64::new(7., -3.);
    let point = position3_from_metres(&[(0., 0., 0.)]);
    drop(arrange);
    let act = info_span!("act").entered();
    let modes = nufft_type1_3d(point, &[value], grid);
    let samples = nufft_type2_3d(point, &Array3::from_elem([1; 3], value), grid);
    drop(act);
    let _assert = info_span!("assert").entered();
    assert_eq!(samples, [value]);
    assert_eq!(modes[[0; 3]], value);
}
#[test]
fn quarter_turn_at_extreme_scales() {
    let _trace = trace();
    for step in [f64::from_bits(1), f64::MAX / 4.] {
        let arrange = info_span!("arrange", step).entered();
        let dx = Length::from_base(step);
        let line = UniformDomain1D::new(4, dx).expect("finite period");
        let grid = UniformGrid3D::new(
            GridShape { x: 4, y: 1, z: 1 },
            AxisSpacing {
                x: dx,
                y: dx,
                z: dx,
            },
        )
        .expect("finite grid");
        let value = Complex64::new(1., 0.);
        let mut coeffs = vec![Complex64::default(); 4];
        coeffs[1] = value;
        let points = [(step, 0., 0.)];
        let point = position3_from_metres(&points);
        drop(arrange);
        let act = info_span!("act").entered();
        let modes = nufft_type1_3d(point, &[value], grid);
        let samples = nufft_type2_3d(
            point,
            &Array3::from_shape_vec([4, 1, 1], coeffs.clone()).expect("one lane"),
            grid,
        );
        let bins = nufft_type1_1d(&[dx], &[value], line);
        let signal = nufft_type2_1d(&Array1::from(coeffs), &[dx], line);
        drop(act);
        let _assert = info_span!("assert").entered();
        for v in [
            modes[[1, 0, 0]],
            bins[[1]],
            samples[0].conj(),
            signal[0].conj(),
        ] {
            // The rounded π/2 differs from the exact quarter turn by at most
            // half an ulp. Cosine is 1-Lipschitz and sine rounds to unity.
            assert!(v.re.abs() <= f64::EPSILON / 2., "{v:?}");
            assert_eq!(v.im, -1.);
        }
    }
}

#[test]
fn gridding_is_invariant_under_exact_quarter_period_scaling() {
    use apollo_nufft::{
        nufft_type1_1d_fast, nufft_type1_3d_fast, nufft_type2_1d_fast, nufft_type2_3d_fast,
        DEFAULT_NUFFT_KERNEL_WIDTH as WIDTH,
    };
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    let values = [Complex64::new(3., -2.)];
    let signal = Array1::from(vec![values[0]; 8]);
    let cube = Array3::from_elem([8; 3], values[0]);
    drop(arrange);
    let run = |step: f64| {
        let _act = info_span!("act", step).entered();
        let h = Length::from_base(step);
        let p = Length::from_base(step * 2.);
        let line = UniformDomain1D::new(8, h).expect("finite line");
        let grid = UniformGrid3D::new(
            GridShape { x: 8, y: 8, z: 8 },
            AxisSpacing { x: h, y: h, z: h },
        )
        .expect("finite grid");
        let coords = [(step * 2., step * 2., step * 2.)];
        let pts = position3_from_metres(&coords);
        (
            nufft_type1_1d_fast(&[p], &values, line, WIDTH),
            nufft_type2_1d_fast(&signal, &[p], line, WIDTH),
            nufft_type1_3d_fast(pts, &values, grid, WIDTH),
            nufft_type2_3d_fast(pts, &cube, grid, WIDTH),
        )
    };
    let reference = run(1.);
    for h in [f64::MAX / 8., f64::from_bits(1)] {
        let got = run(h);
        let _assert = info_span!("assert").entered();
        assert!(got.0.iter().eq(reference.0.iter()));
        assert_eq!(got.1, reference.1);
        assert!(got.2.iter().eq(reference.2.iter()));
        assert_eq!(got.3, reference.3);
    }
}
#[test]
fn hermes_quarter_turn() {
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    let step = Length::from_base(f64::from_bits(1));
    let domain = UniformDomain1D::new(4, step).expect("finite line");
    let points = vec![step; 4096];
    let mut values = vec![Complex64::default(); 4096];
    values[0] = Complex64::new(1., 0.);
    let mut modes = Array1::from(vec![Complex64::default(); 4]);
    modes[[1]] = values[0];
    drop(arrange);
    let act = info_span!("act").entered();
    let bins = nufft_type1_1d(&points, &values, domain);
    let samples = nufft_type2_1d(&modes, &points, domain);
    drop(act);
    let _assert = info_span!("assert").entered();
    assert_eq!(bins[[1]].im, -1.);
    assert_eq!(samples.len(), 4096);
    assert!(samples
        .iter()
        .all(|v| v.im == 1. && v.re.abs() <= f64::EPSILON / 2.));
}

#[test]
fn repeated_subnormal_periods_preserve_signed_quarter_turns() {
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    let step = f64::from_bits(1);
    let domain = UniformDomain1D::new(4, Length::from_base(step)).expect("four subnormal units");
    let positions = [5. * step, -5. * step, f64::MAX].map(Length::from_base);
    let mut modes = Array1::from(vec![Complex64::default(); 4]);
    modes[[1]] = Complex64::new(1., 0.);
    drop(arrange);
    let samples = info_span!("act").in_scope(|| nufft_type2_1d(&modes, &positions, domain));
    let _assert = info_span!("assert").entered();
    assert_eq!(samples.len(), 3);
    assert_eq!(samples[0].im, 1.);
    assert_eq!(samples[1].im, -1.);
    assert_eq!(samples[2], Complex64::new(1., 0.));
}
