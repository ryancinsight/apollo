//! Independent dense basis, without floor, two-tap selection or production geometry.
use crate::{RadonPlan, Sinogram};
use leto::Array2;
use std::f64::consts::PI;

#[test]
fn truncated_detector_matches_dense_matrix_and_transpose() {
    for (m, n, ds) in [(4, 8, 1.0), (255, 5, 0.8), (256, 8, 1.0), (257, 1, 2.0)] {
        let angles: Vec<_> = (0..m).map(|i| PI * i as f64 / m as f64).collect();
        let plan = RadonPlan::new(
            8,
            8,
            crate::radians(angles.clone()),
            n,
            aequitas::systems::si::quantities::Length::<f64>::from_base(ds),
            aequitas::systems::si::quantities::Length::<f64>::from_base(1.0),
        )
        .expect("geometry");
        let x = Array2::from_shape_fn([8, 8], |[r, c]| ((r * 11 + c * 7) % 13) as f64 - 6.0);
        let g = Array2::from_shape_fn([m, n], |[i, j]| ((i * 5 + j * 3) % 17) as f64 - 8.0);
        let mut ax = Array2::<f64>::zeros([m, n]);
        let mut atg = Array2::<f64>::zeros([8, 8]);
        for (i, t) in angles.iter().enumerate() {
            for ([r, c], v) in x.indexed_iter() {
                let u = ((c as f64 - 3.5) * t.cos() + (r as f64 - 3.5) * t.sin()) / ds;
                for j in 0..n {
                    let center = j as f64 - (n as f64 - 1.0) / 2.0;
                    let w = (1.0 - (u - center).abs()).max(0.0);
                    ax[[i, j]] += w * v;
                    atg[[r, c]] += w * g[[i, j]];
                }
            }
        }
        let actual = plan.forward(&x).expect("forward");
        let lhs: f64 = actual
            .values()
            .iter()
            .zip(g.iter())
            .map(|(a, b)| a * b)
            .sum();
        let back = plan.backproject(&Sinogram::new(g)).expect("adjoint");
        let rhs: f64 = x.iter().zip(back.iter()).map(|(a, b)| a * b).sum();
        assert!((lhs - rhs).abs() < 1e-9, "{m}: {lhs} vs {rhs}");
        for (a, b) in actual
            .values()
            .iter()
            .zip(ax.iter())
            .chain(back.iter().zip(atg.iter()))
        {
            assert!((a - b).abs() < 1e-10, "{m}: {a} vs {b}");
        }
    }
}

#[test]
fn single_bin_keeps_both_shoulders_and_excludes_support_limits() {
    // With spacing four the outer pixels project to +/-1 and their
    // immediate neighbours around zero project to +/-0.25.
    let plan = RadonPlan::new(
        1,
        9,
        crate::radians([0.0]),
        1,
        aequitas::systems::si::quantities::Length::<f64>::from_base(4.0),
        aequitas::systems::si::quantities::Length::<f64>::from_base(1.0),
    )
    .expect("geometry");
    let g = Sinogram::new(Array2::from_shape_fn([1, 1], |_| 1.0));
    let b = plan.backproject(&g).expect("adjoint");
    for (j, w) in [0.0, 0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25, 0.0]
        .into_iter()
        .enumerate()
    {
        let x = Array2::from_shape_fn([1, 9], |[_, c]| if c == j { 1.0 } else { 0.0 });
        let a = plan.forward(&x).expect("forward");
        assert!((a.values()[[0, 0]] - w).abs() < 1e-15);
        assert!((b[[0, j]] - w).abs() < 1e-15);
    }
}
