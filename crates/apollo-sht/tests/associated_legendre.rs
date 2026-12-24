//! Public basis, convention and quadrature regressions.
use apollo_sht::{
    associated_legendre, infrastructure::kernel::spherical_harmonic::gauss_legendre_nodes_weights,
    real_spherical_harmonic, spherical_harmonic, Azimuth, PolarAngle,
};

#[test]
fn rodrigues_oracle_through_degree_85() {
    for row in include_str!("data/legendre.tsv").lines() {
        let mut fields = row.split_ascii_whitespace();
        let l = fields.next().expect("degree").parse().expect("integer");
        let m = fields.next().expect("order").parse().expect("integer");
        let x = fields.next().expect("cosine").parse().expect("binary64");
        let expected: f64 = fields.next().expect("reference").parse().expect("binary64");
        let got = associated_legendre(l, m, x);
        if expected == 0.0 {
            assert_eq!(got, expected, "{row}");
        } else {
            assert!(
                ((got - expected) / expected).abs() <= 1e-11,
                "{row} got {got}"
            );
        }
    }
}

#[test]
fn order_is_checked_and_cosine_roundoff_is_tolerated() {
    assert!(std::panic::catch_unwind(|| associated_legendre(1, 2, 0.0)).is_err());
    for x in [1.0 + f64::EPSILON, -1.0 - f64::EPSILON] {
        assert_eq!(associated_legendre(85, 54, x), 0.0);
    }
}

#[test]
fn gauss_exactness_and_symmetry_through_high_orders() {
    for n in [1, 2, 3, 32, 85, 86, 128] {
        let (nodes, weights) = gauss_legendre_nodes_weights(n);
        assert!(nodes.windows(2).all(|p| p[0] < p[1]));
        for i in 0..n {
            assert!(nodes[i].abs() < 1.0 && weights[i] > 0.0);
            assert!((nodes[i] + nodes[n - 1 - i]).abs() < 1e-15);
            assert_eq!(weights[i], weights[n - 1 - i]);
        }
        for k in 0..2 * n {
            let exact = if k % 2 == 0 {
                2.0 / (k + 1) as f64
            } else {
                0.0
            };
            let sum: f64 = nodes
                .iter()
                .zip(&weights)
                .map(|(x, w)| w * x.powi(k as i32))
                .sum();
            assert!((sum - exact).abs() <= 5e-14, "n={n} k={k}");
        }
    }
}

#[test]
fn signed_complex_and_real_phase_conventions() {
    let t = PolarAngle::from_radians(1.1);
    let p = Azimuth::from_radians(0.4);
    for (l, m) in [(1, 1), (4, 2), (85, 83), (85, 84)] {
        let y = spherical_harmonic(l, m, t, p);
        let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
        assert_eq!(spherical_harmonic(l, -m, t, p), y.conj() * sign);
        for (order, component) in [(m, y.re), (-m, y.im)] {
            assert_eq!(
                real_spherical_harmonic(l, order, t, p).expect("valid"),
                std::f64::consts::SQRT_2 * component
            );
        }
    }
}
