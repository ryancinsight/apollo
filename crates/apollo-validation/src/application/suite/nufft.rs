use crate::domain::report::NufftReport;
use aequitas::systems::si::quantities::Length;
use apollo_nufft::{
    metre_displacements, nufft_type1_1d, nufft_type1_1d_fast, nufft_type1_3d, nufft_type1_3d_fast,
    nufft_type2_1d, nufft_type2_1d_fast, position3_from_metres, AxisSpacing, GridShape,
    UniformDomain1D, UniformGrid3D, DEFAULT_NUFFT_KERNEL_WIDTH,
};
use eunomia::Complex64;
use leto::Array1;

use super::metrics::relative_complex_error;
use super::{SuiteResult, NUFFT_FAST_RELATIVE_LIMIT};

/// Validate NUFFT fast paths against exact direct sums.
pub fn run_nufft_suite() -> SuiteResult<NufftReport> {
    let domain = UniformDomain1D::new(32, Length::from_base(0.05))?;
    let length = domain.length().into_base();
    let positions: Vec<f64> = (0..20)
        .map(|i| (i as f64 * 0.137).rem_euclid(length))
        .collect();
    let values: Vec<Complex64> = (0..20)
        .map(|i| Complex64::new((0.3 * i as f64).cos(), (0.2 * i as f64).sin()))
        .collect();
    let exact_1d = nufft_type1_1d(metre_displacements(&positions), &values, domain);
    let fast_1d = nufft_type1_1d_fast(
        metre_displacements(&positions),
        &values,
        domain,
        DEFAULT_NUFFT_KERNEL_WIDTH,
    );
    let type1_1d_max_relative_error = relative_complex_error(exact_1d.iter(), fast_1d.iter());

    let coefficients = Array1::from_shape_fn([domain.n()], |[k]| {
        Complex64::new((0.4 * k as f64).cos(), -(0.25 * k as f64).sin())
    });
    let exact_type2 = nufft_type2_1d(&coefficients, metre_displacements(&positions), domain);
    let fast_type2 = nufft_type2_1d_fast(
        &coefficients,
        metre_displacements(&positions),
        domain,
        DEFAULT_NUFFT_KERNEL_WIDTH,
    );
    let type2_1d_max_relative_error = relative_complex_error(exact_type2.iter(), fast_type2.iter());

    let grid = UniformGrid3D::new(
        GridShape { x: 8, y: 8, z: 8 },
        AxisSpacing {
            x: Length::from_base(0.125),
            y: Length::from_base(0.125),
            z: Length::from_base(0.125),
        },
    )?;
    let points: Vec<(f64, f64, f64)> = (0..12)
        .map(|i| {
            (
                (0.071 * i as f64).rem_euclid(1.0),
                (0.113 * i as f64).rem_euclid(1.0),
                (0.157 * i as f64).rem_euclid(1.0),
            )
        })
        .collect();
    let exact_3d = nufft_type1_3d(position3_from_metres(&points), &values[..12], grid);
    let fast_3d = nufft_type1_3d_fast(
        position3_from_metres(&points),
        &values[..12],
        grid,
        DEFAULT_NUFFT_KERNEL_WIDTH,
    );
    let type1_3d_max_relative_error = relative_complex_error(exact_3d.iter(), fast_3d.iter());

    let irrational_positions: Vec<f64> = (0..20)
        .map(|i| {
            ((2.0_f64.sqrt() * i as f64) * domain.spacing().into_base())
                .rem_euclid(domain.length().into_base())
        })
        .collect();
    let irrational_exact =
        nufft_type1_1d(metre_displacements(&irrational_positions), &values, domain);
    let irrational_fast = nufft_type1_1d_fast(
        metre_displacements(&irrational_positions),
        &values,
        domain,
        DEFAULT_NUFFT_KERNEL_WIDTH,
    );
    let irrational_positions_max_relative_error =
        relative_complex_error(irrational_exact.iter(), irrational_fast.iter());

    let clustered_positions: Vec<f64> = (0..20)
        .map(|i| {
            (domain.length().into_base() - 1.0e-6 * (i as f64 + 1.0))
                .rem_euclid(domain.length().into_base())
        })
        .collect();
    let clustered_exact =
        nufft_type1_1d(metre_displacements(&clustered_positions), &values, domain);
    let clustered_fast = nufft_type1_1d_fast(
        metre_displacements(&clustered_positions),
        &values,
        domain,
        DEFAULT_NUFFT_KERNEL_WIDTH,
    );
    let clustered_positions_max_relative_error =
        relative_complex_error(clustered_exact.iter(), clustered_fast.iter());

    let passed = [
        type1_1d_max_relative_error,
        type2_1d_max_relative_error,
        type1_3d_max_relative_error,
        irrational_positions_max_relative_error,
        clustered_positions_max_relative_error,
    ]
    .into_iter()
    .all(|error| error <= NUFFT_FAST_RELATIVE_LIMIT);

    Ok(NufftReport {
        type1_1d_max_relative_error,
        type2_1d_max_relative_error,
        type1_3d_max_relative_error,
        irrational_positions_max_relative_error,
        clustered_positions_max_relative_error,
        passed,
    })
}
