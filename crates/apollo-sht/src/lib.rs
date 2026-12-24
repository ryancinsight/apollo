#![deny(missing_docs)]
//! Spherical harmonic transform plans for Apollo.
//!
//! `apollo-sht` owns spherical-surface sampling metadata, complex coefficient
//! storage, Gauss-Legendre quadrature, orthonormal spherical harmonic kernels,
//! and forward/inverse transform plans.

/// Application-layer SHT plans.
pub mod application;
/// Domain contracts and metadata.
pub mod domain;
/// Infrastructure kernel namespace.
pub mod infrastructure;
#[cfg(test)]
mod verification;

pub use application::execution::plan::sht::{ShtComplexStorage, ShtPlan, ShtRealStorage};
pub use domain::contracts::error::{ShtError, ShtResult};
pub use domain::metadata::direction::{Azimuth, PolarAngle};
pub use domain::metadata::grid::SphericalGridSpec;
pub use domain::spectrum::coefficients::SphericalHarmonicCoefficients;
pub use infrastructure::kernel::laplace_beltrami::laplace_beltrami_eigenvalue;
pub use infrastructure::kernel::real_spherical_harmonic::{
    real_spherical_harmonic, RealShError, RealSphericalHarmonicBasis, MAX_REAL_SH_DEGREE,
};
pub use infrastructure::kernel::spherical_harmonic::{associated_legendre, spherical_harmonic};

#[cfg(feature = "wgpu")]
pub use infrastructure::transport::gpu::*;
