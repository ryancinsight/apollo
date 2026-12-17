#![deny(missing_docs)]
//! Discrete Radon transform and CT-style reconstruction plans for Apollo.
//!
//! The Radon transform maps a 2D image into projection lines indexed by angle
//! and detector coordinate. This crate defines a discrete image model where
//! each pixel value is a point mass located at its pixel center. Forward Radon
//! analysis deposits each mass onto detector bins with linear weights; adjoint
//! backprojection uses the same weights in reverse, preserving the inner-product
//! identity `<R f, p> = <f, R* p>`.
//!
//! For fractional detector index f, bin j has weight max(0, 1 - |f - j|).
//! Both operators omit unavailable taps without renormalizing. At -0.25
//! bin zero retains 0.75, and the last bin behaves symmetrically. This also
//! applies to one-bin detectors and to the adjoint stage of reconstruction.
//! Relative to strict CPU truncation, regenerate cached projections and
//! sensitivity maps when the footprint crosses a detector endpoint.
//!
//! Filtered backprojection applies a direct DFT ramp filter to each projection
//! before adjoint backprojection. This exposes the CT reconstruction primitive
//! while keeping the forward model, adjoint, and filter in one crate-owned
//! hierarchy.

/// Application-layer Radon plans.
pub mod application;
/// Domain contracts, geometry, and projection storage.
pub mod domain;
/// Infrastructure kernel namespace.
pub mod infrastructure;
#[cfg(test)]
mod verification;

pub use application::execution::plan::radon::{RadonPlan, RadonStorage};
pub use domain::contracts::error::{RadonError, RadonResult};
pub use domain::geometry::parallel_beam::{radians, ParallelBeamGeometry};
pub use domain::projection::sinogram::Sinogram;
pub use infrastructure::kernel::direct::{
    adjoint_backproject, adjoint_backproject_into, forward_project, forward_project_into,
};
pub use infrastructure::kernel::filter::{ramp_filter_projection, ramp_filter_projection_into};

#[cfg(feature = "wgpu")]
pub use infrastructure::transport::gpu::*;
