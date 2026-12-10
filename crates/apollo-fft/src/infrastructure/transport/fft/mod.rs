//! Dialect-neutral dense-FFT descriptors and planning values.

pub(crate) mod kernel;
pub(crate) mod stages;

#[cfg(feature = "wgpu")]
mod capacity;

#[cfg(feature = "wgpu")]
mod operands;

#[cfg(feature = "wgpu")]
mod ops;

#[cfg(feature = "wgpu")]
mod plan;

#[cfg(feature = "wgpu")]
pub use capacity::{FftLimit, FftResource};
#[cfg(feature = "wgpu")]
pub use operands::FftOperands;
#[cfg(feature = "wgpu")]
pub use ops::FftOps;
#[cfg(feature = "wgpu")]
pub use plan::{plan_fft, plan_fft_axes, plan_fft_shape, FftDirection, FftPlan};
