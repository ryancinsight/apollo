pub mod cpu;

#[cfg(any(feature = "cuda", feature = "wgpu"))]
pub(crate) mod fft;

#[cfg(feature = "cuda")]
pub mod cuda;

#[cfg(feature = "wgpu")]
pub mod transform;

#[cfg(feature = "wgpu")]
/// Dense split-complex WGPU FFT planning and dispatch.
pub mod wgpu;
