//! Reusable typed accelerator buffers for the fast NUFFT paths.

mod prepared;

use eunomia::Complex32;
use hephaestus_core::ComputeDevice;
use hephaestus_wgpu::{WgpuBuffer, WgpuDevice, WgpuGroupedSequence};

use super::configuration::{FastConfiguration1D, FastConfiguration3D};
use super::{
    descriptors::ModeParams,
    gridding::{Geometry, LocalGrid},
};
use crate::infrastructure::transport::gpu::domain::error::{NufftWgpuError, NufftWgpuResult};
use crate::infrastructure::transport::gpu::{NufftWgpuPlan1D, NufftWgpuPlan3D};
use prepared::{PreparedFftPair, PreparedModes};

/// Snapshot of a complex grid for diagnostics and value-semantic tests.
#[cfg(any(test, feature = "diagnostics"))]
#[derive(Clone, Debug)]
pub struct NufftGridSnapshot {
    /// Real components in storage order.
    pub re: Vec<f32>,
    /// Imaginary components in storage order.
    pub im: Vec<f32>,
}

/// Intermediate Type-2 grids captured at the declared diagnostic boundary.
#[cfg(any(test, feature = "diagnostics"))]
#[derive(Clone, Debug)]
pub struct NufftType2GridDiagnostics {
    /// Grid after loading the spectral coefficients.
    pub after_load: NufftGridSnapshot,
    /// Grid after the inverse FFT.
    pub after_ifft: NufftGridSnapshot,
}

/// Pre-allocated provider buffers for repeated one-dimensional fast NUFFT execution.
#[derive(Debug)]
pub struct NufftGpuBuffers1D {
    pub(crate) value_buffer: WgpuBuffer<Complex32>,
    #[cfg(any(test, feature = "diagnostics"))]
    pub(crate) real_grid: WgpuBuffer<f32>,
    #[cfg(any(test, feature = "diagnostics"))]
    pub(crate) imaginary_grid: WgpuBuffer<f32>,
    pub(crate) output_buffer: WgpuBuffer<Complex32>,
    pub(crate) coefficient_buffer: WgpuBuffer<Complex32>,
    pub(super) host_readback: Vec<Complex32>,
    kernels: PreparedModes<1>,
    pub(super) local: LocalGrid<f32, 1>,
    fft: PreparedFftPair<1>,
    /// Output Fourier-mode count.
    pub(crate) n: usize,
    #[cfg(any(test, feature = "diagnostics"))]
    /// Oversampled grid length.
    pub(crate) m: usize,
    /// Maximum non-uniform sample count per dispatch.
    pub(crate) max_samples: usize,
}

impl NufftGpuBuffers1D {
    /// Allocate buffers and prepare every pipeline used by one fast one-dimensional configuration.
    ///
    /// Reusing the returned allocation avoids provider-buffer allocation and pipeline preparation
    /// on warm executions.
    ///
    /// # Errors
    ///
    /// Returns an error when the requested layout is invalid or the device cannot allocate a
    /// buffer or prepare a pipeline.
    pub fn new(
        device: &WgpuDevice,
        plan: &NufftWgpuPlan1D,
        max_samples: usize,
    ) -> NufftWgpuResult<Self> {
        let configuration = FastConfiguration1D::new(plan)?;
        let n = configuration.n;
        let m = configuration.oversampled_len;
        let sample_capacity = super::gridding::sample_capacity(device, max_samples)?;
        let output_capacity = n.max(max_samples).max(1);
        let value_buffer = device.alloc_zeroed(sample_capacity)?;
        let real_grid = device.alloc_zeroed(m.max(1))?;
        let imaginary_grid = device.alloc_zeroed(m.max(1))?;
        let output_buffer = device.alloc_zeroed(output_capacity)?;
        let coefficient_buffer = device.alloc_zeroed(n.max(1))?;
        let fft = PreparedFftPair::new(device, &real_grid, &imaginary_grid, [m])?;
        let kernels = PreparedModes::new(
            device,
            &real_grid,
            &imaginary_grid,
            &configuration.deconvolution,
            &coefficient_buffer,
            &output_buffer,
            ModeParams::new([n, 1, 1], [m, 1, 1]),
        )?;
        let local = LocalGrid::new(
            device,
            Geometry {
                shape: [m],
                periods: [configuration.length],
                width: configuration.kernel_width,
                beta: configuration.beta,
                normalizer: configuration.i0_beta,
            },
            sample_capacity,
            &value_buffer,
            &output_buffer,
            &real_grid,
            &imaginary_grid,
        )?;
        Ok(Self {
            value_buffer,
            #[cfg(any(test, feature = "diagnostics"))]
            real_grid,
            #[cfg(any(test, feature = "diagnostics"))]
            imaginary_grid,
            output_buffer,
            coefficient_buffer,
            host_readback: vec![Complex32::new(0.0, 0.0); output_capacity],
            local,
            kernels,
            fft,
            n,
            #[cfg(any(test, feature = "diagnostics"))]
            m,
            max_samples,
        })
    }

    pub(crate) fn encode_forward(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
    ) -> hephaestus_core::Result<()> {
        self.fft.encode_forward(sequence)
    }

    pub(crate) fn validate_device(&self, device: &WgpuDevice) -> NufftWgpuResult<()> {
        self.fft.validate_device(device)
    }

    pub(crate) fn encode_inverse(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
    ) -> hephaestus_core::Result<()> {
        self.fft.encode_inverse(sequence)
    }

    pub(crate) fn encode_extract(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
    ) -> hephaestus_core::Result<()> {
        self.kernels.extract.encode_in_sequence(sequence)
    }

    pub(crate) fn encode_load(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
    ) -> hephaestus_core::Result<()> {
        self.kernels.load.encode_in_sequence(sequence)
    }

    pub(crate) fn write_coefficients(
        &self,
        device: &WgpuDevice,
        coefficients: &[Complex32],
    ) -> NufftWgpuResult<()> {
        device.write_sub_buffer(&self.coefficient_buffer, 0, coefficients)?;
        Ok(())
    }

    pub(crate) fn readback_prefix(&self, len: usize) -> NufftWgpuResult<&[Complex32]> {
        prefix(&self.host_readback, len)
    }
}

/// Pre-allocated provider buffers for repeated three-dimensional fast NUFFT execution.
#[derive(Debug)]
pub struct NufftGpuBuffers3D {
    pub(crate) value_buffer: WgpuBuffer<Complex32>,
    #[cfg(any(test, feature = "diagnostics"))]
    pub(crate) real_grid: WgpuBuffer<f32>,
    #[cfg(any(test, feature = "diagnostics"))]
    pub(crate) imaginary_grid: WgpuBuffer<f32>,
    pub(crate) output_buffer: WgpuBuffer<Complex32>,
    pub(crate) coefficient_buffer: WgpuBuffer<Complex32>,
    pub(super) host_coefficients: Vec<Complex32>,
    pub(super) host_readback: Vec<Complex32>,
    kernels: PreparedModes<3>,
    pub(super) local: LocalGrid<(f32, f32, f32), 3>,
    fft: PreparedFftPair<3>,
    /// Output shape `(nx, ny, nz)`.
    pub(crate) shape: (usize, usize, usize),
    #[cfg(any(test, feature = "diagnostics"))]
    /// Oversampled grid dimensions `(mx, my, mz)`.
    pub(crate) oversampled: (usize, usize, usize),
    /// Maximum non-uniform sample count per dispatch.
    pub(crate) max_samples: usize,
}

impl NufftGpuBuffers3D {
    /// Allocate buffers and prepare every pipeline used by one fast three-dimensional configuration.
    ///
    /// Reusing the returned allocation avoids provider-buffer allocation and pipeline preparation
    /// on warm executions.
    ///
    /// # Errors
    ///
    /// Returns an error when a shape product overflows, the requested layout is invalid, or the
    /// device cannot allocate a buffer or prepare a pipeline.
    pub fn new(
        device: &WgpuDevice,
        plan: &NufftWgpuPlan3D,
        max_samples: usize,
    ) -> NufftWgpuResult<Self> {
        let configuration = FastConfiguration3D::new(plan)?;
        let shape = configuration.shape;
        let oversampled = configuration.oversampled;
        let grid_len = oversampled
            .0
            .checked_mul(oversampled.1)
            .and_then(|value| value.checked_mul(oversampled.2))
            .ok_or(NufftWgpuError::InvalidPlan {
                message: "oversampled 3D grid length overflows usize",
            })?;
        let mode_len = shape
            .0
            .checked_mul(shape.1)
            .and_then(|value| value.checked_mul(shape.2))
            .ok_or(NufftWgpuError::InvalidPlan {
                message: "3D mode-grid length overflows usize",
            })?;
        let sample_capacity = super::gridding::sample_capacity(device, max_samples)?;
        let output_capacity = mode_len.max(max_samples).max(1);
        let value_buffer = device.alloc_zeroed(sample_capacity)?;
        let real_grid = device.alloc_zeroed(grid_len.max(1))?;
        let imaginary_grid = device.alloc_zeroed(grid_len.max(1))?;
        let output_buffer = device.alloc_zeroed(output_capacity)?;
        let coefficient_buffer = device.alloc_zeroed(mode_len.max(1))?;
        let fft = PreparedFftPair::new(
            device,
            &real_grid,
            &imaginary_grid,
            [oversampled.0, oversampled.1, oversampled.2],
        )?;
        let kernels = PreparedModes::new(
            device,
            &real_grid,
            &imaginary_grid,
            &configuration.deconvolution,
            &coefficient_buffer,
            &output_buffer,
            ModeParams::new(shape.into(), oversampled.into()),
        )?;
        let local = LocalGrid::new(
            device,
            Geometry {
                shape: oversampled.into(),
                periods: configuration.lengths.into(),
                width: configuration.kernel_width,
                beta: configuration.beta,
                normalizer: configuration.i0_beta,
            },
            sample_capacity,
            &value_buffer,
            &output_buffer,
            &real_grid,
            &imaginary_grid,
        )?;
        Ok(Self {
            value_buffer,
            #[cfg(any(test, feature = "diagnostics"))]
            real_grid,
            #[cfg(any(test, feature = "diagnostics"))]
            imaginary_grid,
            output_buffer,
            coefficient_buffer,
            host_coefficients: vec![Complex32::new(0.0, 0.0); mode_len],
            host_readback: vec![Complex32::new(0.0, 0.0); output_capacity],
            local,
            kernels,
            fft,
            shape,
            #[cfg(any(test, feature = "diagnostics"))]
            oversampled,
            max_samples,
        })
    }

    pub(crate) fn encode_forward(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
    ) -> hephaestus_core::Result<()> {
        self.fft.encode_forward(sequence)
    }

    pub(crate) fn validate_device(&self, device: &WgpuDevice) -> NufftWgpuResult<()> {
        self.fft.validate_device(device)
    }

    pub(crate) fn encode_inverse(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
    ) -> hephaestus_core::Result<()> {
        self.fft.encode_inverse(sequence)
    }

    pub(crate) fn encode_extract(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
    ) -> hephaestus_core::Result<()> {
        self.kernels.extract.encode_in_sequence(sequence)
    }

    pub(crate) fn encode_load(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
    ) -> hephaestus_core::Result<()> {
        self.kernels.load.encode_in_sequence(sequence)
    }

    pub(crate) fn write_coefficients(
        &mut self,
        device: &WgpuDevice,
        coefficients: &leto::Array3<Complex32>,
    ) -> NufftWgpuResult<()> {
        if let Some(contiguous) = coefficients.as_slice() {
            device.write_sub_buffer(&self.coefficient_buffer, 0, contiguous)?;
        } else {
            refill_host_coefficients(&mut self.host_coefficients, coefficients);
            device.write_sub_buffer(&self.coefficient_buffer, 0, &self.host_coefficients)?;
        }
        Ok(())
    }

    pub(crate) fn readback_prefix(&self, len: usize) -> NufftWgpuResult<&[Complex32]> {
        prefix(&self.host_readback, len)
    }
}

pub(crate) fn ensure_sample_capacity(max_samples: usize, actual: usize) -> NufftWgpuResult<()> {
    if actual > max_samples {
        return Err(NufftWgpuError::InputLengthMismatch {
            expected: max_samples,
            actual,
        });
    }
    Ok(())
}

fn prefix(values: &[Complex32], len: usize) -> NufftWgpuResult<&[Complex32]> {
    values
        .get(..len)
        .ok_or(NufftWgpuError::InputLengthMismatch {
            expected: values.len(),
            actual: len,
        })
}

fn refill_host_coefficients(
    workspace: &mut Vec<Complex32>,
    coefficients: &leto::Array3<Complex32>,
) {
    workspace.clear();
    workspace.extend(coefficients.iter().copied());
}

#[cfg(test)]
mod tests {
    use super::refill_host_coefficients;
    use crate::infrastructure::transport::gpu::verification::count_allocations;
    use eunomia::Complex32;
    use leto::{Array3, Layout, VecStorage};

    fn strided_coefficients(shift: f32) -> Array3<Complex32> {
        let layout = Layout::try_new([3, 2, 2], [1, 6, 3], 0).expect("strided layout");
        let storage = (0..12)
            .map(|index| Complex32::new(index as f32 + shift, shift - index as f32))
            .collect();
        Array3::new(layout, VecStorage::new(storage)).expect("strided coefficients")
    }

    #[test]
    fn noncontiguous_coefficient_refill_reuses_retained_capacity() {
        let first = strided_coefficients(0.0);
        let second = strided_coefficients(0.25);
        let mut workspace = Vec::with_capacity(second.len());
        refill_host_coefficients(&mut workspace, &first);
        let retained_pointer = workspace.as_ptr();
        let retained_capacity = workspace.capacity();

        let ((), allocations) =
            count_allocations(|| refill_host_coefficients(&mut workspace, &second));

        let expected = second.iter().copied().collect::<Vec<_>>();
        assert_eq!(workspace, expected);
        assert_eq!(workspace.as_ptr(), retained_pointer);
        assert_eq!(workspace.capacity(), retained_capacity);
        assert_eq!(allocations, 0, "retained coefficient refill allocated");
    }
}
