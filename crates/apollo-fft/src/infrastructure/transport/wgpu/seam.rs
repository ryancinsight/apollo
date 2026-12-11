use hephaestus_core::{HephaestusError, Result};

use super::{plan_fft, plan_fft_axes, plan_fft_shape, FftDirection, FftOperands, FftOps};
use crate::WgpuResult;

use hephaestus_wgpu::{WgpuBuffer, WgpuCommandStream, WgpuDevice, WgpuGroupedSequence};

use super::{
    plan::WgpuFftPlan,
    scalar::WgpuFftScalar,
    sizing::{Sizing, WgpuFftRequirements},
};

/// WGPU implementation of the device-neutral dense complex FFT seam.
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuFftOps;

impl WgpuFftOps {
    /// Report the exact plan requirements using the selected scalar and device.
    /// Computes strategy and capacities without allocating buffers or shaders.
    ///
    /// # Errors
    /// Rejects invalid shapes, axes, or scalar capabilities. A device ceiling
    /// failure carries the resource, required value, and inclusive limit
    /// returned by preparation for the same shape and axes.
    pub fn requirements<T: WgpuFftScalar, const R: usize>(
        &self,
        device: &WgpuDevice,
        shape: [usize; R],
        axes: &[usize],
    ) -> WgpuResult<WgpuFftRequirements> {
        T::validate_fft_capability(device)?;
        let plan = plan_fft_shape(shape, FftDirection::Forward, axes)?;
        Ok(Sizing::for_device::<T, R>(device, &plan)?.requirements)
    }

    fn prepare<T: WgpuFftScalar, const R: usize>(
        device: &WgpuDevice,
        operands: FftOperands<'_, WgpuBuffer<T>, R>,
        direction: FftDirection,
        axes: Option<&[usize]>,
    ) -> WgpuResult<WgpuPreparedFft<R, T>> {
        T::validate_fft_capability(device)?;
        if !device.owns_buffer(operands.real.buffer)
            || !device.owns_buffer(operands.imaginary.buffer)
        {
            return Err(
                invalid("FFT component buffers must belong to the preparation device").into(),
            );
        }
        let aliases = operands.real.buffer.raw() == operands.imaginary.buffer.raw();
        let logical = if let Some(axes) = axes {
            plan_fft_axes::<T, _, R>(&operands, direction, axes, aliases)?
        } else {
            plan_fft::<T, _, R>(&operands, direction, aliases)?
        };
        Ok(WgpuPreparedFft {
            plan: WgpuFftPlan::new(
                device,
                logical,
                operands.real.buffer.clone(),
                operands.imaginary.buffer.clone(),
            )?,
        })
    }
}

/// Prepared WGPU FFT resources bound to fixed split-complex device buffers.
///
/// Inputs are not filtered for IEEE special values. NaNs propagate through
/// butterfly arithmetic, infinities remain non-finite, and a transform of
/// signed zeros is numerically zero but does not preserve zero signs.
pub struct WgpuPreparedFft<const R: usize, T = f32> {
    plan: WgpuFftPlan<T>,
}

fn invalid(message: impl Into<String>) -> HephaestusError {
    HephaestusError::InvalidConfiguration {
        message: message.into(),
    }
}

impl<const R: usize, T: WgpuFftScalar> WgpuPreparedFft<R, T> {
    /// Validate that `device` owns this prepared plan and its fixed operands.
    ///
    /// Consumers that upload input before opening a command stream use this
    /// preflight to reject a foreign device before any queue mutation.
    ///
    /// # Errors
    ///
    /// Returns a typed ownership failure when the plan was prepared by a
    /// different WGPU device.
    pub fn validate_device(&self, device: &WgpuDevice) -> Result<()> {
        if !device.owns_buffer(&self.plan.real) {
            return Err(HephaestusError::DispatchFailed {
                message: "prepared WGPU FFT belongs to a different device".to_owned(),
            });
        }
        Ok(())
    }

    /// Encode this prepared FFT into an existing WGPU command stream.
    ///
    /// This composes FFT execution with a larger accelerator operation without
    /// forcing an intermediate queue submission or rebuilding provider state.
    ///
    /// # Errors
    ///
    /// Returns a typed ownership or command-encoding failure.
    pub fn encode_into(&self, stream: &mut WgpuCommandStream<'_>) -> Result<()> {
        self.validate_device(stream.device())?;
        self.plan.encode(stream)
    }

    /// Encode the prepared FFT into an active WGPU grouped sequence.
    ///
    /// This WGPU-specific composition boundary lets a provider consumer keep
    /// adjacent kernels and every FFT stage in one provenance-carrying compute
    /// pass. The prepared plan owns cloned handles to its fixed operands, so no
    /// Hephaestus-managed resource allocation, pipeline compilation, bind-group
    /// construction, or device copy occurs.
    ///
    /// # Errors
    ///
    /// Returns a typed ownership error when the sequence was not opened by the
    /// preparation device.
    pub fn encode_in_sequence(&self, sequence: &mut WgpuGroupedSequence<'_>) -> Result<()> {
        self.validate_device(sequence.device())?;
        self.plan.encode_in_sequence(sequence)
    }
}

impl<T: WgpuFftScalar> FftOps<WgpuDevice, T> for WgpuFftOps {
    type Prepared<'a, const R: usize>
        = WgpuPreparedFft<R, T>
    where
        T: 'a;

    fn prepare_fft<'a, const R: usize>(
        &self,
        device: &'a WgpuDevice,
        operands: FftOperands<'a, WgpuBuffer<T>, R>,
        direction: FftDirection,
    ) -> WgpuResult<Self::Prepared<'a, R>> {
        Self::prepare(device, operands, direction, None)
    }

    fn prepare_fft_axes<'a, const R: usize>(
        &self,
        device: &'a WgpuDevice,
        operands: FftOperands<'a, WgpuBuffer<T>, R>,
        direction: FftDirection,
        axes: &[usize],
    ) -> WgpuResult<Self::Prepared<'a, R>> {
        Self::prepare(device, operands, direction, Some(axes))
    }

    fn encode_fft<const R: usize>(
        &self,
        device: &WgpuDevice,
        prepared: &Self::Prepared<'_, R>,
        stream: &mut WgpuCommandStream<'_>,
    ) -> Result<()> {
        prepared.validate_device(device)?;
        prepared.encode_into(stream)
    }
}

#[cfg(test)]
#[path = "tests_seam.rs"]
mod tests;

#[cfg(test)]
#[path = "tests_scalar.rs"]
mod scalar_tests;
