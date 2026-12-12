//! Retained Hephaestus plans and grouped NUFFT-domain dispatch state.

use apollo_fft::{FftDirection, FftOperands, FftOps, WgpuFftOps, WgpuPreparedFft};
use core::marker::PhantomData;
use eunomia::Complex32;
use hephaestus_core::ComputeDevice;
use hephaestus_core::{GroupedBinding, GroupedKernelDevice, StridedView};
use hephaestus_wgpu::{WgpuBoundGroupedDispatch, WgpuBuffer, WgpuDevice, WgpuGroupedSequence};
use leto::Layout;

use super::super::{
    descriptors::{Extract, Load, ModeKernel, ModeParams},
    fast_support::grid,
};
use crate::infrastructure::transport::gpu::domain::error::{NufftWgpuError, NufftWgpuResult};

pub(super) struct PreparedFftPair<const R: usize> {
    forward: WgpuPreparedFft<R>,
    inverse: WgpuPreparedFft<R>,
}

impl<const R: usize> core::fmt::Debug for PreparedFftPair<R> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let Self {
            forward: _,
            inverse: _,
        } = self;
        formatter
            .debug_struct("PreparedFftPair")
            .field("forward", &"prepared")
            .field("inverse", &"prepared")
            .finish()
    }
}

impl<const R: usize> PreparedFftPair<R> {
    pub(super) fn new(
        device: &WgpuDevice,
        real: &WgpuBuffer<f32>,
        imaginary: &WgpuBuffer<f32>,
        shape: [usize; R],
    ) -> NufftWgpuResult<Self> {
        let layout = Layout::c_contiguous(shape).map_err(|_| NufftWgpuError::InvalidPlan {
            message: "oversampled FFT shape cannot form a dense layout",
        })?;
        let operands = || FftOperands {
            real: StridedView::new(real, &layout),
            imaginary: StridedView::new(imaginary, &layout),
        };
        let ops = WgpuFftOps;
        Ok(Self {
            forward: ops.prepare_fft(device, operands(), FftDirection::Forward)?,
            inverse: ops.prepare_fft(device, operands(), FftDirection::Inverse)?,
        })
    }

    pub(super) fn encode_forward(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
    ) -> hephaestus_core::Result<()> {
        self.forward.encode_in_sequence(sequence)
    }

    pub(super) fn validate_device(&self, device: &WgpuDevice) -> NufftWgpuResult<()> {
        self.forward.validate_device(device)?;
        Ok(())
    }

    pub(super) fn encode_inverse(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
    ) -> hephaestus_core::Result<()> {
        self.inverse.encode_in_sequence(sequence)
    }
}

#[derive(Debug)]
pub(super) struct PreparedModes<const R: usize> {
    pub(super) extract: WgpuBoundGroupedDispatch<ModeKernel<Extract, R>>,
    pub(super) load: WgpuBoundGroupedDispatch<ModeKernel<Load, R>>,
}

impl<const R: usize> PreparedModes<R> {
    pub(super) fn new(
        device: &WgpuDevice,
        real: &WgpuBuffer<f32>,
        imaginary: &WgpuBuffer<f32>,
        deconvolution: &[f32],
        coefficients: &WgpuBuffer<Complex32>,
        output: &WgpuBuffer<Complex32>,
        params: ModeParams,
    ) -> NufftWgpuResult<Self> {
        let factors = device.upload(deconvolution)?;
        let bindings = [
            GroupedBinding::read(0, 0, &factors),
            GroupedBinding::read(0, 1, coefficients),
            GroupedBinding::read_write(0, 2, real),
            GroupedBinding::read_write(0, 3, imaginary),
            GroupedBinding::read_write(0, 4, output),
        ];
        let size = |dims: [u32; 3]| grid(dims.into_iter().map(|n| n as usize).product());
        Ok(Self {
            extract: device.bind_grouped_dispatch(
                &device.prepare_grouped(&ModeKernel::<Extract, R>(PhantomData))?,
                &bindings,
                &params,
                size(params.shape)?,
            )?,
            load: device.bind_grouped_dispatch(
                &device.prepare_grouped(&ModeKernel::<Load, R>(PhantomData))?,
                &bindings,
                &params,
                size(params.oversampled)?,
            )?,
        })
    }
}
