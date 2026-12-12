//! Kaiser--Bessel spread/FFT/extract and load/IFFT/interpolate dispatch.

use eunomia::Complex32;
use hephaestus_core::{GroupedCommandStream, GroupedKernelDevice};
use hephaestus_wgpu::WgpuDevice;

use super::{
    buffers::{ensure_sample_capacity, NufftGpuBuffers1D, NufftGpuBuffers3D},
    fast_support::download,
    NufftGpuKernel,
};
use crate::infrastructure::transport::gpu::domain::error::NufftWgpuResult;

#[cfg(any(test, feature = "diagnostics"))]
use super::{
    buffers::NufftType2GridDiagnostics,
    fast_support::{snapshot_one, snapshot_three},
};

impl NufftGpuKernel {
    pub(crate) fn execute_fast_type1_1d_with_buffers(
        device: &WgpuDevice,
        buffers: &mut NufftGpuBuffers1D,
        positions: &[f32],
        values: &[Complex32],
    ) -> NufftWgpuResult<()> {
        buffers.validate_device(device)?;
        ensure_sample_capacity(buffers.max_samples, positions.len())?;
        buffers.local.update(device, positions, |x| [x])?;
        device.write_sub_buffer(&buffers.value_buffer, 0, values)?;
        let mut stream = device.grouped_stream()?;
        stream.encode_grouped_sequence("apollo-nufft-fast-type1-1d", |sequence| {
            buffers.local.spread(sequence)?;
            buffers.encode_forward(sequence)?;
            buffers.encode_extract(sequence)
        })?;
        stream.submit_grouped()?;
        buffers.local.submitted();
        download(
            device,
            &buffers.output_buffer,
            &mut buffers.host_readback[..buffers.n],
        )
    }

    pub(crate) fn execute_fast_type2_1d_with_buffers(
        device: &WgpuDevice,
        buffers: &mut NufftGpuBuffers1D,
        positions: &[f32],
    ) -> NufftWgpuResult<()> {
        buffers.validate_device(device)?;
        ensure_sample_capacity(buffers.max_samples, positions.len())?;
        buffers.local.update(device, positions, |x| [x])?;
        let mut stream = device.grouped_stream()?;
        stream.encode_grouped_sequence("apollo-nufft-fast-type2-1d", |sequence| {
            buffers.encode_load(sequence)?;
            buffers.encode_inverse(sequence)?;
            buffers.local.interpolate(sequence)
        })?;
        stream.submit_grouped()?;
        buffers.local.submitted();
        download(
            device,
            &buffers.output_buffer,
            &mut buffers.host_readback[..positions.len()],
        )
    }

    pub(crate) fn execute_fast_type1_3d_with_buffers(
        device: &WgpuDevice,
        buffers: &mut NufftGpuBuffers3D,
        positions: &[(f32, f32, f32)],
        values: &[Complex32],
    ) -> NufftWgpuResult<()> {
        buffers.validate_device(device)?;
        ensure_sample_capacity(buffers.max_samples, positions.len())?;
        buffers
            .local
            .update(device, positions, |(x, y, z)| [x, y, z])?;
        device.write_sub_buffer(&buffers.value_buffer, 0, values)?;
        let mut stream = device.grouped_stream()?;
        stream.encode_grouped_sequence("apollo-nufft-fast-type1-3d", |sequence| {
            buffers.local.spread(sequence)?;
            buffers.encode_forward(sequence)?;
            buffers.encode_extract(sequence)
        })?;
        stream.submit_grouped()?;
        buffers.local.submitted();
        download(
            device,
            &buffers.output_buffer,
            &mut buffers.host_readback[..buffers.shape.0 * buffers.shape.1 * buffers.shape.2],
        )
    }

    pub(crate) fn execute_fast_type2_3d_with_buffers(
        device: &WgpuDevice,
        buffers: &mut NufftGpuBuffers3D,
        positions: &[(f32, f32, f32)],
    ) -> NufftWgpuResult<()> {
        buffers.validate_device(device)?;
        ensure_sample_capacity(buffers.max_samples, positions.len())?;
        buffers
            .local
            .update(device, positions, |(x, y, z)| [x, y, z])?;
        let mut stream = device.grouped_stream()?;
        stream.encode_grouped_sequence("apollo-nufft-fast-type2-3d", |sequence| {
            buffers.encode_load(sequence)?;
            buffers.encode_inverse(sequence)?;
            buffers.local.interpolate(sequence)
        })?;
        stream.submit_grouped()?;
        buffers.local.submitted();
        download(
            device,
            &buffers.output_buffer,
            &mut buffers.host_readback[..positions.len()],
        )
    }

    #[cfg(any(test, feature = "diagnostics"))]
    pub(crate) fn execute_fast_type2_1d_with_diagnostics(
        device: &WgpuDevice,
        buffers: &mut NufftGpuBuffers1D,
        positions: &[f32],
    ) -> NufftWgpuResult<NufftType2GridDiagnostics> {
        buffers.validate_device(device)?;
        ensure_sample_capacity(buffers.max_samples, positions.len())?;
        buffers.local.update(device, positions, |x| [x])?;
        let (after_load, after_ifft) = {
            let mut stream = device.grouped_stream()?;
            stream.encode_grouped_sequence("apollo-nufft-diagnostics-load-1d", |sequence| {
                buffers.encode_load(sequence)
            })?;
            stream.submit_grouped()?;
            let after_load = snapshot_one(device, buffers)?;
            let mut stream = device.grouped_stream()?;
            stream.encode_grouped_sequence("apollo-nufft-diagnostics-ifft-1d", |sequence| {
                buffers.encode_inverse(sequence)
            })?;
            stream.submit_grouped()?;
            let after_ifft = snapshot_one(device, buffers)?;
            let mut stream = device.grouped_stream()?;
            stream
                .encode_grouped_sequence("apollo-nufft-diagnostics-interpolate-1d", |sequence| {
                    buffers.local.interpolate(sequence)
                })?;
            stream.submit_grouped()?;
            (after_load, after_ifft)
        };
        buffers.local.submitted();
        download(
            device,
            &buffers.output_buffer,
            &mut buffers.host_readback[..positions.len()],
        )?;
        Ok(NufftType2GridDiagnostics {
            after_load,
            after_ifft,
        })
    }

    #[cfg(any(test, feature = "diagnostics"))]
    pub(crate) fn execute_fast_type2_3d_with_diagnostics(
        device: &WgpuDevice,
        buffers: &mut NufftGpuBuffers3D,
        positions: &[(f32, f32, f32)],
    ) -> NufftWgpuResult<NufftType2GridDiagnostics> {
        buffers.validate_device(device)?;
        ensure_sample_capacity(buffers.max_samples, positions.len())?;
        buffers
            .local
            .update(device, positions, |(x, y, z)| [x, y, z])?;
        let (after_load, after_ifft) = {
            let mut stream = device.grouped_stream()?;
            stream.encode_grouped_sequence("apollo-nufft-diagnostics-load-3d", |sequence| {
                buffers.encode_load(sequence)
            })?;
            stream.submit_grouped()?;
            let after_load = snapshot_three(device, buffers)?;
            let mut stream = device.grouped_stream()?;
            stream.encode_grouped_sequence("apollo-nufft-diagnostics-ifft-3d", |sequence| {
                buffers.encode_inverse(sequence)
            })?;
            stream.submit_grouped()?;
            let after_ifft = snapshot_three(device, buffers)?;
            let mut stream = device.grouped_stream()?;
            stream
                .encode_grouped_sequence("apollo-nufft-diagnostics-interpolate-3d", |sequence| {
                    buffers.local.interpolate(sequence)
                })?;
            stream.submit_grouped()?;
            (after_load, after_ifft)
        };
        buffers.local.submitted();
        download(
            device,
            &buffers.output_buffer,
            &mut buffers.host_readback[..positions.len()],
        )?;
        Ok(NufftType2GridDiagnostics {
            after_load,
            after_ifft,
        })
    }
}
