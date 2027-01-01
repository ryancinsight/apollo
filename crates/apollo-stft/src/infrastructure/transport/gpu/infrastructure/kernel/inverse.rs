use apollo_fft::{WgpuError, WgpuResult};
use eunomia::{layout::cast_slice, Complex32};
use hephaestus_core::{ComputeDevice, DeviceBuffer, GroupedCommandStream, GroupedKernelDevice};
use hephaestus_wgpu::WgpuDevice;
use leto::StorageMut;

use super::StftGpuKernel;
use crate::infrastructure::transport::gpu::infrastructure::buffers::StftGpuBuffers;

impl StftGpuKernel {
    /// Execute one inverse STFT using retained provider state.
    pub(crate) fn execute_inverse_with_buffers(
        device: &WgpuDevice,
        spectrum: &[Complex32],
        signal_len: usize,
        buffers: &mut StftGpuBuffers,
    ) -> WgpuResult<()> {
        if signal_len != buffers.signal_len() {
            return Err(WgpuError::LengthMismatch {
                expected: buffers.signal_len(),
                actual: signal_len,
            });
        }
        if spectrum.len() != buffers.spectrum.len() / 2 {
            return Err(WgpuError::LengthMismatch {
                expected: buffers.spectrum.len() / 2,
                actual: spectrum.len(),
            });
        }
        buffers.inverse_fft.validate_device(device)?;

        // Eunomia guarantees padding-free repr(C) real/imaginary pairs.
        // The shader consumes those same two scalar lanes in order. Borrow
        // the caller's bytes for the upload, retaining no host copy.
        device.write_buffer(&buffers.spectrum, cast_slice(spectrum))?;

        let mut stream = device.grouped_stream()?;
        stream.encode_grouped_sequence("apollo-stft-inverse", |sequence| {
            buffers.inverse_deinterleave.encode_in_sequence(sequence)?;
            buffers.inverse_fft.encode_in_sequence(sequence)?;
            buffers.inverse_window.encode_in_sequence(sequence)?;
            buffers.overlap_add.encode_in_sequence(sequence)
        })?;
        stream.submit_grouped()?;
        device.download(&buffers.reconstructed, buffers.inverse_host.as_mut_slice())?;
        Ok(())
    }
}
