//! Shared typed-buffer preparation and transfer operations for fast NUFFT dispatch.

use eunomia::Complex32;
use hephaestus_core::DispatchGrid;
#[cfg(any(test, feature = "diagnostics"))]
use hephaestus_core::{ComputeDevice, DeviceBuffer};
use hephaestus_wgpu::{WgpuBuffer, WgpuDevice};

#[cfg(any(test, feature = "diagnostics"))]
use super::buffers::{NufftGpuBuffers1D, NufftGpuBuffers3D};
use super::descriptors::WORKGROUP_SIZE;
#[cfg(any(test, feature = "diagnostics"))]
use crate::NufftWgpuError;
use crate::NufftWgpuResult;

#[cfg(any(test, feature = "diagnostics"))]
use super::buffers::NufftGridSnapshot;

#[cfg(any(test, feature = "diagnostics"))]
pub(super) fn product(shape: (usize, usize, usize)) -> NufftWgpuResult<usize> {
    shape
        .0
        .checked_mul(shape.1)
        .and_then(|value| value.checked_mul(shape.2))
        .ok_or(NufftWgpuError::InvalidPlan {
            message: "3D grid length overflows usize",
        })
}

pub(super) fn grid(elements: usize) -> NufftWgpuResult<DispatchGrid> {
    Ok(DispatchGrid::covering_domain(
        [elements, 1, 1],
        [WORKGROUP_SIZE as usize, 1, 1],
    )?)
}

pub(super) fn download(
    device: &WgpuDevice,
    buffer: &WgpuBuffer<Complex32>,
    output: &mut [Complex32],
) -> NufftWgpuResult<()> {
    device.download_sub_buffer(buffer, 0, output)?;
    Ok(())
}

#[cfg(any(test, feature = "diagnostics"))]
pub(super) fn snapshot_one(
    device: &WgpuDevice,
    buffers: &NufftGpuBuffers1D,
) -> NufftWgpuResult<NufftGridSnapshot> {
    snapshot(
        device,
        &buffers.real_grid,
        &buffers.imaginary_grid,
        buffers.m,
    )
}

#[cfg(any(test, feature = "diagnostics"))]
pub(super) fn snapshot_three(
    device: &WgpuDevice,
    buffers: &NufftGpuBuffers3D,
) -> NufftWgpuResult<NufftGridSnapshot> {
    snapshot(
        device,
        &buffers.real_grid,
        &buffers.imaginary_grid,
        product(buffers.oversampled)?,
    )
}

#[cfg(any(test, feature = "diagnostics"))]
fn snapshot(
    device: &WgpuDevice,
    real: &WgpuBuffer<f32>,
    imaginary: &WgpuBuffer<f32>,
    len: usize,
) -> NufftWgpuResult<NufftGridSnapshot> {
    let mut re = vec![0.0; real.len()];
    let mut im = vec![0.0; imaginary.len()];
    device.download(real, &mut re)?;
    device.download(imaginary, &mut im)?;
    re.truncate(len);
    im.truncate(len);
    Ok(NufftGridSnapshot { re, im })
}
