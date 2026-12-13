//! Sample-capacity validation against the device dispatch limit.

use super::super::descriptors::WORKGROUP_SIZE;
use crate::NufftWgpuResult;
use hephaestus_wgpu::WgpuDevice;

/// Clamp `requested` to at least one sample and reject capacities whose
/// one-thread-per-sample dispatch would exceed the device's workgroup limit.
pub(crate) fn sample_capacity(device: &WgpuDevice, requested: usize) -> NufftWgpuResult<usize> {
    let limits = device.limits();
    let capacity = requested.max(1);
    if capacity.div_ceil(WORKGROUP_SIZE as usize)
        > limits.max_compute_workgroups_per_dimension as usize
    {
        return Err(crate::NufftWgpuError::InvalidPlan {
            message: "sample capacity exceeds WGPU dispatch limit",
        });
    }
    Ok(capacity)
}
