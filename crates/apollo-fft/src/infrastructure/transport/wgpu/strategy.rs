//! Dense-FFT axis strategies and prepared Bluestein data.

use hephaestus_wgpu::WgpuBuffer;

use super::super::fft::stages::RadixStages;

use super::kernel::ChirpParams;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AxisStrategy {
    Identity,
    FusedRadix2,
    StagedRadix2,
    ChirpZ { n: usize, m: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    pub(crate) const fn len(self, dimensions: [usize; 3]) -> usize {
        match self {
            Self::X => dimensions[0],
            Self::Y => dimensions[1],
            Self::Z => dimensions[2],
        }
    }

    pub(crate) fn batch_count(self, dimensions: [usize; 3]) -> Option<usize> {
        match self {
            Self::X => dimensions[1].checked_mul(dimensions[2]),
            Self::Y => dimensions[0].checked_mul(dimensions[2]),
            Self::Z => dimensions[0].checked_mul(dimensions[1]),
        }
    }

    pub(crate) const fn shader_index(self) -> u32 {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }
}

pub(super) fn fused_grid(batch: u32, max_per_axis: u32) -> [u32; 2] {
    let x = batch.min(max_per_axis);
    [x, batch.div_ceil(x)]
}

pub(crate) struct ChirpData<T> {
    pub(crate) real_kernel: WgpuBuffer<T>,
    pub(crate) imaginary_kernel: WgpuBuffer<T>,
    pub(crate) direct_real: WgpuBuffer<T>,
    pub(crate) direct_imaginary: WgpuBuffer<T>,
    pub(crate) params: ChirpParams,
    pub(crate) forward_radix: RadixStages,
    pub(crate) inverse_radix: RadixStages,
}
