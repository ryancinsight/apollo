//! Typed dense-FFT kernel interface shared by accelerator dialects.

use eunomia::{Pod, Zeroable};

/// Threads launched in one accelerator workgroup.
pub(crate) const WORKGROUP_SIZE: u32 = 256;

/// Per-dispatch radix FFT values shared by all kernel dialects.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct FftParams {
    pub(crate) n: u32,
    pub(crate) stage: u32,
    pub(crate) inverse: u32,
    pub(crate) batch_count: u32,
    pub(crate) root_half: u32,
    pub(crate) scale_index: u32,
    pub(crate) padding: [u32; 2],
}

const _: () = assert!(core::mem::size_of::<FftParams>() == 32);
