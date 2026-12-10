//! CUDA C source for the shared typed radix-two FFT descriptors.

use std::borrow::Cow;

use core::marker::PhantomData;

use eunomia::Pod;
use hephaestus_core::{BindingDecl, CudaC, KernelInterface, KernelSource};

use super::super::fft::kernel::{FftParams, WORKGROUP_SIZE};

/// Dialect-independent identity of one FFT entry point.
pub(crate) trait FftEntry {
    const LABEL: &'static str;
    const ENTRY: &'static str;
}

/// Zero-sized typed descriptor for one split-complex FFT operation.
pub(crate) struct FftKernel<T, E>(PhantomData<(T, E)>);

impl<T, E> FftKernel<T, E> {
    pub(crate) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<T: Pod, E: FftEntry> KernelInterface for FftKernel<T, E> {
    type Params = FftParams;
    const LABEL: &'static str = E::LABEL;
    const BINDINGS: &'static [BindingDecl] = &[
        BindingDecl::read_write::<T>(),
        BindingDecl::read_write::<T>(),
    ];
    const WORKGROUP: [u32; 3] = [WORKGROUP_SIZE, 1, 1];
}

pub(crate) struct BitReverse;
pub(crate) struct Butterfly;
pub(crate) struct Scale;

impl FftEntry for BitReverse {
    const LABEL: &'static str = "apollo-fft-bit-reverse";
    const ENTRY: &'static str = "fft_bitrev";
}
impl FftEntry for Butterfly {
    const LABEL: &'static str = "apollo-fft-butterfly";
    const ENTRY: &'static str = "fft_forward";
}
impl FftEntry for Scale {
    const LABEL: &'static str = "apollo-fft-scale";
    const ENTRY: &'static str = "fft_scale";
}

/// Entries represented by the CUDA radix-two source.
pub(crate) trait CudaFftEntry: FftEntry {}

impl CudaFftEntry for BitReverse {}
impl CudaFftEntry for Butterfly {}
impl CudaFftEntry for Scale {}

impl<E: CudaFftEntry> KernelSource<CudaC> for FftKernel<f32, E> {
    const ENTRY: &'static str = E::ENTRY;

    fn source(&self) -> Cow<'static, str> {
        Cow::Borrowed(include_str!("shaders/fft.cu"))
    }
}
