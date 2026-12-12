//! Typed kernel descriptors and parameter layouts for NUFFT dispatch.

use core::{marker::PhantomData, mem};
use std::borrow::Cow;

use eunomia::{Complex32, Pod, Zeroable};
use hephaestus_core::{
    BindingDecl, GroupedBindingDecl, GroupedKernelInterface, GroupedKernelSource, KernelInterface,
    KernelSource, Wgsl,
};

pub(crate) const WORKGROUP_SIZE: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct Position3Pod {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) z: f32,
    pub(crate) padding: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct NufftParams {
    pub(crate) n0: u32,
    pub(crate) n1: u32,
    pub(crate) n2: u32,
    pub(crate) sample_count: u32,
    pub(crate) l0: f32,
    pub(crate) l1: f32,
    pub(crate) l2: f32,
    pub(crate) padding: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct ModeParams {
    pub(crate) shape: [u32; 3],
    pub(crate) oversampled: [u32; 3],
    padding: [u32; 2],
}

impl ModeParams {
    // FastConfiguration validates all six dimensions against the shader index type.
    pub(crate) fn new(shape: [usize; 3], oversampled: [usize; 3]) -> Self {
        Self {
            shape: shape.map(|n| n as u32),
            oversampled: oversampled.map(|n| n as u32),
            padding: [0; 2],
        }
    }
}

const _: () = assert!(mem::size_of::<Position3Pod>() == 16);
const _: () = assert!(mem::size_of::<NufftParams>() == 32);
const _: () = assert!(mem::size_of::<ModeParams>() == 32);

pub(crate) trait DirectOperation {
    const LABEL: &'static str;
    const ENTRY: &'static str;
}

pub(crate) struct Type1One;
pub(crate) struct Type2One;
pub(crate) struct Type1Three;
pub(crate) struct Type2Three;

impl DirectOperation for Type1One {
    const LABEL: &'static str = "apollo-nufft-direct-type1-1d";
    const ENTRY: &'static str = "nufft_type1_1d";
}
impl DirectOperation for Type2One {
    const LABEL: &'static str = "apollo-nufft-direct-type2-1d";
    const ENTRY: &'static str = "nufft_type2_1d";
}
impl DirectOperation for Type1Three {
    const LABEL: &'static str = "apollo-nufft-direct-type1-3d";
    const ENTRY: &'static str = "nufft_type1_3d";
}
impl DirectOperation for Type2Three {
    const LABEL: &'static str = "apollo-nufft-direct-type2-3d";
    const ENTRY: &'static str = "nufft_type2_3d";
}

pub(crate) struct DirectKernel<O>(PhantomData<O>);

impl<O> DirectKernel<O> {
    pub(crate) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<O: DirectOperation> KernelInterface for DirectKernel<O> {
    type Params = NufftParams;
    const LABEL: &'static str = O::LABEL;
    const BINDINGS: &'static [BindingDecl] = &[
        BindingDecl::read_only::<Position3Pod>(),
        BindingDecl::read_only::<Complex32>(),
        BindingDecl::read_write::<Complex32>(),
    ];
    const WORKGROUP: [u32; 3] = [WORKGROUP_SIZE, 1, 1];
}

impl<O: DirectOperation> KernelSource<Wgsl> for DirectKernel<O> {
    const ENTRY: &'static str = O::ENTRY;

    fn source(&self) -> Cow<'static, str> {
        Cow::Borrowed(include_str!("../shaders/nufft.wgsl"))
    }
}

pub(super) trait ModeOperation {
    const ENTRY: &'static str;
}

pub(super) struct Extract;
pub(super) struct Load;

impl ModeOperation for Extract {
    const ENTRY: &'static str = "extract";
}
impl ModeOperation for Load {
    const ENTRY: &'static str = "load_modes";
}

pub(super) struct ModeKernel<O, const R: usize>(pub(super) PhantomData<O>);

impl<O: ModeOperation, const R: usize> GroupedKernelInterface for ModeKernel<O, R> {
    type Params = ModeParams;
    const LABEL: &'static str = if R == 1 {
        "apollo-nufft-modes-1d"
    } else {
        "apollo-nufft-modes-3d"
    };
    const BINDINGS: &'static [GroupedBindingDecl] = &[
        GroupedBindingDecl::read_only::<f32>(0, 0),
        GroupedBindingDecl::read_only::<Complex32>(0, 1),
        GroupedBindingDecl::read_write::<f32>(0, 2),
        GroupedBindingDecl::read_write::<f32>(0, 3),
        GroupedBindingDecl::read_write::<Complex32>(0, 4),
    ];
    const PARAM_GROUP: u32 = 1;
    const PARAM_BINDING: u32 = 0;
    const WORKGROUP: [u32; 3] = [WORKGROUP_SIZE, 1, 1];
}

impl<O: ModeOperation, const R: usize> GroupedKernelSource<Wgsl> for ModeKernel<O, R> {
    const ENTRY: &'static str = O::ENTRY;
    fn source(&self) -> Cow<'static, str> {
        Cow::Borrowed(if R == 1 {
            concat!(
                include_str!("../shaders/modes.wgsl"),
                include_str!("../shaders/nufft_fast_1d.wgsl")
            )
        } else {
            concat!(
                include_str!("../shaders/modes.wgsl"),
                include_str!("../shaders/nufft_fast_3d.wgsl")
            )
        })
    }
}
