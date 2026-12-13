//! WGSL kernel interfaces for the local gridding entry points.
//!
//! One zero-sized [`Local`] descriptor per entry point and rank selects the
//! shader source, binding layout and entry name at compile time.

use super::plan::Parameters;
use eunomia::Complex32;
use hephaestus_core::{GroupedBindingDecl, GroupedKernelInterface, GroupedKernelSource, Wgsl};
use std::{borrow::Cow, marker::PhantomData};

/// A local gridding shader entry point.
pub(super) trait Operation {
    const ENTRY: &'static str;
}

/// Per-sample, per-axis Kaiser--Bessel weight preparation.
pub(super) struct Prepare;
/// One-thread-per-cell spreading for sparse occupancy.
pub(super) struct Spread;
/// Workgroup-cooperative spreading for crowded cells.
pub(super) struct Cooperative;
/// Uniform-grid to sample interpolation.
pub(super) struct Interpolate;

impl Operation for Prepare {
    const ENTRY: &'static str = "prepare_weights";
}
impl Operation for Cooperative {
    const ENTRY: &'static str = "cooperative";
}
impl Operation for Spread {
    const ENTRY: &'static str = "spread";
}
impl Operation for Interpolate {
    const ENTRY: &'static str = "interpolate";
}

/// Kernel descriptor for operation `O` over a rank-`R` grid.
pub(super) struct Local<O, const R: usize>(pub(super) PhantomData<O>);

const STORAGE: &[GroupedBindingDecl] = &[
    GroupedBindingDecl::read_only::<u32>(0, 0),
    GroupedBindingDecl::read_write::<Complex32>(0, 1),
    GroupedBindingDecl::read_write::<f32>(0, 2),
    GroupedBindingDecl::read_write::<f32>(0, 3),
    GroupedBindingDecl::read_write::<f32>(0, 4),
    GroupedBindingDecl::read_write::<f32>(0, 5),
    GroupedBindingDecl::read_write::<f32>(0, 6),
];

impl<O: Operation, const R: usize> GroupedKernelInterface for Local<O, R> {
    type Params = Parameters;
    const LABEL: &'static str = if R == 1 {
        "apollo-nufft-local-1d"
    } else {
        "apollo-nufft-local-3d"
    };
    const BINDINGS: &'static [GroupedBindingDecl] = STORAGE.split_at(4 + R).0;
    const PARAM_GROUP: u32 = 1;
    const PARAM_BINDING: u32 = 0;
    const WORKGROUP: [u32; 3] = [super::super::descriptors::WORKGROUP_SIZE, 1, 1];
}

impl<O: Operation, const R: usize> GroupedKernelSource<Wgsl> for Local<O, R> {
    const ENTRY: &'static str = O::ENTRY;
    fn source(&self) -> Cow<'static, str> {
        Cow::Borrowed(if R == 1 {
            concat!(
                include_str!("../../shaders/local.wgsl"),
                include_str!("../../shaders/local_1d.wgsl")
            )
        } else {
            concat!(
                include_str!("../../shaders/local.wgsl"),
                include_str!("../../shaders/local_3d.wgsl")
            )
        })
    }
}
