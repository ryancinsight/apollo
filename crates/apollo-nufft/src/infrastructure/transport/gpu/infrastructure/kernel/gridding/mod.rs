//! Reusable local gridding commands shared by both directions.
//! See [design](design.md) for the periodic support and adjoint arguments.

mod plan;
#[cfg(test)]
mod tests;

use super::fast_support::grid;
use crate::NufftWgpuResult;
use eunomia::Complex32;
use hephaestus_core::{
    ComputeDevice, GroupedBinding, GroupedBindingDecl, GroupedKernelDevice, GroupedKernelInterface,
    GroupedKernelSource, Wgsl,
};
use hephaestus_wgpu::{WgpuBoundGroupedDispatch, WgpuBuffer, WgpuDevice, WgpuGroupedSequence};
use plan::{Parameters, Plan};
use std::{borrow::Cow, marker::PhantomData};

trait Operation {
    const ENTRY: &'static str;
}

struct Prepare;
struct Spread;
struct Cooperative;
struct Interpolate;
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

struct Local<O, const R: usize>(PhantomData<O>);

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
    const WORKGROUP: [u32; 3] = [super::descriptors::WORKGROUP_SIZE, 1, 1];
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

#[derive(Debug)]
pub(super) struct LocalGrid<P, const R: usize> {
    plan: Plan<P, R>,
    #[cfg(test)]
    uploads: usize,
    metadata: WgpuBuffer<u32>,
    prepare: WgpuBoundGroupedDispatch<Local<Prepare, R>>,
    cooperative: WgpuBoundGroupedDispatch<Local<Cooperative, R>>,
    spread: WgpuBoundGroupedDispatch<Local<Spread, R>>,
    interpolate: WgpuBoundGroupedDispatch<Local<Interpolate, R>>,
}

pub(super) struct Geometry<const R: usize> {
    pub(super) shape: [usize; R],
    pub(super) periods: [f64; R],
    pub(super) width: usize,
    pub(super) beta: f32,
    pub(super) normalizer: f32,
}

impl<P: Copy + PartialEq, const R: usize> LocalGrid<P, R> {
    pub(super) fn new(
        device: &WgpuDevice,
        geometry: Geometry<R>,
        capacity: usize,
        values: &WgpuBuffer<Complex32>,
        output: &WgpuBuffer<Complex32>,
        real: &WgpuBuffer<f32>,
        imaginary: &WgpuBuffer<f32>,
    ) -> NufftWgpuResult<Self> {
        let Geometry {
            shape,
            periods,
            width,
            beta,
            normalizer,
        } = geometry;
        let limits = device.limits();
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let plan = Plan::new(shape, periods, width, beta, normalizer, capacity, limit)?;
        let metadata = device.alloc_zeroed(plan.words.len())?;
        // Allocate each axis separately so a million 12-tap samples never
        // require a single 144 MB binding on a 128 MiB device.
        let weights = shape
            .into_iter()
            .map(|m| device.alloc_zeroed::<f32>(capacity * m.min(2 * width)))
            .collect::<hephaestus_core::Result<Vec<_>>>()?;
        let mut bindings = vec![
            GroupedBinding::read(0, 0, &metadata),
            GroupedBinding::read_write(0, 1, values),
            GroupedBinding::read_write(0, 2, real),
            GroupedBinding::read_write(0, 3, imaginary),
        ];
        for (axis, buffer) in weights.iter().enumerate() {
            bindings.push(GroupedBinding::read_write(0, 4 + axis as u32, buffer));
        }
        let samples = grid(capacity)?;
        let prepare = device.bind_grouped_dispatch(
            &device.prepare_grouped(&Local::<Prepare, R>(PhantomData))?,
            &bindings,
            &plan.params,
            samples,
        )?;
        let spread = device.bind_grouped_dispatch(
            &device.prepare_grouped(&Local::<Spread, R>(PhantomData))?,
            &bindings,
            &plan.params,
            grid(shape.iter().product())?,
        )?;
        let cells = shape.iter().product::<usize>() as u32;
        let rows = cells.div_ceil(limits.max_compute_workgroups_per_dimension);
        let cooperative = device.bind_grouped_dispatch(
            &device.prepare_grouped(&Local::<Cooperative, R>(PhantomData))?,
            &bindings,
            &plan.params,
            hephaestus_core::DispatchGrid::new(cells.div_ceil(rows), rows, 1),
        )?;
        bindings[1] = GroupedBinding::read_write(0, 1, output);
        let interpolate = device.bind_grouped_dispatch(
            &device.prepare_grouped(&Local::<Interpolate, R>(PhantomData))?,
            &bindings,
            &plan.params,
            samples,
        )?;
        Ok(Self {
            plan,
            #[cfg(test)]
            uploads: 0,
            metadata,
            prepare,
            cooperative,
            spread,
            interpolate,
        })
    }

    pub(super) fn update(
        &mut self,
        device: &WgpuDevice,
        input: &[P],
        components: impl Fn(P) -> [f32; R],
    ) -> NufftWgpuResult<()> {
        let plan = &mut self.plan;
        if plan.valid && plan.positions == input {
            return Ok(());
        }
        plan.rebuild(input, components)?;
        let used = plan.params.records as usize + input.len() * (1 + 2 * R);
        device.write_sub_buffer(&self.metadata, 0, &plan.words[..used])?;
        #[cfg(test)]
        {
            self.uploads += 1;
        }
        self.prepare.update_params(device, &plan.params)?;
        if plan.peak >= super::descriptors::WORKGROUP_SIZE {
            self.cooperative.update_params(device, &plan.params)?;
        } else {
            self.spread.update_params(device, &plan.params)?;
        }
        self.interpolate.update_params(device, &plan.params)?;
        plan.positions.clear();
        plan.positions.extend_from_slice(input);
        Ok(())
    }

    fn ensure_weights(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
    ) -> hephaestus_core::Result<()> {
        if !self.plan.valid && !self.plan.positions.is_empty() {
            self.prepare.encode_in_sequence(sequence)?;
        }
        Ok(())
    }

    pub(super) fn spread(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
    ) -> hephaestus_core::Result<()> {
        self.ensure_weights(sequence)?;
        if self.plan.peak >= super::descriptors::WORKGROUP_SIZE {
            self.cooperative.encode_in_sequence(sequence)
        } else {
            self.spread.encode_in_sequence(sequence)
        }
    }

    pub(super) fn interpolate(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
    ) -> hephaestus_core::Result<()> {
        self.ensure_weights(sequence)?;
        self.interpolate.encode_in_sequence(sequence)
    }

    pub(super) fn submitted(&mut self) {
        self.plan.valid = true;
    }
}

pub(super) fn sample_capacity(device: &WgpuDevice, requested: usize) -> NufftWgpuResult<usize> {
    let limits = device.limits();
    let capacity = requested.max(1);
    if capacity.div_ceil(super::descriptors::WORKGROUP_SIZE as usize)
        > limits.max_compute_workgroups_per_dimension as usize
    {
        return Err(crate::NufftWgpuError::InvalidPlan {
            message: "sample capacity exceeds WGPU dispatch limit",
        });
    }
    Ok(capacity)
}
