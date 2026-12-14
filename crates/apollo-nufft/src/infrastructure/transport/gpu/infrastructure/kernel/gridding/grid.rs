//! Resident per-plan local gridding state: the coordinate plan, its uploaded
//! metadata, and the four bound dispatches that consume it.

use super::super::{descriptors::WORKGROUP_SIZE, fast_support::grid};
use super::interface::{Cooperative, Interpolate, Local, Prepare, Spread};
use super::plan::Plan;
use crate::NufftWgpuResult;
use eunomia::Complex32;
use hephaestus_core::{ComputeDevice, GroupedBinding, GroupedKernelDevice};
use hephaestus_wgpu::{WgpuBoundGroupedDispatch, WgpuBuffer, WgpuDevice, WgpuGroupedSequence};
use std::marker::PhantomData;

#[derive(Debug)]
pub(crate) struct LocalGrid<P, const R: usize> {
    pub(super) plan: Plan<P, R>,
    #[cfg(test)]
    pub(super) uploads: usize,
    metadata: WgpuBuffer<u32>,
    prepare: WgpuBoundGroupedDispatch<Local<Prepare, R>>,
    cooperative: WgpuBoundGroupedDispatch<Local<Cooperative, R>>,
    spread: WgpuBoundGroupedDispatch<Local<Spread, R>>,
    interpolate: WgpuBoundGroupedDispatch<Local<Interpolate, R>>,
}

pub(crate) struct Geometry<const R: usize> {
    pub(crate) shape: [usize; R],
    pub(crate) periods: [f64; R],
    pub(crate) width: usize,
    pub(crate) beta: f32,
    pub(crate) normalizer: f32,
}

impl<P: Copy + PartialEq, const R: usize> LocalGrid<P, R> {
    pub(crate) fn new(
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

    pub(crate) fn update(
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
        if plan.peak >= WORKGROUP_SIZE {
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

    pub(crate) fn spread(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
    ) -> hephaestus_core::Result<()> {
        self.ensure_weights(sequence)?;
        if self.plan.peak >= WORKGROUP_SIZE {
            self.cooperative.encode_in_sequence(sequence)
        } else {
            self.spread.encode_in_sequence(sequence)
        }
    }

    pub(crate) fn interpolate(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
    ) -> hephaestus_core::Result<()> {
        self.ensure_weights(sequence)?;
        self.interpolate.encode_in_sequence(sequence)
    }

    pub(crate) fn submitted(&mut self) {
        self.plan.valid = true;
    }
}
