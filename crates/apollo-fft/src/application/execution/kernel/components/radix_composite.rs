use eunomia::Complex;

mod adaptive;
pub(crate) mod arity;
mod cache;
mod core;
mod flat_pass;
mod state;

use crate::application::execution::kernel::components::winograd::ShortWinogradScalar;
use crate::application::execution::kernel::radix_stage::normalize_scalar;
use crate::application::execution::kernel::tuning::RADIX_PARALLEL_CHUNK_THRESHOLD;
pub(crate) use cache::{CompositeCache, CompositeTables};
pub(crate) use state::CompositeState;

pub(crate) fn release_thread_local_scratch() {
    cache::release_thread_local_scratch();
    adaptive::release_thread_local_scratch();
}

#[cfg(test)]
pub(crate) fn thread_local_scratch_capacity() -> usize {
    cache::thread_local_scratch_capacity() + adaptive::thread_local_scratch_capacity()
}

/// Execute a fused multi-stage Stockham composite pass over all output groups.
///
/// Each output group is `prev_len * r_total` elements. `P` controls
/// whether groups run sequentially or through Moirai's work-stealing scheduler.
/// `composite_fused_adaptive` handles the per-group multi-stage recursion using
/// the thread-local bump arena.
#[inline]
pub(super) fn stockham_stage_fused_adaptive<P, F, const INVERSE: bool>(
    src: &[Complex<F>],
    dst: &mut [Complex<F>],
    prev_len: usize,
    radices: &[usize],
    twiddles: &[&[Complex<F>]],
    pointwise_spectrum: Option<&[Complex<F>]>,
) where
    P: moirai::ExecutionPolicy,
    F: CompositeCache + ShortWinogradScalar,
{
    let r_total: usize = radices.iter().product();
    let stage_len = prev_len * r_total;
    let groups = src.len() / stage_len;
    moirai::for_each_chunk_mut_enumerated_with::<P, _, _>(dst, stage_len, |b, dst_block| {
        let pw = pointwise_spectrum.map(|ps| &ps[b * stage_len..(b + 1) * stage_len]);
        adaptive::composite_fused_adaptive::<F, INVERSE>(
            src, dst_block, prev_len, b, groups, radices, twiddles, pw,
        );
    });
}

pub fn forward_inplace_with_radices<F: CompositeCache + ShortWinogradScalar + 'static>(
    data: &mut [Complex<F>],
    radices: &[usize],
) {
    let tables = F::cached_tables::<false>(radices);
    forward_inplace_with_tables(data, radices, &tables);
}

/// Test seam for the bit-parity probe: the forward composite with the flat
/// path forced onto hermes' portable scalar backend, so composite sizes
/// get the same scalar-vs-SIMD divergence measurement the Stockham probe
/// gives power-of-two sizes. Only the flat branch (`n <= FUSE_THRESHOLD`)
/// has a backend to force; larger transforms run the scalar adaptive code
/// on every path and route to the ordinary core. Runs sequentially so the
/// only difference from [`forward_inplace_with_radices`] is the backend
/// arithmetic.
#[cfg(test)]
pub(crate) fn forward_inplace_with_radices_forced_scalar<F>(
    data: &mut [Complex<F>],
    radices: &[usize],
) where
    F: CompositeCache + ShortWinogradScalar + 'static,
    hermes_simd::Scalar: hermes_simd::SimdKernel<F>,
{
    use crate::application::execution::kernel::tuning::FUSE_THRESHOLD;
    let tables = F::cached_tables::<false>(radices);
    if data.len() <= FUSE_THRESHOLD {
        core::composite_flat_forced_scalar::<F, false>(data, radices, &tables, None);
    } else {
        core::composite_core_with_radices::<moirai::Sequential, F, false>(
            data, radices, &tables, None,
        );
    }
}

pub(crate) fn forward_inplace_with_tables<F: CompositeCache + ShortWinogradScalar + 'static>(
    data: &mut [Complex<F>],
    radices: &[usize],
    tables: &CompositeTables<Complex<F>>,
) {
    core::composite_core_with_radices::<
        moirai::AdaptiveWithThreshold<RADIX_PARALLEL_CHUNK_THRESHOLD>,
        F,
        false,
    >(data, radices, tables, None);
}

#[inline]
pub fn forward_inplace_with_pointwise<F: CompositeCache + ShortWinogradScalar + 'static>(
    data: &mut [Complex<F>],
    radices: &[usize],
    pointwise_spectrum: &[Complex<F>],
) {
    let tables = F::cached_tables::<false>(radices);
    core::composite_core_with_radices::<
        moirai::AdaptiveWithThreshold<RADIX_PARALLEL_CHUNK_THRESHOLD>,
        F,
        false,
    >(data, radices, &tables, Some(pointwise_spectrum));
}

#[inline]
pub fn inverse_inplace_unnorm_with_radices<F: CompositeCache + ShortWinogradScalar + 'static>(
    data: &mut [Complex<F>],
    radices: &[usize],
) {
    let tables = F::cached_tables::<true>(radices);
    inverse_inplace_unnorm_with_tables(data, radices, &tables);
}

pub(crate) fn inverse_inplace_unnorm_with_tables<
    F: CompositeCache + ShortWinogradScalar + 'static,
>(
    data: &mut [Complex<F>],
    radices: &[usize],
    tables: &CompositeTables<Complex<F>>,
) {
    core::composite_core_with_radices::<
        moirai::AdaptiveWithThreshold<RADIX_PARALLEL_CHUNK_THRESHOLD>,
        F,
        true,
    >(data, radices, tables, None);
}

#[inline]
pub fn inverse_inplace_with_radices<F: CompositeCache + ShortWinogradScalar + 'static>(
    data: &mut [Complex<F>],
    radices: &[usize],
) {
    let tables = F::cached_tables::<true>(radices);
    inverse_inplace_with_tables(data, radices, &tables);
}

pub(crate) fn inverse_inplace_with_tables<F: CompositeCache + ShortWinogradScalar + 'static>(
    data: &mut [Complex<F>],
    radices: &[usize],
    tables: &CompositeTables<Complex<F>>,
) {
    core::composite_core_with_radices::<
        moirai::AdaptiveWithThreshold<RADIX_PARALLEL_CHUNK_THRESHOLD>,
        F,
        true,
    >(data, radices, tables, None);
    normalize_scalar(data, F::from_precise(1.0 / data.len() as f64));
}

#[cfg(test)]
mod tests;
