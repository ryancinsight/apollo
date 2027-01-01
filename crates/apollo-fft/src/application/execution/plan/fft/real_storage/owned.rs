//! Owned full inverses for spectra outside the real-split route.
//!
//! An immutable spectrum cannot serve as mutable FFT storage. Copy exactly
//! its logical elements once into a worker-local Mnemosyne lease. Leto
//! applies the input strides and offset during assignment. The plan then
//! sees a dense, zero-offset view and performs its usual normalization.
//! Only the real result escapes. A backing clone could instead copy unrelated
//! storage or retain a non-contiguous layout rejected by the line kernel.

use super::{FftPlan1D, MixedRadixScalar, PlanScratch, RealFftData};
use crate::application::execution::kernel::mixed_radix::scalar::plan_scratch::with_view_staging;
use eunomia::Complex;
use leto::{Array, ArrayView, ArrayViewMut, Layout, VecStorage};

#[inline]
fn execute<T: RealFftData, const N: usize>(
    input: ArrayView<'_, Complex<T::PlanScalar>, N>,
    scratch: &mut [Complex<T::PlanScalar>],
    inverse: impl FnOnce(ArrayViewMut<'_, Complex<T::PlanScalar>, N>),
) -> Vec<T> {
    let layout = Layout::c_contiguous(input.shape()).expect("validated plan shape");
    let mut bins = ArrayViewMut::new(layout, scratch);
    bins.assign(&input);
    inverse(bins);
    scratch.iter().copied().map(T::from_spectrum).collect()
}

/// The scalar pool gives nested Stockham work its own depth slot.
#[inline]
pub(super) fn line<T: RealFftData>(
    plan: &FftPlan1D<T::PlanScalar>,
    input: ArrayView<'_, Complex<T::PlanScalar>, 1>,
) -> Vec<T> {
    assert_eq!(plan.len(), input.size(), "complex inverse length mismatch");
    T::PlanScalar::with_scratch(plan.len(), |scratch| {
        execute::<T, 1>(input, scratch, |mut bins| {
            plan.inverse_complex_slice_inplace(bins.as_mut_slice().expect("packed line"))
        })
    })
}

/// The rank-specific staging role is disjoint from axis transpose scratch.
#[inline]
pub(super) fn field<T: RealFftData, const N: usize>(
    shape: [usize; N],
    input: ArrayView<'_, Complex<T::PlanScalar>, N>,
    inverse: impl FnOnce(ArrayViewMut<'_, Complex<T::PlanScalar>, N>),
) -> Array<T, VecStorage<T>, N>
where
    Complex<T::PlanScalar>: PlanScratch,
{
    assert_eq!(shape, input.shape(), "complex inverse shape mismatch");
    let result = with_view_staging::<_, N, _>(input.size(), |scratch| {
        execute::<T, N>(input, scratch, inverse)
    });
    Array::from_shape_vec(shape, result).expect("one real element per logical bin")
}
