mod construction;
use crate::application::execution::kernel::components::base128::instance_major::{
    Plan64, State128, State256, State512, State64,
};
use crate::application::execution::kernel::mixed_radix::MixedRadixScalar;
use crate::domain::metadata::route::RouteAdvisory;
use crate::domain::metadata::shape::Shape1D;
use eunomia::Complex;
use leto::Array1;
use leto::ArrayViewMut1;
use std::sync::Arc;

use super::executors::runtime_tiny_direct_dispatch;
use crate::application::execution::kernel::components::bluestein::BluesteinState;
use crate::application::execution::kernel::components::column_route::State180;
use crate::application::execution::kernel::components::four_step::FourStepState;
use crate::application::execution::kernel::components::good_thomas::PfaState;
use crate::application::execution::kernel::components::rader::RaderState;
use crate::application::execution::kernel::components::radix_composite::CompositeState;
use crate::application::execution::kernel::mixed_radix::scalar::plan_scratch::PlanScratch;
use crate::application::execution::plan::fft::layout::with_c_order_view;

/// Reusable 1D FFT plan generic over `MixedRadixScalar`.
pub struct FftPlan1D<F: MixedRadixScalar> {
    pub(crate) n: usize,
    #[cfg(test)]
    pub(crate) strategy: super::strategy::PlanStrategy<F>,
    /// Efficiency class of the selected route, recorded at construction
    /// for [`route_advisory`](Self::route_advisory).
    pub(crate) route_advisory: RouteAdvisory,

    // Cached variables to completely bypass enum matching in the hot path:
    pub(crate) n1: usize,
    pub(crate) n2: usize,
    /// Permutation tables retained by a reusable Good-Thomas route.
    pub(crate) pfa: Option<Arc<PfaState<F>>>,
    /// Stage tables retained by a reusable composite radix route.
    pub(crate) composite: Option<Arc<CompositeState<F>>>,
    /// Permutation and convolution tables retained by a reusable Rader route.
    pub(crate) rader: Option<Arc<RaderState<F>>>,
    /// Complete forward table for Stockham or a split base route above 128.
    pub(crate) twiddle_fwd: Option<Arc<[F::Complex]>>,
    /// Inverse table, built on the first inverse execution rather than at
    /// construction: the retained-footprint attribution measured the eager
    /// inverse build as a full 16n retained per plan size that forward-only
    /// consumers never touch (`gap_audit.md#retained-attribution`).
    pub(crate) twiddle_inv: std::sync::OnceLock<Arc<[F::Complex]>>,
    /// Split twiddle table for the real transform of length `2n` that uses
    /// this plan as its half, built on the first real-split execution rather
    /// than at construction (the same lazy pattern as `twiddle_inv`):
    /// complex-only consumers never touch it, and the 1-D real split
    /// otherwise regenerates its untangle twiddles by a restarted recurrence
    /// on every call.
    pub(crate) split_twiddles: std::sync::OnceLock<Arc<[F::Complex]>>,
    pub(crate) base128: Option<Arc<State128<F>>>,
    /// The 256-point two-pass base (ADR 0061), built at n = 256 in place of
    /// the split state where its width runs, as four blocks under the
    /// radix-4 sink at n = 1024, as eight blocks under a radix-8 pass
    /// ahead of them at n = 2048, under the chain of two such passes at
    /// n = 8192 and 16384 at either width, under the chain of three at
    /// n = 131072 at four lanes.
    pub(crate) base256: Option<Arc<State256<F>>>,
    /// The 512-point single-pass base (sixteen rows of thirty-two), built
    /// at n = 512 at either native width, as eight blocks under a radix-8
    /// pass ahead of them at n = 4096, under the chain of two at
    /// n = 32768, and under the chain of three at n = 262144 at four lanes
    /// (ADR 0061).
    pub(crate) base512: Option<Arc<State512<F>>>,
    pub(crate) base64: Option<Arc<State64<F>>>,
    /// The 180 column route (ADR 0062): five register-resident 36-point
    /// transforms under a radix-5 column pass, built where the vector frame
    /// holds four complexes a register.
    pub(crate) column180: Option<Arc<State180<F>>>,
    /// The chirp-z tables for a length every shaped route declines.
    pub(crate) bluestein: Option<Arc<BluesteinState<F>>>,
    /// Tables retained by a reusable four-step route: present at every
    /// length the multi-dimensional lane gate admits, whether or not this
    /// plan's own strategy executes through it, so borrowed lane passes
    /// share one warm owner instead of rebuilding per execution.
    pub(crate) four_step: Option<Arc<FourStepState<F>>>,

    // Function pointers for execution routing, selected at construction for
    // this length on this host. The framed small power-of-two executors carry
    // `#[target_feature]`, so the pointer type is `unsafe fn` and each call
    // site discharges the contract the selection established.
    pub(crate) forward_impl: unsafe fn(&Self, &mut [F::Complex]),
    pub(crate) inverse_impl: unsafe fn(&Self, &mut [F::Complex]),
    pub(crate) inverse_unnorm_impl: unsafe fn(&Self, &mut [F::Complex]),
}

impl<F: MixedRadixScalar> Clone for FftPlan1D<F> {
    fn clone(&self) -> Self {
        Self {
            n: self.n,
            #[cfg(test)]
            strategy: self.strategy.clone(),
            route_advisory: self.route_advisory,
            n1: self.n1,
            n2: self.n2,
            pfa: self.pfa.clone(),
            composite: self.composite.clone(),
            rader: self.rader.clone(),
            twiddle_fwd: self.twiddle_fwd.clone(),
            twiddle_inv: self.twiddle_inv.clone(),
            split_twiddles: self.split_twiddles.clone(),
            base128: self.base128.clone(),
            base256: self.base256.clone(),
            base512: self.base512.clone(),
            base64: self.base64.clone(),
            column180: self.column180.clone(),
            bluestein: self.bluestein.clone(),
            four_step: self.four_step.clone(),
            // `OnceLock: Clone` clones the initialized state, so a clone of a
            // plan that has run an inverse keeps the table handle.
            forward_impl: self.forward_impl,
            inverse_impl: self.inverse_impl,
            inverse_unnorm_impl: self.inverse_unnorm_impl,
        }
    }
}

impl<F: MixedRadixScalar> std::fmt::Debug for FftPlan1D<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FftPlan1D").field("n", &self.n).finish()
    }
}

impl<F: MixedRadixScalar<Complex = Complex<F>>> FftPlan1D<F> {
    /// Inverse twiddle table, built through the global cache on first use.
    ///
    /// The first inverse execution on a plan pays one cache acquisition (a
    /// build on the process-wide first touch of `(n, inverse)`, a map hit and
    /// `Arc` clone thereafter); every later call reads the initialized
    /// `OnceLock` with no synchronization beyond its acquire load.
    #[inline]
    /// The forward stage-major table of the power-of-two routes that run
    /// on one: built exactly when no base route is selected, so a plan
    /// dispatched to those executors without it is a routing defect, never
    /// a transform to skip (the 2^19 case of 2026-09-15 ran the generic
    /// executor with a base state and read as a transform 14x faster than
    /// RustFFT).
    pub(super) fn forward_twiddles(&self) -> &[F::Complex] {
        self.twiddle_fwd
            .as_deref()
            .expect("invariant: a power-of-two plan without a base route owns its forward table")
    }

    pub(crate) fn inverse_twiddles(&self) -> &Arc<[F::Complex]> {
        self.twiddle_inv
            .get_or_init(|| F::cached_twiddle_inv(self.n))
    }

    #[inline]
    pub(super) fn base64_forward_plan(&self) -> &Plan64<F> {
        self.base64
            .as_ref()
            .expect("invariant: the base-64 route is selected only when built")
            .forward()
    }

    pub(super) fn base64_inverse_plan(&self) -> &Plan64<F> {
        self.base64
            .as_ref()
            .expect("invariant: the base-64 route is selected only when built")
            .inverse()
    }

    /// The base-256 route's plan state: both directions' plans and sink
    /// tables.
    #[inline]
    pub(super) fn base256_state(&self) -> &State256<F> {
        self.base256
            .as_deref()
            .expect("invariant: the base-256 executor requires its plan state")
    }

    /// The base-512 route's plan state: both directions' plans and sink
    /// tables.
    #[inline]
    pub(super) fn base512_state(&self) -> &State512<F> {
        self.base512
            .as_deref()
            .expect("invariant: the base-512 executor requires its plan state")
    }

    /// The base-128 route's state: both directions' plans in the shape
    /// the plan width selected.
    #[inline]
    pub(super) fn base128_state(&self) -> &State128<F> {
        self.base128
            .as_deref()
            .expect("invariant: base-128 executor requires its plan state")
    }

    pub(super) fn bluestein_state(&self) -> &BluesteinState<F> {
        self.bluestein
            .as_deref()
            .expect("invariant: the Bluestein executor requires its plan state")
    }

    pub(super) fn composite_state(&self) -> &CompositeState<F> {
        self.composite
            .as_deref()
            .expect("invariant: a composite executor requires its plan state")
    }

    pub(super) fn pfa_state(&self) -> &PfaState<F> {
        self.pfa
            .as_deref()
            .expect("invariant: a Good-Thomas executor requires its plan state")
    }

    pub(super) fn rader_state(&self) -> &RaderState<F> {
        self.rader
            .as_deref()
            .expect("invariant: a Rader executor requires its plan state")
    }

    pub(super) fn column180_state(&self) -> &State180<F> {
        self.column180
            .as_deref()
            .expect("invariant: the 180 executor requires its plan state")
    }

    /// Return the plan length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.n
    }

    /// The efficiency class of the route this plan selected.
    ///
    /// Every length produces a correct transform; the classes differ in
    /// the constant factor of their `O(n log n)` cost. A caller that
    /// cares about per-length cost can inspect this to warn (or choose a
    /// neighbouring length) when a plan lands on
    /// [`RouteAdvisory::General`]. See
    /// [`crate::domain::metadata::route`] for the class definitions.
    #[must_use]
    pub fn route_advisory(&self) -> RouteAdvisory {
        self.route_advisory
    }

    /// The split twiddle table for a real transform of length `2 * self.n`
    /// served by this plan as the half-length transform: the `W_{2n}^k` the
    /// real split's untangle consumes, each evaluated directly and retained
    /// across calls, so the transcendental evaluations happen once per plan
    /// rather than once per split (the 2-D and 3-D plans retain the same
    /// table for their lanes).
    pub(crate) fn split_twiddles(&self) -> &[F::Complex] {
        self.split_twiddles.get_or_init(|| {
            crate::application::execution::kernel::real_fft::split_twiddle_table::<F>(2 * self.n)
                .into()
        })
    }

    /// Return whether the plan length is zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Return the validated shape owned by this plan.
    #[must_use]
    pub fn shape(&self) -> Shape1D {
        Shape1D::new(self.n).expect("invariant: the plan was built from a validated shape")
    }

    /// Forward transform of a complex signal in-place.
    pub fn forward_complex_inplace(&self, data: &mut Array1<F::Complex>) {
        self.forward_complex_slice_inplace(data.as_slice_mut().expect("Array must be contiguous"));
    }

    /// Inverse transform of a complex signal in-place with normalization.
    pub fn inverse_complex_inplace(&self, data: &mut Array1<F::Complex>) {
        self.inverse_complex_slice_inplace(data.as_slice_mut().expect("Array must be contiguous"));
    }

    /// Inverse transform of a complex signal in-place without normalization.
    pub fn inverse_complex_unnorm_inplace(&self, data: &mut Array1<F::Complex>) {
        self.inverse_complex_slice_unnorm_inplace(
            data.as_slice_mut().expect("Array must be contiguous"),
        );
    }

    /// Forward transform of a complex Leto view in-place.
    ///
    /// Any valid layout is accepted: a C-dense view transforms in place and a
    /// strided view is staged through thread-local scratch and written back
    /// in its logical order, as the 2-D and 3-D plans do.
    ///
    /// # Panics
    ///
    /// Panics if the view length differs from the plan length.
    pub fn forward_complex_leto_inplace(&self, data: ArrayViewMut1<'_, F::Complex>)
    where
        F::Complex: PlanScratch,
    {
        with_c_order_view(data, |mut view| {
            self.forward_complex_slice_inplace(
                view.as_mut_slice()
                    .expect("invariant: a C-order view over its dense block is a slice"),
            );
        });
    }

    /// Inverse transform of a complex Leto view in-place with normalization.
    ///
    /// Any valid layout is accepted: a C-dense view transforms in place and a
    /// strided view is staged through thread-local scratch and written back
    /// in its logical order, as the 2-D and 3-D plans do.
    ///
    /// # Panics
    ///
    /// Panics if the view length differs from the plan length.
    pub fn inverse_complex_leto_inplace(&self, data: ArrayViewMut1<'_, F::Complex>)
    where
        F::Complex: PlanScratch,
    {
        with_c_order_view(data, |mut view| {
            self.inverse_complex_slice_inplace(
                view.as_mut_slice()
                    .expect("invariant: a C-order view over its dense block is a slice"),
            );
        });
    }

    /// Inverse transform of a complex Leto view in-place without normalization.
    ///
    /// Any valid layout is accepted: a C-dense view transforms in place and a
    /// strided view is staged through thread-local scratch and written back
    /// in its logical order, as the 2-D and 3-D plans do.
    ///
    /// # Panics
    ///
    /// Panics if the view length differs from the plan length.
    pub fn inverse_complex_leto_unnorm_inplace(&self, data: ArrayViewMut1<'_, F::Complex>)
    where
        F::Complex: PlanScratch,
    {
        with_c_order_view(data, |mut view| {
            self.inverse_complex_slice_unnorm_inplace(
                view.as_mut_slice()
                    .expect("invariant: a C-order view over its dense block is a slice"),
            );
        });
    }

    /// Reject slices whose length differs from the plan length.
    ///
    /// Dispatch selects length-specialized kernels from `self.n` alone; the
    /// tiny and small power-of-two kernels index `self.n` elements unchecked,
    /// so a mismatched slice must never reach them. Mirrors the static plan's
    /// entry assertion in [`super::executors::static_fft_dispatch`].
    #[inline]
    #[track_caller]
    fn assert_plan_length(&self, len: usize) {
        assert_eq!(len, self.n, "FFT plan length mismatch");
    }

    /// Forward transform of a complex slice in-place.
    ///
    /// # Panics
    ///
    /// Panics if `slice.len()` differs from the plan length.
    #[inline]
    #[track_caller]
    pub fn forward_complex_slice_inplace(&self, slice: &mut [F::Complex]) {
        self.assert_plan_length(slice.len());
        if runtime_tiny_direct_dispatch::<F, false, false>(self.n, slice) {
            return;
        }
        // SAFETY: `assert_plan_length` established `slice.len() == self.n`, and
        // the executor was selected at construction for this length on this
        // host's detected feature set, which is the whole of its contract.
        unsafe { (self.forward_impl)(self, slice) };
    }

    /// Inverse transform of a complex slice in-place with normalization.
    ///
    /// # Panics
    ///
    /// Panics if `slice.len()` differs from the plan length.
    #[inline]
    #[track_caller]
    pub fn inverse_complex_slice_inplace(&self, slice: &mut [F::Complex]) {
        self.assert_plan_length(slice.len());
        if runtime_tiny_direct_dispatch::<F, true, true>(self.n, slice) {
            return;
        }
        // SAFETY: `assert_plan_length` established `slice.len() == self.n`, and
        // the executor was selected at construction for this length on this
        // host's detected feature set, which is the whole of its contract.
        unsafe { (self.inverse_impl)(self, slice) };
    }

    /// Inverse transform of a complex slice in-place without normalization.
    ///
    /// # Panics
    ///
    /// Panics if `slice.len()` differs from the plan length.
    #[inline]
    #[track_caller]
    pub fn inverse_complex_slice_unnorm_inplace(&self, slice: &mut [F::Complex]) {
        self.assert_plan_length(slice.len());
        if runtime_tiny_direct_dispatch::<F, true, false>(self.n, slice) {
            return;
        }
        // SAFETY: `assert_plan_length` established `slice.len() == self.n`, and
        // the executor was selected at construction for this length on this
        // host's detected feature set, which is the whole of its contract.
        unsafe { (self.inverse_unnorm_impl)(self, slice) };
    }

    /// Forward transform of a complex signal (allocating).
    #[must_use]
    pub fn forward_complex(&self, input: &Array1<F::Complex>) -> Array1<F::Complex> {
        let mut output = input.clone();
        self.forward_complex_inplace(&mut output);
        output
    }

    /// Inverse transform of a complex signal (allocating).
    #[must_use]
    pub fn inverse_complex(&self, input: &Array1<F::Complex>) -> Array1<F::Complex> {
        let mut output = input.clone();
        self.inverse_complex_inplace(&mut output);
        output
    }
}
