//! Mixed-radix strategy facade.
//!
//! Routes in-place FFTs to the best available kernel for the given length:
//!
//! ## Dispatch hierarchy (f64 / f32)
//!
//! | Input length       | Kernel selected |
//! |--------------------|-----------------|
//! | Power of two < 64  | **Fixed power-of-two codelets / Stockham** — monomorphized stack-resident DFTs while they remain faster than the generic power route. |
//! | Power of two >= 64 | **Stockham autosort / four-step** — out-of-place ping-pong FFT using a thread-local scratch buffer, with square four-step retained for large even-exponent powers. |
//! | Short non-power composite | **Winograd/Good-Thomas codelets** — monomorphized stack-resident DFTs. |
//! | 2/3/5/7-smooth     | **Composite mixed-radix** — Cooley-Tukey DIT with digit-reversal. |
//! | Coprime composite  | **Good-Thomas PFA** — CRT remapping without inter-stage twiddles. |
//! | Prime              | **Rader convolution** — N-1 cyclic convolution with cached spectrum/permutation. |
//!
//! ## Dispatch hierarchy (F16)
//!
//! `Complex<F16>` is storage-only. Lengths 2, 4, 8, 16, and 32 use the
//! stack-resident f32 codelets; larger lengths are owned by the public API,
//! which resolves a cached f32 plan and uses `run_via_complex32`.
//!
//! ## Monomorphization
//!
//! All f64/f32 dispatch is driven by a single generic body in `dispatch.rs`
//! parameterized by `scalar::MixedRadixScalar`. The compiler emits fully
//! inlined, optimal machine code per precision through monomorphization.
//! `const INVERSE` and `const NORMALIZE` booleans eliminate dead branches at
//! compile time.
//!
//! ## SSOT principle
//!
//! One dispatch body serves all precision × direction × normalization
//! combinations. No algorithm body is duplicated across precision variants.

pub(crate) mod caches;
pub(crate) mod dispatch;
pub(crate) mod scalar;
#[cfg(test)]
mod tests;
pub(crate) mod traits;

pub(crate) use dispatch::*;
pub(crate) use scalar::MixedRadixScalar;

pub(crate) fn release_thread_local_scratch() {
    crate::application::execution::kernel::components::radix_composite::
        release_thread_local_scratch();
    crate::application::execution::kernel::components::winograd::traits::
        release_thread_local_scratch();
    crate::application::execution::kernel::precision_bridge::release_thread_local_scratch();
    caches::scratch::release_thread_local_scratch();
    scalar::plan_scratch::release_thread_local_scratch();
    caches::prune_thread_local_weak_indexes();
    scalar::bluestein_cache::prune_thread_local();
    #[cfg(test)]
    crate::application::execution::kernel::components::resident::prune_thread_local();
}

#[cfg(test)]
pub(crate) fn thread_local_scratch_capacity() -> usize {
    crate::application::execution::kernel::components::radix_composite::
        thread_local_scratch_capacity()
        + crate::application::execution::kernel::components::winograd::traits::
            thread_local_scratch_capacity()
        + crate::application::execution::kernel::precision_bridge::thread_local_scratch_capacity()
        + caches::scratch::thread_local_scratch_capacity()
        + scalar::plan_scratch::thread_local_scratch_capacity()
}
