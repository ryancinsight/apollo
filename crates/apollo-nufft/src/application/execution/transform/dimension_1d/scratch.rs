//! One per-thread Mnemosyne pool shared by the gridded and direct routes.
use eunomia::Complex64;
use leto::Array1;
use mnemosyne::scratch::ScratchPool;

thread_local! {
    pub(super) static COMPLEX_SCRATCH_POOL: ScratchPool<Complex64> = const { ScratchPool::new() };
}

pub(super) fn release_complex_scratch() {
    COMPLEX_SCRATCH_POOL.with(|pool| pool.release());
}

#[cfg(test)]
pub(super) fn complex_scratch_capacity() -> usize {
    COMPLEX_SCRATCH_POOL.with(|pool| pool.capacity())
}

/// Hermes needs interleaved contiguous pairs. Gather each strided bin
/// once before parallel dispatch. All readers finish before the lease
/// returns. Their weight buffers have an independent scratch role.
#[inline]
pub(super) fn with_coefficients<R>(
    bins: &Array1<Complex64>,
    run: impl FnOnce(&[Complex64]) -> R,
) -> R {
    if let Some(values) = bins.as_slice() {
        return run(values);
    }
    COMPLEX_SCRATCH_POOL.with(|pool| {
        pool.with_scratch(bins.size(), |values| {
            for (slot, bin) in values.iter_mut().zip(bins.iter()) {
                *slot = *bin;
            }
            run(values)
        })
    })
}
