//! Per-thread index ordering for validated peak sets.

use eunomia::{Complex, RealField};
use mnemosyne::scratch::ScratchPool;

thread_local! {
    static INDICES: ScratchPool<usize> = const { ScratchPool::new() };
}

/// Magnitude is evaluated in T. The exact widening of the resulting scalar
/// preserves the existing total comparison, including non-finite strengths.
/// Distinct indices have distinct validated bins, so equal strengths still
/// produce a strict order. An unstable sort therefore preserves the precise
/// subtraction sequence and requires no auxiliary sort allocation.
#[inline]
pub(super) fn with_strongest_first<T: RealField>(
    spectrum: &[Complex<T>],
    peaks: &[usize],
    visit: impl FnOnce(&[usize]),
) {
    match peaks {
        [] => visit(&[]),
        [_] => visit(&[0]),
        _ => INDICES.with(|pool| {
            pool.with_scratch(peaks.len(), |order| {
                for (index, slot) in order.iter_mut().enumerate() {
                    *slot = index;
                }
                let strength = |i: usize| spectrum[peaks[i]].norm().to_f64();
                order.sort_unstable_by(|&a, &b| {
                    strength(b)
                        .total_cmp(&strength(a))
                        .then_with(|| peaks[a].cmp(&peaks[b]))
                });
                visit(order);
            });
        }),
    }
}
