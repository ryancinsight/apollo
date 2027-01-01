//! Scoped bucket records. Every field is initialized before sorting and
//! every consumer finishes before the Mnemosyne lease is returned.
use crate::domain::metadata::grid::UniformDomain1D;
use crate::infrastructure::kernel::kaiser_bessel::bucket_count;
use eunomia::Complex64;
use mnemosyne::{ScratchElement, ScratchPool};

type Record<A, B> = (A, B, usize);
thread_local! {
    pub(super) static POINTS: ScratchPool<Record<f64, Complex64>> = const { ScratchPool::new() };
    pub(super) static POSITIONS: ScratchPool<Record<usize, f64>> = const { ScratchPool::new() };
}

pub(super) fn release() {
    POINTS.with(|pool| pool.release());
    POSITIONS.with(|pool| pool.release());
}

/// Keep bucket order and the original record width in both directions.
/// The input index restores caller order after interpolation.
#[inline]
pub(super) fn with_sorted<A, B>(
    pool: &'static std::thread::LocalKey<ScratchPool<Record<A, B>>>,
    positions: &[f64],
    domain: UniformDomain1D,
    oversampled_len: usize,
    kernel_width: usize,
    project: impl Fn(usize, f64) -> (A, B),
    consume: impl FnOnce(&[Record<A, B>]),
) where
    Record<A, B>: ScratchElement,
{
    let buckets = bucket_count(oversampled_len, kernel_width);
    let length = domain.length_base();
    let scale = buckets as f64 / length;
    pool.with(|pool| {
        pool.with_scratch(positions.len(), |records| {
            for (i, (&x, slot)) in positions.iter().zip(records.iter_mut()).enumerate() {
                let wrapped = x.rem_euclid(length);
                let (a, b) = project(i, wrapped);
                *slot = (
                    a,
                    b,
                    super::super::phase::bucket(buckets, wrapped, length, scale),
                );
            }
            records.sort_unstable_by_key(|r| r.2);
            consume(records);
        })
    });
}
