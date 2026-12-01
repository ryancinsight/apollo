//! Bluestein cache entry construction and two-level cache retrieval.

use crate::application::execution::kernel::mixed_radix::scalar::{
    BluesteinEntry, BluesteinKey, BluesteinStore,
};
use crate::application::execution::kernel::mixed_radix::{dispatch_inplace, MixedRadixScalar};
use eunomia::Complex;
use std::sync::Arc;

/// Fetch or build the Bluestein cache entry (kernel FFT).
///
/// Both indexes retain weak references; the calling plan or operation owns the
/// returned spectrum. The global write lock is acquired only on a miss after
/// confirming the miss under the read lock, preventing self-deadlock.
pub fn cached_bluestein_entry<F, const INVERSE: bool>(
    n: usize,
    generator_inverse: usize,
) -> BluesteinEntry<F::Complex>
where
    F: MixedRadixScalar<Complex = Complex<F>> + BluesteinStore<Cpx = Complex<F>>,
{
    let m = n - 1;
    let key: BluesteinKey = (m, INVERSE, generator_inverse);

    if let Some(v) = F::tl_get(key).and_then(|entry| entry.upgrade()) {
        return v;
    }

    let cached = F::global()
        .read()
        .get(&key)
        .and_then(std::sync::Weak::upgrade);
    if let Some(v) = cached {
        F::tl_insert(key, Arc::downgrade(&v));
        return v;
    }

    let entry = build_bluestein_entry::<F, INVERSE>(n, m, generator_inverse);
    let v = {
        let mut write_guard = F::global().write();
        if let Some(value) = write_guard.get(&key).and_then(std::sync::Weak::upgrade) {
            value
        } else {
            write_guard.insert(key, Arc::downgrade(&entry));
            entry
        }
    };
    F::tl_insert(key, Arc::downgrade(&v));
    v
}

/// Build a fresh Bluestein cache entry: the forward FFT of the zero-padded
/// Rader kernel.
///
/// Steps:
/// 1. Rader time-domain kernel: `K[j] = exp(sign · 2πi · g_inv^j / N)`.
/// 2. Zero-pad to `P = next_pow2(2M - 1)`.
/// 3. Forward Stockham FFT (unnormalized) → `kernel_fft`.
fn build_bluestein_entry<F, const INVERSE: bool>(
    n: usize,
    m: usize,
    generator_inverse: usize,
) -> BluesteinEntry<F::Complex>
where
    F: MixedRadixScalar<Complex = Complex<F>>,
{
    let p = if F::BLUESTEIN_PAD_POWER_OF_TWO {
        (2 * m - 1).next_power_of_two()
    } else {
        next_7_smooth(2 * m - 1)
    };
    debug_assert!(is_7_smooth(p));

    // Build Rader time-domain kernel, zero-padded to P.
    let sign = if INVERSE { 1.0_f64 } else { -1.0_f64 };
    let mut cur = 1usize;
    // Phase precision: the chirp phase is evaluated in f64 and narrowed exactly
    // once, where `F::complex` materializes the constant at F's own precision.
    // Narrowing the *angle* first would cost roughly 2 extra ulps of F32 twiddle
    // accuracy (|a| < 2π, so ulp(a) in f32 is ~4.8e-7, against ~6e-8 for one
    // rounding of the result) to save f64 trig on a path that runs once per
    // (m, INVERSE, generator_inverse) key and is then served from the two-level
    // cache — the trig cost is amortized to nothing, so the accuracy is free.
    //
    // Memory: the kernel is built in the pooled Bluestein scratch (thread-local,
    // aligned, reused across plans) so populating the cache adds no transient
    // allocation. The final `to_vec` is the cached storage itself.
    let kernel_vec = F::with_bluestein_scratch(p, |buf| {
        buf[..p].fill(F::complex(0.0, 0.0));
        for j in 0..m {
            let a = sign * std::f64::consts::TAU * (cur as f64) / (n as f64);
            buf[j] = F::complex(a.cos(), a.sin());
            cur = (cur * generator_inverse) % n;
        }

        // Forward FFT (unnormalized) of the zero-padded kernel.
        // For pow2 p (common for f32 rader bluestein pads via next_power_of_two), use direct
        // stockham_forward_sized (with_bluestein_scratch + tw) to hit avx _sized sub paths (f32/f64).
        // This advances "full f32 avx/pot sub with_scratch" (unblocks n113/257 f32 bias, mono for
        // kernel cache build on worst md rader primes, mem reuse of TL pool, zero extra for composite p).
        // For non-pow2 7-smooth p, dispatch (avoids Rader re-entry). Use exact p (buf may be larger due align).
        if p.is_power_of_two() && p >= 64 {
            F::with_twiddle_fwd(p, |tw| {
                <F as MixedRadixScalar>::with_scratch(p, |scratch| {
                    // Direct sized for pow2 p in f32 kernel build (avx_with_scratch_sized sub for f32 rader bluestein pads;
                    // unblocks n113/257 f32, ensures mono/ZST for cache pop, reuses with_bluestein_scratch TL pool).
                    // Matches convolve style; cascade for hot pads, general sized for others.
                    if p == 64 {
                        F::stockham_forward_sized::<6>(buf, scratch, tw);
                    } else if p == 128 {
                        F::stockham_forward_sized::<7>(buf, scratch, tw);
                    } else if p == 256 {
                        F::stockham_forward_sized::<8>(buf, scratch, tw);
                    } else if p == 512 {
                        F::stockham_forward_sized::<9>(buf, scratch, tw);
                    } else if p == 1024 {
                        F::stockham_forward_sized::<10>(buf, scratch, tw);
                    } else if p == 2048 {
                        F::stockham_forward_sized::<11>(buf, scratch, tw);
                    } else {
                        F::stockham_forward(buf, scratch, tw);
                    }
                });
            });
        } else {
            dispatch_inplace::<F, false, false>(&mut buf[..p], None);
        }

        buf[..p].to_vec()
    });
    Arc::from(kernel_vec)
}

#[inline]
fn is_7_smooth(mut n: usize) -> bool {
    if n == 0 {
        return false;
    }
    while n % 2 == 0 {
        n /= 2;
    }
    while n % 3 == 0 {
        n /= 3;
    }
    while n % 5 == 0 {
        n /= 5;
    }
    while n % 7 == 0 {
        n /= 7;
    }
    n == 1
}

#[inline]
fn next_7_smooth(min_val: usize) -> usize {
    let mut candidate = min_val;
    while !is_7_smooth(candidate) {
        candidate += 1;
    }
    candidate
}
