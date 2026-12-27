//! The gate for the crate's cross-backend reproducibility contract.
//!
//! Backend arms are *not* bit-identical, by design: the AVX arm contracts
//! multiply-adds (`fmaddsub`) where the portable scalar arm keeps
//! multiplication and addition separate. The contract (crate README,
//! "Cross-backend reproducibility") is the bound
//! `64 * log2(n) * eps * peak` on the divergence between any two arms, and
//! the tests in this module assert it:
//!
//! - [`stockham_scalar_avx_bit_parity_probe`]: scalar vs AVX Stockham,
//!   f64 and f32, `n = 32..4096`, deterministic sinusoid input (the
//!   original PR #797 probe).
//! - [`stockham_parity_large_sizes_and_avx512`]: the same arms plus the
//!   AVX-512 arm, pseudo-random inputs, `n` up to 131072 (f64) / 32768
//!   (f32). On hosts with AVX-512 the AVX-512 arm is additionally asserted
//!   bitwise equal to the AVX arm, the property the 2026-12-27 Linux
//!   measurement found on every row.
//! - [`composite_scalar_simd_parity_probe`]: mixed-radix (factor-3 and
//!   other composite) sizes, production dispatch vs the forced-scalar
//!   seam in `radix_composite`, against the same bound form.
//!
//! Fail-loud policy: on an x86_64 host without AVX+FMA these tests *fail*
//! rather than pass silently — a runner change must not un-gate the
//! contract invisibly. The AVX-512 arm alone is conditional on the host
//! having AVX-512F, and prints a notice when it cannot run; the scalar
//! and AVX arms are not conditional.
//!
//! The pinned backend matrix (`backend_matrix`) is Windows-gated because
//! it pins threads through Win32; this probe is the orthogonal check that
//! runs on any x86_64 host. NEON is not covered: this module is x86_64
//! only, and the ARM CI job compiles it out.
//!
//! Run with `--nocapture` to see the per-size tables.

use super::avx::precise::avx512_backend::Avx512BackendPrecise;
use super::avx::reduced::avx512_backend::Avx512BackendReduced;
use super::precision::{
    PreciseStockham, PreciseStockhamAvxFma, ReducedStockham, ReducedStockhamAvxFma, StockhamAvx512,
    StockhamPrecision,
};
use super::transform::transform_sized;
use crate::application::execution::kernel::components::radix_composite;
use crate::application::execution::kernel::mixed_radix::MixedRadixScalar;
use crate::application::execution::kernel::radix_shape::factorize_composite;
use eunomia::{Complex32, Complex64};

fn run_once<P: StockhamPrecision>(
    src: &[P::Complex],
    twiddles: &[P::Complex],
    log2: u32,
    zero: P::Complex,
) -> Vec<P::Complex> {
    let mut work = src.to_vec();
    let mut scratch = vec![zero; src.len()];
    transform_sized::<P>(&mut work, &mut scratch, twiddles, None, log2);
    work
}

fn ordered64(x: f64) -> i64 {
    let b = x.to_bits() as i64;
    if b < 0 {
        i64::MIN - b
    } else {
        b
    }
}

fn ordered32(x: f32) -> i64 {
    let b = x.to_bits() as i32;
    if b < 0 {
        (i32::MIN - b) as i64
    } else {
        b as i64
    }
}

/// The gate must not pass on a host where it measured nothing.
fn require_avx_fma() {
    assert!(
        std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("fma"),
        "x86_64 host without AVX+FMA: the bounded-divergence gate cannot \
         run here and must not pass silently (see the crate's \
         cross-backend reproducibility contract)"
    );
}

#[test]
fn stockham_scalar_avx_bit_parity_probe() {
    require_avx_fma();
    println!("log2  n      f64 differing  f64 max_ulp  f32 differing  f32 max_ulp");
    for log2 in 5u32..=12 {
        let n = 1usize << log2;

        // f64 pair (Precise).
        let src64: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new((0.017 * i as f64).sin(), 0.25 * (0.031 * i as f64).cos()))
            .collect();
        let tw64 = <f64 as MixedRadixScalar>::cached_twiddle_fwd(n);
        let scalar64 =
            run_once::<PreciseStockham>(&src64, tw64.as_ref(), log2, Complex64::new(0.0, 0.0));
        let avx64 = run_once::<PreciseStockhamAvxFma>(
            &src64,
            tw64.as_ref(),
            log2,
            Complex64::new(0.0, 0.0),
        );
        let peak64 = scalar64.iter().map(|c| c.norm()).fold(0.0, f64::max);
        let mut diff64 = 0usize;
        let mut max_ulp64 = 0u64;
        let mut err64 = 0.0f64;
        for (a, b) in scalar64.iter().zip(avx64.iter()) {
            for (x, y) in [(a.re, b.re), (a.im, b.im)] {
                if x.to_bits() != y.to_bits() {
                    diff64 += 1;
                    max_ulp64 = max_ulp64.max((ordered64(x) - ordered64(y)).unsigned_abs());
                }
            }
            err64 = err64.max((*a - *b).norm());
        }
        assert!(
            err64 <= 64.0 * f64::from(log2) * f64::EPSILON * peak64,
            "f64 backend divergence at n={n}: {err64:e} (peak {peak64:e})"
        );

        // f32 pair (Reduced).
        let src32: Vec<Complex32> = (0..n)
            .map(|i| Complex32::new((0.017 * i as f32).sin(), 0.25 * (0.031 * i as f32).cos()))
            .collect();
        let tw32 = <f32 as MixedRadixScalar>::cached_twiddle_fwd(n);
        let scalar32 =
            run_once::<ReducedStockham>(&src32, tw32.as_ref(), log2, Complex32::new(0.0, 0.0));
        let avx32 = run_once::<ReducedStockhamAvxFma>(
            &src32,
            tw32.as_ref(),
            log2,
            Complex32::new(0.0, 0.0),
        );
        let peak32 = scalar32.iter().map(|c| c.norm()).fold(0.0f32, f32::max);
        let mut diff32 = 0usize;
        let mut max_ulp32 = 0u64;
        let mut err32 = 0.0f32;
        for (a, b) in scalar32.iter().zip(avx32.iter()) {
            for (x, y) in [(a.re, b.re), (a.im, b.im)] {
                if x.to_bits() != y.to_bits() {
                    diff32 += 1;
                    max_ulp32 = max_ulp32.max((ordered32(x) - ordered32(y)).unsigned_abs());
                }
            }
            err32 = err32.max((*a - *b).norm());
        }
        assert!(
            err32 <= 64.0 * log2 as f32 * f32::EPSILON * peak32,
            "f32 backend divergence at n={n}: {err32:e} (peak {peak32:e})"
        );

        println!(
            "{log2:>4}  {n:>6}  {diff64:>7}/{}  {max_ulp64:>10}  {diff32:>7}/{}  {max_ulp32:>10}",
            2 * n,
            2 * n
        );
    }
}

/// Deterministic pseudo-random input in [-1, 1) per component (LCG;
/// reproducible across runs and hosts, unlike the sinusoid's libm calls).
fn lcg_input64(n: usize, seed: u64) -> Vec<Complex64> {
    let mut s = seed;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };
    (0..n).map(|_| Complex64::new(next(), next())).collect()
}

fn divergence64(scalar: &[Complex64], other: &[Complex64]) -> (f64, usize) {
    let mut err = 0.0f64;
    let mut diff = 0usize;
    for (a, b) in scalar.iter().zip(other.iter()) {
        if a.re.to_bits() != b.re.to_bits() || a.im.to_bits() != b.im.to_bits() {
            diff += 1;
        }
        err = err.max((*a - *b).norm());
    }
    (err, diff)
}

fn divergence32(scalar: &[Complex32], other: &[Complex32]) -> (f32, usize) {
    let mut err = 0.0f32;
    let mut diff = 0usize;
    for (a, b) in scalar.iter().zip(other.iter()) {
        if a.re.to_bits() != b.re.to_bits() || a.im.to_bits() != b.im.to_bits() {
            diff += 1;
        }
        err = err.max((*a - *b).norm());
    }
    (err, diff)
}

#[test]
fn stockham_parity_large_sizes_and_avx512() {
    require_avx_fma();
    let has512 = std::arch::is_x86_feature_detected!("avx512f");
    if !has512 {
        eprintln!(
            "notice: host lacks AVX-512F; the AVX-512 arm of the parity \
             gate is not measurable on this host (scalar and AVX arms ran)"
        );
    }
    println!("prec  arm     n        err        bound      err/bound  differing");
    for log2 in 4u32..=17 {
        let n = 1usize << log2;
        let tw64 = <f64 as MixedRadixScalar>::cached_twiddle_fwd(n);
        for seed in [1u64, 0x9e37_79b9_7f4a_7c15] {
            let src = lcg_input64(n, seed ^ n as u64);
            let scalar =
                run_once::<PreciseStockham>(&src, tw64.as_ref(), log2, Complex64::new(0.0, 0.0));
            let peak = scalar.iter().map(|c| c.norm()).fold(0.0, f64::max);
            let bound = 64.0 * f64::from(log2) * f64::EPSILON * peak;
            let avx = run_once::<PreciseStockhamAvxFma>(
                &src,
                tw64.as_ref(),
                log2,
                Complex64::new(0.0, 0.0),
            );
            let (err, diff) = divergence64(&scalar, &avx);
            assert!(
                err <= bound,
                "f64 AVX divergence at n={n}: {err:e} > bound {bound:e}"
            );
            println!(
                "f64   avx     {n:>7}  {err:e}  {bound:e}  {:e}  {diff}",
                err / bound
            );
            if has512 {
                let avx512 = run_once::<StockhamAvx512<Avx512BackendPrecise>>(
                    &src,
                    tw64.as_ref(),
                    log2,
                    Complex64::new(0.0, 0.0),
                );
                let (err512, diff512) = divergence64(&scalar, &avx512);
                assert!(
                    err512 <= bound,
                    "f64 AVX-512 divergence at n={n}: {err512:e} > bound {bound:e}"
                );
                // Measured property (2026-12-27): the AVX-512 arm is
                // bitwise identical to the AVX arm. Assert it so a future
                // wide-arm change has to reckon with the contract
                // explicitly rather than drifting silently.
                let (_, cross_diff) = divergence64(&avx, &avx512);
                assert_eq!(
                    cross_diff, 0,
                    "AVX-512 arm must stay bitwise identical to the AVX arm at n={n}"
                );
                println!(
                    "f64   avx512  {n:>7}  {err512:e}  {bound:e}  {:e}  {diff512}",
                    err512 / bound
                );
            }
        }
        if log2 <= 15 {
            let src64 = lcg_input64(n, 7 ^ n as u64);
            let src: Vec<Complex32> = src64
                .iter()
                .map(|c| Complex32::new(c.re as f32, c.im as f32))
                .collect();
            let tw32 = <f32 as MixedRadixScalar>::cached_twiddle_fwd(n);
            let scalar =
                run_once::<ReducedStockham>(&src, tw32.as_ref(), log2, Complex32::new(0.0, 0.0));
            let peak = scalar.iter().map(|c| c.norm()).fold(0.0f32, f32::max);
            let bound = 64.0 * log2 as f32 * f32::EPSILON * peak;
            let avx = run_once::<ReducedStockhamAvxFma>(
                &src,
                tw32.as_ref(),
                log2,
                Complex32::new(0.0, 0.0),
            );
            let (err, diff) = divergence32(&scalar, &avx);
            assert!(
                err <= bound,
                "f32 AVX divergence at n={n}: {err:e} > bound {bound:e}"
            );
            println!(
                "f32   avx     {n:>7}  {err:e}  {bound:e}  {:e}  {diff}",
                err / bound
            );
            if has512 {
                let avx512 = run_once::<StockhamAvx512<Avx512BackendReduced>>(
                    &src,
                    tw32.as_ref(),
                    log2,
                    Complex32::new(0.0, 0.0),
                );
                let (err512, diff512) = divergence32(&scalar, &avx512);
                assert!(
                    err512 <= bound,
                    "f32 AVX-512 divergence at n={n}: {err512:e} > bound {bound:e}"
                );
                let (_, cross_diff) = divergence32(&avx, &avx512);
                assert_eq!(
                    cross_diff, 0,
                    "AVX-512 arm must stay bitwise identical to the AVX arm at n={n}"
                );
                println!(
                    "f32   avx512  {n:>7}  {err512:e}  {bound:e}  {:e}  {diff512}",
                    err512 / bound
                );
            }
        }
    }
}

/// Mixed-radix sizes: production composite dispatch vs the forced-scalar
/// seam, against the same bound form as the Stockham gate. Before the
/// seam existed these sizes had no scalar/SIMD pair to measure — only an
/// accuracy check against a naive DFT oracle, which bounds error against
/// the exact result, not divergence between arms.
#[test]
fn composite_scalar_simd_parity_probe() {
    require_avx_fma();
    println!("prec  n        radices              err        bound      err/bound  differing");
    for &n in &[96usize, 192, 240, 768, 3072, 6144, 12288] {
        let radices = factorize_composite(n).expect("probe size must factor as a composite");
        let src = lcg_input64(n, 0x51de_5eed ^ n as u64);
        let mut dispatched = src.clone();
        radix_composite::forward_inplace_with_radices::<f64>(&mut dispatched, &radices);
        let mut scalar = src;
        radix_composite::forward_inplace_with_radices_forced_scalar::<f64>(&mut scalar, &radices);
        let peak = scalar.iter().map(|c| c.norm()).fold(0.0, f64::max);
        let bound = 64.0 * (n as f64).log2() * f64::EPSILON * peak;
        let (err, diff) = divergence64(&scalar, &dispatched);
        assert!(
            err <= bound,
            "f64 composite divergence at n={n} (radices {radices:?}): {err:e} > bound {bound:e}"
        );
        println!(
            "f64   {n:>7}  {radices:?}  {err:e}  {bound:e}  {:e}  {diff}",
            err / bound
        );
    }
    for &n in &[96usize, 768, 6144] {
        let radices = factorize_composite(n).expect("probe size must factor as a composite");
        let src64 = lcg_input64(n, 0x51de_5eed ^ n as u64);
        let src: Vec<Complex32> = src64
            .iter()
            .map(|c| Complex32::new(c.re as f32, c.im as f32))
            .collect();
        let mut dispatched = src.clone();
        radix_composite::forward_inplace_with_radices::<f32>(&mut dispatched, &radices);
        let mut scalar = src;
        radix_composite::forward_inplace_with_radices_forced_scalar::<f32>(&mut scalar, &radices);
        let peak = scalar.iter().map(|c| c.norm()).fold(0.0f32, f32::max);
        let bound = 64.0 * (n as f32).log2() * f32::EPSILON * peak;
        let (err, diff) = divergence32(&scalar, &dispatched);
        assert!(
            err <= bound,
            "f32 composite divergence at n={n} (radices {radices:?}): {err:e} > bound {bound:e}"
        );
        println!(
            "f32   {n:>7}  {radices:?}  {err:e}  {bound:e}  {:e}  {diff}",
            err / bound
        );
    }
}
