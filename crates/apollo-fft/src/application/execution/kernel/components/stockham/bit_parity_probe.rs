//! Bit-level parity probe between the scalar and AVX+FMA Stockham backends.
//!
//! The pinned backend matrix (`backend_matrix`) is Windows-gated because it
//! pins threads through Win32; this probe asks the orthogonal question on any
//! x86_64 host: are the two backends' outputs *bit-identical*, and if not,
//! how large is the divergence in ULPs? The AVX arm contracts multiply-adds
//! (`fmaddsub`), so bitwise equality is not expected by design — the probe
//! quantifies the gap and asserts the documented reduction-order bound
//! `64 * log2(n) * eps * peak` still holds, so a genuinely broken backend
//! (wrong twiddle, wrong lane) fails here rather than merely differing.
//!
//! Run with `--nocapture` to see the per-size table.

use super::precision::{
    PreciseStockham, PreciseStockhamAvxFma, ReducedStockham, ReducedStockhamAvxFma,
    StockhamPrecision,
};
use super::transform::transform_sized;
use crate::application::execution::kernel::mixed_radix::MixedRadixScalar;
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

#[test]
fn stockham_scalar_avx_bit_parity_probe() {
    if !(std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("fma")) {
        eprintln!("host lacks avx+fma; bit parity probe not measurable");
        return;
    }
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
