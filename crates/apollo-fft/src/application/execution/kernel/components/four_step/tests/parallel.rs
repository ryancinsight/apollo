//! Parity tests for parallel four-step `MultiplyTranspose` and `radix2_split`.

use super::super::execution::{multiply_transpose_band, radix2_split};
use super::super::state::FourStepState;
use super::super::workspace::scratch_len;
use crate::application::execution::kernel::mixed_radix::MixedRadixScalar;
use eunomia::{Complex32, Complex64};
use std::sync::OnceLock;

fn signal_f64(n: usize) -> Vec<Complex64> {
    (0..n)
        .map(|i| {
            let x = f64::from(u32::try_from(i).expect("test length fits u32"));
            Complex64::new((0.013 * x).sin(), 0.37 * (0.029 * x).cos())
        })
        .collect()
}

fn signal_f32(n: usize) -> Vec<Complex32> {
    (0..n)
        .map(|i| {
            let lo = f32::from(u16::try_from(i & 0xFFFF).expect("masked low 16 bits fit u16"));
            let hi = f32::from(u16::try_from(i >> 16).expect("test length fits u32"));
            let x = hi.mul_add(65_536.0, lo);
            Complex32::new((0.013 * x).sin(), 0.37 * (0.029 * x).cos())
        })
        .collect()
}

#[test]
fn multiply_transpose_band_matches_scalar_reference_fwd_and_inv() {
    let n1 = 256_usize;
    let n2 = 256_usize;
    let n = n1 * n2;
    let scratch = signal_f64(n);
    let twiddles = f64::cached_four_step_twiddles(n1, n2);
    let mut parallel_fwd = vec![Complex64::default(); n];
    let mut parallel_inv = vec![Complex64::default(); n];

    moirai::for_each_chunk_mut_enumerated_with::<moirai::Parallel, _, _>(
        &mut parallel_fwd,
        16 * n2,
        |band_idx, out_band| {
            multiply_transpose_band::<f64, false>(
                &scratch,
                &twiddles,
                out_band,
                band_idx * 16,
                n1,
                n2,
            );
        },
    );
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Parallel, _, _>(
        &mut parallel_inv,
        16 * n2,
        |band_idx, out_band| {
            multiply_transpose_band::<f64, true>(
                &scratch,
                &twiddles,
                out_band,
                band_idx * 16,
                n1,
                n2,
            );
        },
    );

    for r in 0..n2 {
        for c in 0..n1 {
            let idx = r * n1 + c;
            let val = scratch[idx];
            let tw = twiddles[idx];
            let dst = c * n2 + r;
            assert_eq!(parallel_fwd[dst], val * tw, "fwd mismatch at ({r},{c})");
            assert_eq!(
                parallel_inv[dst],
                val * tw.conj(),
                "inv mismatch at ({r},{c})"
            );
        }
    }
}

#[test]
fn parallel_matrix_and_radix2_split_roundtrip_f64_and_f32() {
    // 65_536 == PARALLEL_ROW_THRESHOLD (even power of two: 256 x 256).
    let n_even = 1_usize << 16;
    let src64 = signal_f64(n_even);
    let mut buf64 = src64.clone();
    let state64 = FourStepState::<f64>::new(n_even);
    let mut scratch64 = vec![Complex64::default(); scratch_len(n_even).expect("scratch len")];
    state64.execute::<false, false>(&mut buf64, &mut scratch64);
    state64.execute::<true, true>(&mut buf64, &mut scratch64);
    let l1_64: f64 = src64.iter().map(|v| v.re.hypot(v.im)).sum();
    let worst64 = buf64
        .iter()
        .zip(&src64)
        .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
        .fold(0.0_f64, f64::max);
    assert!(worst64 <= 32.0 * 16.0 * (f64::EPSILON / 2.0) * l1_64);

    // Exercise parallel `radix2_split` directly at 2 * 65_536 = 131_072.
    let n_odd = n_even * 2;
    let src_odd64 = signal_f64(n_odd);
    let mut odd64 = src_odd64.clone();
    let tw_odd64 = OnceLock::new();
    let mut odd_scratch64 =
        vec![Complex64::default(); n_odd + scratch_len(n_even).expect("child scratch")];
    radix2_split::<f64, false>(&state64, &tw_odd64, &mut odd64, &mut odd_scratch64);
    radix2_split::<f64, true>(&state64, &tw_odd64, &mut odd64, &mut odd_scratch64);
    f64::normalize(&mut odd64, n_odd);
    let l1_odd64: f64 = src_odd64.iter().map(|v| v.re.hypot(v.im)).sum();
    let worst_odd64 = odd64
        .iter()
        .zip(&src_odd64)
        .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
        .fold(0.0_f64, f64::max);
    assert!(worst_odd64 <= 32.0 * 17.0 * (f64::EPSILON / 2.0) * l1_odd64);

    let src32 = signal_f32(n_even);
    let mut buf32 = src32.clone();
    let state32 = FourStepState::<f32>::new(n_even);
    let mut scratch32 = vec![Complex32::default(); scratch_len(n_even).expect("scratch len")];
    state32.execute::<false, false>(&mut buf32, &mut scratch32);
    state32.execute::<true, true>(&mut buf32, &mut scratch32);
    let l1_32: f32 = src32.iter().map(|v| v.re.hypot(v.im)).sum();
    let worst32 = buf32
        .iter()
        .zip(&src32)
        .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
        .fold(0.0_f32, f32::max);
    assert!(worst32 <= 32.0 * 16.0 * (f32::EPSILON / 2.0) * l1_32);

    let src_odd32 = signal_f32(n_odd);
    let mut odd32 = src_odd32.clone();
    let tw_odd32 = OnceLock::new();
    let mut odd_scratch32 =
        vec![Complex32::default(); n_odd + scratch_len(n_even).expect("child scratch")];
    radix2_split::<f32, false>(&state32, &tw_odd32, &mut odd32, &mut odd_scratch32);
    radix2_split::<f32, true>(&state32, &tw_odd32, &mut odd32, &mut odd_scratch32);
    f32::normalize(&mut odd32, n_odd);
    let l1_odd32: f32 = src_odd32.iter().map(|v| v.re.hypot(v.im)).sum();
    let worst_odd32 = odd32
        .iter()
        .zip(&src_odd32)
        .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
        .fold(0.0_f32, f32::max);
    assert!(worst_odd32 <= 32.0 * 17.0 * (f32::EPSILON / 2.0) * l1_odd32);
}
