//! One-dimensional real-storage transform implementations.

use super::{fill_real, fill_spectrum, split, RealFftData};
use crate::application::execution::kernel::mixed_radix::{forward_inplace, inverse_inplace};
use crate::application::execution::kernel::real_fft::{
    mirror_half_spectrum_in_place, split_twiddles,
};
use crate::application::execution::plan::fft::dimension_1d::{FftPlan1D, StaticFftPlan1D};
use eunomia::Complex;
use leto::Array1;

/// The power-of-two length from which the static forward takes the split;
/// below it the zero-sized plan's constant-length kernels win or tie, and at
/// it the two measure at parity (ADR 0063).
const STATIC_FORWARD_SPLIT_FLOOR: usize = 128;

pub(super) fn forward_half_into<T: RealFftData>(
    half_plan: &FftPlan1D<T::PlanScalar>,
    input: &[T],
    out: &mut [Complex<T::PlanScalar>],
) {
    debug_assert_eq!(input.len(), 2 * half_plan.n);
    split::forward(
        input,
        out,
        half_plan.split_twiddles().iter().copied(),
        |packed| {
            half_plan.forward_complex_slice_inplace(packed);
        },
    );
}

pub(super) fn inverse_half_into<T: RealFftData>(
    half_plan: &FftPlan1D<T::PlanScalar>,
    input: &mut [Complex<T::PlanScalar>],
    out: &mut [T],
) {
    let n = out.len();
    debug_assert_eq!(n, 2 * half_plan.n);
    split::inverse_packed::<T>(
        input,
        n,
        half_plan.split_twiddles().iter().copied(),
        |packed| {
            half_plan.inverse_complex_slice_inplace(packed);
        },
    );
    split::unpack(&input[..n / 2], out);
}

pub(super) fn forward_into_via_split<T: RealFftData>(
    half_plan: &FftPlan1D<T::PlanScalar>,
    input: &Array1<T>,
    output: &mut Array1<Complex<T::PlanScalar>>,
) -> bool {
    let n = input.size();
    if !T::real_split_applies(n) || output.size() != n {
        return false;
    }
    let (Some(src), Some(dst)) = (input.as_slice(), output.as_slice_mut()) else {
        return false;
    };
    T::forward_1d_half_into(half_plan, src, dst);
    mirror_half_spectrum_in_place(dst);
    true
}

pub(super) fn forward_slice_owned_via_split<T: RealFftData>(
    half_plan: &FftPlan1D<T::PlanScalar>,
    input: &[T],
) -> Vec<Complex<T::PlanScalar>> {
    let n = input.len();
    let mut output = vec![Complex::<T::PlanScalar>::default(); n];
    T::forward_1d_half_into(half_plan, input, &mut output);
    mirror_half_spectrum_in_place(&mut output);
    output
}

pub(super) fn forward_static_into<T: RealFftData, const N: usize>(
    input: &Array1<T>,
    output: &mut Array1<Complex<T::PlanScalar>>,
) {
    // Where the split admits `N`, the half transform runs through the
    // plan-free runtime kernel (ADR 0063): `N / 2` is not a const-generic
    // argument on the stable toolchain and the bound names no plan cache.
    // On the forward the static plan's constant-length power-of-two kernels
    // win at 4 and 8 by more than half (0.44x, 0.45x of the split's runtime
    // half on the census host, two runs) and at 32 by 14% in one run; at 16
    // and 64 the two sit inside that host's run-to-run drift (1.04-1.06x,
    // 0.95-1.25x) and at 128 at parity (1.02x, one run). The forward keeps
    // the static plan on powers of two below 128 and takes the split from
    // there, where it wins from 256 (1.35x).
    if T::real_split_applies(N) && (N >= STATIC_FORWARD_SPLIT_FLOOR || !N.is_power_of_two()) {
        if let (Some(src), Some(dst)) = (input.as_slice(), output.as_slice_mut()) {
            if src.len() == N && dst.len() == N {
                split::forward(src, dst, split_twiddles(N), |packed| {
                    forward_inplace::<T::PlanScalar>(packed);
                });
                mirror_half_spectrum_in_place(dst);
                return;
            }
        }
    }
    fill_spectrum(input, output);
    StaticFftPlan1D::<T::PlanScalar, N>::new().forward_complex_inplace(output);
}

pub(super) fn inverse_static_into<T: RealFftData, const N: usize>(
    input: &Array1<Complex<T::PlanScalar>>,
    output: &mut Array1<T>,
    scratch: &mut Array1<Complex<T::PlanScalar>>,
) {
    // The split reads only the lower `N / 2 + 1` bins, copied into the front
    // of `scratch`, and runs the half-length inverse through the runtime
    // kernel (ADR 0063).
    if T::real_split_applies(N) {
        if let (Some(bins), Some(values), Some(work)) = (
            input.as_slice(),
            output.as_slice_mut(),
            scratch.as_slice_mut(),
        ) {
            if bins.len() == N && values.len() == N && work.len() == N {
                let depth = N / 2 + 1;
                let half = &mut work[..depth];
                half.copy_from_slice(&bins[..depth]);
                split::inverse_packed::<T>(half, N, split_twiddles(N), |packed| {
                    inverse_inplace::<T::PlanScalar>(packed);
                });
                split::unpack(&half[..N / 2], values);
                return;
            }
        }
    }
    scratch.assign(&input.view());
    StaticFftPlan1D::<T::PlanScalar, N>::new().inverse_complex_inplace(scratch);
    fill_real(scratch, output);
}

#[cfg(test)]
mod split_twiddle_table_tests {
    use super::split;
    use crate::application::execution::kernel::real_fft::split_twiddle_table;
    use crate::application::execution::plan::fft::dimension_1d::FftPlan1D;
    use crate::domain::metadata::shape::Shape1D;
    use eunomia::{Complex32, Complex64};

    /// The 1-D real split must untangle with the directly evaluated split
    /// twiddle table — the table the 2-D and 3-D plans retain for their
    /// lanes — not the restarted recurrence the plan-free route regenerates
    /// per call. The two sources differ in the last bits (the recurrence is
    /// the term the real-split parity tolerance carries an allowance for),
    /// so pin the public half-spectrum output bitwise against the same
    /// split driven by the table.
    #[test]
    fn forward_half_into_uses_directly_evaluated_split_twiddles() {
        for &n in &[512usize, 400] {
            let input32: Vec<f32> = (0..n)
                .map(|i| (0.013 * i as f32).sin() + 0.5 * (0.007 * i as f32).cos())
                .collect();
            let mut api = vec![Complex32::new(0.0, 0.0); n / 2 + 1];
            crate::fft_1d_slice_half_into::<f32>(&input32, &mut api);
            let plan32 = FftPlan1D::<f32>::new(
                Shape1D::new(n / 2).expect("half length is a valid 1D shape"),
            );
            let mut reference = vec![Complex32::new(0.0, 0.0); n / 2 + 1];
            split::forward::<f32>(
                &input32,
                &mut reference,
                split_twiddle_table::<f32>(n).iter().copied(),
                |packed| plan32.forward_complex_slice_inplace(packed),
            );
            assert_eq!(api, reference, "f32 n={n}");

            let input64: Vec<f64> = (0..n)
                .map(|i| (0.013 * i as f64).sin() + 0.5 * (0.007 * i as f64).cos())
                .collect();
            let mut api64 = vec![Complex64::new(0.0, 0.0); n / 2 + 1];
            crate::fft_1d_slice_half_into::<f64>(&input64, &mut api64);
            let plan64 = FftPlan1D::<f64>::new(
                Shape1D::new(n / 2).expect("half length is a valid 1D shape"),
            );
            let mut reference64 = vec![Complex64::new(0.0, 0.0); n / 2 + 1];
            split::forward::<f64>(
                &input64,
                &mut reference64,
                split_twiddle_table::<f64>(n).iter().copied(),
                |packed| plan64.forward_complex_slice_inplace(packed),
            );
            assert_eq!(api64, reference64, "f64 n={n}");
        }
    }
}
