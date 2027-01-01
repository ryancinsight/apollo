//! The full inverse of 1 + N δ[k] is δ[x] + 1 in any rank.
use crate::count_allocations;
use eunomia::Complex64;
use leto::{Array, Layout, VecStorage};
use tracing::info_span;

type Owned<T, const N: usize> = Array<T, VecStorage<T>, N>;

fn check<const N: usize>(
    shape: [usize; N],
    stride: isize,
    inverse: impl Fn(&Owned<Complex64, N>) -> Owned<f64, N>,
) {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let arrange = info_span!("arrange", rank = N, stride).entered();
    let count = shape.iter().product::<usize>();
    let mut strides = [0; N];
    let mut step = stride;
    for axis in (0..N).rev() {
        strides[axis] = step;
        step *= isize::try_from(shape[axis]).expect("small extent");
    }
    let mut backing = vec![Complex64::new(f64::NAN, f64::NAN); 4096];
    let offset = if stride < 0 { count } else { 1 };
    for i in 0..count {
        let slot = if stride < 0 { offset - i } else { offset + i };
        backing[slot] = Complex64::new(
            if i == 0 {
                1. + f64::from(u32::try_from(count).expect("small volume"))
            } else {
                1.
            },
            0.,
        );
        // A length-four split must ignore even a non-Hermitian upper half.
        if shape[N - 1] == 4 && i % 4 == 3 {
            backing[slot].re = f64::NAN;
        }
    }
    let bins = Array::new(
        Layout::try_new(shape, strides, offset).expect("valid view"),
        VecStorage::new(backing),
    )
    .expect("legal subrange");
    let original: Vec<_> = bins.iter().copied().collect();
    drop(arrange);
    let act = info_span!("act").entered();
    drop(inverse(&bins));
    let (signal, allocations) = count_allocations(|| inverse(&bins));
    drop(act);
    let _assert = info_span!("assert").entered();
    assert_eq!(signal.shape(), shape);
    for (i, &value) in signal.iter().enumerate() {
        assert_eq!(value, if i == 0 { 2. } else { 1. });
    }
    assert!(bins
        .iter()
        .zip(original)
        .all(|(a, b)| a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits()));
    assert_eq!(allocations, 1, "only the returned array may allocate");
}
#[test]
fn offset_line() {
    check([3], 1, apollo_fft::ifft_1d_array::<f64>);
}
#[test]
fn reversed_line() {
    check([3], -1, apollo_fft::ifft_1d_array::<f64>);
}
#[test]
fn offset_plane() {
    check([2, 3], 1, apollo_fft::ifft_2d_array::<f64>);
}
#[test]
fn reversed_plane() {
    check([2, 3], -1, apollo_fft::ifft_2d_array::<f64>);
}
#[test]
fn offset_volume() {
    check([2, 2, 3], 1, apollo_fft::ifft_3d_array::<f64>);
}
#[test]
fn reversed_volume() {
    check([2, 2, 3], -1, apollo_fft::ifft_3d_array::<f64>);
}

#[test]
fn reversed_radix_line_keeps_outer_bins_during_nested_work() {
    use apollo_fft::{PlanCacheProvider, RealFftData, Shape1D};
    let plan = f64::get_1d_plan(Shape1D::new(512).expect("positive radix length"));
    check([512], -1, |bins| f64::inverse_1d(plan.as_ref(), bins));
}

#[test]
fn split_ignores_upper_rank_1() {
    check([4], 1, apollo_fft::ifft_1d_array::<f64>);
    check([4], -1, apollo_fft::ifft_1d_array::<f64>);
}

#[test]
fn split_ignores_upper_rank_2() {
    check([2, 4], 1, apollo_fft::ifft_2d_array::<f64>);
    check([2, 4], -1, apollo_fft::ifft_2d_array::<f64>);
}

#[test]
fn split_ignores_upper_rank_3() {
    check([2, 2, 4], 1, apollo_fft::ifft_3d_array::<f64>);
    check([2, 2, 4], -1, apollo_fft::ifft_3d_array::<f64>);
}
