use crate::application::execution::kernel::direct::dft_forward;
use eunomia::{Complex64, F64};

fn signal(n: usize) -> Vec<Complex64> {
    (0..n)
        .map(|k| {
            let t = F64::from_count(k).0;
            Complex64::new((0.27 * t).sin(), (0.35 * t).cos())
        })
        .collect()
}

/// Sample `k` carries the phases `0.27 k` and `0.35 k`; `k` converts exactly
/// below 2^53, so each sample equals the same expression on the literal index.
#[test]
fn signal_phases_follow_the_sample_index() {
    let samples = signal(3);
    assert_eq!(samples[0], Complex64::new(0.0, 1.0));
    assert_eq!(
        samples[2],
        Complex64::new((0.27_f64 * 2.0).sin(), (0.35_f64 * 2.0).cos())
    );
}

fn max_abs_err(a: &[Complex64], b: &[Complex64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

/// Verify that forced Bluestein convolution matches the direct transform on
/// a bounded prime. The production threshold is a routing decision, not a
/// mathematical precondition of the convolution theorem.
#[test]
fn bluestein_matches_direct_for_n17() {
    let n = 17usize;
    let input = signal(n);
    let expected = dft_forward(&input);
    let mut got = input;

    super::super::rader_fft_with_convolution_backend::<f64, false, super::super::Bluestein>(
        &mut got,
    );

    let err = max_abs_err(&got, &expected);
    assert!(err < 1e-8, "Bluestein N=17 forward max_err={err:.2e}");
}

/// Verify unnormalized inverse composition for forced Bluestein on the same
/// bounded prime.
#[test]
fn bluestein_roundtrip_n17() {
    let n = 17usize;
    let input = signal(n);
    let mut data = input.clone();

    super::super::rader_fft_with_convolution_backend::<f64, false, super::super::Bluestein>(
        &mut data,
    );
    super::super::rader_fft_with_convolution_backend::<f64, true, super::super::Bluestein>(
        &mut data,
    );
    let count = F64::from_count(n).0;
    for x in &mut data {
        *x /= count;
    }

    let err = max_abs_err(&data, &input);
    assert!(err < 1e-8, "Bluestein N=17 roundtrip max_err={err:.2e}");
}

#[test]
fn test_is_7_smooth() {
    use crate::application::execution::kernel::radix_shape::{is_seven_smooth, next_seven_smooth};
    assert!(is_seven_smooth(1));
    assert!(is_seven_smooth(2));
    assert!(is_seven_smooth(3));
    assert!(is_seven_smooth(4));
    assert!(is_seven_smooth(5));
    assert!(is_seven_smooth(6));
    assert!(is_seven_smooth(7));
    assert!(is_seven_smooth(8));
    assert!(is_seven_smooth(9));
    assert!(is_seven_smooth(10));
    assert!(!is_seven_smooth(11));
    assert!(!is_seven_smooth(13));
    assert!(is_seven_smooth(20160));
    assert_eq!(next_seven_smooth(20013), 20160);
}
