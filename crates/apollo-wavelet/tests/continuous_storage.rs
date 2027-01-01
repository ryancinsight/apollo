//! Exercise public CWT destinations across the convolution boundary.
use apollo_fft::F16;
use apollo_wavelet::{ContinuousWavelet, CwtPlan, WaveletError, WaveletScale, WaveletStorage};
use leto::{Array2, Layout, VecStorage};
use mnemosyne::counting::{measure, CountingAllocator};
use std::alloc::System;

#[global_allocator]
static HOST: CountingAllocator<System> = CountingAllocator::new(System);

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

fn plan(n: usize) -> CwtPlan {
    CwtPlan::new(
        n,
        [0.5, 1.25, 3.0]
            .map(|s| WaveletScale::samples(s).expect("positive scale"))
            .to_vec(),
        ContinuousWavelet::Ricker,
    )
    .expect("valid plan")
}

fn warm<T: WaveletStorage + std::fmt::Debug + PartialEq>(n: usize) {
    let _case = tracing::info_span!("transform", n, storage = std::any::type_name::<T>()).entered();
    let (plan, input, mut output) = tracing::info_span!("arrange").in_scope(|| {
        let mut input = vec![T::from_cpu(0.0); n];
        input[n / 2] = T::from_cpu(-2.0);
        (plan(n), input, Array2::from_elem([3, n], T::from_cpu(0.0)))
    });
    let delta = tracing::info_span!("act").in_scope(|| {
        plan.transform_typed_into(&vec![T::from_cpu(1.0); n], &mut output, T::PROFILE)
            .expect("warm");
        measure(|| {
            plan.transform_typed_into(&input, &mut output, T::PROFILE)
                .expect("transform")
        })
        .1
    });
    tracing::info_span!("assert").in_scope(|| {
        let expected = plan
            .transform(&input.iter().copied().map(T::to_cpu).collect::<Vec<_>>())
            .expect("owned");
        for (&value, &owner) in output.iter().zip(expected.values().iter()) {
            assert_eq!(value, T::from_cpu(owner));
        }
        assert!(output.iter().any(|x| x.to_cpu() < 0.0));
        assert_eq!(
            (delta.allocations, delta.reallocations, delta.deallocations),
            (0, 0, 0)
        );
    });
}

#[test]
fn warm_direct() {
    let _trace = trace();
    warm::<f32>(7);
    warm::<F16>(7);
    warm::<f64>(7);
}
#[test]
fn warm_spectrum() {
    let _trace = trace();
    for n in [8, 13, 9, 8] {
        warm::<f32>(n);
        warm::<F16>(n);
        warm::<f64>(n);
    }
}

fn check_layout<T: WaveletStorage + std::fmt::Debug + PartialEq>(n: usize) {
    let _case = tracing::info_span!("layout", n, storage = std::any::type_name::<T>()).entered();
    let padding = T::from_cpu(42.0);
    let (input, mut reversed, mut overlap) = tracing::info_span!("arrange").in_scope(|| {
        let pitch = isize::try_from(n + 1).expect("bounded pitch");
        let destination = |strides, offset| {
            Array2::new(
                Layout::try_new([3, n], strides, offset).expect("bounded"),
                VecStorage::generate(3 * (n + 1), || padding),
            )
            .expect("storage")
        };
        let mut input = vec![T::from_cpu(0.0); n];
        input[1] = T::from_cpu(1.0);
        (
            input,
            destination([pitch, -1], n - 1),
            destination([2, 1], 0),
        )
    });
    let plan = plan(n);
    let results = tracing::info_span!("act").in_scope(|| {
        (
            plan.transform_typed_into(&input, &mut reversed, T::PROFILE),
            plan.transform_typed_into(&input, &mut overlap, T::PROFILE),
        )
    });
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(
            results,
            (Ok(()), Err(WaveletError::CoefficientShapeMismatch))
        );
        assert!(overlap
            .into_storage()
            .into_inner()
            .iter()
            .all(|&v| v == padding));
        let mut signal = vec![0.0; n];
        signal[1] = 1.0;
        let reference = plan.transform(&signal).expect("owned");
        let physical = reversed.into_storage().into_inner();
        for (row, expected) in physical.chunks_exact(n + 1).zip(
            reference
                .values()
                .as_slice()
                .expect("dense")
                .chunks_exact(n),
        ) {
            assert_eq!(row[n], padding);
            for (&value, &owner) in row[..n].iter().rev().zip(expected) {
                assert_eq!(value, T::from_cpu(owner));
            }
        }
    });
}

#[test]
fn checked_layouts_preserve_padding_and_reject_aliases() {
    let _trace = trace();
    for n in [7, 8, 13] {
        check_layout::<f32>(n);
        check_layout::<F16>(n);
        check_layout::<f64>(n);
    }
}

#[test]
fn strided_impulse_matches_closed_form_across_reuse() {
    use apollo_wavelet::infrastructure::kernel::continuous::convolution::{
        transform_len, CwtSpectrum,
    };
    fn traits<
        T: Send + Sync + Clone + std::fmt::Debug + std::panic::UnwindSafe + std::panic::RefUnwindSafe,
    >() {
    }
    traits::<CwtSpectrum>();
    let _trace = trace();
    for n in [13, 9, 8, 7, 1, 13] {
        let (plan, src) = tracing::info_span!("arrange", n).in_scope(|| {
            let samples = (0..n)
                .flat_map(|i| [if i == n / 2 { -2.0 } else { 0.0 }, f64::NAN])
                .collect();
            (
                plan(n),
                leto::Array1::from_shape_vec([2 * n], samples).expect("interleaved"),
            )
        });
        let actual = tracing::info_span!("act").in_scope(|| {
            let view = src
                .slice_with::<1>(&[leto::SliceArg::range(Some(0), None, 2)])
                .expect("stride");
            plan.transform_leto(view).expect("valid signal")
        });
        tracing::info_span!("assert").in_scope(|| {
            let exact = |i| f64::from(u32::try_from(i).expect("small index"));
            for (row, scale) in actual
                .as_slice()
                .expect("dense")
                .chunks_exact(n)
                .zip(plan.scales())
            {
                let scale = scale.value();
                let ricker = |lag: f64| {
                    let t = lag / scale;
                    2.0 / (3.0_f64.sqrt() * std::f64::consts::PI.powf(0.25))
                        * (1.0 - t * t)
                        * (-0.5 * t * t).exp()
                        / scale.sqrt()
                };
                // The plan's direct-vs-FFT error bound for an impulse of norm 2.
                let norm = (0..2 * n - 1)
                    .map(|i| ricker(exact(i) - exact(n - 1)).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let bound =
                    (exact(n) + 8.0 * exact(transform_len(n)).log2()) * f64::EPSILON * 2.0 * norm;
                for (i, value) in row.iter().enumerate() {
                    let expected = -2.0 * ricker(exact(n / 2) - exact(i));
                    assert!(
                        (value - expected).abs() <= bound,
                        "n={n} shift={i} actual={value} expected={expected} bound={bound}"
                    );
                }
            }
        });
    }
}

#[test]
fn convolution_bound_never_wraps_to_a_shorter_buffer() {
    use apollo_wavelet::infrastructure::kernel::continuous::convolution::transform_len;
    let _trace = trace();
    let largest = tracing::info_span!("arrange").in_scope(|| 1usize << (usize::BITS - 2));
    let (accepted, rejected) = tracing::info_span!("act").in_scope(|| {
        (
            transform_len(largest),
            [largest + 1, 2 * largest, usize::MAX]
                .map(|n| std::panic::catch_unwind(|| transform_len(n))),
        )
    });
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(accepted, 2 * largest);
        assert!(rejected.into_iter().all(|result| result.is_err()));
    });
}
