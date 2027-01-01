//! Public DWT ownership, shape and arithmetic contracts.
use apollo_fft::{CpuStorage, PrecisionProfile, F16};
use apollo_wavelet::{
    DiscreteWavelet, DwtCoefficients, DwtLetoCoefficients, DwtPlan, WaveletError, WaveletStorage,
};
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

#[test]
fn malformed_levels_do_not_repartition_samples() {
    let _trace = trace();
    let plan = DwtPlan::new(8, 2, DiscreteWavelet::Haar).expect("valid Haar plan");
    let array =
        |len| apollo_leto_interop::try_array1_from_slice(&vec![1.0; len]).expect("valid Leto band");
    for lengths in [&[3, 3][..], &[2, 4], &[6], &[4, 1, 1]] {
        let coeff = tracing::info_span!("arrange", ?lengths).in_scope(|| {
            DwtLetoCoefficients::new(8, 2, array(2), lengths.iter().copied().map(array).collect())
        });
        let results = tracing::info_span!("act").in_scope(|| {
            [
                plan.inverse_leto(&coeff),
                plan.inverse_leto_typed(&coeff, PrecisionProfile::HIGH_ACCURACY_F64),
            ]
        });
        tracing::info_span!("assert").in_scope(|| {
            for result in results {
                assert!(matches!(
                    result,
                    Err(WaveletError::CoefficientShapeMismatch)
                ));
            }
        });
    }
}

#[test]
fn invalid_shift_is_a_shape_error() {
    let _trace = trace();
    let levels = tracing::info_span!("arrange").in_scope(|| usize::BITS as usize);
    let result = tracing::info_span!("act")
        .in_scope(|| DwtCoefficients::new(2, levels, vec![1.0, 2.0], vec![]));
    tracing::info_span!("assert")
        .in_scope(|| assert_eq!(result, Err(WaveletError::CoefficientShapeMismatch)));
}

fn check<T: WaveletStorage + PartialEq + std::fmt::Debug>() {
    for levels in 1..=5 {
        let _case =
            tracing::info_span!("inverse", levels, storage = std::any::type_name::<T>()).entered();
        let plan = DwtPlan::new(32, levels, DiscreteWavelet::Haar).expect("valid Haar plan");
        let (approximation, details, expected) = tracing::info_span!("arrange").in_scope(|| {
            let n = 32 >> levels;
            let approximation: Vec<_> = (0..n).map(|i| T::from_cpu(3.0 - f64::from(i))).collect();
            let details: Vec<_> = (0..32 - n)
                .map(|i| T::from_cpu(f64::from(i) - 7.5))
                .collect();
            // Haar transpose sends each pair to its scaled sum and difference.
            let mut reference: Vec<_> = approximation
                .iter()
                .copied()
                .map(CpuStorage::to_cpu)
                .collect();
            let mut end = details.len();
            while end > 0 {
                let start = end - reference.len();
                reference = reference
                    .iter()
                    .zip(&details[start..end])
                    .flat_map(|(low, high)| {
                        let x = low * std::f64::consts::FRAC_1_SQRT_2;
                        let y = high.to_cpu() * std::f64::consts::FRAC_1_SQRT_2;
                        [x + y, x - y]
                    })
                    .collect();
                end = start;
            }
            (
                approximation,
                details,
                reference.into_iter().map(T::from_cpu).collect::<Vec<_>>(),
            )
        });
        let mut output = [T::from_cpu(0.0); 32];
        let run = |out: &mut [T]| {
            plan.inverse_typed_into(&approximation, &details, out, T::PROFILE)
                .expect("inverse")
        };
        let delta = tracing::info_span!("act").in_scope(|| {
            plan.inverse_typed_into(
                &vec![T::from_cpu(0.0); approximation.len()],
                &vec![T::from_cpu(0.0); details.len()],
                &mut output,
                T::PROFILE,
            )
            .expect("warm inverse");
            output.fill(T::from_cpu(1.0));
            measure(|| run(&mut output)).1
        });
        tracing::info_span!("assert").in_scope(|| {
            assert_eq!(output.as_slice(), expected);
            assert_eq!(
                (delta.allocations, delta.reallocations, delta.deallocations),
                (0, 0, 0)
            );
        });
    }
}

#[test]
fn warm_inverse_uses_only_supplied_output_and_reused_workspace() {
    let _trace = trace();
    check::<f64>();
    check::<f32>();
    check::<F16>();
}

fn forward_contract<T: WaveletStorage + PartialEq + std::fmt::Debug>() {
    let signal: Vec<_> = (0..32)
        .map(|i| T::from_cpu(f64::from(i * i - 6 * i + 1) / 8.0))
        .collect();
    for levels in 1..=5 {
        let _case =
            tracing::info_span!("forward", levels, storage = std::any::type_name::<T>()).entered();
        let (plan, mut approximation, mut details, expected, detail) =
            tracing::info_span!("arrange").in_scope(|| {
                let plan =
                    DwtPlan::new(32, levels, DiscreteWavelet::Haar).expect("valid Haar plan");
                let mut low: Vec<_> = signal.iter().copied().map(T::to_cpu).collect();
                let mut detail = Vec::new();
                for _ in 0..levels {
                    low = low
                        .chunks_exact(2)
                        .map(|pair| {
                            let x = pair[0] * std::f64::consts::FRAC_1_SQRT_2;
                            let y = pair[1] * std::f64::consts::FRAC_1_SQRT_2;
                            detail.push(T::from_cpu(x - y));
                            x + y
                        })
                        .collect();
                }
                (
                    plan,
                    vec![T::from_cpu(0.0); low.len()],
                    vec![T::from_cpu(0.0); detail.len()],
                    low.into_iter().map(T::from_cpu).collect::<Vec<_>>(),
                    detail,
                )
            });
        let delta = tracing::info_span!("act").in_scope(|| {
            plan.forward_typed_into(
                &[T::from_cpu(0.0); 32],
                &mut approximation,
                &mut details,
                T::PROFILE,
            )
            .expect("warm forward");
            measure(|| {
                plan.forward_typed_into(&signal, &mut approximation, &mut details, T::PROFILE)
                    .expect("forward")
            })
            .1
        });
        tracing::info_span!("assert").in_scope(|| {
            assert_eq!(approximation, expected);
            assert_eq!(details, detail);
            assert_eq!(
                (delta.allocations, delta.reallocations, delta.deallocations),
                (0, 0, 0)
            );
        });
    }
}

#[test]
fn warm_forward_borrows_input_and_writes_supplied_buffers() {
    let _trace = trace();
    forward_contract::<f64>();
    forward_contract::<f32>();
    forward_contract::<F16>();
}

#[test]
fn strided_four_tap_bands_match_periodic_matrix_and_transpose() {
    let _trace = trace();
    // D4 taps in declared order. Keep repeated matrix columns at N=2.
    let low_taps = [
        0.482_962_913_144_534_1,
        0.836_516_303_737_807_9,
        0.224_143_868_042_013_4,
        -0.129_409_522_551_260_34,
    ];
    let high_taps = [low_taps[3], -low_taps[2], low_taps[1], -low_taps[0]];
    for levels in 1..=5 {
        let _case = tracing::info_span!("Daubechies4", levels).entered();
        let (plan, source, expected, rows, signal) =
            tracing::info_span!("arrange").in_scope(|| {
                let plan =
                    DwtPlan::new(32, levels, DiscreteWavelet::Daubechies4).expect("valid D4 plan");
                let mut low: Vec<_> = (0..32).map(|i| f64::from(13 * i % 19 - 9)).collect();
                let source = leto::Array1::from_shape_vec(
                    [64],
                    low.iter().flat_map(|&x| [x, f64::NAN]).collect(),
                )
                .expect("valid interleaved source");
                let mut rows = Vec::new();
                for _ in 0..levels {
                    let apply = |filter: [f64; 4]| {
                        (0..low.len())
                            .step_by(2)
                            .map(|i| {
                                filter
                                    .iter()
                                    .enumerate()
                                    .fold(0.0, |sum, (j, tap)| sum + tap * low[(i + j) % low.len()])
                            })
                            .collect::<Vec<_>>()
                    };
                    rows.push(apply(high_taps));
                    low = apply(low_taps);
                }
                let mut signal = low.clone();
                for row in rows.iter().rev() {
                    let n = 2 * row.len();
                    signal = (0..n)
                        .map(|col| {
                            let mut value = 0.0;
                            for (r, (&approximation, &details)) in
                                signal.iter().zip(row).enumerate()
                            {
                                for tap in 0..4 {
                                    if (2 * r + tap) % n == col {
                                        value += low_taps[tap] * approximation
                                            + high_taps[tap] * details;
                                    }
                                }
                            }
                            value
                        })
                        .collect();
                }
                (plan, source, low, rows, signal)
            });
        let (bands, restored, typed) = tracing::info_span!("act").in_scope(|| {
            let view = source
                .slice_with::<1>(&[leto::SliceArg::range(Some(0), None, 2)])
                .expect("valid stride");
            let bands = plan.forward_leto(view).expect("strided forward");
            let restored = plan.inverse_leto(&bands).expect("native inverse");
            let typed = plan
                .inverse_leto_typed(&bands, PrecisionProfile::HIGH_ACCURACY_F64)
                .expect("typed inverse");
            (bands, restored, typed)
        });
        tracing::info_span!("assert").in_scope(|| {
            assert_eq!(
                bands.approximation().as_slice().expect("contiguous result"),
                expected
            );
            assert_eq!(bands.details().len(), rows.len());
            for (band, row) in bands.details().iter().zip(rows) {
                assert_eq!(band.as_slice().expect("contiguous result"), row);
            }
            assert_eq!(restored.as_slice().expect("contiguous result"), signal);
            assert_eq!(typed.as_slice().expect("contiguous result"), signal);
        });
    }
}
