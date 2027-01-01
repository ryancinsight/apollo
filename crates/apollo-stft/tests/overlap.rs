//! Exercise overlap admission and allocation through the public inverse.
use apollo_stft::{FrameLength, HopLength, StftError, StftPlan};
use eunomia::Complex64;
use leto::Array1;
use mnemosyne::counting::measure;
mod support;
use support::trace;

#[test]
fn inverse_checks_the_strict_weight_floor_without_temporary_storage() {
    let _trace = trace();
    // Every sample sees two frames. Weights are 2*t² or 2, so the exact
    // admission boundary is t = 2^-26. DC-only frames invert to a constant.
    let floor = f64::EPSILON.sqrt();
    for (t, accepted) in [
        (floor.next_down(), false),
        (floor, false),
        (floor.next_up(), true),
        (1.0, true),
    ] {
        let _case = tracing::info_span!("inverse_into", t, accepted).entered();
        let (plan, spectrum, mut output) = tracing::info_span!("arrange").in_scope(|| {
            let plan = StftPlan::with_window_values(
                FrameLength::new(8).expect("positive length"),
                HopLength::new(4).expect("positive length"),
                [t, 1.0, 1.0, 1.0, t, 1.0, 1.0, 1.0],
            )
            .expect("finite window");
            let mut bins =
                vec![Complex64::new(0.0, 0.0); plan.frame_count(16) * plan.spectrum_len()];
            for frame in bins.chunks_exact_mut(plan.spectrum_len()) {
                frame[0].re = 8.0;
            }
            (plan, Array1::from(bins), Array1::from(vec![-3.0; 16]))
        });
        let (result, counts) = tracing::info_span!("act").in_scope(|| {
            let mut warm = output.clone();
            assert_eq!(
                plan.inverse_into(&spectrum, 16, &mut warm).is_ok(),
                accepted
            );
            measure(|| plan.inverse_into(&spectrum, 16, &mut output))
        });
        let _assert = tracing::info_span!("assert").entered();
        if accepted {
            result.expect("admissible inverse");
            for (i, &sample) in output.iter().enumerate() {
                let expected = if i % 4 == 0 {
                    (2.0 * t) / (2.0 * (t * t))
                } else {
                    1.0
                };
                assert_eq!(sample.to_bits(), expected.to_bits());
            }
        } else {
            assert_eq!(result, Err(StftError::WindowNotOverlapAdd));
            assert!(output.iter().all(|&x| x == -3.0));
        }
        assert_eq!(
            (
                counts.allocations,
                counts.deallocations,
                counts.reallocations
            ),
            (0, 0, 0)
        );
    }
}

#[test]
fn admission_matches_full_frame_scatter() {
    let _trace = trace();
    for n in [7usize, 8] {
        for hop in 1..=n {
            for len in [n, n + 1, 4 * n + 3] {
                for edge in [0.0, -0.5, f64::MAX] {
                    let _case = tracing::info_span!("inverse_into", n, hop, len, edge).entered();
                    let (plan, spectrum, mut output, valid) = tracing::info_span!("arrange")
                        .in_scope(|| {
                            let mut window = vec![edge; n];
                            window[n / 2] = 1.0;
                            // Scatter every frame without assuming periodicity.
                            let mut energy = vec![0.0; len];
                            let frames = 1 + len.div_ceil(hop);
                            for m in 0..frames {
                                for (j, &w) in window.iter().enumerate() {
                                    if let Some(i) =
                                        (m * hop + j).checked_sub(n / 2).filter(|&i| i < len)
                                    {
                                        energy[i] += w * w;
                                    }
                                }
                            }
                            let max = energy.iter().copied().fold(0.0, f64::max);
                            let valid = energy.iter().all(|&w| w > f64::EPSILON * max);
                            let plan = StftPlan::with_window_values(
                                FrameLength::new(n).expect("positive length"),
                                HopLength::new(hop).expect("positive length"),
                                window,
                            )
                            .expect("finite window");
                            let spectrum = Array1::from(vec![
                                Complex64::new(0.0, 0.0);
                                frames * plan.spectrum_len()
                            ]);
                            (plan, spectrum, Array1::from(vec![-3.0; len]), valid)
                        });
                    let result = tracing::info_span!("act")
                        .in_scope(|| plan.inverse_into(&spectrum, len, &mut output));
                    let _assert = tracing::info_span!("assert").entered();
                    if valid {
                        result.expect("admissible inverse");
                        assert!(output.iter().all(|&x| x == 0.0));
                    } else {
                        assert_eq!(result, Err(StftError::WindowNotOverlapAdd));
                        assert!(output.iter().all(|&x| x == -3.0));
                    }
                }
            }
        }
    }
}

#[test]
fn window_validation_precedes_coefficient_generation() {
    use apollo_stft::Window;
    let _guard = trace();
    let windows = tracing::info_span!("arrange").in_scope(|| {
        [
            Window::Hann,
            Window::Hamming,
            Window::Blackman,
            Window::Tukey { alpha: 0.0 },
            Window::Tukey { alpha: 0.5 },
            Window::Tukey { alpha: 1.0 },
        ]
    });
    for window in windows {
        let (zero, one) = tracing::info_span!("act", ?window)
            .in_scope(|| (window.coefficients(0), window.coefficients(1)));
        let _assert = tracing::info_span!("assert", ?window).entered();
        assert_eq!(zero, Err(StftError::EmptyFrameLength));
        assert_eq!(one.expect("singleton").as_slice(), Some([1.0].as_slice()));
    }
    assert_eq!(
        Window::Tukey { alpha: f64::NAN }.coefficients(0),
        Err(StftError::InvalidWindowParameter)
    );
}
