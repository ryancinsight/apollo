//! Peak processing order, returned storage and validation.
mod support;

use apollo_stft::{estimate_peaks, PeakEstimationError};
use eunomia::Complex64;
use mnemosyne::counting::measure;
use std::num::NonZeroUsize;

#[test]
fn warm_ordering_allocates_only_the_owned_estimates() {
    let _guard = support::trace();
    let spectrum = tracing::info_span!("arrange").in_scope(|| {
        // For N=32 a unit cosine at an integral bin contributes 16 at
        // either image. All three positive peaks tie. DC comes last
        // in the requested output but absent from the estimate.
        let mut bins = [Complex64::new(0.0, 0.0); 32];
        for k in [3, 7, 11] {
            bins[k].re = 16.0;
            bins[32 - k].re = 16.0;
        }
        bins
    });
    let rounds = NonZeroUsize::new(3).expect("three passes");
    let warm = estimate_peaks(&spectrum, &[3, 7, 11, 0], rounds).expect("warm");
    for peaks in [&[11, 3, 7, 0][..], &[7, 3], &[11, 7, 3, 0], &[7], &[]] {
        let _case = tracing::info_span!("estimate_peaks", ?peaks).entered();
        let (result, cost) = tracing::info_span!("act")
            .in_scope(|| measure(|| estimate_peaks(&spectrum, peaks, rounds)));
        let _assert = tracing::info_span!("assert").entered();
        let values = result.expect("valid peaks");
        assert_eq!(values.len(), peaks.len());
        for (value, &k) in values.iter().zip(peaks) {
            if k == 0 {
                assert!(value.is_none());
                continue;
            }
            let tone = value.expect("resolved integer tone");
            assert_eq!(
                tone.position(),
                f64::from(u32::try_from(k).expect("small bin"))
            );
            assert_eq!(tone.amplitude(), 1.0);
            assert_eq!(tone.phase(), 0.0);
        }
        assert_eq!(
            cost.bytes_allocated,
            std::mem::size_of_val(values.as_slice())
        );
        assert_eq!(
            (cost.allocations, cost.reallocations, cost.deallocations),
            (usize::from(!peaks.is_empty()), 0, 0)
        );
    }
    assert_eq!(
        warm[0].expect("first result survives reuse").position(),
        3.0
    );
}

#[test]
fn equal_strength_uses_bin_order_and_preserves_requested_positions() {
    let _guard = support::trace();
    let spectrum = tracing::info_span!("arrange").in_scope(|| {
        let mut bins = [Complex64::new(0.0, 0.0); 32];
        for (k, re) in [
            (2, 2.0),
            (3, 16.0),
            (4, -3.0),
            (6, 4.0),
            (7, 16.0),
            (8, -2.0),
        ] {
            bins[k].re = re;
            bins[32 - k].re = re;
        }
        bins
    });
    let run = |peaks: &[usize], passes| {
        estimate_peaks(
            &spectrum,
            peaks,
            NonZeroUsize::new(passes).expect("positive passes"),
        )
        .expect("valid peaks")
    };
    let (first, reversed, later, ordered) = tracing::info_span!("act").in_scope(|| {
        (
            run(&[3], 1),
            run(&[7, 3], 1),
            run(&[7, 3], 3),
            run(&[3, 7], 3),
        )
    });
    let _assert = tracing::info_span!("assert").entered();
    assert!(first[0].is_some());
    assert_eq!(first[0], reversed[1]);
    assert_ne!(reversed[0], run(&[7], 1)[0]);
    assert_ne!(later, reversed);
    assert!(later.iter().all(Option::is_some));
    assert_eq!(later, [ordered[1], ordered[0]]);
    let (error, cost) = measure(|| estimate_peaks(&spectrum, &[7, 7, 32], NonZeroUsize::MIN));
    assert_eq!(error, Err(PeakEstimationError::DuplicatePeak { bin: 7 }));
    assert_eq!(cost.allocations, 0);
}

#[test]
fn large_permutation_retains_only_the_returned_vector() {
    let _guard = support::trace();
    let (bins, peaks) = tracing::info_span!("arrange").in_scope(|| {
        // Odd multiplication permutes residues modulo 1024. Spacing of
        // three bins isolates every peak's two adjacent bins. The real
        // DFT of amplitude A at k is exactly 4096 A at k and its mirror.
        let mut bins = vec![Complex64::new(0.0, 0.0); 8192];
        let mut peaks = Vec::with_capacity(1024);
        for i in 0..1024_u32 {
            let k = 3 * (1 + (i * 619) % 1024);
            let amplitude = f64::from(1 + k % 17);
            let index = usize::try_from(k).expect("index below 3073");
            bins[index].re = 4096.0 * amplitude;
            bins[8192 - index].re = bins[index].re;
            peaks.push(index);
        }
        (bins, peaks)
    });
    let (result, cost) = tracing::info_span!("act").in_scope(|| {
        let run = || estimate_peaks(&bins, &peaks, NonZeroUsize::MIN).expect("distinct bins");
        drop(run());
        measure(run)
    });
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(result.len(), peaks.len());
    for (&bin, value) in peaks.iter().zip(&result) {
        let tone = value.expect("isolated peak");
        let k = u32::try_from(bin).expect("small bin");
        assert_eq!(tone.position(), f64::from(k));
        assert_eq!(tone.amplitude(), f64::from(1 + k % 17));
        assert_eq!(tone.phase(), 0.0);
    }
    assert_eq!(
        cost.bytes_allocated,
        std::mem::size_of_val(result.as_slice())
    );
    assert_eq!(
        (cost.allocations, cost.reallocations, cost.deallocations),
        (1, 0, 0)
    );
}
