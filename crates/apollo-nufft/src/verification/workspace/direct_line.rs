//! A single occupied +1 mode yields exp(iπx/2) for a period of four.
use super::{count_allocations, trace, Complex64, Length, UniformDomain1D};
use crate::application::execution::transform::dimension_1d::{
    dimension_1d_scratch_capacities, release_dimension_1d_scratch, DIRECT_PAR_OP_THRESHOLD,
};
use crate::nufft_type2_1d;
use leto::{Array1, Layout, VecStorage};
use tracing::info_span;

#[test]
fn logical_bins_survive_scheduling_transition() {
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    let domain = UniformDomain1D::new(4, Length::from_base(1.)).expect("four bins");
    let threshold = DIRECT_PAR_OP_THRESHOLD / 4;
    let points = (0..=threshold)
        .map(|i| Length::from_base(if i % 2 == 0 { 0. } else { 1. }))
        .collect::<Vec<_>>();
    let mut bins = [Complex64::default(); 4];
    bins[1] = Complex64::new(1., 0.);
    drop(arrange);
    for count in [threshold - 1, threshold, threshold + 1] {
        for (stride, offset, mode) in [(1, 2, 3), (-2, 8, 6)] {
            let arrange = info_span!("arrange", count, stride).entered();
            let mut backing = vec![Complex64::new(9., -7.); 4096];
            for index in [0, 1, 2, 3] {
                let slot = if stride < 0 {
                    offset - index * 2
                } else {
                    offset + index
                };
                backing[slot] = if slot == mode { bins[1] } else { bins[0] };
            }
            let input = Array1::new(
                Layout::try_new([4], [stride], offset).expect("valid strides"),
                VecStorage::new(backing),
            )
            .expect("offset bins");
            release_dimension_1d_scratch();
            drop(arrange);
            let act = info_span!("act").entered();
            let evaluate = || nufft_type2_1d(&input, &points[..count], domain);
            drop(evaluate());
            let (samples, allocations) = count_allocations(evaluate);
            let capacity = dimension_1d_scratch_capacities().0;
            release_dimension_1d_scratch();
            drop(act);
            let _assert = info_span!("assert").entered();
            assert_eq!(samples.len(), count);
            for (i, v) in samples.iter().enumerate() {
                if i % 2 == 0 {
                    assert_eq!(*v, bins[1]);
                } else {
                    assert_eq!(v.im, 1.);
                    assert!(v.re.abs() <= f64::EPSILON / 2.);
                }
            }
            assert!(input.iter().copied().eq(bins));
            assert_eq!(allocations, 1, "only the returned samples");
            if stride < 0 && count >= threshold {
                assert!((4..4096).contains(&capacity));
            } else {
                assert_eq!(capacity, 0);
            }
            assert_eq!(dimension_1d_scratch_capacities().0, 0);
        }
    }
}
#[test]
fn require_one_coefficient_per_bin() {
    let _trace = trace();
    for count in [3, 5] {
        let arrange = info_span!("arrange", count).entered();
        let domain = UniformDomain1D::new(4, Length::from_base(1.)).expect("four bins");
        let bins = Array1::from(vec![Complex64::new(2., -1.); count]);
        drop(arrange);
        let result = info_span!("act")
            .in_scope(|| std::panic::catch_unwind(|| nufft_type2_1d(&bins, &[], domain)));
        let _assert = info_span!("assert").entered();
        let error = result.expect_err("mismatched domain");
        assert!(error
            .downcast_ref::<String>()
            .is_some_and(|s| s.contains("coefficient count")));
    }
}
