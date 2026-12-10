//! Provider-neutral staged radix execution parameters.

use super::kernel::FftParams;

/// Value parameters for one typed radix-two execution plan.
///
/// Apollo derives the stage values for each provider's typed dispatch.
pub(crate) struct RadixStages {
    pub(crate) bit_reverse: FftParams,
    pub(crate) butterflies: Box<[FftParams]>,
    pub(crate) inverse_scale: Option<FftParams>,
    pub(crate) fft_len: u32,
    #[cfg(feature = "wgpu")]
    pub(crate) radix_four: bool,
}

impl RadixStages {
    fn params(
        fft_len: u32,
        stage: u32,
        inverse: u32,
        batch_count: u32,
        root_half: u32,
        scale_index: u32,
    ) -> FftParams {
        FftParams {
            n: fft_len,
            stage,
            inverse,
            batch_count,
            root_half,
            scale_index,
            padding: [0; 2],
        }
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn empty() -> Self {
        Self {
            bit_reverse: Self::params(0, 0, 0, 0, 0, 0),
            butterflies: Box::default(),
            inverse_scale: None,
            fft_len: 0,
            radix_four: false,
        }
    }

    pub(crate) fn radix_two(
        fft_len: u32,
        batch_count: u32,
        inverse: bool,
        root_half: u32,
        scale_index: u32,
    ) -> Self {
        Self::new(fft_len, batch_count, inverse, root_half, scale_index, 1)
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn radix_four(
        fft_len: u32,
        batch_count: u32,
        inverse: bool,
        root_half: u32,
        scale_index: u32,
    ) -> Self {
        Self::new(fft_len, batch_count, inverse, root_half, scale_index, 2)
    }

    fn new(
        fft_len: u32,
        batch_count: u32,
        inverse: bool,
        root_half: u32,
        scale_index: u32,
        radix_log2: u32,
    ) -> Self {
        debug_assert!(fft_len.is_power_of_two());
        debug_assert_eq!(fft_len.trailing_zeros() % radix_log2, 0);
        let bit_reverse = Self::params(
            fft_len,
            0,
            u32::from(inverse),
            batch_count,
            root_half,
            scale_index,
        );
        let butterflies = (0..fft_len.trailing_zeros() / radix_log2)
            .map(|stage| FftParams {
                stage,
                ..bit_reverse
            })
            .collect();
        Self {
            bit_reverse,
            butterflies,
            inverse_scale: inverse.then_some(bit_reverse),
            fft_len,
            #[cfg(feature = "wgpu")]
            radix_four: radix_log2 == 2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RadixStages;

    #[test]
    fn radix_two_emits_ordered_stages_and_inverse_only_scale() {
        let forward = RadixStages::radix_two(16, 3, false, 32, 68);
        let inverse = RadixStages::radix_two(16, 3, true, 32, 68);
        for (index, (forward, inverse)) in forward
            .butterflies
            .iter()
            .zip(&inverse.butterflies)
            .enumerate()
        {
            assert_eq!(forward.stage, index as u32);
            assert_eq!(inverse.stage, index as u32);
            assert_eq!(
                (
                    inverse.n,
                    inverse.batch_count,
                    inverse.root_half,
                    inverse.scale_index
                ),
                (16, 3, 32, 68)
            );
            assert_eq!((forward.inverse, inverse.inverse), (0, 1));
        }
        assert_eq!(forward.butterflies.len(), 4);
        assert_eq!(inverse.butterflies.len(), 4);
        assert!(forward.inverse_scale.is_none());
        assert_eq!(inverse.inverse_scale.expect("inverse scale").stage, 0);
        assert!(RadixStages::radix_two(1, 1, false, 0, 0)
            .butterflies
            .is_empty());
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn radix_four_folds_two_binary_stages_per_pass() {
        let plan = RadixStages::radix_four(64, 2, true, 32, 70);
        assert!(plan.radix_four);
        assert_eq!(
            plan.butterflies.iter().map(|p| p.stage).collect::<Vec<_>>(),
            [0, 1, 2]
        );
        assert_eq!(plan.inverse_scale.expect("inverse scale").scale_index, 70);
    }
}
