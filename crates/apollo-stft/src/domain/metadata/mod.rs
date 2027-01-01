//! STFT metadata: validated configuration for the short-time Fourier transform.

use crate::domain::contracts::error::{StftError, StftResult};
use aequitas::systems::si::quantities::Frequency;
use core::num::NonZeroUsize;
use serde::{Deserialize, Serialize};

/// Frame length in samples. Distinct from [`HopLength`] so the two counts
/// cannot be swapped.
///
/// ```compile_fail
/// use apollo_stft::{FrameLength, HopLength, StftPlan};
/// let frame = FrameLength::new(8).unwrap();
/// let hop = HopLength::new(4).unwrap();
/// let _swapped = StftPlan::new(hop, frame);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(transparent)]
pub struct FrameLength(NonZeroUsize);

/// Hop length in samples. Distinct from [`FrameLength`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(transparent)]
pub struct HopLength(NonZeroUsize);

impl FrameLength {
    /// A positive frame length.
    pub const fn new(samples: usize) -> StftResult<Self> {
        match NonZeroUsize::new(samples) {
            Some(count) => Ok(Self(count)),
            None => Err(StftError::EmptyFrameLength),
        }
    }

    /// Sample count.
    #[must_use]
    pub const fn samples(self) -> usize {
        self.0.get()
    }
}

impl HopLength {
    /// A positive hop length.
    pub const fn new(samples: usize) -> StftResult<Self> {
        match NonZeroUsize::new(samples) {
            Some(count) => Ok(Self(count)),
            None => Err(StftError::EmptyHopSize),
        }
    }

    /// Sample count.
    #[must_use]
    pub const fn samples(self) -> usize {
        self.0.get()
    }
}

/// Validated STFT configuration: frame length and hop size.
///
/// # Invariants
/// `frame_len > 0`, `hop_len > 0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StftConfig {
    frame_len: FrameLength,
    hop_len: HopLength,
    sample_rate: Option<Frequency<f64>>,
}

impl StftConfig {
    /// Create a configuration from two positive sample counts.
    ///
    /// Both length types enforce positivity during construction and
    /// deserialization. Plan validation separately checks the hop against
    /// the frame length.
    pub fn new(frame_len: FrameLength, hop_len: HopLength) -> Self {
        Self {
            frame_len,
            hop_len,
            sample_rate: None,
        }
    }

    /// Attach a sample rate. Peak frequencies are `position * rate / frame`.
    #[must_use]
    pub fn with_sample_rate(mut self, sample_rate: Frequency<f64>) -> Self {
        self.sample_rate = Some(sample_rate);
        self
    }

    /// Return the frame length in samples.
    #[must_use]
    pub const fn frame_len(self) -> usize {
        self.frame_len.samples()
    }

    /// Return the hop length in samples.
    #[must_use]
    pub const fn hop_len(self) -> usize {
        self.hop_len.samples()
    }

    /// Frame length newtype.
    #[must_use]
    pub const fn frame(self) -> FrameLength {
        self.frame_len
    }

    /// Hop length newtype.
    #[must_use]
    pub const fn hop(self) -> HopLength {
        self.hop_len
    }

    /// Optional sample rate.
    #[must_use]
    pub const fn sample_rate(self) -> Option<Frequency<f64>> {
        self.sample_rate
    }
}
