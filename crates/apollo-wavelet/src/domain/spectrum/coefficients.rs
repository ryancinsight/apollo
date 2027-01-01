//! Wavelet coefficient containers.

use crate::domain::contracts::error::{WaveletError, WaveletResult};
use leto::Array2;

/// Half-open bounds of detail level `level` (0 = finest) within a flat
/// detail buffer of the halving shape any `(len, levels)` DWT plan fixes:
/// `len - (len >> level)..len - (len >> (level + 1))`. Shared by
/// [`DwtCoefficients`]'s `f64` owner buffer and the typed per-storage flat
/// buffers, so both derive one level shape from `(len, levels)` instead of
/// storing it.
#[must_use]
pub(crate) const fn detail_level_bounds(len: usize, level: usize) -> (usize, usize) {
    (len - (len >> level), len - (len >> (level + 1)))
}

/// Multilevel DWT coefficient storage.
///
/// Detail levels are stored contiguously in one buffer, finest level first:
/// level `i` occupies `detail_level(i) = &details[len - (len >> i)..len - (len >> (i + 1))]`,
/// the halving level shape every `DwtPlan` fixes for its levels — one
/// allocation instead of one per level, and level access is a slice view
/// rather than a pointer chase.
#[derive(Debug, Clone, PartialEq)]
pub struct DwtCoefficients {
    len: usize,
    levels: usize,
    approximation: Vec<f64>,
    details: Vec<f64>,
}

impl DwtCoefficients {
    /// Create DWT coefficient storage from the flat detail buffer.
    ///
    /// # Errors
    /// `CoefficientShapeMismatch` unless `levels < usize::BITS as usize`,
    /// `approximation.len() == len >> levels`
    /// and `details.len() == len - (len >> levels)` — the two halves of the
    /// telescoping shape the level slices are derived from.
    pub fn new(
        len: usize,
        levels: usize,
        approximation: Vec<f64>,
        details: Vec<f64>,
    ) -> WaveletResult<Self> {
        if levels >= usize::BITS as usize
            || approximation.len() != len >> levels
            || details.len() != len - (len >> levels)
        {
            return Err(WaveletError::CoefficientShapeMismatch);
        }
        Ok(Self {
            len,
            levels,
            approximation,
            details,
        })
    }

    /// Return original signal length.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Return true when original signal length is zero.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Return decomposition levels.
    #[must_use]
    pub const fn levels(&self) -> usize {
        self.levels
    }

    /// Return the coarsest approximation coefficients.
    #[must_use]
    pub fn approximation(&self) -> &[f64] {
        &self.approximation
    }

    /// Return the flat detail buffer, finest level first.
    ///
    /// Level boundaries are derived from `(len, levels)`; prefer
    /// [`Self::detail_levels`] for per-level views.
    #[must_use]
    pub fn details(&self) -> &[f64] {
        &self.details
    }

    /// Iterate the detail levels, finest first, each as a contiguous slice.
    pub fn detail_levels(&self) -> impl DoubleEndedIterator<Item = &[f64]> {
        let len = self.len;
        (0..self.levels).map(move |level| self.detail_slice(len, level))
    }

    /// Return detail level `level` (0 = finest), or `None` when out of range.
    #[must_use]
    pub fn detail_level(&self, level: usize) -> Option<&[f64]> {
        (level < self.levels).then(|| self.detail_slice(self.len, level))
    }

    /// Level slice from the telescoping offsets; `level < self.levels` is the
    /// caller's proven invariant.
    fn detail_slice(&self, len: usize, level: usize) -> &[f64] {
        let (start, end) = detail_level_bounds(len, level);
        &self.details[start..end]
    }
}

/// CWT coefficient matrix with shape `(scales, samples)`.
#[derive(Debug, Clone, PartialEq)]
pub struct CwtCoefficients {
    scales: Vec<crate::WaveletScale>,
    values: Array2<f64>,
}

impl CwtCoefficients {
    /// Create CWT coefficient storage.
    #[must_use]
    pub fn new(scales: Vec<crate::WaveletScale>, values: Array2<f64>) -> Self {
        Self { scales, values }
    }

    /// Return CWT scales.
    #[must_use]
    pub fn scales(&self) -> &[crate::WaveletScale] {
        &self.scales
    }

    /// Return dense coefficient matrix.
    #[must_use]
    pub fn values(&self) -> &Array2<f64> {
        &self.values
    }
}
