//! Mellin scale-domain configuration.

use crate::domain::contracts::error::{MellinError, MellinResult};
use aequitas::systems::si::quantities::Dimensionless;
use serde::{Deserialize, Serialize};

/// Positive scale interval shared by a Mellin plan and the signal it reads.
///
/// The bounds are dimensionless. A Mellin scale is the positive integration
/// variable `r`, not a length. Storing both ends in one value stops a caller
/// from passing four adjacent raw bounds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScaleInterval {
    min: Dimensionless<f64>,
    max: Dimensionless<f64>,
}

impl ScaleInterval {
    /// Validate a positive, finite, strictly ordered interval.
    pub fn new(min: f64, max: f64) -> MellinResult<Self> {
        if !min.is_finite() || !max.is_finite() || min <= 0.0 || max <= 0.0 {
            return Err(MellinError::InvalidScaleBound);
        }
        if min >= max {
            return Err(MellinError::InvalidScaleOrder);
        }
        Ok(Self {
            min: Dimensionless::from_base(min),
            max: Dimensionless::from_base(max),
        })
    }

    /// Lower endpoint.
    #[must_use]
    pub const fn min(self) -> Dimensionless<f64> {
        self.min
    }

    /// Upper endpoint.
    #[must_use]
    pub const fn max(self) -> Dimensionless<f64> {
        self.max
    }

    /// Lower endpoint in the dimensionless base.
    #[must_use]
    pub(crate) fn min_base(self) -> f64 {
        *self.min.as_base()
    }

    /// Upper endpoint in the dimensionless base.
    #[must_use]
    pub(crate) fn max_base(self) -> f64 {
        *self.max.as_base()
    }
}

/// Real Mellin exponent `s` in `r^(s-1)`.
///
/// Distinct from a scale bound, so an exponent cannot be passed where an
/// endpoint belongs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MellinExponent(Dimensionless<f64>);

impl MellinExponent {
    /// A finite exponent.
    pub fn new(value: f64) -> MellinResult<Self> {
        if !value.is_finite() {
            return Err(MellinError::InvalidExponent);
        }
        Ok(Self(Dimensionless::from_base(value)))
    }

    /// The exponent as a dimensionless quantity.
    #[must_use]
    pub const fn value(self) -> Dimensionless<f64> {
        self.0
    }

    /// Base value used by the moment kernel.
    #[must_use]
    pub(crate) fn base(self) -> f64 {
        *self.0.as_base()
    }
}

/// Validated Mellin transform scale configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MellinScaleConfig {
    samples: usize,
    scales: ScaleInterval,
}

impl MellinScaleConfig {
    /// Create a validated Mellin scale configuration.
    pub fn new(samples: usize, scales: ScaleInterval) -> MellinResult<Self> {
        if samples == 0 {
            return Err(MellinError::EmptySampleCount);
        }
        Ok(Self { samples, scales })
    }

    /// Return sample count.
    #[must_use]
    pub const fn samples(self) -> usize {
        self.samples
    }

    /// Return the scale interval.
    #[must_use]
    pub const fn scales(self) -> ScaleInterval {
        self.scales
    }

    /// Return minimum scale.
    #[must_use]
    pub const fn min_scale(self) -> Dimensionless<f64> {
        self.scales.min
    }

    /// Return maximum scale.
    #[must_use]
    pub const fn max_scale(self) -> Dimensionless<f64> {
        self.scales.max
    }

    /// Minimum scale in the dimensionless base.
    #[must_use]
    pub(crate) fn min_scale_base(self) -> f64 {
        self.scales.min_base()
    }

    /// Maximum scale in the dimensionless base.
    #[must_use]
    pub(crate) fn max_scale_base(self) -> f64 {
        self.scales.max_base()
    }
}
