//! Wavelet family descriptors.

use crate::domain::contracts::error::{WaveletError, WaveletResult};
use aequitas::systems::si::quantities::{Angle, Dimensionless};
use aequitas::systems::si::units::Radian;
use serde::{Deserialize, Serialize};

/// Positive CWT scale in normalized samples.
///
/// Distinct from a raw `f64` so a scale cannot be passed where a sample index
/// or a carrier belongs. The value is dimensionless normalized time: aequitas
/// has no sample-count dimension, and a physical [`aequitas::systems::si::quantities::Time`]
/// would claim seconds the transform does not have.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WaveletScale(Dimensionless<f64>);

impl WaveletScale {
    /// A finite scale strictly greater than zero, in samples.
    pub fn samples(value: f64) -> WaveletResult<Self> {
        if !value.is_finite() || value <= 0.0 {
            return Err(WaveletError::InvalidScale);
        }
        Ok(Self(Dimensionless::from_base(value)))
    }

    /// Sample count stored in the dimensionless base.
    #[must_use]
    pub fn value(self) -> f64 {
        *self.0.as_base()
    }
}

/// Orthogonal supported wavelets supported by the DWT plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiscreteWavelet {
    /// Haar wavelet, also known as Daubechies-1.
    Haar,
    /// Daubechies-4 orthogonal wavelet.
    Daubechies4,
}

/// Continuous analysis wavelets supported by the CWT plan.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ContinuousWavelet {
    /// Ricker wavelet, also known as the Mexican hat wavelet.
    Ricker,
    /// Real Morlet wavelet with angular carrier frequency `omega0`.
    ///
    /// # Admissibility theorem
    ///
    /// Apollo uses the DC-corrected real Morlet wavelet
    ///
    /// `psi(t) = pi^(-1/4) (cos(omega0 t) - exp(-omega0^2/2)) exp(-t^2/2)`.
    ///
    /// Since `int cos(omega0 t) exp(-t^2/2) dt = sqrt(2pi) exp(-omega0^2/2)`
    /// and `int exp(-t^2/2) dt = sqrt(2pi)`, subtracting
    /// `exp(-omega0^2/2)` gives zero integral and therefore zero DC response
    /// in the continuous limit.
    Morlet {
        /// Phase advance per normalized sample.
        ///
        /// The base unit is the radian. This is not
        /// [`AngularFrequency`](aequitas::systems::si::quantities::AngularFrequency),
        /// which is radians per second: the carrier has no physical time unit.
        omega0: Angle<f64>,
    },
}

impl ContinuousWavelet {
    /// Reject a non-finite Morlet carrier. Ricker has no carrier.
    pub fn validate(self) -> WaveletResult<()> {
        if let Self::Morlet { omega0 } = self {
            if !omega0.as_base().is_finite() {
                return Err(WaveletError::InvalidCarrier);
            }
        }
        Ok(())
    }

    /// Morlet carrier in radians per sample, or zero for Ricker.
    #[must_use]
    pub fn carrier_radians(self) -> f64 {
        match self {
            Self::Ricker => 0.0,
            Self::Morlet { omega0 } => *omega0.as_base(),
        }
    }
}

/// Morlet carrier from a radian value.
#[must_use]
pub fn morlet_carrier(radians_per_sample: f64) -> Angle<f64> {
    Angle::from_unit::<Radian>(radians_per_sample)
}
