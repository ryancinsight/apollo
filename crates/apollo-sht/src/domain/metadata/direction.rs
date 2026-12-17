//! Polar and azimuth angles on the unit sphere.
//!
//! The two directions are distinct types so a caller cannot pass φ where θ
//! belongs. Both store an aequitas [`Angle`](aequitas::systems::si::quantities::Angle)
//! whose base unit is the radian.

use aequitas::systems::si::quantities::{Angle, AngularWavenumber, Wavenumber};
use aequitas::systems::si::units::{Degree, Radian};

/// Colatitude θ, measured from the positive z axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolarAngle(Angle<f64>);

/// Azimuth φ, measured from the positive x axis toward y.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Azimuth(Angle<f64>);

impl PolarAngle {
    /// Colatitude from a value already in radians.
    #[must_use]
    pub fn from_radians(radians: f64) -> Self {
        Self(Angle::from_unit::<Radian>(radians))
    }

    /// Colatitude from a value in degrees of arc.
    #[must_use]
    pub fn from_degrees(degrees: f64) -> Self {
        Self(Angle::from_unit::<Degree>(degrees))
    }

    /// The stored angle.
    #[must_use]
    pub const fn angle(self) -> Angle<f64> {
        self.0
    }

    /// Radians, the base unit. Kernels read this once per angle.
    #[must_use]
    pub fn radians(self) -> f64 {
        *self.0.as_base()
    }
}

impl Azimuth {
    /// Azimuth from a value already in radians.
    #[must_use]
    pub fn from_radians(radians: f64) -> Self {
        Self(Angle::from_unit::<Radian>(radians))
    }

    /// Azimuth from a value in degrees of arc.
    #[must_use]
    pub fn from_degrees(degrees: f64) -> Self {
        Self(Angle::from_unit::<Degree>(degrees))
    }

    /// The stored angle.
    #[must_use]
    pub const fn angle(self) -> Angle<f64> {
        self.0
    }

    /// Radians, the base unit. Kernels read this once per angle.
    #[must_use]
    pub fn radians(self) -> f64 {
        *self.0.as_base()
    }
}

/// One full turn in radians.
///
/// This is the aequitas bridge from a unit wavenumber to an angular
/// wavenumber, so the factor 2π is not written here. It is bit-identical to
/// `2 * π` for binary64, which the unit test pins, and therefore bit-identical
/// to `τ`.
#[must_use]
pub(crate) fn full_turn_radians() -> f64 {
    *AngularWavenumber::from_wavenumber(Wavenumber::from_base(1.0)).as_base()
}

/// `τ / count`, with `τ` taken from [`full_turn_radians`].
#[must_use]
pub(crate) fn full_turn_over(count: f64) -> f64 {
    full_turn_radians() / count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_turn_matches_two_pi_and_radian_round_trip_is_exact() {
        assert_eq!(
            full_turn_radians().to_bits(),
            (2.0 * std::f64::consts::PI).to_bits()
        );
        assert_eq!(
            full_turn_radians().to_bits(),
            std::f64::consts::TAU.to_bits()
        );
        let polar = PolarAngle::from_radians(std::f64::consts::PI);
        assert_eq!(polar.radians().to_bits(), std::f64::consts::PI.to_bits());
        let azimuth = Azimuth::from_degrees(180.0);
        let expected = Angle::<f64>::from_unit::<Degree>(180.0);
        assert_eq!(azimuth.angle(), expected);
        assert!(azimuth.radians().is_finite());
    }

    #[test]
    fn longitude_step_matches_tau_over_count() {
        for count in [1.0_f64, 4.0, 13.0, 360.0] {
            assert_eq!(
                full_turn_over(count).to_bits(),
                (std::f64::consts::TAU / count).to_bits()
            );
        }
    }
}
