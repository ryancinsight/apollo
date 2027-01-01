//! Uniform periodic domain descriptors for NUFFT plans.

use aequitas::systems::si::quantities::{AngularWavenumber, Length};
use gaia_cartesian::uniform_displacement;
use serde::{Deserialize, Serialize};
use thiserror::Error;

mod decode;

/// NUFFT metadata validation error.
#[derive(Debug, Error, Clone, PartialEq)]
#[error("invalid NUFFT metadata field {field}: {value} ({reason})")]
pub struct NufftMetadataError {
    field: &'static str,
    value: String,
    reason: &'static str,
}

impl NufftMetadataError {
    fn validation(field: &'static str, value: impl ToString, reason: &'static str) -> Self {
        Self {
            field,
            value: value.to_string(),
            reason,
        }
    }
}

/// Uniform 1D periodic domain descriptor used by NUFFT surfaces.
///
/// `dx` is a displacement. Sample coordinates that use this domain are the
/// same kind of displacement from the domain origin.
///
/// TODO(aequitas#212): replace these `Length` displacements with the affine
/// position type once aequitas distinguishes a position from a displacement.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "decode::UniformDomain1D")]
pub struct UniformDomain1D {
    /// Number of uniform samples or Fourier bins.
    pub(crate) n: usize,
    /// Spatial step, stored in metres.
    pub(crate) dx: Length<f64>,
}

/// Validate the same physical displacement returned by the descriptor.
fn check_period(
    field: &'static str,
    n: usize,
    step: Length<f64>,
) -> Result<(), NufftMetadataError> {
    let period = uniform_displacement(n as f64, step);
    if !period.as_base().is_finite() {
        return Err(NufftMetadataError::validation(
            field,
            step.as_base(),
            "period must be finite",
        ));
    }
    Ok(())
}

impl UniformDomain1D {
    /// Create a validated 1D uniform domain descriptor.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty domain, invalid spacing or a nonfinite period.
    pub fn new(n: usize, dx: Length<f64>) -> Result<Self, NufftMetadataError> {
        let step = *dx.as_base();
        if n == 0 {
            return Err(NufftMetadataError::validation("n", n, "must be > 0"));
        }
        if !step.is_finite() || step <= 0.0 {
            return Err(NufftMetadataError::validation(
                "dx",
                step,
                "must be finite and > 0",
            ));
        }
        check_period("dx", n, dx)?;
        Ok(Self { n, dx })
    }

    /// Number of uniform samples or Fourier bins.
    #[must_use]
    pub const fn n(self) -> usize {
        self.n
    }

    /// Spatial step.
    #[must_use]
    pub const fn spacing(self) -> Length<f64> {
        self.dx
    }

    /// Physical periodic domain length `n · dx`.
    #[must_use]
    pub fn length(self) -> Length<f64> {
        uniform_displacement(self.n as f64, self.dx)
    }

    /// [`Self::length`] in metres.
    #[must_use]
    pub(crate) fn length_base(self) -> f64 {
        *self.length().as_base()
    }
}

/// Axis counts of a 3D NUFFT grid, named so `x`, `y` and `z` cannot be
/// swapped by argument position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridShape {
    /// Sample count along x.
    pub x: usize,
    /// Sample count along y.
    pub y: usize,
    /// Sample count along z.
    pub z: usize,
}

/// Per-axis spacing of a 3D NUFFT grid.
///
/// Each spacing is a displacement. A position on the grid is a displacement
/// from the domain origin along the same axis.
///
/// TODO(aequitas#212): an affine position type would own coordinates that are
/// not displacements.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AxisSpacing {
    /// Spacing along x.
    pub x: Length<f64>,
    /// Spacing along y.
    pub y: Length<f64>,
    /// Spacing along z.
    pub z: Length<f64>,
}

/// One non-uniform 3D sample, as displacements from the domain origin.
///
/// Field order is the grid axis order: `x`, then `y`, then `z`.
///
/// TODO(aequitas#212): replace `Length` with the affine position type.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct SamplePosition3D {
    /// Displacement along x.
    pub x: Length<f64>,
    /// Displacement along y.
    pub y: Length<f64>,
    /// Displacement along z.
    pub z: Length<f64>,
}

/// Uniform 3D periodic grid descriptor used by NUFFT surfaces.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "decode::UniformGrid3D")]
pub struct UniformGrid3D {
    /// X dimension.
    pub(crate) nx: usize,
    /// Y dimension.
    pub(crate) ny: usize,
    /// Z dimension.
    pub(crate) nz: usize,
    /// X spacing.
    pub(crate) dx: Length<f64>,
    /// Y spacing.
    pub(crate) dy: Length<f64>,
    /// Z spacing.
    pub(crate) dz: Length<f64>,
}

impl UniformGrid3D {
    /// Create a validated 3D uniform grid descriptor.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty axis, invalid spacing, nonfinite period or unrepresentable volume.
    pub fn new(shape: GridShape, spacing: AxisSpacing) -> Result<Self, NufftMetadataError> {
        let dx = *spacing.x.as_base();
        let dy = *spacing.y.as_base();
        let dz = *spacing.z.as_base();
        if shape.x == 0 {
            return Err(NufftMetadataError::validation("nx", shape.x, "must be > 0"));
        }
        if shape.y == 0 {
            return Err(NufftMetadataError::validation("ny", shape.y, "must be > 0"));
        }
        if shape.z == 0 {
            return Err(NufftMetadataError::validation("nz", shape.z, "must be > 0"));
        }
        for (field, value) in [("dx", dx), ("dy", dy), ("dz", dz)] {
            if !value.is_finite() || value <= 0.0 {
                return Err(NufftMetadataError::validation(
                    field,
                    value,
                    "must be finite and > 0",
                ));
            }
        }
        check_period("dx", shape.x, spacing.x)?;
        check_period("dy", shape.y, spacing.y)?;
        check_period("dz", shape.z, spacing.z)?;
        // Preserve NUFFT field diagnostics above. Delegate element-count
        // admission to the same descriptor used by dense FFT plans.
        apollo_fft::Shape3D::new(shape.x, shape.y, shape.z).map_err(|error| {
            NufftMetadataError::validation("shape", error, "volume must fit usize")
        })?;
        Ok(Self {
            nx: shape.x,
            ny: shape.y,
            nz: shape.z,
            dx: spacing.x,
            dy: spacing.y,
            dz: spacing.z,
        })
    }

    /// Sample count along x.
    #[must_use]
    pub const fn nx(self) -> usize {
        self.nx
    }

    /// Sample count along y.
    #[must_use]
    pub const fn ny(self) -> usize {
        self.ny
    }

    /// Sample count along z.
    #[must_use]
    pub const fn nz(self) -> usize {
        self.nz
    }

    /// Spacing along x, y and z.
    #[must_use]
    pub const fn spacing(self) -> AxisSpacing {
        AxisSpacing {
            x: self.dx,
            y: self.dy,
            z: self.dz,
        }
    }

    /// Physical periodic domain lengths `n · dx` on each axis.
    #[must_use]
    pub fn lengths(self) -> [Length<f64>; 3] {
        [
            uniform_displacement(self.nx as f64, self.dx),
            uniform_displacement(self.ny as f64, self.dy),
            uniform_displacement(self.nz as f64, self.dz),
        ]
    }

    /// [`Self::lengths`] in metres, in axis order `(x, y, z)`.
    #[must_use]
    pub(crate) fn lengths_base(self) -> (f64, f64, f64) {
        let [x, y, z] = self.lengths();
        (*x.as_base(), *y.as_base(), *z.as_base())
    }
}

/// Angular wavenumber `2π / length` in radians per metre.
///
/// The factor `2π` is [`AngularWavenumber::from_wavelength`]. For every finite
/// positive length this is bit-identical to `2 * π / length`, because binary64
/// `τ` is exactly `2 * π` and division by a common positive length preserves
/// that equality.
#[must_use]
pub(crate) fn radians_per_metre(length: f64) -> f64 {
    AngularWavenumber::from_wavelength(Length::from_base(length)).into_base()
}

/// One full turn in radians: the angular wavenumber of a unit wavenumber.
///
/// Bit-identical to `2 * π` when that product equals τ, which the unit test
/// pins. Kernels that historically multiplied by `2π` before dividing by a
/// length keep that association.
#[must_use]
pub(crate) fn full_turn_radians() -> f64 {
    use aequitas::systems::si::quantities::Wavenumber;
    *AngularWavenumber::from_wavenumber(Wavenumber::from_base(1.0)).as_base()
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::units::{Meter, Millimeter};

    #[test]
    fn normalized_and_typed_periodic_lengths_include_every_interval() {
        let mm = Length::from_unit::<Millimeter>;
        let m = Length::from_unit::<Meter>;
        let axis = UniformDomain1D::new(1, mm(125.0)).expect("one valid periodic sample");
        assert_eq!(axis.length_base().to_bits(), 0.125_f64.to_bits());
        assert_eq!(
            axis.length().in_unit::<Millimeter>().to_bits(),
            125.0_f64.to_bits()
        );
        assert_eq!(
            axis.spacing().in_unit::<Millimeter>().to_bits(),
            125.0_f64.to_bits()
        );
        let grid = UniformGrid3D::new(
            GridShape { x: 3, y: 4, z: 1 },
            AxisSpacing {
                x: m(0.25),
                y: mm(125.0),
                z: m(2.0),
            },
        )
        .expect("positive mixed-unit spacings");
        let (x, y, z) = grid.lengths_base();
        assert_eq!(
            [x, y, z].map(f64::to_bits),
            [0.75_f64, 0.5, 2.0].map(f64::to_bits)
        );
        assert!(UniformGrid3D::new(
            GridShape { x: 1, y: 0, z: 1 },
            AxisSpacing {
                x: m(1.0),
                y: m(1.0),
                z: m(1.0),
            },
        )
        .is_err());
    }

    #[test]
    fn angular_wavenumber_matches_two_pi_over_length_bits() {
        assert_eq!(
            full_turn_radians().to_bits(),
            (2.0 * std::f64::consts::PI).to_bits()
        );
        for length in [0.125_f64, 0.5, 1.0, 2.0, std::f64::consts::PI] {
            let typed = radians_per_metre(length);
            let historical = 2.0 * std::f64::consts::PI / length;
            assert_eq!(typed.to_bits(), historical.to_bits(), "length {length}");
            let associated = full_turn_radians() * 3.0 * 0.25 / length;
            let historical_product = 2.0 * std::f64::consts::PI * 3.0 * 0.25 / length;
            assert_eq!(associated.to_bits(), historical_product.to_bits());
        }
    }
}
