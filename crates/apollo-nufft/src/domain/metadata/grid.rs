//! Uniform periodic domain descriptors for NUFFT plans.

use aequitas::systems::si::quantities::Length;
use gaia_cartesian::uniform_displacement;
use serde::{Deserialize, Serialize};
use thiserror::Error;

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
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UniformDomain1D {
    /// Number of uniform samples or Fourier bins.
    pub n: usize,
    /// Spatial step size.
    pub dx: f64,
}

impl UniformDomain1D {
    /// Create a validated 1D uniform domain descriptor.
    pub fn new(n: usize, dx: f64) -> Result<Self, NufftMetadataError> {
        Self::try_new_typed(n, Length::from_base(dx))
    }

    /// Create a periodic domain from a typed spatial step.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty domain or a nonpositive or nonfinite step.
    pub fn try_new_typed(n: usize, dx: Length<f64>) -> Result<Self, NufftMetadataError> {
        let dx = *dx.as_base();
        if n == 0 {
            return Err(NufftMetadataError::validation("n", n, "must be > 0"));
        }
        if !dx.is_finite() || dx <= 0.0 {
            return Err(NufftMetadataError::validation(
                "dx",
                dx,
                "must be finite and > 0",
            ));
        }
        Ok(Self { n, dx })
    }

    /// Return the physical periodic domain length.
    #[must_use]
    pub fn length(self) -> f64 {
        *self.length_typed().as_base()
    }

    /// Return the physical periodic domain length as an SI quantity.
    #[must_use]
    pub fn length_typed(self) -> Length<f64> {
        uniform_displacement(self.n as f64, Length::from_base(self.dx))
    }
}

/// Uniform 3D periodic grid descriptor used by NUFFT surfaces.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UniformGrid3D {
    /// X dimension.
    pub nx: usize,
    /// Y dimension.
    pub ny: usize,
    /// Z dimension.
    pub nz: usize,
    /// X spacing.
    pub dx: f64,
    /// Y spacing.
    pub dy: f64,
    /// Z spacing.
    pub dz: f64,
}

impl UniformGrid3D {
    /// Create a validated 3D uniform grid descriptor.
    pub fn new(
        nx: usize,
        ny: usize,
        nz: usize,
        dx: f64,
        dy: f64,
        dz: f64,
    ) -> Result<Self, NufftMetadataError> {
        Self::try_new_typed([nx, ny, nz], [dx, dy, dz].map(Length::from_base))
    }

    /// Create a periodic grid from typed per-axis spacings.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty axis or a nonpositive or nonfinite spacing.
    pub fn try_new_typed(
        [nx, ny, nz]: [usize; 3],
        spacing: [Length<f64>; 3],
    ) -> Result<Self, NufftMetadataError> {
        let [dx, dy, dz] = spacing.map(|step| *step.as_base());
        if nx == 0 {
            return Err(NufftMetadataError::validation("nx", nx, "must be > 0"));
        }
        if ny == 0 {
            return Err(NufftMetadataError::validation("ny", ny, "must be > 0"));
        }
        if nz == 0 {
            return Err(NufftMetadataError::validation("nz", nz, "must be > 0"));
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
        Ok(Self {
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
        })
    }

    /// Return the physical domain lengths.
    #[must_use]
    pub fn lengths(self) -> (f64, f64, f64) {
        let [x, y, z] = self.lengths_typed();
        (*x.as_base(), *y.as_base(), *z.as_base())
    }

    /// Return the physical periodic domain lengths as SI quantities.
    #[must_use]
    pub fn lengths_typed(self) -> [Length<f64>; 3] {
        [(self.nx, self.dx), (self.ny, self.dy), (self.nz, self.dz)]
            .map(|(count, step)| uniform_displacement(count as f64, Length::from_base(step)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::units::{Meter, Millimeter};

    #[test]
    fn normalized_and_typed_periodic_lengths_include_every_interval() {
        let mm = Length::from_unit::<Millimeter>;
        let m = Length::from_unit::<Meter>;
        let axis = UniformDomain1D::try_new_typed(1, mm(125.0)).expect("one valid periodic sample");
        assert_eq!(axis.length().to_bits(), 0.125_f64.to_bits());
        assert_eq!(
            axis.length_typed().in_unit::<Millimeter>().to_bits(),
            125.0_f64.to_bits()
        );
        let grid = UniformGrid3D::try_new_typed([3, 4, 1], [m(0.25), mm(125.0), m(2.0)])
            .expect("positive mixed-unit spacings");
        let (x, y, z) = grid.lengths();
        assert_eq!(
            [x, y, z].map(f64::to_bits),
            [0.75_f64, 0.5, 2.0].map(f64::to_bits)
        );
        assert!(UniformGrid3D::try_new_typed([1, 0, 1], [m(1.0); 3]).is_err());
    }
}
