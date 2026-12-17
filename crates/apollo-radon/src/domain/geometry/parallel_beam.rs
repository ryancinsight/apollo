//! Validated parallel-beam Radon geometry.

use crate::domain::contracts::error::{RadonError, RadonResult};
use aequitas::systems::si::quantities::{Angle, AngularWavenumber, Length, Wavenumber};
use serde::{Deserialize, Serialize};

/// Parallel-beam geometry for a 2D discrete image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParallelBeamGeometry {
    rows: usize,
    cols: usize,
    angles: Vec<Angle<f64>>,
    detector_count: usize,
    detector_spacing: Length<f64>,
    /// Image pixel size. The historical API used one length unit per pixel.
    pixel_size: Length<f64>,
}

impl ParallelBeamGeometry {
    /// Create validated parallel-beam geometry.
    pub fn new(
        rows: usize,
        cols: usize,
        angles: Vec<Angle<f64>>,
        detector_count: usize,
        detector_spacing: Length<f64>,
        pixel_size: Length<f64>,
    ) -> RadonResult<Self> {
        if rows == 0 {
            return Err(RadonError::EmptyRows);
        }
        if cols == 0 {
            return Err(RadonError::EmptyCols);
        }
        if angles.is_empty() {
            return Err(RadonError::EmptyAngles);
        }
        if angles.iter().any(|angle| !angle.as_base().is_finite()) {
            return Err(RadonError::InvalidAngle);
        }
        if detector_count == 0 {
            return Err(RadonError::EmptyDetectors);
        }
        let spacing = *detector_spacing.as_base();
        if !spacing.is_finite() || spacing <= 0.0 {
            return Err(RadonError::InvalidDetectorSpacing);
        }
        let pixel = *pixel_size.as_base();
        if !pixel.is_finite() || pixel <= 0.0 {
            return Err(RadonError::InvalidPixelSize);
        }
        Ok(Self {
            rows,
            cols,
            angles,
            detector_count,
            detector_spacing,
            pixel_size,
        })
    }

    /// Return image row count.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Return image column count.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Borrow projection angles.
    #[must_use]
    pub fn angles(&self) -> &[Angle<f64>] {
        &self.angles
    }

    /// Return projection angle count.
    #[must_use]
    pub fn angle_count(&self) -> usize {
        self.angles.len()
    }

    /// Return detector bin count.
    #[must_use]
    pub const fn detector_count(&self) -> usize {
        self.detector_count
    }

    /// Return detector bin spacing.
    #[must_use]
    pub const fn detector_spacing(&self) -> Length<f64> {
        self.detector_spacing
    }

    /// Return the image pixel size.
    ///
    /// Pixel coordinates are this size times the centered pixel index. A size
    /// of one metre reproduces the historical index-valued coordinates.
    #[must_use]
    pub const fn pixel_size(&self) -> Length<f64> {
        self.pixel_size
    }

    /// Convert a detector coordinate to a fractional detector index.
    ///
    /// The ratio of two lengths is dimensionless. The bin offset is unchanged.
    #[must_use]
    pub fn detector_index(&self, coordinate: Length<f64>) -> f64 {
        self.detector_index_metres(coordinate.into_base())
    }

    /// Fractional detector index of a coordinate already expressed in metres.
    #[must_use]
    pub(crate) fn detector_index_metres(&self, coordinate_metres: f64) -> f64 {
        coordinate_metres / self.detector_spacing.into_base()
            + 0.5 * (self.detector_count as f64 - 1.0)
    }

    /// Centered x-coordinate of a column, `pixel_size` times the centered index.
    #[must_use]
    pub fn x(&self, col: usize) -> Length<f64> {
        let index = col as f64 - 0.5 * (self.cols as f64 - 1.0);
        Length::from_base(index * self.pixel_size.into_base())
    }

    /// Centered y-coordinate of a row, `pixel_size` times the centered index.
    #[must_use]
    pub fn y(&self, row: usize) -> Length<f64> {
        let index = row as f64 - 0.5 * (self.rows as f64 - 1.0);
        Length::from_base(index * self.pixel_size.into_base())
    }
}

/// Projection angles from values already expressed in radians.
#[must_use]
pub fn radians<I>(values: I) -> Vec<Angle<f64>>
where
    I: IntoIterator<Item = f64>,
{
    values
        .into_iter()
        .map(Angle::<f64>::from_unit::<aequitas::systems::si::units::Radian>)
        .collect()
}

/// One full turn in radians, from the aequitas wavenumber bridge.
///
/// Bit-identical to `2π` in binary64. Radon kernels that multiply by `2π`
/// before dividing keep that association by using this value.
#[must_use]
pub(crate) fn full_turn_radians() -> f64 {
    *AngularWavenumber::from_wavenumber(Wavenumber::from_base(1.0)).as_base()
}
