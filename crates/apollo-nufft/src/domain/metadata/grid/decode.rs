//! Wire names and field order match the existing derived serializers.
//! Only validated descriptors escape this module.
use super::{AxisSpacing, GridShape, Length, NufftMetadataError};
use serde::Deserialize;

#[derive(Deserialize)]
pub(super) struct UniformDomain1D {
    n: usize,
    dx: Length<f64>,
}

impl TryFrom<UniformDomain1D> for super::UniformDomain1D {
    type Error = NufftMetadataError;

    fn try_from(raw: UniformDomain1D) -> Result<Self, Self::Error> {
        Self::new(raw.n, raw.dx)
    }
}

#[derive(Deserialize)]
pub(super) struct UniformGrid3D {
    nx: usize,
    ny: usize,
    nz: usize,
    dx: Length<f64>,
    dy: Length<f64>,
    dz: Length<f64>,
}

impl TryFrom<UniformGrid3D> for super::UniformGrid3D {
    type Error = NufftMetadataError;

    fn try_from(raw: UniformGrid3D) -> Result<Self, Self::Error> {
        Self::new(
            GridShape {
                x: raw.nx,
                y: raw.ny,
                z: raw.nz,
            },
            AxisSpacing {
                x: raw.dx,
                y: raw.dy,
                z: raw.dz,
            },
        )
    }
}
