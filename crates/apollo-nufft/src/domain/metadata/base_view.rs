//! Zero-copy views between aequitas quantities and kernel scalars.
//!
//! [`Length<f64>`](aequitas::systems::si::quantities::Length) is
//! `#[repr(transparent)]` over `f64` in the metre. A kernel reads that storage
//! once at its boundary; it does not convert per sample.

use super::grid::SamplePosition3D;
use aequitas::systems::si::quantities::Length;
use core::mem::{align_of, size_of};

/// Reinterpret metre displacements as [`Length`] values.
///
/// Numpy and other host buffers cross this boundary already expressed in
/// metres. Callers that hold millimetres or another unit construct
/// [`Length::from_unit`](Length::from_unit) instead of this view.
///
/// TODO(aequitas#212): these are displacements from the domain origin, not
/// affine positions.
#[must_use]
pub fn metre_displacements(values: &[f64]) -> &[Length<f64>] {
    // SAFETY: `Length<f64>` is `#[repr(transparent)]` over `f64`.
    unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<Length<f64>>(), values.len()) }
}

/// Base-unit metres of a length slice, for a kernel that already runs in metres.
#[must_use]
pub(crate) fn metre_values(values: &[Length<f64>]) -> &[f64] {
    // SAFETY: `Length<f64>` is `#[repr(transparent)]` over `f64`.
    unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<f64>(), values.len()) }
}

/// Reinterpret `(x, y, z)` metre triples as [`SamplePosition3D`].
///
/// Column 0 is x, column 1 is y, column 2 is z, the same order as
/// [`super::grid::GridShape`].
#[must_use]
pub fn position3_from_metres(values: &[(f64, f64, f64)]) -> &[SamplePosition3D] {
    debug_assert_eq!(size_of::<SamplePosition3D>(), size_of::<(f64, f64, f64)>());
    debug_assert_eq!(
        align_of::<SamplePosition3D>(),
        align_of::<(f64, f64, f64)>()
    );
    // SAFETY: `SamplePosition3D` is `#[repr(C)]` and holds three
    // `#[repr(transparent)]` `Length<f64>` fields, so it has the layout of
    // `(f64, f64, f64)`. The debug asserts above lock that layout in tests.
    unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<SamplePosition3D>(), values.len()) }
}

/// Base-unit metre triples for a 3D kernel.
#[must_use]
pub(crate) fn position3_metres(values: &[SamplePosition3D]) -> &[(f64, f64, f64)] {
    debug_assert_eq!(size_of::<SamplePosition3D>(), size_of::<(f64, f64, f64)>());
    debug_assert_eq!(
        align_of::<SamplePosition3D>(),
        align_of::<(f64, f64, f64)>()
    );
    // SAFETY: inverse of [`position3_from_metres`].
    unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<(f64, f64, f64)>(), values.len()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::units::Millimeter;

    #[test]
    fn metre_view_is_bit_identical_and_millimetres_are_not() {
        let metres = [0.0_f64, -0.0, 1.25, f64::MIN_POSITIVE];
        let view = metre_displacements(&metres);
        assert_eq!(
            metre_values(view)
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            metres.map(f64::to_bits)
        );
        let millimetre = Length::<f64>::from_unit::<Millimeter>(1.25);
        assert_ne!(millimetre.into_base().to_bits(), 1.25_f64.to_bits());
        assert_eq!(
            Length::<f64>::from_unit::<Millimeter>(1.25)
                .in_unit::<Millimeter>()
                .to_bits(),
            1.25_f64.to_bits()
        );
    }

    #[test]
    fn position3_view_preserves_axis_order_and_bits() {
        let raw = [(0.25_f64, -1.5, 3.0), (0.0, 0.0, 0.0)];
        let typed = position3_from_metres(&raw);
        assert_eq!(typed[0].x.into_base().to_bits(), 0.25_f64.to_bits());
        assert_eq!(typed[0].y.into_base().to_bits(), (-1.5_f64).to_bits());
        assert_eq!(typed[0].z.into_base().to_bits(), 3.0_f64.to_bits());
        let back = position3_metres(typed);
        assert_eq!(
            back.iter()
                .flat_map(|(x, y, z)| [x.to_bits(), y.to_bits(), z.to_bits()])
                .collect::<Vec<_>>(),
            raw.iter()
                .flat_map(|(x, y, z)| [x.to_bits(), y.to_bits(), z.to_bits()])
                .collect::<Vec<_>>()
        );
        assert_eq!(size_of::<SamplePosition3D>(), size_of::<(f64, f64, f64)>());
        assert_eq!(
            align_of::<SamplePosition3D>(),
            align_of::<(f64, f64, f64)>()
        );
    }
}
