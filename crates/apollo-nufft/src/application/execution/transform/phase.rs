//! Direct Fourier phase for a validated finite period L.
//!
//! For integral k, x and x % L differ by whole periods. Preserve the
//! original multiplication order for ordinary inputs. If τ/L or its
//! product overflows, form the bounded fraction first. Its magnitude
//! is at most one, so even the largest signed mode times τ fits.
use crate::domain::metadata::grid::{full_turn_radians, radians_per_metre};

#[derive(Clone, Copy)]
pub(super) struct Phase {
    length: f64,
    rate: f64,
}

impl Phase {
    #[inline]
    pub(super) fn new(length: f64) -> Self {
        Self {
            length,
            rate: radians_per_metre(length),
        }
    }

    #[inline]
    pub(super) fn angle(self, k: i64, x: f64) -> f64 {
        finish(self.rate * k as f64 * x, k, x, self.length)
    }
}

/// Scalar line synthesis historically divides after multiplication.
#[inline]
pub(super) fn synthesis(k: i64, x: f64, length: f64) -> f64 {
    let numerator = full_turn_radians() * k as f64 * x;
    // A subnormal numerator can lose significant bits before division
    // restores the magnitude (e.g. τ times the smallest subnormal).
    if numerator.is_subnormal() {
        return full_turn_radians() * k as f64 * ((x % length) / length);
    }
    finish(numerator / length, k, x, length)
}

#[inline]
fn finish(angle: f64, k: i64, x: f64, length: f64) -> f64 {
    if angle.is_finite() && x.abs() < length {
        angle
    } else {
        full_turn_radians() * k as f64 * ((x % length) / length)
    }
}

/// The wrapped displacement lies in [0,L]. Scaling before division
/// preserves the original grid coordinate unless the product overflows.
/// In that case dividing first bounds the product by the grid extent.
#[inline]
pub(super) fn coordinate(extent: usize, wrapped: f64, length: f64) -> f64 {
    let product = extent as f64 * wrapped;
    if product.is_finite() {
        product / length
    } else {
        (wrapped / length) * extent as f64
    }
}

/// Bucket selection normally uses the precomputed scale. Tiny periods
/// can overflow that scale even when all bucket coordinates are small.
#[inline]
pub(super) fn bucket(extent: usize, wrapped: f64, length: f64, scale: f64) -> usize {
    let value = if scale.is_finite() {
        wrapped * scale
    } else {
        coordinate(extent, wrapped, length)
    };
    (value.floor() as usize).min(extent - 1)
}
