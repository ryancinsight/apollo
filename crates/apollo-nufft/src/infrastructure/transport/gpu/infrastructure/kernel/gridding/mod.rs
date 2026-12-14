//! Reusable local gridding commands shared by both directions.
//! See [design](design.md) for the periodic support and adjoint arguments.

mod capacity;
mod grid;
mod interface;
mod plan;
#[cfg(test)]
mod tests;

pub(super) use capacity::sample_capacity;
pub(super) use grid::{Geometry, LocalGrid};
