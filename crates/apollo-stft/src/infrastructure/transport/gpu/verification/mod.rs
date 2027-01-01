//! Value-semantic STFT GPU verification manifest.
//!
//! Each private leaf owns one independent metadata, differential,
//! reconstruction, host-boundary, or reusable-storage contract. The
//! weighted-overlap-add identity remains documented in ADR 0008 and is
//! exercised by the inverse leaf without duplicating test support.

mod admission;
#[cfg(test)]
mod forward;
#[cfg(test)]
mod inverse;
#[cfg(test)]
mod metadata;
#[cfg(test)]
mod oracle;
#[cfg(test)]
mod rejection;
#[cfg(test)]
mod reusable;
#[cfg(test)]
mod selected_axis;
#[cfg(test)]
mod support;
#[cfg(test)]
mod typed;
