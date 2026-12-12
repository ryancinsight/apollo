//! Stable bins over periodic stencil starts. See design.md for the interval proof.

use crate::{NufftWgpuError, NufftWgpuResult};
use eunomia::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(super) struct Parameters {
    pub(super) shape: [u32; 3],
    pub(super) width: u32,
    pub(super) samples: u32,
    pub(super) records: u32,
    pub(super) beta: f32,
    pub(super) normalizer: f32,
}

#[derive(Debug)]
pub(super) struct Plan<P, const R: usize> {
    pub(super) params: Parameters,
    pub(super) words: Vec<u32>,
    pub(super) positions: Vec<P>,
    pub(super) valid: bool,
    pub(super) peak: u32,
    periods: [f64; R],
}

fn invalid(message: &'static str) -> NufftWgpuError {
    NufftWgpuError::InvalidPlan { message }
}

fn elements(count: usize, limit: u64) -> NufftWgpuResult<usize> {
    if count > u32::MAX as usize || count as u64 > limit / 4 {
        return Err(invalid(
            "coordinate plan exceeds storage binding or index range",
        ));
    }
    Ok(count)
}

impl<P: Copy + PartialEq, const R: usize> Plan<P, R> {
    pub(super) fn new(
        shape: [usize; R],
        periods: [f64; R],
        width: usize,
        beta: f32,
        normalizer: f32,
        capacity: usize,
        limit: u64,
    ) -> NufftWgpuResult<Self> {
        if periods.iter().any(|l| !l.is_finite() || *l <= 0.0) || !normalizer.is_normal() {
            return Err(invalid(
                "invalid periodic length or unrepresentable Kaiser-Bessel normalizer",
            ));
        }
        let mut dims = [1; 3];
        let mut bins = 1usize;
        for (i, m) in shape.into_iter().enumerate() {
            dims[i] = u32::try_from(m).map_err(|_| invalid("grid dimension exceeds u32"))?;
            bins = bins
                .checked_mul(m.div_ceil(width))
                .ok_or_else(|| invalid("bin count overflow"))?;
            elements(
                capacity
                    .checked_mul(m.min(2 * width))
                    .ok_or_else(|| invalid("weight table overflow"))?,
                limit,
            )?;
        }
        let records = bins
            .checked_add(1)
            .ok_or_else(|| invalid("bin offsets overflow"))?;
        let size = capacity
            .checked_mul(1 + 2 * R)
            .and_then(|n| n.checked_add(records))
            .ok_or_else(|| invalid("coordinate plan length overflow"))?;
        let size = elements(size, limit)?;
        Ok(Self {
            params: Parameters {
                shape: dims,
                width: width as u32,
                samples: 0,
                records: records as u32,
                beta,
                normalizer,
            },
            words: vec![0; size],
            positions: Vec::with_capacity(capacity),
            valid: false,
            peak: 0,
            periods,
        })
    }

    /// Layout in u32 words: B+1 offsets, S original indices, S records of
    /// R (integer start, fractional bits) pairs. All indices fit by construction.
    pub(super) fn rebuild(
        &mut self,
        input: &[P],
        components: impl Fn(P) -> [f32; R],
    ) -> NufftWgpuResult<()> {
        if input.len() > self.positions.capacity() {
            return Err(NufftWgpuError::InputLengthMismatch {
                expected: self.positions.capacity(),
                actual: input.len(),
            });
        }
        if input
            .iter()
            .any(|&x| components(x).iter().any(|v| !v.is_finite()))
        {
            return Err(invalid("non-finite NUFFT coordinate"));
        }
        self.valid = false;
        let p = &mut self.params;
        p.samples = input.len() as u32;
        let (offsets, rest) = self.words.split_at_mut(p.records as usize);
        let (ids, data) = rest.split_at_mut(input.len());
        offsets.fill(0);
        let bin = |record: &[u32]| {
            (0..R).fold(0, |bin, axis| {
                bin * p.shape[axis].div_ceil(p.width) + record[2 * axis] / p.width
            }) as usize
        };
        for (&point, record) in input.iter().zip(data.chunks_exact_mut(2 * R)) {
            for (axis, x) in components(point).into_iter().enumerate() {
                let m = p.shape[axis];
                let period = self.periods[axis];
                let (start, fraction) = stencil(x, period, m, p.width);
                record[2 * axis] = start;
                record[2 * axis + 1] = fraction.to_bits();
            }
            offsets[bin(record)] += 1;
        }
        // Inclusive ends become exclusive starts by decrementing from the
        // last sample to the first. The untouched final end is S.
        let mut end = 0;
        self.peak = 0;
        for at in offsets.iter_mut() {
            self.peak = self.peak.max(*at);
            end += *at;
            *at = end;
        }
        for (id, record) in data.chunks_exact(2 * R).take(input.len()).enumerate().rev() {
            let next = &mut offsets[bin(record)];
            *next -= 1;
            ids[*next as usize] = id as u32;
        }
        // In-place pull permutation. Each cycle places original record
        // ids[slot] at slot and closes with the saved first record. The
        // metadata requires at least three u32 words per sample and fits
        // u32, so the high bit is free to mark visited slots until upload.
        let visited = 1 << 31;
        for root in 0..ids.len() {
            if ids[root] & visited != 0 {
                continue;
            }
            let mut slot = root;
            let first: [[u32; 2]; R] = std::array::from_fn(|axis| {
                let offset = 2 * (root * R + axis);
                [data[offset], data[offset + 1]]
            });
            loop {
                let from = ids[slot] as usize;
                ids[slot] |= visited;
                let dst = 2 * R * slot;
                if from == root {
                    data[dst..dst + 2 * R].copy_from_slice(first.as_flattened());
                    break;
                }
                data.copy_within(2 * R * from..2 * R * (from + 1), dst);
                slot = from;
            }
        }
        for id in ids {
            *id &= !visited;
        }
        Ok(())
    }
}

/// The signed remainder preserves a negative displacement close to the seam.
/// Multiply before dividing: |remainder| <= f32::MAX and m fits in u32, so
/// the product fits in the domain precision and 15 * 22 / 22 stays integral.
fn stencil(x: f32, period: f64, m: u32, width: u32) -> (u32, f32) {
    let rem = f64::from(x) % period;
    let size = f64::from(m);
    let numerator = rem * size;
    let t = numerator / period;
    let mut floor = t.floor();
    let mut fraction = t - floor;
    if fraction == 0.0 {
        // A quotient just inside the open support may round to an integer.
        // Recover which side via the two product residuals. Subnormal f32
        // fractions can flush on the device, so preserve membership explicitly.
        let residual = (-t).mul_add(period, numerator) + rem.mul_add(size, -numerator);
        if residual < 0.0 {
            floor -= 1.0;
            fraction = 1.0;
        } else if residual > 0.0 {
            fraction = residual / period;
            if fraction == 0.0 {
                fraction = f64::from(f32::MIN_POSITIVE);
            }
        }
    }
    let part = if fraction > 0.0 {
        (fraction as f32).max(f32::MIN_POSITIVE)
    } else {
        0.0
    };
    let cell = floor.rem_euclid(size) as u32;
    ((cell + m - (width - 1) % m) % m, part)
}
