//! Per-worker records preserve the original comparison and input permutation.
use super::{
    bucket_count, position3_metres, Complex64, Ordering, SamplePosition3D, ScratchPool,
    UniformGrid3D,
};
thread_local! {
static POINTS:ScratchPool<IndexedPoint3D>=const{ScratchPool::new()};
static POSITIONS:ScratchPool<IndexedPosition3D>=const{ScratchPool::new()};
}
pub(super) fn release() {
    POINTS.with(|p| p.release());
    POSITIONS.with(|p| p.release());
}
#[derive(Clone, Copy, bytemuck::Zeroable)]
pub(super) struct IndexedPoint3D {
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) z: f64,
    pub(super) value: Complex64,
    pub(super) bucket: usize,
}

#[derive(Clone, Copy, bytemuck::Zeroable)]
pub(super) struct IndexedPosition3D {
    pub(super) index: usize,
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) z: f64,
    pub(super) bucket: usize,
}

trait BucketIndexed3D {
    fn bucket(&self) -> usize;
    fn x(&self) -> f64;
    fn y(&self) -> f64;
    fn z(&self) -> f64;
}

impl BucketIndexed3D for IndexedPoint3D {
    #[inline]
    fn bucket(&self) -> usize {
        self.bucket
    }

    #[inline]
    fn x(&self) -> f64 {
        self.x
    }

    #[inline]
    fn y(&self) -> f64 {
        self.y
    }

    #[inline]
    fn z(&self) -> f64 {
        self.z
    }
}

impl BucketIndexed3D for IndexedPosition3D {
    #[inline]
    fn bucket(&self) -> usize {
        self.bucket
    }

    #[inline]
    fn x(&self) -> f64 {
        self.x
    }

    #[inline]
    fn y(&self) -> f64 {
        self.y
    }

    #[inline]
    fn z(&self) -> f64 {
        self.z
    }
}

#[inline]
fn index_positions_by_bucket_3d<T, F>(
    positions: &[SamplePosition3D],
    grid: UniformGrid3D,
    oversampled_shape: [usize; 3],
    kernel_width: usize,
    pool: &'static std::thread::LocalKey<ScratchPool<T>>,
    mut project: F,
    consume: impl FnOnce(&[T]),
) where
    T: BucketIndexed3D + mnemosyne::ScratchElement,
    F: FnMut(usize, f64, f64, f64, usize) -> T,
{
    let positions = position3_metres(positions);
    let (lx, ly, lz) = grid.lengths_base();
    let bx = bucket_count(oversampled_shape[0], kernel_width);
    let by = bucket_count(oversampled_shape[1], kernel_width);
    let bz = bucket_count(oversampled_shape[2], kernel_width);
    let sx = bx as f64 / lx;
    let sy = by as f64 / ly;
    let sz = bz as f64 / lz;

    pool.with(|pool| {
        pool.with_scratch(positions.len(), |indexed| {
            for (slot, record) in
                indexed
                    .iter_mut()
                    .zip(positions.iter().enumerate().map(|(index, &(x, y, z))| {
                        let x_mod = x.rem_euclid(lx);
                        let y_mod = y.rem_euclid(ly);
                        let z_mod = z.rem_euclid(lz);
                        let ix = super::super::phase::bucket(bx, x_mod, lx, sx);
                        let iy = super::super::phase::bucket(by, y_mod, ly, sy);
                        let iz = super::super::phase::bucket(bz, z_mod, lz, sz);
                        let bucket = (ix * by + iy) * bz + iz;
                        project(index, x_mod, y_mod, z_mod, bucket)
                    }))
            {
                *slot = record;
            }

            indexed.sort_unstable_by(|lhs, rhs| {
                lhs.bucket()
                    .cmp(&rhs.bucket())
                    .then_with(|| lhs.x().partial_cmp(&rhs.x()).unwrap_or(Ordering::Equal))
                    .then_with(|| lhs.y().partial_cmp(&rhs.y()).unwrap_or(Ordering::Equal))
                    .then_with(|| lhs.z().partial_cmp(&rhs.z()).unwrap_or(Ordering::Equal))
            });
            consume(indexed);
        })
    });
}

pub(super) fn with_points_3d(
    positions: &[SamplePosition3D],
    values: &[Complex64],
    grid: UniformGrid3D,
    oversampled_shape: [usize; 3],
    kernel_width: usize,
    consume: impl FnOnce(&[IndexedPoint3D]),
) {
    index_positions_by_bucket_3d(
        positions,
        grid,
        oversampled_shape,
        kernel_width,
        &POINTS,
        |index, x_mod, y_mod, z_mod, bucket| IndexedPoint3D {
            x: x_mod,
            y: y_mod,
            z: z_mod,
            value: values[index],
            bucket,
        },
        consume,
    )
}

pub(super) fn with_positions_3d(
    positions: &[SamplePosition3D],
    grid: UniformGrid3D,
    oversampled_shape: [usize; 3],
    kernel_width: usize,
    consume: impl FnOnce(&[IndexedPosition3D]),
) {
    index_positions_by_bucket_3d(
        positions,
        grid,
        oversampled_shape,
        kernel_width,
        &POSITIONS,
        |index, x_mod, y_mod, z_mod, bucket| IndexedPosition3D {
            index,
            x: x_mod,
            y: y_mod,
            z: z_mod,
            bucket,
        },
        consume,
    )
}
