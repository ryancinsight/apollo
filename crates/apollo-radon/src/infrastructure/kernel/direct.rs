//! Direct discrete Radon projection and adjoint backprojection kernels.
use crate::domain::geometry::parallel_beam::ParallelBeamGeometry;
use leto::Array2;
use mnemosyne::scratch::ScratchPool;

/// Below this angle count, scalar accumulation avoids Hermes dispatch and scratch setup.
const RADON_HERMES_BACKPROJECT_ANGLE_THRESHOLD: usize = 256;

thread_local! {
    static DIRECTIONS: ScratchPool<f64> = const { ScratchPool::new() };
    static BACKPROJECT_SAMPLE_SCRATCH: ScratchPool<f64> = const { ScratchPool::new() };
    static BACKPROJECT_WEIGHT_SCRATCH: ScratchPool<f64> = const { ScratchPool::new() };
}

/// Release this module's three thread-local backprojection scratch pools on
/// the calling thread: capacities return to their recorded provisions
/// (zero unless a bounded provision was recorded), so a thread that ran a
/// backprojection no longer holds its high-water mark for its life. The
/// eleventh slice of APOLLO-MEM-SIBLING-THREAD-SCRATCH, following the ten
/// landed precedents.
pub fn release_scratch() {
    DIRECTIONS.with(|pool| pool.release());
    BACKPROJECT_SAMPLE_SCRATCH.with(|pool| pool.release());
    BACKPROJECT_WEIGHT_SCRATCH.with(|pool| pool.release());
}

#[cfg(test)]
pub(crate) fn backproject_scratch_capacities() -> (usize, usize) {
    BACKPROJECT_SAMPLE_SCRATCH.with(|sample_pool| {
        BACKPROJECT_WEIGHT_SCRATCH
            .with(|weight_pool| (sample_pool.capacity(), weight_pool.capacity()))
    })
}

/// Execute the forward discrete Radon projection.
///
/// Embarrassingly parallel over the angle dimension: each angle writes to a
/// disjoint, contiguous sinogram row, so chunking the row-major buffer by
/// `detector_count` provides data-race-free mutable access without synchronisation.
#[must_use]
pub fn forward_project(image: &Array2<f64>, geometry: &ParallelBeamGeometry) -> Array2<f64> {
    let mut sinogram = Array2::zeros([geometry.angle_count(), geometry.detector_count()]);
    forward_project_into(image, geometry, &mut sinogram);
    sinogram
}

/// Execute the forward discrete Radon projection into caller-owned storage.
///
/// The output is cleared before accumulation so callers can safely reuse a
/// sinogram buffer across repeated projections.
pub fn forward_project_into(
    image: &Array2<f64>,
    geometry: &ParallelBeamGeometry,
    sinogram: &mut Array2<f64>,
) {
    sinogram.fill(0.0);
    let ncols = sinogram.shape()[1];
    let flat = sinogram
        .as_slice_mut()
        .expect("sinogram must be contiguous (standard layout)");
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        flat,
        ncols,
        |angle_index, row| {
            let (sin_theta, cos_theta) = geometry.angles()[angle_index].into_base().sin_cos();
            for r in 0..geometry.rows() {
                let y = geometry.y(r).into_base();
                for c in 0..geometry.cols() {
                    let det_coord = geometry.x(c).into_base() * cos_theta + y * sin_theta;
                    deposit(
                        geometry.detector_index_metres(det_coord),
                        image[[r, c]],
                        row,
                    );
                }
            }
        },
    );
}

/// Execute the adjoint of the discrete Radon projection.
///
/// Embarrassingly parallel over the image row dimension: each output row reads
/// the sinogram immutably (`Array2<f64>`: Sync) and writes only to its own row
/// of the output image.
#[must_use]
pub fn adjoint_backproject(sinogram: &Array2<f64>, geometry: &ParallelBeamGeometry) -> Array2<f64> {
    let cols = geometry.cols();
    let mut image = Array2::zeros([geometry.rows(), cols]);
    adjoint_backproject_into(sinogram, geometry, &mut image);
    image
}

/// Execute the adjoint projection into caller-owned image storage.
pub fn adjoint_backproject_into(
    sinogram: &Array2<f64>,
    geometry: &ParallelBeamGeometry,
    image: &mut Array2<f64>,
) {
    let cols = geometry.cols();
    let ncols = image.shape()[1];
    let flat = image
        .as_slice_mut()
        .expect("image must be contiguous (standard layout)");
    // Project with exactly the same arithmetic as forward_project_into.
    // One read-only table per call avoids sin_cos per pixel and angle.
    with_directions(geometry, |directions| {
        moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
            flat,
            ncols,
            |r, row| {
                let y = geometry.y(r).into_base();
                for (c, value) in row.iter_mut().take(cols).enumerate() {
                    let x = geometry.x(c).into_base();
                    *value = if directions.len() >= RADON_HERMES_BACKPROJECT_ANGLE_THRESHOLD {
                        backproject_pixel_hermes(x, y, sinogram, geometry, directions)
                    } else {
                        backproject_pixel_scalar(x, y, sinogram, geometry, directions)
                    };
                }
            },
        );
    });
}

fn with_directions<R>(geometry: &ParallelBeamGeometry, run: impl FnOnce(&[[f64; 2]]) -> R) -> R {
    DIRECTIONS.with(|pool| {
        pool.with_scratch(geometry.angle_count() * 2, |storage| {
            let (directions, _) = storage.as_chunks_mut::<2>();
            for (pair, angle) in directions.iter_mut().zip(geometry.angles()) {
                *pair = angle.into_base().sin_cos().into();
            }
            run(directions)
        })
    })
}

fn backproject_pixel_scalar(
    x: f64,
    y: f64,
    sinogram: &Array2<f64>,
    geometry: &ParallelBeamGeometry,
    directions: &[[f64; 2]],
) -> f64 {
    directions
        .iter()
        .enumerate()
        .map(|(angle_index, &[sin_theta, cos_theta])| {
            let det_coord = x * cos_theta + y * sin_theta;
            sample_linear(
                geometry.detector_index_metres(det_coord),
                sinogram,
                angle_index,
            )
        })
        .sum()
}

fn backproject_pixel_hermes(
    x: f64,
    y: f64,
    sinogram: &Array2<f64>,
    geometry: &ParallelBeamGeometry,
    directions: &[[f64; 2]],
) -> f64 {
    let lane_len = geometry.angle_count() * 2;
    BACKPROJECT_SAMPLE_SCRATCH.with(|sample_pool| {
        sample_pool.with_scratch(lane_len, |samples| {
            BACKPROJECT_WEIGHT_SCRATCH.with(|weight_pool| {
                weight_pool.with_scratch(lane_len, |weights| {
                    fill_backproject_lanes(samples, weights, x, y, sinogram, geometry, directions);
                    hermes_simd::dot::<f64>(samples, weights)
                        .expect("Radon backprojection Hermes dot uses equal-length angle lanes")
                })
            })
        })
    })
}

fn fill_backproject_lanes(
    samples: &mut [f64],
    weights: &mut [f64],
    x: f64,
    y: f64,
    sinogram: &Array2<f64>,
    geometry: &ParallelBeamGeometry,
    directions: &[[f64; 2]],
) {
    for (angle_index, (&[sin_theta, cos_theta], (sample_pair, weight_pair))) in directions
        .iter()
        .zip(samples.chunks_exact_mut(2).zip(weights.chunks_exact_mut(2)))
        .enumerate()
    {
        let det_coord = x * cos_theta + y * sin_theta;
        fill_linear_sample_weight(
            geometry.detector_index_metres(det_coord),
            sinogram,
            angle_index,
            sample_pair,
            weight_pair,
        );
    }
}

/// Zero-extended linear basis. Return the first valid bin and two weights.
/// A zero second weight means there is no second access, including at knots.
#[inline]
fn detector_taps(index: f64, count: usize) -> Option<(usize, f64, f64)> {
    if index >= 0.0 && index < count as f64 {
        let left = index.floor() as usize;
        let fraction = index - left as f64;
        return Some((
            left,
            1.0 - fraction,
            if left + 1 < count { fraction } else { 0.0 },
        ));
    }
    if count != 0 && index > -1.0 && index < 0.0 {
        return Some((0, 1.0 + index, 0.0));
    }
    None
}

fn deposit(index: f64, mass: f64, row: &mut [f64]) {
    let Some((left, w0, w1)) = detector_taps(index, row.len()) else {
        return;
    };
    row[left] += mass * w0;
    if w1 > 0.0 {
        row[left + 1] += mass * w1;
    }
}

fn sample_linear(index: f64, sinogram: &Array2<f64>, angle_index: usize) -> f64 {
    let Some((left, w0, w1)) = detector_taps(index, sinogram.shape()[1]) else {
        return 0.0;
    };
    let mut value = sinogram[[angle_index, left]] * w0;
    if w1 > 0.0 {
        value += sinogram[[angle_index, left + 1]] * w1;
    }
    value
}

fn fill_linear_sample_weight(
    index: f64,
    sinogram: &Array2<f64>,
    angle_index: usize,
    samples: &mut [f64],
    weights: &mut [f64],
) {
    debug_assert_eq!(samples.len(), 2);
    debug_assert_eq!(weights.len(), 2);
    let Some((left, w0, w1)) = detector_taps(index, sinogram.shape()[1]) else {
        samples.fill(0.0);
        weights.fill(0.0);
        return;
    };
    samples[0] = sinogram[[angle_index, left]];
    samples[1] = if w1 > 0.0 {
        sinogram[[angle_index, left + 1]]
    } else {
        0.0
    };
    weights[0] = w0;
    weights[1] = w1;
}

#[cfg(test)]
mod tests {
    use super::*;
    use eunomia::{assert_abs_diff_eq, FloatElement};

    fn geometry(
        angles: impl IntoIterator<Item = f64>,
        detectors: usize,
        spacing: f64,
    ) -> ParallelBeamGeometry {
        use aequitas::systems::si::quantities::Length;
        ParallelBeamGeometry::new(
            3,
            3,
            crate::radians(angles),
            detectors,
            Length::from_base(spacing),
            Length::from_base(1.0),
        )
        .expect("valid geometry")
    }

    #[test]
    fn hermes_backproject_pixel_matches_scalar_formula_at_threshold() {
        let angles = (0..RADON_HERMES_BACKPROJECT_ANGLE_THRESHOLD)
            .map(|index| std::f64::consts::PI * f64::from_count(index) / 511.0)
            .collect::<Vec<_>>();
        let geometry = geometry(angles, 7, 0.75);
        let sinogram = Array2::from_shape_fn(
            [geometry.angle_count(), geometry.detector_count()],
            |[angle, detector]| {
                (f64::from_count(angle) * 0.017).sin() + (f64::from_count(detector) * 0.031).cos()
            },
        );

        for (x, y) in [(-0.5, -0.25), (0.0, 0.0), (0.75, 0.5)] {
            let expected = with_directions(&geometry, |dirs| {
                backproject_pixel_scalar(x, y, &sinogram, &geometry, dirs)
            });
            let actual = with_directions(&geometry, |dirs| {
                backproject_pixel_hermes(x, y, &sinogram, &geometry, dirs)
            });
            assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-11);
        }
    }

    #[test]
    fn release_scratch_returns_backproject_pools_to_baseline_and_serves_again() {
        let angles = (0..RADON_HERMES_BACKPROJECT_ANGLE_THRESHOLD)
            .map(|index| std::f64::consts::PI * f64::from_count(index) / 511.0)
            .collect::<Vec<_>>();
        let geometry = geometry(angles, 7, 0.75);
        let sinogram = Array2::from_shape_fn(
            [geometry.angle_count(), geometry.detector_count()],
            |[angle, detector]| {
                (f64::from_count(angle) * 0.017).sin() + (f64::from_count(detector) * 0.031).cos()
            },
        );
        let first = with_directions(&geometry, |dirs| {
            backproject_pixel_hermes(0.25, -0.5, &sinogram, &geometry, dirs)
        });
        let lane_len = geometry.angle_count() * 2;
        assert!(
            super::backproject_scratch_capacities().0 >= lane_len,
            "the Hermes backprojection must retain its sample lanes"
        );
        super::release_scratch();
        DIRECTIONS.with(|pool| assert_eq!(pool.capacity(), 0));
        assert_eq!(
            super::backproject_scratch_capacities(),
            (0, 0),
            "release must return every pool to baseline"
        );
        let second = with_directions(&geometry, |dirs| {
            backproject_pixel_hermes(0.25, -0.5, &sinogram, &geometry, dirs)
        });
        assert!(
            super::backproject_scratch_capacities().0 >= lane_len,
            "the pools must serve after release"
        );
        assert_eq!(first, second, "post-release output must match");
    }

    #[test]
    fn backproject_lanes_match_linear_sample_formula() {
        let angles = (0..RADON_HERMES_BACKPROJECT_ANGLE_THRESHOLD)
            .map(|index| std::f64::consts::PI * index as f64 / 257.0)
            .collect::<Vec<_>>();
        let geometry = geometry(angles, 5, 1.0);
        let sinogram = Array2::from_shape_fn(
            [geometry.angle_count(), geometry.detector_count()],
            |[angle, detector]| angle as f64 * 0.25 - detector as f64 * 0.5,
        );
        let mut samples = vec![f64::NAN; geometry.angle_count() * 2];
        let mut weights = vec![f64::NAN; geometry.angle_count() * 2];

        with_directions(&geometry, |dirs| {
            fill_backproject_lanes(
                &mut samples,
                &mut weights,
                0.25,
                -0.75,
                &sinogram,
                &geometry,
                dirs,
            )
        });

        for angle_index in 0..geometry.angle_count() {
            let angle = geometry.angles()[angle_index];
            let (sin_theta, cos_theta) = angle.into_base().sin_cos();
            let det_coord = 0.25 * cos_theta - 0.75 * sin_theta;
            let expected = sample_linear(
                geometry.detector_index_metres(det_coord),
                &sinogram,
                angle_index,
            );
            let lane = angle_index * 2;
            let actual = samples[lane] * weights[lane] + samples[lane + 1] * weights[lane + 1];
            assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
        }
    }
}
