//! 3D Type-1 NUFFT executions and plans.
//!
//! This module implements a Kaiser-Bessel gridding NUFFT backed by Apollo's
//! in-repo FFT plan rather than external FFT crates.
//!
//! The exact direct transform serves as the mathematical reference surface,
//! while the fast path uses oversampled grid spreading followed by Apollo FFT
//! execution and deconvolution.
//!
//! # Mathematical contract
//!
//! Type-1 NUFFT maps non-uniform samples `(x_j, y_j, z_j, c_j)` to uniform
//! Fourier bins
//!
//! `f_{k_x,k_y,k_z} = Σ_j c_j exp(-2πi (k_x x_j / L_x + k_y y_j / L_y + k_z z_j / L_z))`
//!
//! The fast path approximates the direct sum by spreading to an oversampled
//! grid with a Kaiser-Bessel kernel and then applying separable Apollo FFT
//! passes on each axis.
//!
//! # Complexity
//!
//! The direct transform is `O(MN)` where `M = n_x n_y n_z` and `N` is the number
//! of samples. The fast transform is `O(N w^3 + m_x m_y m_z log(m_x m_y m_z))`
//! where `w` is the kernel width and `(m_x, m_y, m_z)` is the oversampled grid.
//!
//! # Failure modes
//!
//! - positions/value arrays must have equal length
//! - oversampling factor must satisfy `sigma >= 2`
//! - kernel width must satisfy `kernel_width >= 2`

mod bucket;
#[cfg(test)]
mod tests;
mod type1;
mod type2;

use crate::domain::metadata::base_view::position3_metres;
use crate::domain::metadata::grid::{radians_per_metre, SamplePosition3D, UniformGrid3D};
use apollo_fft::{ApolloError, ApolloResult, CpuStorage, FftPlan1D, PrecisionProfile, Shape1D};
use eunomia::Complex64;
use leto::{Array3, ArrayView3, ArrayViewMut3};
use mnemosyne::scratch::ScratchPool;
use std::cmp::Ordering;
use std::f64::consts::PI;

thread_local! {
    static GRID3D_SCRATCH: ScratchPool<Complex64> = const { ScratchPool::new() };
    static MODES3D_SCRATCH: ScratchPool<Complex64> = const { ScratchPool::new() };
    static OUTPUT3D_SCRATCH: ScratchPool<Complex64> = const { ScratchPool::new() };
    static WEIGHT3D_SCRATCH_X: ScratchPool<f64> = const { ScratchPool::new() };
    static WEIGHT3D_SCRATCH_Y: ScratchPool<f64> = const { ScratchPool::new() };
    static WEIGHT3D_SCRATCH_Z: ScratchPool<f64> = const { ScratchPool::new() };
    static FFT3D_LANE_SCRATCH: ScratchPool<Complex64> = const { ScratchPool::new() };
}

/// Release this module's thread-local scratch pools on the calling
/// thread: capacities return to their recorded provisions (zero unless a
/// bounded provision was recorded). Called by the crate-level release;
/// the fifth slice of APOLLO-MEM-SIBLING-THREAD-SCRATCH.
pub fn release_dimension_3d_scratch() {
    bucket::release();
    GRID3D_SCRATCH.with(|pool| pool.release());
    MODES3D_SCRATCH.with(|pool| pool.release());
    OUTPUT3D_SCRATCH.with(|pool| pool.release());
    WEIGHT3D_SCRATCH_X.with(|pool| pool.release());
    WEIGHT3D_SCRATCH_Y.with(|pool| pool.release());
    WEIGHT3D_SCRATCH_Z.with(|pool| pool.release());
    FFT3D_LANE_SCRATCH.with(|pool| pool.release());
}

/// Release every thread-local scratch pool this crate's transform modules
/// own on the calling thread. The fifth slice of
/// APOLLO-MEM-SIBLING-THREAD-SCRATCH, following the apollo-fwht,
/// apollo-gft, apollo-dctdst, and apollo-czt precedents.
pub fn release_scratch() {
    super::dimension_1d::release_dimension_1d_scratch();
    release_dimension_3d_scratch();
}

#[cfg(test)]
pub(crate) fn dimension_3d_scratch_capacities() -> (usize, usize) {
    GRID3D_SCRATCH.with(|grid_pool| {
        MODES3D_SCRATCH.with(|modes_pool| (grid_pool.capacity(), modes_pool.capacity()))
    })
}

use crate::application::execution::transform::dimension_1d::{
    write_typed_output, NufftComplexStorage,
};
use crate::infrastructure::kernel::kaiser_bessel::{
    bucket_count, fft_signed_index, i0, kb_kernel, plan_deconv,
};
use crate::DEFAULT_NUFFT_OVERSAMPLING;

fn supported_radix2_oversampled_len(n: usize, sigma: usize, kernel_width: usize) -> usize {
    let lower = n
        .checked_mul(sigma)
        .expect("NUFFT oversampled length overflow")
        .max(2 * kernel_width + 1);
    lower
        .checked_next_power_of_two()
        .expect("NUFFT radix length overflow")
}

fn array1_value(array: &leto::Array<f64, leto::MnemosyneStorage<f64>, 1>, index: usize) -> f64 {
    *array
        .get([index])
        .expect("invariant: validated rank-1 Leto index")
}

fn view3_value(view: &ArrayView3<'_, Complex64>, index: [usize; 3]) -> Complex64 {
    *view
        .get(index)
        .expect("invariant: validated rank-3 Leto view index")
}

fn view3_mut_value(view: &mut ArrayViewMut3<'_, Complex64>, index: [usize; 3]) -> Complex64 {
    *view
        .get(index)
        .expect("invariant: validated rank-3 Leto mutable view index")
}

fn view3_write(view: &mut ArrayViewMut3<'_, Complex64>, index: [usize; 3], value: Complex64) {
    *view
        .get_mut(index)
        .expect("invariant: validated rank-3 Leto mutable view index") = value;
}

fn view3_add_assign(view: &mut ArrayViewMut3<'_, Complex64>, index: [usize; 3], value: Complex64) {
    *view
        .get_mut(index)
        .expect("invariant: validated rank-3 Leto mutable view index") += value;
}

/// Every logical index written by a pass must have its own physical slot.
/// The contiguous case needs no stride search. Read-only inputs may broadcast.
fn check_writable(layout: leto::Layout<3>) -> ApolloResult<()> {
    if layout.is_c_dense() || matches!(layout.is_injective(), Ok(true)) {
        return Ok(());
    }
    Err(ApolloError::validation(
        "volume_layout",
        format!("{layout:?}"),
        "distinct writable elements",
    ))
}

fn view3_fill(view: &mut ArrayViewMut3<'_, Complex64>, value: Complex64) {
    if let Some(slice) = view.as_mut_slice() {
        slice.fill(value);
        return;
    }

    let [nx, ny, nz] = view.shape();
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                view3_write(view, [ix, iy, iz], value);
            }
        }
    }
}

/// Reusable 3D type-1 NUFFT plan using separable Kaiser-Bessel spreading.
pub struct NufftPlan3D {
    grid: UniformGrid3D,
    mx: usize,
    my: usize,
    mz: usize,
    w: usize,
    beta: f64,
    i0_beta: f64,
    deconv_x: leto::Array<f64, leto::MnemosyneStorage<f64>, 1>,
    deconv_y: leto::Array<f64, leto::MnemosyneStorage<f64>, 1>,
    deconv_z: leto::Array<f64, leto::MnemosyneStorage<f64>, 1>,
    fft_x: FftPlan1D<f64>,
    fft_y: FftPlan1D<f64>,
    fft_z: FftPlan1D<f64>,
}

impl std::fmt::Debug for NufftPlan3D {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NufftPlan3D")
            .field("grid", &self.grid)
            .field("oversampled_shape", &(self.mx, self.my, self.mz))
            .field("kernel_width", &self.w)
            .finish()
    }
}

impl NufftPlan3D {
    /// Create a reusable 3D NUFFT plan.
    #[must_use]
    pub fn new(grid: UniformGrid3D, sigma: usize, kernel_width: usize) -> Self {
        let diameter = super::workspace::diameter(sigma, kernel_width);

        let mx = supported_radix2_oversampled_len(grid.nx, sigma, kernel_width);
        let my = supported_radix2_oversampled_len(grid.ny, sigma, kernel_width);
        let mz = supported_radix2_oversampled_len(grid.nz, sigma, kernel_width);
        super::workspace::check_volume([mx, my, mz]);
        let beta = PI * (1.0 - 1.0 / (2.0 * sigma as f64)) * diameter as f64;
        let i0_beta = i0(beta);

        let deconv_x = plan_deconv(grid.nx, mx, kernel_width, beta, i0_beta);
        let deconv_y = plan_deconv(grid.ny, my, kernel_width, beta, i0_beta);
        let deconv_z = plan_deconv(grid.nz, mz, kernel_width, beta, i0_beta);

        let fft_x = FftPlan1D::<f64>::new(
            Shape1D::new(mx).expect("NUFFT oversampled length must be valid"),
        );
        let fft_y = FftPlan1D::<f64>::new(
            Shape1D::new(my).expect("NUFFT oversampled length must be valid"),
        );
        let fft_z = FftPlan1D::<f64>::new(
            Shape1D::new(mz).expect("NUFFT oversampled length must be valid"),
        );

        Self {
            grid,
            mx,
            my,
            mz,
            w: kernel_width,
            beta,
            i0_beta,
            deconv_x,
            deconv_y,
            deconv_z,
            fft_x,
            fft_y,
            fft_z,
        }
    }

    fn with_workspace<R>(
        &self,
        run: impl FnOnce(&mut ArrayViewMut3<'_, Complex64>, &mut [f64], &mut [f64], &mut [f64]) -> R,
    ) -> R {
        let size_grid = self.mx * self.my * self.mz;
        let size_w = 2 * self.w + 1;
        GRID3D_SCRATCH.with(|grid_pool| {
            grid_pool.with_scratch(size_grid, |grid_vec| {
                let mut scratch_grid = ArrayViewMut3::new(
                    leto::Layout::c_contiguous([self.mx, self.my, self.mz])
                        .expect("3D NUFFT grid scratch shape is validated"),
                    grid_vec,
                );

                WEIGHT3D_SCRATCH_X.with(|wx_pool| {
                    wx_pool.with_scratch(size_w, |wx| {
                        WEIGHT3D_SCRATCH_Y.with(|wy_pool| {
                            wy_pool.with_scratch(size_w, |wy| {
                                WEIGHT3D_SCRATCH_Z.with(|wz_pool| {
                                    wz_pool.with_scratch(size_w, |wz| {
                                        run(&mut scratch_grid, wx, wy, wz)
                                    })
                                })
                            })
                        })
                    })
                })
            })
        })
    }
    fn ifft_z_pass(&self, grid: &mut ArrayViewMut3<'_, Complex64>) {
        self.lane_fft_pass::<2, true>(grid, &self.fft_z, self.mz);
    }

    fn ifft_y_pass(&self, grid: &mut ArrayViewMut3<'_, Complex64>) {
        self.lane_fft_pass::<1, true>(grid, &self.fft_y, self.my);
    }

    fn ifft_x_pass(&self, grid: &mut ArrayViewMut3<'_, Complex64>) {
        self.lane_fft_pass::<0, true>(grid, &self.fft_x, self.mx);
    }

    fn fft_z_pass(&self, grid: &mut ArrayViewMut3<'_, Complex64>) {
        self.lane_fft_pass::<2, false>(grid, &self.fft_z, self.mz);
    }

    fn fft_y_pass(&self, grid: &mut ArrayViewMut3<'_, Complex64>) {
        self.lane_fft_pass::<1, false>(grid, &self.fft_y, self.my);
    }

    fn fft_x_pass(&self, grid: &mut ArrayViewMut3<'_, Complex64>) {
        self.lane_fft_pass::<0, false>(grid, &self.fft_x, self.mx);
    }

    #[inline]
    fn apply_fft_to_lane<const INVERSE: bool>(fft: &FftPlan1D<f64>, lane: &mut [Complex64]) {
        if INVERSE {
            fft.inverse_complex_slice_unnorm_inplace(lane);
        } else {
            fft.forward_complex_slice_inplace(lane);
        }
    }

    fn lane_fft_pass<const AXIS: usize, const INVERSE: bool>(
        &self,
        grid: &mut ArrayViewMut3<'_, Complex64>,
        fft: &FftPlan1D<f64>,
        lane_len: usize,
    ) {
        FFT3D_LANE_SCRATCH.with(|pool| {
            pool.with_scratch(lane_len, |lane| match AXIS {
                0 => {
                    for iy in 0..self.my {
                        for iz in 0..self.mz {
                            for ix in 0..self.mx {
                                lane[ix] = view3_mut_value(grid, [ix, iy, iz]);
                            }
                            Self::apply_fft_to_lane::<INVERSE>(fft, lane);
                            for ix in 0..self.mx {
                                view3_write(grid, [ix, iy, iz], lane[ix]);
                            }
                        }
                    }
                }
                1 => {
                    for ix in 0..self.mx {
                        for iz in 0..self.mz {
                            for iy in 0..self.my {
                                lane[iy] = view3_mut_value(grid, [ix, iy, iz]);
                            }
                            Self::apply_fft_to_lane::<INVERSE>(fft, lane);
                            for iy in 0..self.my {
                                view3_write(grid, [ix, iy, iz], lane[iy]);
                            }
                        }
                    }
                }
                2 => {
                    for ix in 0..self.mx {
                        for iy in 0..self.my {
                            for iz in 0..self.mz {
                                lane[iz] = view3_mut_value(grid, [ix, iy, iz]);
                            }
                            Self::apply_fft_to_lane::<INVERSE>(fft, lane);
                            for iz in 0..self.mz {
                                view3_write(grid, [ix, iy, iz], lane[iz]);
                            }
                        }
                    }
                }
                _ => unreachable!("3D NUFFT axis must be one of 0, 1, or 2"),
            });
        });
    }
}

/// Exact direct 3D type-1 NUFFT.
#[must_use]
pub fn nufft_type1_3d(
    positions: &[SamplePosition3D],
    values: &[Complex64],
    grid: UniformGrid3D,
) -> Array3<Complex64> {
    assert_eq!(
        positions.len(),
        values.len(),
        "positions/value length mismatch"
    );
    let positions = position3_metres(positions);
    let (lx, ly, lz) = grid.lengths_base();
    let two_pi_lx = radians_per_metre(lx);
    let two_pi_ly = radians_per_metre(ly);
    let two_pi_lz = radians_per_metre(lz);

    super::workspace::check_volume([grid.nx, grid.ny, grid.nz]);
    Array3::from_shape_fn([grid.nx, grid.ny, grid.nz], |[kx, ky, kz]| {
        let kx_signed = fft_signed_index(kx, grid.nx);
        let ky_signed = fft_signed_index(ky, grid.ny);
        let kz_signed = fft_signed_index(kz, grid.nz);
        positions.iter().zip(values.iter()).fold(
            Complex64::new(0.0, 0.0),
            |acc, (&(x, y, z), &value)| {
                let angle = -(two_pi_lx * kx_signed as f64 * x
                    + two_pi_ly * ky_signed as f64 * y
                    + two_pi_lz * kz_signed as f64 * z);
                acc + value * Complex64::new(angle.cos(), angle.sin())
            },
        )
    })
}

/// Exact direct 3D type-2 NUFFT.
#[must_use]
pub fn nufft_type2_3d(
    positions: &[SamplePosition3D],
    modes: &Array3<Complex64>,
    grid: UniformGrid3D,
) -> Vec<Complex64> {
    assert_eq!(
        modes.shape(),
        [grid.nx, grid.ny, grid.nz],
        "modes shape must match grid dimensions"
    );
    let positions = position3_metres(positions);
    let (lx, ly, lz) = grid.lengths_base();
    let two_pi_lx = radians_per_metre(lx);
    let two_pi_ly = radians_per_metre(ly);
    let two_pi_lz = radians_per_metre(lz);

    positions
        .iter()
        .map(|&(x, y, z)| {
            let mut acc = Complex64::new(0.0, 0.0);
            for kx in 0..grid.nx {
                for ky in 0..grid.ny {
                    for kz in 0..grid.nz {
                        let angle = two_pi_lx * fft_signed_index(kx, grid.nx) as f64 * x
                            + two_pi_ly * fft_signed_index(ky, grid.ny) as f64 * y
                            + two_pi_lz * fft_signed_index(kz, grid.nz) as f64 * z;
                        acc += modes[[kx, ky, kz]] * Complex64::new(angle.cos(), angle.sin());
                    }
                }
            }
            acc
        })
        .collect()
}

/// Fast 3D type-1 NUFFT convenience wrapper.
#[must_use]
pub fn nufft_type1_3d_fast(
    positions: &[SamplePosition3D],
    values: &[Complex64],
    grid: UniformGrid3D,
    kernel_width: usize,
) -> Array3<Complex64> {
    NufftPlan3D::new(grid, DEFAULT_NUFFT_OVERSAMPLING, kernel_width).type1(positions, values)
}

/// Fast 3D type-2 NUFFT convenience wrapper.
///
/// Interpolates uniform Fourier coefficients at non-uniform positions using
/// Kaiser-Bessel spreading of the deconvolved oversampled grid followed by
/// a separable inverse Apollo FFT on each axis.
#[must_use]
pub fn nufft_type2_3d_fast(
    positions: &[SamplePosition3D],
    modes: &Array3<Complex64>,
    grid: UniformGrid3D,
    kernel_width: usize,
) -> Vec<Complex64> {
    NufftPlan3D::new(grid, DEFAULT_NUFFT_OVERSAMPLING, kernel_width).type2(positions, modes)
}
