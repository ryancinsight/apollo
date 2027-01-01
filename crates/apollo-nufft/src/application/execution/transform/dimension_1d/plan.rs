//! 1D NUFFT plan construction and gridded type-1/type-2 evaluation.

use super::bucket::{with_sorted, POINTS, POSITIONS};
use super::{array1_from_vec, write_typed_output, NufftComplexStorage};
use crate::domain::metadata::base_view::{metre_displacements, metre_values};
use crate::domain::metadata::grid::UniformDomain1D;
use crate::infrastructure::kernel::kaiser_bessel::{fft_signed_index, i0, kb_kernel};
use aequitas::systems::si::quantities::Length;
use apollo_fft::{ApolloError, ApolloResult, CpuStorage, FftPlan1D, PrecisionProfile, Shape1D};
use eunomia::Complex64;
use leto::Array1;
use mnemosyne::scratch::ScratchPool;
use std::f64::consts::PI;

thread_local! {
    static COMPLEX_SCRATCH_POOL: ScratchPool<Complex64> = const { ScratchPool::new() };
}

pub(super) fn release_complex_scratch() {
    COMPLEX_SCRATCH_POOL.with(|pool| pool.release());
}

#[cfg(test)]
pub(super) fn complex_scratch_capacity() -> usize {
    COMPLEX_SCRATCH_POOL.with(|pool| pool.capacity())
}

/// Reusable 1D NUFFT plan using Kaiser-Bessel spreading.
pub struct NufftPlan1D {
    pub(crate) n_out: usize,
    pub(crate) m: usize,
    w: usize,
    beta: f64,
    i0_beta: f64,
    domain: UniformDomain1D,
    deconv: leto::Array<f64, leto::MnemosyneStorage<f64>, 1>,
    fft_plan: FftPlan1D<f64>,
}

impl std::fmt::Debug for NufftPlan1D {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NufftPlan1D")
            .field("n_out", &self.n_out)
            .field("oversampled_len", &self.m)
            .field("kernel_width", &self.w)
            .field("domain", &self.domain)
            .finish()
    }
}

impl NufftPlan1D {
    /// Create a reusable 1D NUFFT plan.
    ///
    /// # Panics
    /// If either parameter is below two or the workspace cannot be represented.
    #[must_use]
    pub fn new(domain: UniformDomain1D, sigma: usize, kernel_width: usize) -> Self {
        let diameter = super::super::workspace::diameter(sigma, kernel_width);
        let m = sigma
            .checked_mul(domain.n)
            .expect("NUFFT oversampled length overflow");
        super::super::workspace::check_grid(m);
        let beta = PI * (1.0 - 1.0 / (2.0 * sigma as f64)) * diameter as f64;
        let i0_beta = i0(beta);

        let deconv = crate::infrastructure::kernel::kaiser_bessel::plan_deconv(
            domain.n,
            m,
            kernel_width,
            beta,
            i0_beta,
        );
        let fft_plan =
            FftPlan1D::<f64>::new(Shape1D::new(m).expect("NUFFT oversampled length must be valid"));

        Self {
            n_out: domain.n,
            m,
            w: kernel_width,
            beta,
            i0_beta,
            domain,
            deconv,
            fft_plan,
        }
    }

    /// Run type-1 NUFFT, non-uniform samples to uniform Fourier bins.
    #[must_use]
    pub fn type1(&self, positions: &[Length<f64>], values: &[Complex64]) -> Array1<Complex64> {
        let mut output = vec![Complex64::new(0.0, 0.0); self.n_out];
        COMPLEX_SCRATCH_POOL.with(|pool| {
            pool.with_scratch(self.m, |grid| {
                self.type1_into(positions, values, grid, &mut output)
            })
        });
        array1_from_vec(output)
    }

    /// Run type-1 NUFFT from Leto position and value views.
    ///
    /// Contiguous Leto views are borrowed directly; strided views are copied once
    /// into logical order before reusing the canonical slice NUFFT kernel.
    ///
    /// Position samples are metres, the base unit of [`Length`].
    /// TODO(aequitas#212): an affine position type would replace that displacement.
    pub fn type1_leto(
        &self,
        positions: leto::ArrayView1<'_, f64>,
        values: leto::ArrayView1<'_, Complex64>,
    ) -> ApolloResult<leto::Array<Complex64, leto::MnemosyneStorage<Complex64>, 1>> {
        self.type1_leto_typed(
            positions,
            values,
            <Complex64 as CpuStorage<Complex64>>::PROFILE,
        )
    }

    /// Run type-1 NUFFT mapping strictly inside zero-allocation bounding limits.
    pub fn type1_into(
        &self,
        positions: &[Length<f64>],
        values: &[Complex64],
        scratch_grid: &mut [Complex64],
        output: &mut [Complex64],
    ) {
        let positions = metre_values(positions);
        assert_eq!(
            positions.len(),
            values.len(),
            "positions/value length mismatch"
        );
        assert_eq!(scratch_grid.len(), self.m, "scratch_grid length mismatch");
        assert_eq!(output.len(), self.n_out, "output length mismatch");

        scratch_grid.fill(Complex64::new(0.0, 0.0));
        let w = self.w as i64;
        let w_f = self.w as f64;
        with_sorted(
            &POINTS,
            positions,
            self.domain,
            self.m,
            self.w,
            |i, x| (x, values[i]),
            |sorted_points| {
                for &(x, value, _) in sorted_points {
                    let t = super::super::phase::coordinate(self.m, x, self.domain.length_base());
                    let m0 = t.round() as i64;
                    let d = t - m0 as f64;
                    for p in -w..=w {
                        let weight = kb_kernel(p as f64 - d, w_f, self.beta, self.i0_beta);
                        if weight != 0.0 {
                            let m_idx = (m0 + p).rem_euclid(self.m as i64) as usize;
                            scratch_grid[m_idx] += value * weight;
                        }
                    }
                }
            },
        );
        self.fft_plan.forward_complex_slice_inplace(scratch_grid);
        let spectrum = &*scratch_grid;

        for k in 0..self.n_out {
            let k_signed = fft_signed_index(k, self.n_out);
            let m_idx = k_signed.rem_euclid(self.m as i64) as usize;
            output[k] = spectrum[m_idx] * self.deconv[k];
        }
    }

    /// Run type-2 NUFFT, interpolating a uniform Fourier grid at non-uniform positions.
    #[must_use]
    pub fn type2(
        &self,
        fourier_coeffs: &Array1<Complex64>,
        positions: &[Length<f64>],
    ) -> Vec<Complex64> {
        let mut output = vec![Complex64::new(0.0, 0.0); positions.len()];
        with_line(fourier_coeffs.view(), |fourier_coeffs| {
            COMPLEX_SCRATCH_POOL.with(|pool| {
                pool.with_scratch(self.m, |grid| {
                    self.type2_into(fourier_coeffs, positions, grid, &mut output)
                })
            })
        });
        output
    }

    /// Run type-2 NUFFT from Leto coefficient and position views.
    pub fn type2_leto(
        &self,
        fourier_coeffs: leto::ArrayView1<'_, Complex64>,
        positions: leto::ArrayView1<'_, f64>,
    ) -> ApolloResult<leto::Array<Complex64, leto::MnemosyneStorage<Complex64>, 1>> {
        if fourier_coeffs.shape()[0] != self.n_out {
            return Err(ApolloError::ShapeMismatch {
                expected: self.n_out.to_string(),
                actual: fourier_coeffs.shape()[0].to_string(),
            });
        }
        self.type2_leto_typed(
            fourier_coeffs,
            positions,
            <Complex64 as CpuStorage<Complex64>>::PROFILE,
        )
    }

    /// Run type-2 NUFFT mapping strictly inside zero-allocation bounding limits.
    pub fn type2_into(
        &self,
        fourier_coeffs: &[Complex64],
        positions: &[Length<f64>],
        scratch_spread: &mut [Complex64],
        output: &mut [Complex64],
    ) {
        let positions = metre_values(positions);
        assert_eq!(
            fourier_coeffs.len(),
            self.n_out,
            "fourier_coeffs length mismatch"
        );
        assert_eq!(
            scratch_spread.len(),
            self.m,
            "scratch_spread length mismatch"
        );
        assert_eq!(output.len(), positions.len(), "output length mismatch");

        scratch_spread.fill(Complex64::new(0.0, 0.0));
        for k in 0..self.n_out {
            let k_signed = fft_signed_index(k, self.n_out);
            let m_idx = k_signed.rem_euclid(self.m as i64) as usize;
            scratch_spread[m_idx] = fourier_coeffs[k] * self.deconv[k];
        }

        // The Type-2 sum is unnormalized, so the inverse is too.
        self.fft_plan
            .inverse_complex_slice_unnorm_inplace(scratch_spread);
        let spread = &*scratch_spread;

        let w = self.w as i64;
        let w_f = self.w as f64;
        with_sorted(
            &POSITIONS,
            positions,
            self.domain,
            self.m,
            self.w,
            |i, x| (i, x),
            |sorted_points| {
                for &(original_index, x_mod, _) in sorted_points {
                    let t =
                        super::super::phase::coordinate(self.m, x_mod, self.domain.length_base());
                    let m0 = t.round() as i64;
                    let d = t - m0 as f64;

                    let mut value = Complex64::new(0.0, 0.0);
                    for p in -w..=w {
                        let weight = kb_kernel(p as f64 - d, w_f, self.beta, self.i0_beta);
                        if weight != 0.0 {
                            let m_idx = (m0 + p).rem_euclid(self.m as i64) as usize;
                            value += spread[m_idx] * weight;
                        }
                    }
                    output[original_index] = value;
                }
            },
        );
    }

    /// Run type-1 NUFFT for `Complex64`, `Complex32`, or mixed `[F16; 2]` storage.
    ///
    /// The owner path remains the `Complex64` Kaiser-Bessel spread, Apollo FFT,
    /// and deconvolution pipeline. Typed storage converts represented input
    /// into that path and quantizes once into caller-owned output storage.
    pub fn type1_typed_into<T: NufftComplexStorage>(
        &self,
        positions: &[Length<f64>],
        values: &[T],
        scratch_grid: &mut [Complex64],
        output: &mut [T],
        profile: PrecisionProfile,
    ) -> ApolloResult<()> {
        Self::validate_type1::<T>(profile, positions.len(), values.len())?;
        if scratch_grid.len() != self.m || output.len() != self.n_out {
            return Err(ApolloError::ShapeMismatch {
                expected: format!("scratch {}, output {}", self.m, self.n_out),
                actual: format!("scratch {}, output {}", scratch_grid.len(), output.len()),
            });
        }
        if let (Some(input), Some(result)) = (T::as_c64_slice(values), T::as_c64_slice_mut(output))
        {
            self.type1_into(positions, input, scratch_grid, result);
            return Ok(());
        }
        COMPLEX_SCRATCH_POOL.with(|pool| {
            pool.with_scratch(values.len(), |values64| {
                for (slot, &val) in values64.iter_mut().zip(values.iter()) {
                    *slot = CpuStorage::to_cpu(val);
                }
                pool.with_scratch(self.n_out, |output64| {
                    self.type1_into(positions, values64, scratch_grid, output64);
                    write_typed_output(output64, output);
                });
            });
        });
        Ok(())
    }

    /// Run typed type-1 NUFFT from Leto position and value views.
    pub fn type1_leto_typed<T: NufftComplexStorage>(
        &self,
        positions: leto::ArrayView1<'_, f64>,
        values: leto::ArrayView1<'_, T>,
        profile: PrecisionProfile,
    ) -> ApolloResult<leto::Array<T, leto::MnemosyneStorage<T>, 1>> {
        Self::validate_type1::<T>(profile, positions.shape()[0], values.shape()[0])?;
        with_line(positions, |positions| {
            with_line(values, |values| {
                let mut output = leto::Array::from_mnemosyne_shape_fn([self.n_out], |_| {
                    T::from_cpu(Complex64::default())
                });
                COMPLEX_SCRATCH_POOL.with(|pool| {
                    pool.with_scratch(self.m, |scratch| {
                        self.type1_typed_into(
                            metre_displacements(positions),
                            values,
                            scratch,
                            output.as_slice_mut().expect("fresh contiguous output"),
                            profile,
                        )
                    })
                })?;
                Ok(output)
            })
        })
    }

    /// Run type-2 NUFFT for `Complex64`, `Complex32`, or mixed `[F16; 2]` storage.
    pub fn type2_typed_into<T: NufftComplexStorage>(
        &self,
        fourier_coeffs: &[T],
        positions: &[Length<f64>],
        scratch_spread: &mut [Complex64],
        output: &mut [T],
        profile: PrecisionProfile,
    ) -> ApolloResult<()> {
        self.validate_type2::<T>(
            profile,
            fourier_coeffs.len(),
            positions.len(),
            scratch_spread.len(),
            output.len(),
        )?;
        if let (Some(input), Some(result)) =
            (T::as_c64_slice(fourier_coeffs), T::as_c64_slice_mut(output))
        {
            self.type2_into(input, positions, scratch_spread, result);
            return Ok(());
        }
        COMPLEX_SCRATCH_POOL.with(|pool| {
            pool.with_scratch(fourier_coeffs.len(), |coeffs64| {
                for (slot, &val) in coeffs64.iter_mut().zip(fourier_coeffs.iter()) {
                    *slot = CpuStorage::to_cpu(val);
                }
                pool.with_scratch(positions.len(), |output64| {
                    self.type2_into(coeffs64, positions, scratch_spread, output64);
                    write_typed_output(output64, output);
                });
            });
        });
        Ok(())
    }

    /// Run typed type-2 NUFFT from Leto coefficient and position views.
    pub fn type2_leto_typed<T: NufftComplexStorage>(
        &self,
        fourier_coeffs: leto::ArrayView1<'_, T>,
        positions: leto::ArrayView1<'_, f64>,
        profile: PrecisionProfile,
    ) -> ApolloResult<leto::Array<T, leto::MnemosyneStorage<T>, 1>> {
        self.validate_type2::<T>(
            profile,
            fourier_coeffs.shape()[0],
            positions.shape()[0],
            self.m,
            positions.shape()[0],
        )?;
        with_line(fourier_coeffs, |fourier_coeffs| {
            with_line(positions, |positions| {
                let mut output = leto::Array::from_mnemosyne_shape_fn([positions.len()], |_| {
                    T::from_cpu(Complex64::default())
                });
                COMPLEX_SCRATCH_POOL.with(|pool| {
                    pool.with_scratch(self.m, |scratch| {
                        self.type2_typed_into(
                            fourier_coeffs,
                            metre_displacements(positions),
                            scratch,
                            output.as_slice_mut().expect("fresh contiguous output"),
                            profile,
                        )
                    })
                })?;
                Ok(output)
            })
        })
    }
    fn validate_type1<T: NufftComplexStorage>(
        profile: PrecisionProfile,
        positions: usize,
        values: usize,
    ) -> ApolloResult<()> {
        profile.ensure_matches(T::PROFILE, || {
            ApolloError::validation(
                "precision_profile",
                format!("{profile:?}"),
                format!(
                    "storage {:?} with compute {:?}",
                    T::PROFILE.storage,
                    T::PROFILE.compute
                ),
            )
        })?;
        if positions != values {
            return Err(ApolloError::ShapeMismatch {
                expected: positions.to_string(),
                actual: values.to_string(),
            });
        }
        Ok(())
    }
    fn validate_type2<T: NufftComplexStorage>(
        &self,
        profile: PrecisionProfile,
        fourier_coeffs: usize,
        positions: usize,
        scratch_spread: usize,
        output: usize,
    ) -> ApolloResult<()> {
        profile.ensure_matches(T::PROFILE, || {
            ApolloError::validation(
                "precision_profile",
                format!("{profile:?}"),
                format!(
                    "storage {:?} with compute {:?}",
                    T::PROFILE.storage,
                    T::PROFILE.compute
                ),
            )
        })?;
        if fourier_coeffs != self.n_out || scratch_spread != self.m || output != positions {
            return Err(ApolloError::ShapeMismatch {
                expected: format!(
                    "coefficients {}, scratch {}, output {}",
                    self.n_out, self.m, positions
                ),
                actual: format!(
                    "coefficients {}, scratch {}, output {}",
                    fourier_coeffs, scratch_spread, output
                ),
            });
        }
        Ok(())
    }
}

/// Keep strided materialization scoped to the kernel, using Leto's Mnemosyne
/// storage in logical order. Contiguous views need no intermediate ownership.
#[inline]
fn with_line<T: Copy, R>(view: leto::ArrayView1<'_, T>, run: impl FnOnce(&[T]) -> R) -> R {
    if let Some(slice) = view.as_slice() {
        return run(slice);
    }
    let line = leto::Array::from_mnemosyne_shape_fn([view.shape()[0]], |index| {
        *view.get(index).expect("valid logical index")
    });
    run(line.as_slice().expect("packed line"))
}
