use super::{
    array1_value, bucket, fft_signed_index, kb_kernel, view3_fill, view3_mut_value, view3_value,
    view3_write, write_typed_output, ApolloError, ApolloResult, Array3, ArrayView3, ArrayViewMut3,
    Complex64, CpuStorage, NufftComplexStorage, NufftPlan3D, PrecisionProfile, SamplePosition3D,
    MODES3D_SCRATCH, OUTPUT3D_SCRATCH,
};
impl NufftPlan3D {
    /// Type-2 3D NUFFT: interpolate from uniform Fourier coefficients to non-uniform points.
    ///
    /// Given modes `f` of shape `[nx, ny, nz]`, computes at each position
    /// `(x, y, z)` the unnormalized sum
    /// `g = Σ_{kx,ky,kz} f[kx,ky,kz] exp(2πi (kx x / Lx + ky y / Ly + kz z / Lz))`
    /// over signed mode indices, the same sum as [`super::nufft_type2_3d`], within
    /// the Kaiser–Bessel gridding error and independent of the oversampling
    /// factor and kernel width.
    ///
    /// # Complexity
    ///
    /// O(P * w^3 + mx*my*mz * log(mx*my*mz)) where P = positions.len() and w = kernel width.
    #[must_use]
    pub fn type2(
        &self,
        positions: &[SamplePosition3D],
        modes: &Array3<Complex64>,
    ) -> Vec<Complex64> {
        let mut output = vec![Complex64::default(); positions.len()];
        self.with_workspace(|grid, x, y, z| {
            self.type2_view_into(positions, modes.view(), grid, x, y, z, &mut output)
        });
        output
    }
    /// Run type-2 3D NUFFT into caller-owned work buffers and output storage.
    pub fn type2_into(
        &self,
        positions: &[SamplePosition3D],
        modes: &Array3<Complex64>,
        scratch_grid: &mut Array3<Complex64>,
        scratch_wx: &mut [f64],
        scratch_wy: &mut [f64],
        scratch_wz: &mut [f64],
        output: &mut [Complex64],
    ) {
        super::check_writable(scratch_grid.layout()).expect("overlapping scratch grid");
        self.type2_view_into(
            positions,
            modes.view(),
            &mut scratch_grid.view_mut(),
            scratch_wx,
            scratch_wy,
            scratch_wz,
            output,
        );
    }

    fn type2_view_into(
        &self,
        positions: &[SamplePosition3D],
        modes: ArrayView3<'_, Complex64>,
        scratch_grid: &mut ArrayViewMut3<'_, Complex64>,
        scratch_wx: &mut [f64],
        scratch_wy: &mut [f64],
        scratch_wz: &mut [f64],
        output: &mut [Complex64],
    ) {
        assert_eq!(
            modes.shape(),
            [self.grid.nx, self.grid.ny, self.grid.nz],
            "modes shape must match plan grid dimensions"
        );
        assert_eq!(
            scratch_grid.shape(),
            [self.mx, self.my, self.mz],
            "scratch_grid shape must match oversampled grid dimensions"
        );
        assert_eq!(
            scratch_wx.len(),
            2 * self.w + 1,
            "scratch_wx length mismatch"
        );
        assert_eq!(
            scratch_wy.len(),
            2 * self.w + 1,
            "scratch_wy length mismatch"
        );
        assert_eq!(
            scratch_wz.len(),
            2 * self.w + 1,
            "scratch_wz length mismatch"
        );
        assert_eq!(output.len(), positions.len(), "output length mismatch");

        // 1. Place deconvolved modes on oversampled grid (zero-padded)
        view3_fill(scratch_grid, Complex64::new(0.0, 0.0));
        for kx in 0..self.grid.nx {
            let kx_idx = fft_signed_index(kx, self.grid.nx).rem_euclid(self.mx as i64) as usize;
            for ky in 0..self.grid.ny {
                let ky_idx = fft_signed_index(ky, self.grid.ny).rem_euclid(self.my as i64) as usize;
                for kz in 0..self.grid.nz {
                    let kz_idx =
                        fft_signed_index(kz, self.grid.nz).rem_euclid(self.mz as i64) as usize;
                    view3_write(
                        scratch_grid,
                        [kx_idx, ky_idx, kz_idx],
                        view3_value(&modes, [kx, ky, kz])
                            * (array1_value(&self.deconv_x, kx)
                                * array1_value(&self.deconv_y, ky)
                                * array1_value(&self.deconv_z, kz)),
                    );
                }
            }
        }

        // 2. Separable unnormalized inverse FFT on the oversampled grid: the
        //    Type-2 sum carries no `1/M` factor, so the grid values are the
        //    sums themselves, as in the direct `nufft_type2_3d`.
        self.ifft_x_pass(scratch_grid);
        self.ifft_y_pass(scratch_grid);
        self.ifft_z_pass(scratch_grid);

        // 3. Interpolate at each non-uniform point using KB kernel
        let (lx, ly, lz) = self.grid.lengths_base();
        let w = self.w as i64;
        let w_f = self.w as f64;

        bucket::with_positions_3d(
            positions,
            self.grid,
            [self.mx, self.my, self.mz],
            self.w,
            |sorted| {
                for point in sorted {
                    let tx = super::super::phase::coordinate(self.mx, point.x, lx);
                    let ty = super::super::phase::coordinate(self.my, point.y, ly);
                    let tz = super::super::phase::coordinate(self.mz, point.z, lz);

                    let m0x = tx.round() as i64;
                    let m0y = ty.round() as i64;
                    let m0z = tz.round() as i64;

                    let dx = tx - m0x as f64;
                    let dy = ty - m0y as f64;
                    let dz = tz - m0z as f64;

                    for (off, p) in (-w..=w).enumerate() {
                        scratch_wx[off] = kb_kernel(p as f64 - dx, w_f, self.beta, self.i0_beta);
                        scratch_wy[off] = kb_kernel(p as f64 - dy, w_f, self.beta, self.i0_beta);
                        scratch_wz[off] = kb_kernel(p as f64 - dz, w_f, self.beta, self.i0_beta);
                    }

                    let mut value = Complex64::new(0.0, 0.0);
                    for (px, &wxv) in scratch_wx.iter().enumerate() {
                        if wxv == 0.0 {
                            continue;
                        }
                        let ix = (m0x + px as i64 - w).rem_euclid(self.mx as i64) as usize;
                        for (py, &wyv) in scratch_wy.iter().enumerate() {
                            if wyv == 0.0 {
                                continue;
                            }
                            let iy = (m0y + py as i64 - w).rem_euclid(self.my as i64) as usize;
                            let wxy = wxv * wyv;
                            for (pz, &wzv) in scratch_wz.iter().enumerate() {
                                if wzv == 0.0 {
                                    continue;
                                }
                                let iz = (m0z + pz as i64 - w).rem_euclid(self.mz as i64) as usize;
                                value += view3_mut_value(scratch_grid, [ix, iy, iz]) * (wxy * wzv);
                            }
                        }
                    }
                    output[point.index] = value;
                }
            },
        );
    }

    /// Run type-2 3D NUFFT for `Complex64`, `Complex32`, or mixed `[F16; 2]` storage.
    pub fn type2_typed_into<T: NufftComplexStorage>(
        &self,
        positions: &[SamplePosition3D],
        modes: &Array3<T>,
        output: &mut [T],
        profile: PrecisionProfile,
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
        if modes.shape() != [self.grid.nx, self.grid.ny, self.grid.nz]
            || output.len() != positions.len()
        {
            return Err(ApolloError::ShapeMismatch {
                expected: format!(
                    "modes {:?}, output {}",
                    [self.grid.nx, self.grid.ny, self.grid.nz],
                    positions.len()
                ),
                actual: format!("modes {:?}, output {}", modes.shape(), output.len()),
            });
        }

        let layout = leto::Layout::c_contiguous(modes.shape()).expect("validated modes");
        self.with_workspace(|grid, x, y, z| {
            if let (Some(input), Some(out)) = (
                modes.as_slice().and_then(T::as_c64_slice),
                T::as_c64_slice_mut(output),
            ) {
                self.type2_view_into(
                    positions,
                    ArrayView3::new(layout, input),
                    grid,
                    x,
                    y,
                    z,
                    out,
                );
                return;
            }
            MODES3D_SCRATCH.with(|pool| {
                pool.with_scratch(self.grid.nx * self.grid.ny * self.grid.nz, |input| {
                    for (slot, &val) in input.iter_mut().zip(modes.iter()) {
                        *slot = CpuStorage::to_cpu(val);
                    }
                    OUTPUT3D_SCRATCH.with(|p| {
                        p.with_scratch(output.len(), |out| {
                            self.type2_view_into(
                                positions,
                                ArrayView3::new(layout, input),
                                grid,
                                x,
                                y,
                                z,
                                out,
                            );
                            write_typed_output(out, output);
                        })
                    });
                })
            });
        });
        Ok(())
    }
}
