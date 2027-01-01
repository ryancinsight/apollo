use super::{
    array1_value, bucket, fft_signed_index, kb_kernel, view3_add_assign, view3_fill,
    view3_mut_value, view3_write, ApolloError, ApolloResult, Array3, ArrayViewMut3, Complex64,
    CpuStorage, NufftComplexStorage, NufftPlan3D, PrecisionProfile, SamplePosition3D,
    MODES3D_SCRATCH, OUTPUT3D_SCRATCH,
};
impl NufftPlan3D {
    /// Run type-1 3D NUFFT.
    #[must_use]
    pub fn type1(&self, positions: &[SamplePosition3D], values: &[Complex64]) -> Array3<Complex64> {
        assert_eq!(
            positions.len(),
            values.len(),
            "positions/value length mismatch"
        );
        let mut output = Array3::zeros([self.grid.nx, self.grid.ny, self.grid.nz]);
        self.with_workspace(|grid, x, y, z| {
            self.type1_view_into(positions, values, grid, x, y, z, &mut output.view_mut())
        });
        output
    }
    /// Spread samples using caller-owned grid, axis weights and Fourier output.
    pub fn type1_into(
        &self,
        positions: &[SamplePosition3D],
        values: &[Complex64],
        scratch_grid: &mut Array3<Complex64>,
        scratch_wx: &mut [f64],
        scratch_wy: &mut [f64],
        scratch_wz: &mut [f64],
        output: &mut Array3<Complex64>,
    ) {
        super::check_writable(scratch_grid.layout()).expect("overlapping scratch grid");
        super::check_writable(output.layout()).expect("overlapping Fourier output");
        self.type1_view_into(
            positions,
            values,
            &mut scratch_grid.view_mut(),
            scratch_wx,
            scratch_wy,
            scratch_wz,
            &mut output.view_mut(),
        );
    }

    fn type1_view_into(
        &self,
        positions: &[SamplePosition3D],
        values: &[Complex64],
        scratch_grid: &mut ArrayViewMut3<'_, Complex64>,
        scratch_wx: &mut [f64],
        scratch_wy: &mut [f64],
        scratch_wz: &mut [f64],
        output: &mut ArrayViewMut3<'_, Complex64>,
    ) {
        assert_eq!(
            positions.len(),
            values.len(),
            "positions/value length mismatch"
        );
        assert_eq!(scratch_grid.shape(), [self.mx, self.my, self.mz]);
        assert_eq!(output.shape(), [self.grid.nx, self.grid.ny, self.grid.nz]);
        assert_eq!(scratch_wx.len(), 2 * self.w + 1);
        assert_eq!(scratch_wy.len(), 2 * self.w + 1);
        assert_eq!(scratch_wz.len(), 2 * self.w + 1);

        view3_fill(scratch_grid, Complex64::new(0.0, 0.0));
        let (lx, ly, lz) = self.grid.lengths_base();
        let w = self.w as i64;
        let w_f = self.w as f64;

        bucket::with_points_3d(
            positions,
            values,
            self.grid,
            [self.mx, self.my, self.mz],
            self.w,
            |sorted_points| {
                for point in sorted_points {
                    let tx = super::super::phase::coordinate(self.mx, point.x, lx);
                    let ty = super::super::phase::coordinate(self.my, point.y, ly);
                    let tz = super::super::phase::coordinate(self.mz, point.z, lz);
                    let m0x = tx.round() as i64;
                    let m0y = ty.round() as i64;
                    let m0z = tz.round() as i64;
                    let dx = tx - m0x as f64;
                    let dy = ty - m0y as f64;
                    let dz = tz - m0z as f64;

                    for (offset, p) in (-w..=w).enumerate() {
                        scratch_wx[offset] = kb_kernel(p as f64 - dx, w_f, self.beta, self.i0_beta);
                        scratch_wy[offset] = kb_kernel(p as f64 - dy, w_f, self.beta, self.i0_beta);
                        scratch_wz[offset] = kb_kernel(p as f64 - dz, w_f, self.beta, self.i0_beta);
                    }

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
                                view3_add_assign(
                                    scratch_grid,
                                    [ix, iy, iz],
                                    point.value * (wxy * wzv),
                                );
                            }
                        }
                    }
                }
            },
        );
        self.forward_oversampled_grid_into(scratch_grid, output);
    }

    /// Run type-1 3D NUFFT for `Complex64`, `Complex32`, or mixed `[F16; 2]` storage.
    pub fn type1_typed_into<T: NufftComplexStorage>(
        &self,
        positions: &[SamplePosition3D],
        values: &[T],
        scratch_grid: &mut Array3<Complex64>,
        scratch_wx: &mut [f64],
        scratch_wy: &mut [f64],
        scratch_wz: &mut [f64],
        output: &mut Array3<T>,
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
        if positions.len() != values.len() {
            return Err(ApolloError::ShapeMismatch {
                expected: positions.len().to_string(),
                actual: values.len().to_string(),
            });
        }
        if scratch_grid.shape() != [self.mx, self.my, self.mz]
            || output.shape() != [self.grid.nx, self.grid.ny, self.grid.nz]
            || scratch_wx.len() != 2 * self.w + 1
            || scratch_wy.len() != 2 * self.w + 1
            || scratch_wz.len() != 2 * self.w + 1
        {
            return Err(ApolloError::ShapeMismatch {
                expected: format!(
                    "scratch {:?}, weights {}, output {:?}",
                    [self.mx, self.my, self.mz],
                    2 * self.w + 1,
                    (self.grid.nx, self.grid.ny, self.grid.nz)
                ),
                actual: format!(
                    "scratch {:?}, weights ({}, {}, {}), output {:?}",
                    scratch_grid.shape(),
                    scratch_wx.len(),
                    scratch_wy.len(),
                    scratch_wz.len(),
                    output.shape()
                ),
            });
        }
        super::check_writable(scratch_grid.layout())?;
        // as_slice_mut already applies the backing offset.
        let layout = leto::Layout::c_contiguous(output.shape()).expect("validated shape");
        if let (Some(input), Some(out)) = (
            T::as_c64_slice(values),
            output.as_slice_mut().and_then(T::as_c64_slice_mut),
        ) {
            self.type1_view_into(
                positions,
                input,
                &mut scratch_grid.view_mut(),
                scratch_wx,
                scratch_wy,
                scratch_wz,
                &mut ArrayViewMut3::new(layout, out),
            );
            return Ok(());
        }
        let slots = output.try_iter_mut().map_err(|err| {
            ApolloError::validation(
                "output_layout",
                err.to_string(),
                "distinct writable elements",
            )
        })?;
        let size_vals = values.len();
        let size_out = self.grid.nx * self.grid.ny * self.grid.nz;

        MODES3D_SCRATCH.with(|vals_pool| {
            vals_pool.with_scratch(size_vals, |vals_vec| {
                for (slot, &val) in vals_vec.iter_mut().zip(values.iter()) {
                    *slot = CpuStorage::to_cpu(val);
                }

                OUTPUT3D_SCRATCH.with(|out_pool| {
                    out_pool.with_scratch(size_out, |out_vec| {
                        let mut output64 = ArrayViewMut3::new(
                            leto::Layout::c_contiguous([self.grid.nx, self.grid.ny, self.grid.nz])
                                .expect("3D NUFFT typed output scratch shape is validated"),
                            out_vec,
                        );

                        self.type1_view_into(
                            positions,
                            vals_vec,
                            &mut scratch_grid.view_mut(),
                            scratch_wx,
                            scratch_wy,
                            scratch_wz,
                            &mut output64,
                        );

                        for (slot, value) in
                            slots.zip(output64.as_slice().expect("packed output").iter().copied())
                        {
                            *slot = T::from_cpu(value);
                        }
                    });
                });
            })
        });
        Ok(())
    }

    fn forward_oversampled_grid_into(
        &self,
        grid: &mut ArrayViewMut3<'_, Complex64>,
        output: &mut ArrayViewMut3<'_, Complex64>,
    ) {
        self.fft_z_pass(grid);
        self.fft_y_pass(grid);
        self.fft_x_pass(grid);

        for kx in 0..self.grid.nx {
            for ky in 0..self.grid.ny {
                for kz in 0..self.grid.nz {
                    let kx_idx =
                        fft_signed_index(kx, self.grid.nx).rem_euclid(self.mx as i64) as usize;
                    let ky_idx =
                        fft_signed_index(ky, self.grid.ny).rem_euclid(self.my as i64) as usize;
                    let kz_idx =
                        fft_signed_index(kz, self.grid.nz).rem_euclid(self.mz as i64) as usize;
                    view3_write(
                        output,
                        [kx, ky, kz],
                        view3_mut_value(grid, [kx_idx, ky_idx, kz_idx])
                            * (array1_value(&self.deconv_x, kx)
                                * array1_value(&self.deconv_y, ky)
                                * array1_value(&self.deconv_z, kz)),
                    );
                }
            }
        }
    }
}
