//! Plan admission and initialization.
use super::super::super::twiddles::cached_power_of_two_twiddle;
use super::FftPlan3D;
use crate::application::execution::kernel::components::base128::instance_major::State64;
use crate::application::execution::kernel::mixed_radix::scalar::plan_scratch::PlanScratch;
use crate::application::execution::kernel::mixed_radix::MixedRadixScalar;
use crate::application::execution::kernel::real_fft::split_twiddle_table;
use crate::domain::metadata::shape::require_storage;
use crate::domain::metadata::shape::Shape3D;
use eunomia::Complex;
use std::sync::Arc;

impl<F: MixedRadixScalar<Complex = Complex<F>>> FftPlan3D<F>
where
    F::Complex: PlanScratch,
{
    /// Create a new 3D plan.
    ///
    /// # Panics
    /// If the shape cannot address a complex buffer of this precision.
    #[must_use]
    pub fn new(shape: Shape3D) -> Self {
        require_storage::<F::Complex, _>([shape.nx(), shape.ny(), shape.nz()]);
        crate::application::execution::kernel::scratch_hook::ensure_registered();
        let (nx, ny, nz) = (shape.nx(), shape.ny(), shape.nz());
        let m = nz / 2;
        let nz_c_val = m + 1;
        Self {
            base64: if [nx, ny, nz].contains(&64) {
                State64::new_if_supported(64).map(Arc::new)
            } else {
                None
            },
            nx,
            ny,
            nz,
            nz_c: nz_c_val,
            twiddle_z_fwd: cached_power_of_two_twiddle::<F, true>(nz),
            twiddle_z_inv: std::sync::OnceLock::new(),
            twiddle_y_fwd: cached_power_of_two_twiddle::<F, true>(ny),
            twiddle_y_inv: std::sync::OnceLock::new(),
            twiddle_x_fwd: cached_power_of_two_twiddle::<F, true>(nx),
            twiddle_x_inv: std::sync::OnceLock::new(),
            twiddle_half_z_fwd: cached_power_of_two_twiddle::<F, true>(m),
            twiddle_half_z_inv: std::sync::OnceLock::new(),
            split_twiddles: split_twiddle_table::<F>(nz),
        }
    }
}
