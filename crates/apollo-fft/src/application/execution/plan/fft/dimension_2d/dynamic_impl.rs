use super::super::lanes;
use super::super::lanes::{Direction, Forward, Inverse, InverseUnnormalized};
use super::super::twiddles::cached_power_of_two_twiddle;
use crate::application::execution::kernel::components::four_step::{self, FourStepState};
use crate::application::execution::kernel::mixed_radix::scalar::plan_scratch::{
    with_2d_scratch, PlanScratch,
};
use crate::application::execution::kernel::mixed_radix::MixedRadixScalar;
use crate::application::execution::kernel::real_fft::split_twiddle_table;
use crate::application::execution::plan::fft::layout::{transpose_matrices, with_c_order_view};
use crate::domain::metadata::shape::require_storage;
use crate::domain::metadata::shape::Shape2D;
use eunomia::Complex;
use leto::{Array2, ArrayViewMut2};
use std::sync::Arc;

/// Reusable 2D FFT plan generic over `MixedRadixScalar`.
pub struct FftPlan2D<F: MixedRadixScalar> {
    // Indexed in logical axis order. Equal lengths share their state.
    sized: [Option<Arc<FourStepState<F>>>; 2],
    nx: usize,
    ny: usize,
    ny_c: usize,
    twiddle_row_fwd: Option<Arc<[F::Complex]>>,
    /// Inverse row table, built on the first inverse execution rather than
    /// at construction: the memory audit measured the eager inverse build
    /// as retained bytes forward-only consumers never touch, and the 1-D
    /// plan made its inverse lazy for exactly this reason
    /// (`dimension_1d/dynamic_impl.rs`, citing
    /// `gap_audit.md#retained-attribution`).
    twiddle_row_inv: std::sync::OnceLock<Option<Arc<[F::Complex]>>>,
    twiddle_col_fwd: Option<Arc<[F::Complex]>>,
    /// Inverse column table, lazy for the same reason as the row inverse.
    twiddle_col_inv: std::sync::OnceLock<Option<Arc<[F::Complex]>>>,
    /// Tables for the packed rows of the real split: a real row of `ny`
    /// samples is `ny/2` complex ones.
    twiddle_half_row_fwd: Option<Arc<[F::Complex]>>,
    /// Inverse half-row table, lazy for the same reason as the row inverse.
    twiddle_half_row_inv: std::sync::OnceLock<Option<Arc<[F::Complex]>>>,
    /// The real split's `W_ny^k`, evaluated once for every row of the
    /// half-spectrum pair rather than once per row.
    split_twiddles: Box<[F::Complex]>,
}

impl<F: MixedRadixScalar> std::fmt::Debug for FftPlan2D<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FftPlan2D")
            .field("nx", &self.nx)
            .field("ny", &self.ny)
            .field("ny_c", &self.ny_c)
            .finish()
    }
}

impl<F> FftPlan2D<F>
where
    F: MixedRadixScalar<Complex = Complex<F>>,
    F::Complex: PlanScratch,
{
    fn sized_axes(nx: usize, ny: usize) -> bool {
        [nx, ny].into_iter().all(|n| matches!(n, 256 | 512 | 1024))
    }

    /// Create a new 2D plan.
    ///
    /// # Panics
    /// If the shape cannot address a complex buffer of this precision.
    #[must_use]
    pub fn new(shape: Shape2D) -> Self {
        require_storage::<F::Complex, _>([shape.nx(), shape.ny()]);
        crate::application::execution::kernel::scratch_hook::ensure_registered();
        let (nx, ny) = (shape.nx(), shape.ny());
        let m = ny / 2;
        let prepare = |n| {
            (F::SIZED_FOUR_STEP
                && Self::sized_axes(nx, ny)
                && crate::application::execution::kernel::pot::one_dimensional_uses_four_step(n))
            .then(|| {
                let state = FourStepState::<F>::new(n);
                state.prepare_planar_forward();
                Arc::new(state)
            })
        };
        let x = prepare(nx);
        let y = if nx == ny { x.clone() } else { prepare(ny) };
        Self {
            sized: [x, y],
            nx,
            ny,
            ny_c: m + 1,
            twiddle_row_fwd: cached_power_of_two_twiddle::<F, true>(ny),
            twiddle_row_inv: std::sync::OnceLock::new(),
            twiddle_col_fwd: cached_power_of_two_twiddle::<F, true>(nx),
            twiddle_col_inv: std::sync::OnceLock::new(),
            twiddle_half_row_fwd: cached_power_of_two_twiddle::<F, true>(m),
            twiddle_half_row_inv: std::sync::OnceLock::new(),
            split_twiddles: split_twiddle_table::<F>(ny),
        }
    }

    /// Return the half-spectrum bookkeeping value `ny / 2 + 1`.
    #[must_use]
    pub fn ny_c(&self) -> usize {
        self.ny_c
    }

    /// Return the full real-domain shape owned by this plan.
    #[must_use]
    pub fn dimensions(&self) -> (usize, usize) {
        (self.nx, self.ny)
    }

    /// Return the validated shape owned by this plan.
    #[must_use]
    pub fn shape(&self) -> Shape2D {
        Shape2D::new(self.nx, self.ny)
            .expect("invariant: the plan was built from a validated shape")
    }

    /// Forward transform of a complex array in-place.
    pub fn forward_complex_inplace(&self, data: &mut Array2<F::Complex>) {
        assert_eq!(
            data.shape(),
            [self.nx, self.ny],
            "complex forward shape mismatch"
        );
        let view = ArrayViewMut2::from(data.view_mut());
        self.forward_complex_leto_inplace(view);
    }

    /// Inverse transform of a complex array in-place with normalization.
    pub fn inverse_complex_inplace(&self, data: &mut Array2<F::Complex>) {
        assert_eq!(
            data.shape(),
            [self.nx, self.ny],
            "complex inverse shape mismatch"
        );
        let view = ArrayViewMut2::from(data.view_mut());
        self.inverse_complex_leto_inplace(view);
    }

    /// Forward complex FFT along a single `axis` in place: the transform of
    /// every row (`axis = 1`) or every column (`axis = 0`), the half of
    /// [`Self::forward_complex_inplace`] a caller needing one axis wants
    /// (a spectral derivative along one direction). Unnormalized, matching
    /// the 1-D forward convention; an `axis` whose extent is 1 is a no-op.
    ///
    /// # Panics
    /// - Shape mismatch with the plan, or `axis >= 2`.
    pub fn forward_axis_complex_inplace(&self, data: &mut Array2<F::Complex>, axis: usize) {
        self.forward_axis_complex_leto_inplace(ArrayViewMut2::from(data.view_mut()), axis);
    }

    /// Inverse complex FFT along a single `axis` in place, normalized by that
    /// axis's length, so a forward then an inverse along the same axis is
    /// the identity. See [`Self::forward_axis_complex_inplace`].
    ///
    /// # Panics
    /// - Shape mismatch with the plan, or `axis >= 2`.
    pub fn inverse_axis_complex_inplace(&self, data: &mut Array2<F::Complex>, axis: usize) {
        self.inverse_axis_complex_leto_inplace(ArrayViewMut2::from(data.view_mut()), axis);
    }

    /// [`Self::forward_axis_complex_inplace`] on a Leto view of any valid
    /// layout, staged through C order as the whole-plane transform is.
    ///
    /// # Panics
    /// - Shape mismatch with the plan, or `axis >= 2`.
    pub fn forward_axis_complex_leto_inplace(
        &self,
        data: ArrayViewMut2<'_, F::Complex>,
        axis: usize,
    ) {
        assert_eq!(data.shape(), [self.nx, self.ny], "axis FFT shape mismatch");
        assert!(axis < 2, "axis must be 0 or 1");
        with_c_order_view(data, |contiguous| {
            self.axis_pass_complex::<Forward>(contiguous, axis);
        });
    }

    /// [`Self::inverse_axis_complex_inplace`] on a Leto view of any valid
    /// layout.
    ///
    /// # Panics
    /// - Shape mismatch with the plan, or `axis >= 2`.
    pub fn inverse_axis_complex_leto_inplace(
        &self,
        data: ArrayViewMut2<'_, F::Complex>,
        axis: usize,
    ) {
        assert_eq!(data.shape(), [self.nx, self.ny], "axis FFT shape mismatch");
        assert!(axis < 2, "axis must be 0 or 1");
        with_c_order_view(data, |contiguous| {
            self.axis_pass_complex::<Inverse>(contiguous, axis);
        });
    }

    /// Forward transform of a complex Leto view in-place.
    ///
    /// C-dense views execute directly. Other valid layouts use reusable
    /// thread-local staging and preserve the view's logical row-major order.
    pub fn forward_complex_leto_inplace(&self, data: ArrayViewMut2<'_, F::Complex>) {
        assert_eq!(
            data.shape(),
            [self.nx, self.ny],
            "complex forward shape mismatch"
        );
        with_c_order_view(data, |mut contiguous| {
            if self.sized_plane::<Forward>(contiguous.reborrow()) {
                return;
            }
            self.axis_pass_complex::<Forward>(contiguous.reborrow(), 1);
            self.axis_pass_complex::<Forward>(contiguous, 0);
        });
    }

    /// Inverse transform of a complex Leto view in-place with normalization.
    ///
    /// C-dense views execute directly. Other valid layouts use reusable
    /// thread-local staging and preserve the view's logical row-major order.
    pub fn inverse_complex_leto_inplace(&self, data: ArrayViewMut2<'_, F::Complex>) {
        assert_eq!(
            data.shape(),
            [self.nx, self.ny],
            "complex inverse shape mismatch"
        );
        with_c_order_view(data, |mut contiguous| {
            if self.sized_plane::<Inverse>(contiguous.reborrow()) {
                return;
            }
            self.axis_pass_complex::<Inverse>(contiguous.reborrow(), 0);
            self.axis_pass_complex::<Inverse>(contiguous, 1);
        });
    }

    /// Inverse transform of a complex array in-place, left unnormalized: the
    /// unscaled sum, equal to [`Self::inverse_complex_inplace`]'s result
    /// times `nx * ny`, the plane's element count.
    pub fn inverse_complex_unnorm_inplace(&self, data: &mut Array2<F::Complex>) {
        assert_eq!(
            data.shape(),
            [self.nx, self.ny],
            "complex inverse shape mismatch"
        );
        let view = ArrayViewMut2::from(data.view_mut());
        self.inverse_complex_unnorm_leto_inplace(view);
    }

    /// Inverse transform of a complex Leto view in-place, left unnormalized:
    /// the unscaled sum, equal to [`Self::inverse_complex_leto_inplace`]'s
    /// result times `nx * ny`, the plane's element count.
    ///
    /// C-dense views execute directly. Other valid layouts use reusable
    /// thread-local staging and preserve the view's logical row-major order.
    pub fn inverse_complex_unnorm_leto_inplace(&self, data: ArrayViewMut2<'_, F::Complex>) {
        assert_eq!(
            data.shape(),
            [self.nx, self.ny],
            "complex inverse shape mismatch"
        );
        with_c_order_view(data, |mut contiguous| {
            if self.sized_plane::<InverseUnnormalized>(contiguous.reborrow()) {
                return;
            }
            self.axis_pass_complex::<InverseUnnormalized>(contiguous.reborrow(), 0);
            self.axis_pass_complex::<InverseUnnormalized>(contiguous, 1);
        });
    }

    /// Both passes already need one transpose buffer. Keep its borrow
    /// through the join and lend the inactive volume to each lane group.
    /// Standalone row transforms never allocate a plane for this shortcut.
    fn sized_plane<D: Direction>(&self, mut view: ArrayViewMut2<'_, F::Complex>) -> bool {
        if !Self::sized_axes(self.nx, self.ny) {
            return false;
        }
        let data = view.as_mut_slice().expect("invariant: C-order plane");
        with_2d_scratch::<F::Complex, _>(data.len(), |scratch| {
            if D::FORWARD {
                self.sized_pass::<D>(data, Some(scratch), 1);
            }
            self.columns::<D>(data, scratch, self.ny);
            if !D::FORWARD {
                self.sized_pass::<D>(data, Some(scratch), 1);
            }
        });
        true
    }

    fn sized_pass<D: Direction>(
        &self,
        data: &mut [F::Complex],
        dead: Option<&mut [F::Complex]>,
        axis: usize,
    ) {
        let len = [self.nx, self.ny][axis];
        if let Some(state) = self.sized[axis].as_deref() {
            let required = four_step::scratch_len(len).expect("admitted sized lane");
            lanes::sized_groups(data, dead, len, required, required, |lane, scratch| {
                lanes::transform::<F, D>(state, lane, scratch)
            });
            return;
        }
        let twiddles = match (axis, D::FORWARD) {
            (0, true) => self.twiddle_col_fwd.as_deref(),
            (0, false) => self.col_inv_twiddles(),
            (_, true) => self.twiddle_row_fwd.as_deref(),
            (_, false) => self.row_inv_twiddles(),
        }
        .expect("power-of-two axis");
        // Reuse one lane per task. Keep at least 32 groups on a
        // square plane, capped at Moirai's normal task byte budget.
        let lanes_per_task =
            (moirai::UNIT_TASK_BYTES / core::mem::size_of::<F::Complex>() / len).clamp(1, 8);
        macro_rules! stockham {
            ($log:literal) => {
                lanes::sized_groups(
                    data,
                    dead,
                    len,
                    len,
                    lanes_per_task * len,
                    |lane, scratch| {
                        let scratch = &mut scratch[..len];
                        if D::NORMALIZE {
                            F::stockham_forward_normalized_sized::<$log>(lane, scratch, twiddles);
                        } else {
                            F::stockham_forward_sized::<$log>(lane, scratch, twiddles);
                        }
                    },
                )
            };
        }
        match len {
            256 => stockham!(8),
            512 => stockham!(9),
            1024 => stockham!(10),
            _ => unreachable!("sized axis"),
        }
    }

    /// The inverse row table, built on first use: forward-only plans never
    /// touch it, so construction must not retain it.
    fn row_inv_twiddles(&self) -> Option<&[F::Complex]> {
        self.twiddle_row_inv
            .get_or_init(|| cached_power_of_two_twiddle::<F, false>(self.ny))
            .as_deref()
    }

    /// The inverse column table, built on first use like the row inverse.
    fn col_inv_twiddles(&self) -> Option<&[F::Complex]> {
        self.twiddle_col_inv
            .get_or_init(|| cached_power_of_two_twiddle::<F, false>(self.nx))
            .as_deref()
    }

    /// The inverse half-row table, built on first use like the row inverse.
    fn half_row_inv_twiddles(&self) -> Option<&[F::Complex]> {
        self.twiddle_half_row_inv
            .get_or_init(|| cached_power_of_two_twiddle::<F, false>(self.ny / 2))
            .as_deref()
    }

    /// One direction's transform of a packed row: the `ny/2` complex samples
    /// that carry a real row's `ny` values in the real split.
    pub(crate) fn half_y_lane<D: Direction>(
        &self,
    ) -> impl Fn(&mut [F::Complex]) + Send + Sync + '_ {
        let twiddles = if D::FORWARD {
            self.twiddle_half_row_fwd.as_deref()
        } else {
            self.half_row_inv_twiddles()
        };
        lanes::lane_over::<F, D>(twiddles)
    }

    /// The real split's twiddles for the rows, `W_ny^k` for `k = 1..⌈ny/4⌉`.
    pub(crate) fn split_twiddles(&self) -> &[F::Complex] {
        &self.split_twiddles
    }

    /// One direction's transform of a full row, for real rows the split does
    /// not admit.
    pub(crate) fn y_lane<D: Direction>(&self) -> impl Fn(&mut [F::Complex]) + Send + Sync + '_ {
        self.lane::<D>(1)
    }

    /// Transforms axis 0 of a C-order `[nx, row_len]` plane in place.
    ///
    /// The half-spectrum pair runs x on the `(nx, ny/2 + 1)` plane its rows
    /// leave, so `row_len` is the plane's, not the plan's. The columns are
    /// transposed into the plan's full-plane scratch, transformed there as
    /// contiguous lanes, and transposed back.
    pub(crate) fn x_axis_inplace<D: Direction>(&self, data: &mut [F::Complex], row_len: usize) {
        with_2d_scratch::<F::Complex, _>(self.nx * row_len, |scratch| {
            self.columns::<D>(data, scratch, row_len);
        });
    }

    fn columns<D: Direction>(
        &self,
        data: &mut [F::Complex],
        scratch: &mut [F::Complex],
        row_len: usize,
    ) {
        transpose_matrices(data, scratch, 1, self.nx, row_len);
        if row_len == self.ny && Self::sized_axes(self.nx, self.ny) {
            self.sized_pass::<D>(scratch, Some(data), 0);
        } else {
            lanes::execute::<F, D>(scratch, data, self.nx, self.lane::<D>(0));
        }
        transpose_matrices(scratch, data, 1, row_len, self.nx);
    }

    fn axis_pass_complex<D: Direction>(
        &self,
        mut data: ArrayViewMut2<'_, F::Complex>,
        axis: usize,
    ) {
        let data_slice = data
            .as_mut_slice()
            .expect("invariant: 2D axis execution receives C-order data");
        match axis {
            0 => self.x_axis_inplace::<D>(data_slice, self.ny),
            1 if Self::sized_axes(self.nx, self.ny) => self.sized_pass::<D>(data_slice, None, 1),
            1 => lanes::contiguous::<F, D, 2>(data_slice, self.ny, self.lane::<D>(1)),
            _ => unreachable!("invariant: the entry points validate the axis"),
        }
    }

    /// One direction's lane transform along `axis`: the cached power-of-two
    /// twiddles where the length has them, the generic mixed radix otherwise.
    fn lane<D: Direction>(&self, axis: usize) -> impl Fn(&mut [F::Complex]) + Send + Sync + '_ {
        let twiddles = match (axis, D::FORWARD) {
            (0, true) => self.twiddle_col_fwd.as_deref(),
            (0, false) => self.col_inv_twiddles(),
            (1, true) => self.twiddle_row_fwd.as_deref(),
            (1, false) => self.row_inv_twiddles(),
            _ => unreachable!("invariant: the entry points validate the axis"),
        };
        lanes::lane_over::<F, D>(twiddles)
    }
}
