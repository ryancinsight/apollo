use crate::application::execution::kernel::components::base128::instance_major;
use crate::application::execution::kernel::components::base128::instance_major::{
    Plan64, State128, State256, State512, State64,
};
use crate::application::execution::kernel::mixed_radix::MixedRadixScalar;
use crate::domain::metadata::route::{good_thomas_advisory, RouteAdvisory};
use crate::domain::metadata::shape::Shape1D;
use core::marker::PhantomData;
use eunomia::Complex;
use leto::Array1;
use leto::ArrayViewMut1;
use std::borrow::Cow;
use std::sync::Arc;

use super::executors::{
    exec_base128_forward, exec_base128_inverse, exec_base128_inverse_unnorm, exec_base256_forward,
    exec_base256_inverse, exec_base256_inverse_unnorm, exec_base512_forward, exec_base512_inverse,
    exec_base512_inverse_unnorm, exec_base64_forward, exec_base64_inverse,
    exec_base64_inverse_unnorm, exec_bluestein_forward, exec_bluestein_inverse,
    exec_bluestein_inverse_unnorm, exec_column180_forward, exec_column180_inverse,
    exec_column180_inverse_unnorm, exec_composite_forward, exec_composite_inverse,
    exec_composite_inverse_unnorm, exec_four_step, exec_good_thomas_forward,
    exec_good_thomas_inverse, exec_good_thomas_inverse_unnorm, exec_identity, exec_pot_forward_2,
    exec_pot_forward_4, exec_pot_forward_512, exec_pot_forward_generic, exec_pot_forward_sized,
    exec_pot_inverse_2, exec_pot_inverse_4, exec_pot_inverse_512, exec_pot_inverse_generic,
    exec_pot_inverse_sized, exec_pot_inverse_unnorm_2, exec_pot_inverse_unnorm_4,
    exec_pot_inverse_unnorm_512, exec_pot_inverse_unnorm_generic, exec_pot_inverse_unnorm_sized,
    exec_rader_forward, exec_rader_inverse, exec_rader_inverse_unnorm, exec_winograd_forward,
    exec_winograd_inverse, exec_winograd_inverse_unnorm, pot_executors_16, pot_executors_32,
    pot_executors_64, pot_executors_8, runtime_tiny_direct_dispatch,
};
use super::strategy::{
    arc_to_cow, generic_four_step_applies, plan_four_step_applies, PlanStrategy,
};
use crate::application::execution::kernel::components::bluestein::BluesteinState;
use crate::application::execution::kernel::components::column_route::State180;
use crate::application::execution::kernel::components::four_step::FourStepState;
use crate::application::execution::kernel::components::good_thomas::PfaState;
use crate::application::execution::kernel::components::rader::RaderState;
use crate::application::execution::kernel::components::radix_composite::CompositeState;
use crate::application::execution::kernel::mixed_radix::scalar::plan_scratch::PlanScratch;
use crate::application::execution::plan::fft::layout::with_c_order_view;

/// Reusable 1D FFT plan generic over `MixedRadixScalar`.
pub struct FftPlan1D<F: MixedRadixScalar> {
    pub(crate) n: usize,
    #[cfg(test)]
    pub(crate) strategy: PlanStrategy<F>,
    /// Efficiency class of the selected route, recorded at construction
    /// for [`route_advisory`](Self::route_advisory).
    pub(crate) route_advisory: RouteAdvisory,

    // Cached variables to completely bypass enum matching in the hot path:
    pub(crate) n1: usize,
    pub(crate) n2: usize,
    /// Permutation tables retained by a reusable Good-Thomas route.
    pub(crate) pfa: Option<Arc<PfaState<F>>>,
    /// Stage tables retained by a reusable composite radix route.
    pub(crate) composite: Option<Arc<CompositeState<F>>>,
    /// Permutation and convolution tables retained by a reusable Rader route.
    pub(crate) rader: Option<Arc<RaderState<F>>>,
    /// Complete forward table for Stockham or a split base route above 128.
    pub(crate) twiddle_fwd: Option<Arc<[F::Complex]>>,
    /// Inverse table, built on the first inverse execution rather than at
    /// construction: the retained-footprint attribution measured the eager
    /// inverse build as a full 16n retained per plan size that forward-only
    /// consumers never touch (`gap_audit.md#retained-attribution`).
    pub(crate) twiddle_inv: std::sync::OnceLock<Arc<[F::Complex]>>,
    /// Split twiddle table for the real transform of length `2n` that uses
    /// this plan as its half, built on the first real-split execution rather
    /// than at construction (the same lazy pattern as `twiddle_inv`):
    /// complex-only consumers never touch it, and the 1-D real split
    /// otherwise regenerates its untangle twiddles by a restarted recurrence
    /// on every call.
    pub(crate) split_twiddles: std::sync::OnceLock<Arc<[F::Complex]>>,
    pub(crate) base128: Option<Arc<State128<F>>>,
    /// The 256-point two-pass base (ADR 0061), built at n = 256 in place of
    /// the split state where its width runs, as four blocks under the
    /// radix-4 sink at n = 1024, as eight blocks under a radix-8 pass
    /// ahead of them at n = 2048, under the chain of two such passes at
    /// n = 8192 and 16384 at either width, under the chain of three at
    /// n = 131072 at four lanes.
    pub(crate) base256: Option<Arc<State256<F>>>,
    /// The 512-point single-pass base (sixteen rows of thirty-two), built
    /// at n = 512 at either native width, as eight blocks under a radix-8
    /// pass ahead of them at n = 4096, under the chain of two at
    /// n = 32768, and under the chain of three at n = 262144 at four lanes
    /// (ADR 0061).
    pub(crate) base512: Option<Arc<State512<F>>>,
    pub(crate) base64: Option<Arc<State64<F>>>,
    /// The 180 column route (ADR 0062): five register-resident 36-point
    /// transforms under a radix-5 column pass, built where the vector frame
    /// holds four complexes a register.
    pub(crate) column180: Option<Arc<State180<F>>>,
    /// The chirp-z tables for a length every shaped route declines.
    pub(crate) bluestein: Option<Arc<BluesteinState<F>>>,
    /// Tables retained by a reusable four-step route: present at every
    /// length the multi-dimensional lane gate admits, whether or not this
    /// plan's own strategy executes through it, so borrowed lane passes
    /// share one warm owner instead of rebuilding per execution.
    pub(crate) four_step: Option<Arc<FourStepState<F>>>,

    // Function pointers for execution routing, selected at construction for
    // this length on this host. The framed small power-of-two executors carry
    // `#[target_feature]`, so the pointer type is `unsafe fn` and each call
    // site discharges the contract the selection established.
    pub(crate) forward_impl: unsafe fn(&Self, &mut [F::Complex]),
    pub(crate) inverse_impl: unsafe fn(&Self, &mut [F::Complex]),
    pub(crate) inverse_unnorm_impl: unsafe fn(&Self, &mut [F::Complex]),
}

impl<F: MixedRadixScalar> Clone for FftPlan1D<F> {
    fn clone(&self) -> Self {
        Self {
            n: self.n,
            #[cfg(test)]
            strategy: self.strategy.clone(),
            route_advisory: self.route_advisory,
            n1: self.n1,
            n2: self.n2,
            pfa: self.pfa.clone(),
            composite: self.composite.clone(),
            rader: self.rader.clone(),
            twiddle_fwd: self.twiddle_fwd.clone(),
            twiddle_inv: self.twiddle_inv.clone(),
            split_twiddles: self.split_twiddles.clone(),
            base128: self.base128.clone(),
            base256: self.base256.clone(),
            base512: self.base512.clone(),
            base64: self.base64.clone(),
            column180: self.column180.clone(),
            bluestein: self.bluestein.clone(),
            four_step: self.four_step.clone(),
            // `OnceLock: Clone` clones the initialized state, so a clone of a
            // plan that has run an inverse keeps the table handle.
            forward_impl: self.forward_impl,
            inverse_impl: self.inverse_impl,
            inverse_unnorm_impl: self.inverse_unnorm_impl,
        }
    }
}

impl<F: MixedRadixScalar> std::fmt::Debug for FftPlan1D<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FftPlan1D").field("n", &self.n).finish()
    }
}

impl<F: MixedRadixScalar<Complex = Complex<F>>> FftPlan1D<F> {
    /// Inverse twiddle table, built through the global cache on first use.
    ///
    /// The first inverse execution on a plan pays one cache acquisition (a
    /// build on the process-wide first touch of `(n, inverse)`, a map hit and
    /// `Arc` clone thereafter); every later call reads the initialized
    /// `OnceLock` with no synchronization beyond its acquire load.
    #[inline]
    /// The forward stage-major table of the power-of-two routes that run
    /// on one: built exactly when no base route is selected, so a plan
    /// dispatched to those executors without it is a routing defect, never
    /// a transform to skip (the 2^19 case of 2026-09-15 ran the generic
    /// executor with a base state and read as a transform 14x faster than
    /// RustFFT).
    pub(super) fn forward_twiddles(&self) -> &[F::Complex] {
        self.twiddle_fwd
            .as_deref()
            .expect("invariant: a power-of-two plan without a base route owns its forward table")
    }

    pub(crate) fn inverse_twiddles(&self) -> &Arc<[F::Complex]> {
        self.twiddle_inv
            .get_or_init(|| F::cached_twiddle_inv(self.n))
    }

    #[inline]
    pub(super) fn base64_forward_plan(&self) -> &Plan64<F> {
        self.base64
            .as_ref()
            .expect("invariant: the base-64 route is selected only when built")
            .forward()
    }

    pub(super) fn base64_inverse_plan(&self) -> &Plan64<F> {
        self.base64
            .as_ref()
            .expect("invariant: the base-64 route is selected only when built")
            .inverse()
    }

    /// The base-256 route's plan state: both directions' plans and sink
    /// tables.
    #[inline]
    pub(super) fn base256_state(&self) -> &State256<F> {
        self.base256
            .as_deref()
            .expect("invariant: the base-256 executor requires its plan state")
    }

    /// The base-512 route's plan state: both directions' plans and sink
    /// tables.
    #[inline]
    pub(super) fn base512_state(&self) -> &State512<F> {
        self.base512
            .as_deref()
            .expect("invariant: the base-512 executor requires its plan state")
    }

    /// The base-128 route's state: both directions' plans in the shape
    /// the plan width selected.
    #[inline]
    pub(super) fn base128_state(&self) -> &State128<F> {
        self.base128
            .as_deref()
            .expect("invariant: base-128 executor requires its plan state")
    }

    pub(super) fn bluestein_state(&self) -> &BluesteinState<F> {
        self.bluestein
            .as_deref()
            .expect("invariant: the Bluestein executor requires its plan state")
    }

    pub(super) fn composite_state(&self) -> &CompositeState<F> {
        self.composite
            .as_deref()
            .expect("invariant: a composite executor requires its plan state")
    }

    pub(super) fn pfa_state(&self) -> &PfaState<F> {
        self.pfa
            .as_deref()
            .expect("invariant: a Good-Thomas executor requires its plan state")
    }

    pub(super) fn rader_state(&self) -> &RaderState<F> {
        self.rader
            .as_deref()
            .expect("invariant: a Rader executor requires its plan state")
    }

    pub(super) fn column180_state(&self) -> &State180<F> {
        self.column180
            .as_deref()
            .expect("invariant: the 180 executor requires its plan state")
    }

    /// Create a new 1D plan.
    #[must_use]
    pub fn new(shape: Shape1D) -> Self {
        crate::application::execution::kernel::scratch_hook::ensure_registered();
        let n = shape.n();
        // 256 and 512 decimate down to the same base rather than paying the
        // four-step's six passes at a size where they dominate the transform.
        // 1024 joins them through the eight-block route, for both scalars.
        //
        // From 256 to 1024 the eight-row form over 32-sample rows is the base
        // (ADR 0061): one kernel at 256, two and four blocks under one radix
        // step above it. The 128 base serves its own length only: the split
        // over 128-blocks it once carried to 1024 is gone, since the 256 base
        // exists on every host the 128 one does.
        // 512 is one sixteen-row block at either width, measured against
        // two 256-blocks under a combining sink at both. 2048 is eight
        // 256-blocks under a radix-8 pass ahead of them at either width —
        // RustFFT's shape, one column pass over its 256-point butterfly —
        // measured against the four 512-blocks under the radix-4 sink at
        // both (ADR 0061). 4096 is eight 512-blocks under the same radix-8
        // pass, RustFFT's shape there (its 512 butterfly under one 8xn pass),
        // and 8192 to 32768 are RustFFT's chains over the same bases: eights
        // over the base with its closing four outside them (8192 = 4 x 8 x
        // 256), the 512 base where the power of two is a multiple of three.
        // Past that the chain is the width's measured choice (ADR 0061):
        // 65536 keeps the four-step at both widths (the chain reads equal
        // within 3%); 131072 (over 256) and 262144 (over 512) chain three
        // passes at four lanes and keep the four-step at eight, where the
        // efficiency core reads 16 to 19% over on the chain; 524288 keeps
        // the four-step (the chain of four passes reads within 4% of it).
        let four_lanes = !instance_major::native_eight_lanes::<F>();
        let base512 = if n == 512 || n == 4096 || n == 32768 || (n == 262_144 && four_lanes) {
            State512::new_if_supported(n).map(Arc::new)
        } else {
            None
        };
        let base256 = if ((256..=16384).contains(&n) && n.is_power_of_two() && base512.is_none())
            || (n == 131_072 && four_lanes)
        {
            State256::new_if_supported(n).map(Arc::new)
        } else {
            None
        };
        // 384 is three 128-blocks under a radix-3 step, the blocks reading
        // the parent at stride three at either width (ADR 0061).
        let base128 = if n == 128 || n == 384 {
            State128::new_if_supported(n).map(Arc::new)
        } else {
            None
        };
        // The same construction at half the row length covers n = 64, which
        // otherwise runs six ping-pong Stockham passes over 1 KB.
        let base64 = if n == 64 {
            State64::new_if_supported(n).map(Arc::new)
        } else {
            None
        };
        // 180 is five 36-point transforms held in registers under a radix-5
        // column pass where the frame holds four complexes a register (ADR
        // 0062); the composite route stays the fallback.
        let column180 = if n == 180 {
            State180::new_if_supported().map(Arc::new)
        } else {
            None
        };
        // The four-step route starts above the sized plans; the base
        // routes reach 2048 as blocks under a radix step and take that
        // length where they built (ADR 0061).
        let owns_four_step_route =
            base512.is_none() && base256.is_none() && plan_four_step_applies::<F>(n);
        let strategy: PlanStrategy<F> = if n <= 1 {
            PlanStrategy::Identity
        } else if base512.is_none() && base256.is_none() && generic_four_step_applies(n) {
            PlanStrategy::FourStep
        } else if n.is_power_of_two() {
            let log2 = n.trailing_zeros();
            PlanStrategy::PowerOfTwo {
                twiddle_fwd: (!owns_four_step_route && base256.is_none()
                    && base512.is_none()
                    && base64.is_none()
                    && base128.is_none())
                .then(|| F::cached_twiddle_fwd(n)),
                log2,
                pot: PhantomData,
            }
        } else if n == 200 {
            PlanStrategy::Composite {
                radices: Cow::Borrowed(F::COMPOSITE_RADICES_200),
            }
        } else if F::use_generated_codelet_plan(n) {
            PlanStrategy::ShortWinograd
        } else if n == 72 && !F::FORCE_COMPOSITE_72 {
            PlanStrategy::GoodThomas { n1: 9, n2: 8 }
        } else if n == 511 {
            PlanStrategy::GoodThomas { n1: 73, n2: 7 }
        } else if n == 36 {
            PlanStrategy::Composite {
                radices: Cow::Borrowed(&[4, 3, 3]),
            }
        } else if n == 48 {
            PlanStrategy::Composite {
                radices: Cow::Borrowed(&[4, 4, 3]),
            }
        } else if n == 63 && F::FORCE_COMPOSITE_63 {
            PlanStrategy::Composite {
                radices: Cow::Borrowed(&[3, 3, 7]),
            }
        } else if n == 72 && F::FORCE_COMPOSITE_72 {
            PlanStrategy::Composite {
                radices: Cow::Borrowed(&[4, 2, 3, 3]),
            }
        } else if n == 72 {
            PlanStrategy::GoodThomas { n1: 9, n2: 8 }
        } else if n == 90 {
            PlanStrategy::Composite {
                radices: Cow::Borrowed(&[2, 3, 3, 5]),
            }
        } else if n == 198 {
            PlanStrategy::Composite {
                radices: Cow::Borrowed(&[2, 3, 3, 11]),
            }
        } else if crate::application::execution::kernel::mixed_radix::traits::is_short_winograd_size(n)
            && (n <= 64 || F::use_generated_codelet_plan(n))
        {
            PlanStrategy::ShortWinograd
        } else if let Some(radices) =
            crate::application::execution::kernel::mixed_radix::dispatch::static_prime23_radices(n)
        {
            // The same table `dispatch_inplace` reads before anything else.
            // The two tables factor these lengths identically and order them
            // differently, and the order is worth 26 to 29%: measured with
            // both routes in one binary, the plan's cached order ran n = 100
            // at 130.65 ns against the dispatcher's 101.40 with `[5, 5, 4]`
            // against `[4, 5, 5]`, and n = 384 at 354.34 against 281.79 with
            // `[3, 4, 4, 4, 2]` against `[4, 4, 4, 2, 3]`. n = 1000, which
            // this table does not carry, reaches the cached order from both
            // routes and measures the same either way — the control that
            // says the order is the difference and not the route.
            PlanStrategy::Composite {
                radices: Cow::Borrowed(radices),
            }
        } else if let Some(radices) = crate::application::execution::kernel::mixed_radix::caches::cached_prime23_radices(n) {
            PlanStrategy::Composite {
                radices: arc_to_cow(radices),
            }
        } else if let Some((n1, n2)) = crate::application::execution::kernel::mixed_radix::caches::cached_coprime_factors(n)
            .filter(|&(n1, n2)| crate::application::execution::kernel::components::good_thomas::has_static_coprime_codelet(n1, n2))
        {
            PlanStrategy::GoodThomas { n1, n2 }
        } else if let Some((n1, n2)) = crate::application::execution::kernel::mixed_radix::caches::cached_coprime_factors(n) {
            PlanStrategy::GoodThomas { n1, n2 }
        } else {
            // Rader's algorithm is valid only for prime n: it maps the
            // transform onto the multiplicative group modulo n, which is
            // cyclic of order n - 1 exactly when n is prime. A composite
            // length reaching here would be transformed by a method whose
            // precondition it fails.
            //
            // Composite lengths do reach here. A length divisible by the
            // square of a prime above the supported radix set (361 = 19^2,
            // 841 = 29^2, 961 = 31^2, ...) is rejected by
            // `factorize_composite` and has no coprime split, so every
            // earlier arm declines it. Bluestein needs no shape at all, so it
            // serves exactly the lengths that reach the end of this chain.
            if crate::application::execution::kernel::radix_shape::is_prime(n) {
                PlanStrategy::Rader
            } else {
                PlanStrategy::Bluestein
            }
        };

        // Cache parameters and assign specialized function pointers
        let mut n1 = 0;
        let mut n2 = 0;
        let mut pfa = None;
        let mut composite = None;
        let mut rader = None;
        let mut twiddle_fwd = None;
        // Lazy: no strategy populates the inverse table at construction.
        let twiddle_inv = std::sync::OnceLock::new();
        // Lazy: only a real split served by this plan builds its table.
        let split_twiddles = std::sync::OnceLock::new();

        let mut bluestein = None;
        // Owned for borrowers, not only for this plan's strategy: the
        // multi-dimensional lane passes borrow the bounded owner's state at
        // every length their gate admits, including the base-route lengths
        // whose own 1-D execution never touches it. The slots initialize
        // lazily, so an unborrowed owner costs the slots alone.
        let four_step = (generic_four_step_applies(n) || owns_four_step_route)
            .then(|| Arc::new(FourStepState::new(n)));
        let mut forward_impl: unsafe fn(&Self, &mut [F::Complex]) = exec_identity::<F>;
        let mut inverse_impl: unsafe fn(&Self, &mut [F::Complex]) = exec_identity::<F>;
        let mut inverse_unnorm_impl: unsafe fn(&Self, &mut [F::Complex]) = exec_identity::<F>;

        match &strategy {
            PlanStrategy::Identity => {}
            PlanStrategy::FourStep => {
                forward_impl = exec_four_step::<F, false, false>;
                inverse_impl = exec_four_step::<F, true, true>;
                inverse_unnorm_impl = exec_four_step::<F, true, false>;
            }
            PlanStrategy::ShortWinograd => {
                macro_rules! assign_winograd {
                    ($size:expr) => {
                        if n == $size {
                            forward_impl = exec_winograd_forward::<F, $size>;
                            inverse_impl = exec_winograd_inverse::<F, $size>;
                            inverse_unnorm_impl = exec_winograd_inverse_unnorm::<F, $size>;
                        }
                    };
                }
                assign_winograd!(2);
                assign_winograd!(3);
                assign_winograd!(4);
                assign_winograd!(5);
                assign_winograd!(6);
                assign_winograd!(7);
                assign_winograd!(8);
                assign_winograd!(9);
                assign_winograd!(10);
                assign_winograd!(11);
                assign_winograd!(12);
                assign_winograd!(13);
                assign_winograd!(14);
                assign_winograd!(15);
                assign_winograd!(16);
                assign_winograd!(17);
                assign_winograd!(18);
                assign_winograd!(19);
                assign_winograd!(20);
                assign_winograd!(21);
                assign_winograd!(22);
                assign_winograd!(23);
                assign_winograd!(24);
                assign_winograd!(25);
                assign_winograd!(26);
                assign_winograd!(27);
                assign_winograd!(28);
                assign_winograd!(29);
                assign_winograd!(30);
                assign_winograd!(31);
                assign_winograd!(32);
                assign_winograd!(33);
                assign_winograd!(34);
                assign_winograd!(35);
                assign_winograd!(36);
                assign_winograd!(37);
                assign_winograd!(38);
                assign_winograd!(39);
                assign_winograd!(40);
                assign_winograd!(41);
                assign_winograd!(42);
                assign_winograd!(43);
                assign_winograd!(44);
                assign_winograd!(45);
                assign_winograd!(46);
                assign_winograd!(47);
                assign_winograd!(48);
                assign_winograd!(49);
                assign_winograd!(50);
                assign_winograd!(51);
                assign_winograd!(52);
                assign_winograd!(53);
                assign_winograd!(54);
                assign_winograd!(55);
                assign_winograd!(56);
                assign_winograd!(58);
                assign_winograd!(60);
                assign_winograd!(62);
                assign_winograd!(63);
                assign_winograd!(64);
                assign_winograd!(72);
                assign_winograd!(81);
                assign_winograd!(96);
                assign_winograd!(99);
                assign_winograd!(108);
                assign_winograd!(112);
                assign_winograd!(120);
                assign_winograd!(121);
                assign_winograd!(126);
                assign_winograd!(128);
                assign_winograd!(144);
                assign_winograd!(154);
                assign_winograd!(168);
                assign_winograd!(180);
                assign_winograd!(189);
                assign_winograd!(222);
                assign_winograd!(242);
                assign_winograd!(246);
                assign_winograd!(259);
                assign_winograd!(275);
                assign_winograd!(280);
                assign_winograd!(296);
                assign_winograd!(363);
                assign_winograd!(400);
            }
            PlanStrategy::PowerOfTwo {
                twiddle_fwd: fwd,
                log2,
                pot: _,
            } => {
                twiddle_fwd.clone_from(fwd);
                if owns_four_step_route {
                    // Preserve the sized power-of-two classification while
                    // running the same four-step policy through its retained
                    // owner, rather than constructing state inside execution.
                    forward_impl = exec_four_step::<F, false, false>;
                    inverse_impl = exec_four_step::<F, true, true>;
                    inverse_unnorm_impl = exec_four_step::<F, true, false>;
                } else {
                    match *log2 {
                        1 => {
                            forward_impl = exec_pot_forward_2::<F>;
                            inverse_impl = exec_pot_inverse_2::<F>;
                            inverse_unnorm_impl = exec_pot_inverse_unnorm_2::<F>;
                        }
                        2 => {
                            forward_impl = exec_pot_forward_4::<F>;
                            inverse_impl = exec_pot_inverse_4::<F>;
                            inverse_unnorm_impl = exec_pot_inverse_unnorm_4::<F>;
                        }
                        3 => {
                            [forward_impl, inverse_impl, inverse_unnorm_impl] =
                                pot_executors_8::<F>();
                        }
                        4 => {
                            [forward_impl, inverse_impl, inverse_unnorm_impl] =
                                pot_executors_16::<F>();
                        }
                        5 => {
                            [forward_impl, inverse_impl, inverse_unnorm_impl] =
                                pot_executors_32::<F>();
                        }
                        6 => {
                            if base64.is_some() {
                                forward_impl = exec_base64_forward::<F>;
                                inverse_impl = exec_base64_inverse::<F>;
                                inverse_unnorm_impl = exec_base64_inverse_unnorm::<F>;
                            } else {
                                [forward_impl, inverse_impl, inverse_unnorm_impl] =
                                    pot_executors_64::<F>();
                            }
                        }
                        7 => {
                            if base128.is_some() {
                                forward_impl = exec_base128_forward::<F>;
                                inverse_impl = exec_base128_inverse::<F>;
                                inverse_unnorm_impl = exec_base128_inverse_unnorm::<F>;
                            } else {
                                forward_impl = exec_pot_forward_sized::<F, 7>;
                                inverse_impl = exec_pot_inverse_sized::<F, 7>;
                                inverse_unnorm_impl = exec_pot_inverse_unnorm_sized::<F, 7>;
                            }
                        }
                        8 => {
                            if base256.is_some() {
                                forward_impl = exec_base256_forward::<F>;
                                inverse_impl = exec_base256_inverse::<F>;
                                inverse_unnorm_impl = exec_base256_inverse_unnorm::<F>;
                            } else {
                                forward_impl = exec_pot_forward_sized::<F, 8>;
                                inverse_impl = exec_pot_inverse_sized::<F, 8>;
                                inverse_unnorm_impl = exec_pot_inverse_unnorm_sized::<F, 8>;
                            }
                        }
                        9 => {
                            if base512.is_some() {
                                forward_impl = exec_base512_forward::<F>;
                                inverse_impl = exec_base512_inverse::<F>;
                                inverse_unnorm_impl = exec_base512_inverse_unnorm::<F>;
                            } else if base256.is_some() {
                                forward_impl = exec_base256_forward::<F>;
                                inverse_impl = exec_base256_inverse::<F>;
                                inverse_unnorm_impl = exec_base256_inverse_unnorm::<F>;
                            } else {
                                forward_impl = exec_pot_forward_512::<F>;
                                inverse_impl = exec_pot_inverse_512::<F>;
                                inverse_unnorm_impl = exec_pot_inverse_unnorm_512::<F>;
                            }
                        }
                        10 => {
                            if base256.is_some() {
                                forward_impl = exec_base256_forward::<F>;
                                inverse_impl = exec_base256_inverse::<F>;
                                inverse_unnorm_impl = exec_base256_inverse_unnorm::<F>;
                            } else {
                                forward_impl = exec_pot_forward_sized::<F, 10>;
                                inverse_impl = exec_pot_inverse_sized::<F, 10>;
                                inverse_unnorm_impl = exec_pot_inverse_unnorm_sized::<F, 10>;
                            }
                        }
                        11 | 13 | 14 | 17 if base256.is_some() => {
                            forward_impl = exec_base256_forward::<F>;
                            inverse_impl = exec_base256_inverse::<F>;
                            inverse_unnorm_impl = exec_base256_inverse_unnorm::<F>;
                        }
                        11 | 12 | 15 | 18 if base512.is_some() => {
                            forward_impl = exec_base512_forward::<F>;
                            inverse_impl = exec_base512_inverse::<F>;
                            inverse_unnorm_impl = exec_base512_inverse_unnorm::<F>;
                        }
                        _ => {
                            forward_impl = exec_pot_forward_generic::<F>;
                            inverse_impl = exec_pot_inverse_generic::<F>;
                            inverse_unnorm_impl = exec_pot_inverse_unnorm_generic::<F>;
                        }
                    }
                }
            }
            &PlanStrategy::GoodThomas {
                n1: factor1,
                n2: factor2,
            } => {
                n1 = factor1;
                n2 = factor2;
                pfa = Some(Arc::new(PfaState::new(factor1, factor2)));
                forward_impl = exec_good_thomas_forward::<F>;
                inverse_impl = exec_good_thomas_inverse::<F>;
                inverse_unnorm_impl = exec_good_thomas_inverse_unnorm::<F>;
            }
            PlanStrategy::Composite { radices } => {
                if column180.is_some() {
                    forward_impl = exec_column180_forward::<F>;
                    inverse_impl = exec_column180_inverse::<F>;
                    inverse_unnorm_impl = exec_column180_inverse_unnorm::<F>;
                } else if base128.is_some() {
                    forward_impl = exec_base128_forward::<F>;
                    inverse_impl = exec_base128_inverse::<F>;
                    inverse_unnorm_impl = exec_base128_inverse_unnorm::<F>;
                } else {
                    composite = Some(Arc::new(CompositeState::new(radices)));
                    forward_impl = exec_composite_forward::<F>;
                    inverse_impl = exec_composite_inverse::<F>;
                    inverse_unnorm_impl = exec_composite_inverse_unnorm::<F>;
                }
            }
            PlanStrategy::Rader => {
                rader = Some(Arc::new(RaderState::new(n)));
                forward_impl = exec_rader_forward::<F>;
                inverse_impl = exec_rader_inverse::<F>;
                inverse_unnorm_impl = exec_rader_inverse_unnorm::<F>;
            }
            PlanStrategy::Bluestein => {
                bluestein = Some(Arc::new(BluesteinState::new(n)));
                forward_impl = exec_bluestein_forward::<F>;
                inverse_impl = exec_bluestein_inverse::<F>;
                inverse_unnorm_impl = exec_bluestein_inverse_unnorm::<F>;
            }
        }

        // Invariant: every non-identity route assigns its executors. The
        // three pointers initialize to `exec_identity`, and the
        // ShortWinograd arm assigns through a macro chain keyed on `n`, so a
        // size admitted by a selection list but omitted by the chain would
        // otherwise construct a plan whose transforms silently return their
        // input. Fail at construction instead: a routing defect must never
        // read as a transform that was skipped.
        if !matches!(strategy, PlanStrategy::Identity) {
            let identity: unsafe fn(&Self, &mut [F::Complex]) = exec_identity::<F>;
            assert!(
                !std::ptr::fn_addr_eq(forward_impl, identity)
                    && !std::ptr::fn_addr_eq(inverse_impl, identity)
                    && !std::ptr::fn_addr_eq(inverse_unnorm_impl, identity),
                "invariant: a non-identity plan route must assign its executors \
                 (a ShortWinograd size missing from the assign list is a routing defect)"
            );
        }

        let route_advisory = match &strategy {
            PlanStrategy::Identity
            | PlanStrategy::ShortWinograd
            | PlanStrategy::FourStep
            | PlanStrategy::PowerOfTwo { .. }
            | PlanStrategy::Composite { .. } => RouteAdvisory::Shaped,
            PlanStrategy::GoodThomas { n1, n2 } => good_thomas_advisory(*n1, *n2),
            PlanStrategy::Rader => RouteAdvisory::Prime,
            PlanStrategy::Bluestein => RouteAdvisory::General,
        };

        Self {
            n,
            #[cfg(test)]
            strategy,
            route_advisory,
            n1,
            n2,
            pfa,
            composite,
            rader,
            twiddle_fwd,
            twiddle_inv,
            split_twiddles,
            base128,
            base256,
            base512,
            base64,
            column180,
            bluestein,
            four_step,
            forward_impl,
            inverse_impl,
            inverse_unnorm_impl,
        }
    }

    /// Return the plan length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.n
    }

    /// The efficiency class of the route this plan selected.
    ///
    /// Every length produces a correct transform; the classes differ in
    /// the constant factor of their `O(n log n)` cost. A caller that
    /// cares about per-length cost can inspect this to warn (or choose a
    /// neighbouring length) when a plan lands on
    /// [`RouteAdvisory::General`]. See
    /// [`crate::domain::metadata::route`] for the class definitions.
    #[must_use]
    pub fn route_advisory(&self) -> RouteAdvisory {
        self.route_advisory
    }

    /// The split twiddle table for a real transform of length `2 * self.n`
    /// served by this plan as the half-length transform: the `W_{2n}^k` the
    /// real split's untangle consumes, each evaluated directly and retained
    /// across calls, so the transcendental evaluations happen once per plan
    /// rather than once per split (the 2-D and 3-D plans retain the same
    /// table for their lanes).
    pub(crate) fn split_twiddles(&self) -> &[F::Complex] {
        self.split_twiddles.get_or_init(|| {
            crate::application::execution::kernel::real_fft::split_twiddle_table::<F>(2 * self.n)
                .into()
        })
    }

    /// Return whether the plan length is zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Return the validated shape owned by this plan.
    #[must_use]
    pub fn shape(&self) -> Shape1D {
        Shape1D::new(self.n).expect("invariant: the plan was built from a validated shape")
    }

    /// Forward transform of a complex signal in-place.
    pub fn forward_complex_inplace(&self, data: &mut Array1<F::Complex>) {
        self.forward_complex_slice_inplace(data.as_slice_mut().expect("Array must be contiguous"));
    }

    /// Inverse transform of a complex signal in-place with normalization.
    pub fn inverse_complex_inplace(&self, data: &mut Array1<F::Complex>) {
        self.inverse_complex_slice_inplace(data.as_slice_mut().expect("Array must be contiguous"));
    }

    /// Inverse transform of a complex signal in-place without normalization.
    pub fn inverse_complex_unnorm_inplace(&self, data: &mut Array1<F::Complex>) {
        self.inverse_complex_slice_unnorm_inplace(
            data.as_slice_mut().expect("Array must be contiguous"),
        );
    }

    /// Forward transform of a complex Leto view in-place.
    ///
    /// Any valid layout is accepted: a C-dense view transforms in place and a
    /// strided view is staged through thread-local scratch and written back
    /// in its logical order, as the 2-D and 3-D plans do.
    ///
    /// # Panics
    ///
    /// Panics if the view length differs from the plan length.
    pub fn forward_complex_leto_inplace(&self, data: ArrayViewMut1<'_, F::Complex>)
    where
        F::Complex: PlanScratch,
    {
        with_c_order_view(data, |mut view| {
            self.forward_complex_slice_inplace(
                view.as_mut_slice()
                    .expect("invariant: a C-order view over its dense block is a slice"),
            );
        });
    }

    /// Inverse transform of a complex Leto view in-place with normalization.
    ///
    /// Any valid layout is accepted: a C-dense view transforms in place and a
    /// strided view is staged through thread-local scratch and written back
    /// in its logical order, as the 2-D and 3-D plans do.
    ///
    /// # Panics
    ///
    /// Panics if the view length differs from the plan length.
    pub fn inverse_complex_leto_inplace(&self, data: ArrayViewMut1<'_, F::Complex>)
    where
        F::Complex: PlanScratch,
    {
        with_c_order_view(data, |mut view| {
            self.inverse_complex_slice_inplace(
                view.as_mut_slice()
                    .expect("invariant: a C-order view over its dense block is a slice"),
            );
        });
    }

    /// Inverse transform of a complex Leto view in-place without normalization.
    ///
    /// Any valid layout is accepted: a C-dense view transforms in place and a
    /// strided view is staged through thread-local scratch and written back
    /// in its logical order, as the 2-D and 3-D plans do.
    ///
    /// # Panics
    ///
    /// Panics if the view length differs from the plan length.
    pub fn inverse_complex_leto_unnorm_inplace(&self, data: ArrayViewMut1<'_, F::Complex>)
    where
        F::Complex: PlanScratch,
    {
        with_c_order_view(data, |mut view| {
            self.inverse_complex_slice_unnorm_inplace(
                view.as_mut_slice()
                    .expect("invariant: a C-order view over its dense block is a slice"),
            );
        });
    }

    /// Reject slices whose length differs from the plan length.
    ///
    /// Dispatch selects length-specialized kernels from `self.n` alone; the
    /// tiny and small power-of-two kernels index `self.n` elements unchecked,
    /// so a mismatched slice must never reach them. Mirrors the static plan's
    /// entry assertion in [`super::executors::static_fft_dispatch`].
    #[inline]
    #[track_caller]
    fn assert_plan_length(&self, len: usize) {
        assert_eq!(len, self.n, "FFT plan length mismatch");
    }

    /// Forward transform of a complex slice in-place.
    ///
    /// # Panics
    ///
    /// Panics if `slice.len()` differs from the plan length.
    #[inline]
    #[track_caller]
    pub fn forward_complex_slice_inplace(&self, slice: &mut [F::Complex]) {
        self.assert_plan_length(slice.len());
        if runtime_tiny_direct_dispatch::<F, false, false>(self.n, slice) {
            return;
        }
        // SAFETY: `assert_plan_length` established `slice.len() == self.n`, and
        // the executor was selected at construction for this length on this
        // host's detected feature set, which is the whole of its contract.
        unsafe { (self.forward_impl)(self, slice) };
    }

    /// Inverse transform of a complex slice in-place with normalization.
    ///
    /// # Panics
    ///
    /// Panics if `slice.len()` differs from the plan length.
    #[inline]
    #[track_caller]
    pub fn inverse_complex_slice_inplace(&self, slice: &mut [F::Complex]) {
        self.assert_plan_length(slice.len());
        if runtime_tiny_direct_dispatch::<F, true, true>(self.n, slice) {
            return;
        }
        // SAFETY: `assert_plan_length` established `slice.len() == self.n`, and
        // the executor was selected at construction for this length on this
        // host's detected feature set, which is the whole of its contract.
        unsafe { (self.inverse_impl)(self, slice) };
    }

    /// Inverse transform of a complex slice in-place without normalization.
    ///
    /// # Panics
    ///
    /// Panics if `slice.len()` differs from the plan length.
    #[inline]
    #[track_caller]
    pub fn inverse_complex_slice_unnorm_inplace(&self, slice: &mut [F::Complex]) {
        self.assert_plan_length(slice.len());
        if runtime_tiny_direct_dispatch::<F, true, false>(self.n, slice) {
            return;
        }
        // SAFETY: `assert_plan_length` established `slice.len() == self.n`, and
        // the executor was selected at construction for this length on this
        // host's detected feature set, which is the whole of its contract.
        unsafe { (self.inverse_unnorm_impl)(self, slice) };
    }

    /// Forward transform of a complex signal (allocating).
    #[must_use]
    pub fn forward_complex(&self, input: &Array1<F::Complex>) -> Array1<F::Complex> {
        let mut output = input.clone();
        self.forward_complex_inplace(&mut output);
        output
    }

    /// Inverse transform of a complex signal (allocating).
    #[must_use]
    pub fn inverse_complex(&self, input: &Array1<F::Complex>) -> Array1<F::Complex> {
        let mut output = input.clone();
        self.inverse_complex_inplace(&mut output);
        output
    }
}
