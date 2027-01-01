//! Plan admission and initialization.
mod selection;
use super::FftPlan1D;
use crate::application::execution::kernel::components::base128::instance_major;
use crate::application::execution::kernel::components::base128::instance_major::{
    State128, State256, State512, State64,
};
use crate::application::execution::kernel::mixed_radix::MixedRadixScalar;
use crate::domain::metadata::route::{good_thomas_advisory, RouteAdvisory};
use crate::domain::metadata::shape::require_storage;
use crate::domain::metadata::shape::Shape1D;
use eunomia::Complex;
use selection::select;
use std::sync::Arc;

use super::super::executors::{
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
    pot_executors_64, pot_executors_8,
};
use super::super::strategy::{generic_four_step_applies, plan_four_step_applies, PlanStrategy};
use crate::application::execution::kernel::components::bluestein::BluesteinState;
use crate::application::execution::kernel::components::column_route::State180;
use crate::application::execution::kernel::components::four_step::FourStepState;
use crate::application::execution::kernel::components::good_thomas::PfaState;
use crate::application::execution::kernel::components::rader::RaderState;
use crate::application::execution::kernel::components::radix_composite::CompositeState;

impl<F: MixedRadixScalar<Complex = Complex<F>>> FftPlan1D<F> {
    /// Create a new 1D plan.
    ///
    /// # Panics
    /// If the shape cannot address a complex buffer of this precision.
    #[must_use]
    pub fn new(shape: Shape1D) -> Self {
        require_storage::<F::Complex, _>([shape.n()]);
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
        let no_wide_base = base512.is_none() && base256.is_none();
        let owns_four_step_route = no_wide_base && plan_four_step_applies::<F>(n);
        let needs_twiddle =
            !owns_four_step_route && no_wide_base && base64.is_none() && base128.is_none();
        let strategy = select::<F>(n, no_wide_base, needs_twiddle);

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
}
