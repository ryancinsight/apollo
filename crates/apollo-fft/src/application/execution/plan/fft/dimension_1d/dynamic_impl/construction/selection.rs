//! Select the route after determining the available register bases.
use super::super::super::strategy::{arc_to_cow, generic_four_step_applies, PlanStrategy};
use crate::application::execution::kernel::mixed_radix::{self, MixedRadixScalar};
use core::marker::PhantomData;
use std::borrow::Cow;

pub(super) fn select<F: MixedRadixScalar>(
    n: usize,
    no_wide_base: bool,
    needs_twiddle: bool,
) -> PlanStrategy<F> {
    if n <= 1 {
        PlanStrategy::Identity
    } else if no_wide_base && generic_four_step_applies(n) {
        PlanStrategy::FourStep
    } else if n.is_power_of_two() {
        let log2 = n.trailing_zeros();
        PlanStrategy::PowerOfTwo {
            twiddle_fwd: needs_twiddle.then(|| F::cached_twiddle_fwd(n)),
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
    } else if mixed_radix::traits::is_short_winograd_size(n)
        && (n <= 64 || F::use_generated_codelet_plan(n))
    {
        PlanStrategy::ShortWinograd
    } else if let Some(radices) = mixed_radix::dispatch::static_prime23_radices(n) {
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
    } else if let Some(radices) = mixed_radix::caches::cached_prime23_radices(n) {
        PlanStrategy::Composite {
            radices: arc_to_cow(radices),
        }
    } else if let Some((n1, n2)) = mixed_radix::caches::cached_coprime_factors(n) {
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
    }
}
