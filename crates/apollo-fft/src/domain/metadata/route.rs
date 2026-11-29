//! Routing advisory: which efficiency class a plan's kernel route belongs
//! to, exposed as plan metadata the caller can inspect.
//!
//! Apollo computes a correct transform at every length. Lengths do not
//! cost the same, though: a length that factors over the small shaped
//! radices runs a dedicated mixed-radix kernel, a prime length runs
//! Rader's algorithm (an `O(n log n)` convolution around the prime), and
//! a length nothing shaped accepts runs the general chirp-Z (Bluestein)
//! convolution — still `O(n log n)`, but with the largest constant of the
//! three because it pads to a power-of-two convolution at roughly twice
//! the length.
//!
//! [`RouteAdvisory`] is the crate's warning mechanism for that spread:
//! plan construction records the class of the route it selected, and a
//! caller that cares about per-length cost can inspect it (for example
//! to log a warning, or to prefer a neighbouring length) instead of
//! discovering the cliff from a profile. It is metadata only — it never
//! changes which transform is computed, and every class produces the
//! same mathematical result.

/// The efficiency class of the kernel route a plan selected.
///
/// Returned by `FftPlan1D::route_advisory`. The classes are ordered by
/// the constant factor of their `O(n log n)` cost, shaped routes first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RouteAdvisory {
    /// A shaped kernel: identity, a power-of-two route, a mixed-radix
    /// composite over the small radix set, a short Winograd codelet, a
    /// four-step route, or a Good-Thomas factorisation whose factors are
    /// both free of prime factors outside the small radix set. This is
    /// the best case and needs no warning.
    Shaped,
    /// A prime length, computed by Rader's algorithm as a convolution of
    /// length `n - 1`. Efficient, but the convolution's own factorisation
    /// decides the constant: a prime whose `n - 1` factors over the small
    /// radices sits near the shaped trend, while one whose `n - 1` does
    /// not takes a padded convolution and costs several times more.
    Prime,
    /// The general route: a chirp-Z (Bluestein) convolution, or a
    /// Good-Thomas factorisation carrying a prime factor outside the
    /// small radix set (which forces a Rader or chirp-Z sub-transform of
    /// that factor). Correct and `O(n log n)`, but the most expensive
    /// class per element — the one a caller may want a warning about.
    General,
}

impl RouteAdvisory {
    /// Whether this class is one a caller would typically warn about:
    /// the general route, whose constant factor is the largest.
    #[must_use]
    pub fn is_general(&self) -> bool {
        matches!(self, Self::General)
    }
}

/// Prime factors the shaped mixed-radix routes are built from. A
/// Good-Thomas factor composed solely of these keeps the shaped class;
/// any other prime factor in either factor demotes the plan to
/// [`RouteAdvisory::General`].
const SHAPED_PRIME_FACTORS: [usize; 8] = [2, 3, 5, 7, 11, 13, 17, 23];

/// Whether `factor` has a prime factor outside the shaped radix set.
pub(crate) fn factor_has_unshaped_prime(mut factor: usize) -> bool {
    for p in SHAPED_PRIME_FACTORS {
        while factor % p == 0 {
            factor /= p;
        }
    }
    factor > 1
}

/// The advisory for a Good-Thomas plan over coprime factors `n1`, `n2`.
pub(crate) fn good_thomas_advisory(n1: usize, n2: usize) -> RouteAdvisory {
    if factor_has_unshaped_prime(n1) || factor_has_unshaped_prime(n2) {
        RouteAdvisory::General
    } else {
        RouteAdvisory::Shaped
    }
}

#[cfg(test)]
mod tests {
    use super::{factor_has_unshaped_prime, good_thomas_advisory, RouteAdvisory};

    #[test]
    fn shaped_factors_stay_shaped() {
        assert!(!factor_has_unshaped_prime(20));
        assert!(!factor_has_unshaped_prime(27));
        assert!(!factor_has_unshaped_prime(23));
        assert_eq!(good_thomas_advisory(20, 27), RouteAdvisory::Shaped);
    }

    #[test]
    fn unshaped_prime_factors_demote() {
        assert!(factor_has_unshaped_prime(19));
        assert!(factor_has_unshaped_prime(38)); // 2 x 19
        assert!(factor_has_unshaped_prime(89));
        assert_eq!(good_thomas_advisory(19, 20), RouteAdvisory::General);
        assert_eq!(good_thomas_advisory(89, 23), RouteAdvisory::General);
    }
}
