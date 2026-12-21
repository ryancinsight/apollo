//! Apollo-owned direct DFT kernel.
//!
//! This module provides the in-repo `O(N²)` discrete Fourier transform used as
//! the reference oracle for Apollo's fast kernels, without production
//! dependencies on external FFT engines.
//!
//! ## Mathematical contract
//!
//! For a complex input vector `x ∈ ℂ^N`, the forward transform is
//!
//! `X_k = Σ_{n=0}^{N-1} x_n · exp(-2π i k n / N)`
//!
//! and the inverse transform is
//!
//! `x_n = (1/N) Σ_{k=0}^{N-1} X_k · exp(2π i k n / N)`.
//!
//! ## Precision contract
//!
//! Both directions take `Complex<T>` for any [`FloatElement`] `T` and run
//! every product, sum, and the inverse's `1/N` normalization in
//! [`FloatElement::Accumulator`] — `T` itself for `f32` and `f64`, `f32` for
//! the reduced-precision formats. Each complex product rounds both of its
//! components once from their exact values (Eunomia's
//! `Complex::mul_correctly_rounded`), so a nearly cancelling pair of real
//! products keeps its residual. The input widens into the accumulator
//! exactly ([`FloatElement::to_accumulator`]); each output narrows into `T`
//! once ([`FloatElement::from_accumulator`]). Sums are sequential in the input
//! order, so each output component carries the recursive-summation error
//! `γ_{N−1}` in the accumulator's unit roundoff (Higham, *Accuracy and
//! Stability of Numerical Algorithms*, 2nd ed., §4.2).
//!
//! The twiddle `exp(±2π i j / N)` is a function of the two integers `j` and
//! `N` alone, so it is constant generation rather than computation on `T`
//! data. The phase index `j = k·n mod N` advances by integer addition, and
//! each of the `N` distinct twiddles is generated once per call into a table.
//! Generation reduces the angle exactly in integers: `4j = q·N + s` with the
//! quadrant `q ∈ {0, 1, 2, 3}` and `0 ≤ s < N`, and the half-quadrant
//! symmetry `sin(π/2 − α) = cos α` folds `s` or `N − s` onto an angle
//! `α < π/4`. Only that `α` is rounded in `f64`, and its sine and cosine are
//! evaluated through eunomia's libm-backed [`FloatElement`] surface (the
//! octant point `α = π/4` takes the correctly rounded `1/√2`); the
//! quadrant rotation and the conjugation are sign changes and swaps, which
//! are exact. The result rounds once into the accumulator. Quarter turns
//! (`4j ≡ 0 mod N`) are therefore exactly `±1` and `±i`, `w_{N−j}` is exactly
//! the conjugate of `w_j`, and each component is within
//! `(π/4)·γ₃(u₆₄) + 2u₆₄` of the exact value, against `2π·γ₃(u₆₄) + 2u₆₄`
//! for the unreduced angle `2π j / N`.
//!
//! ## Failure modes
//!
//! * zero-length transforms panic
//!
//! ## Complexity
//!
//! `O(N²)` complex products and `O(N)` sine and cosine evaluations; `O(N)`
//! auxiliary space for the twiddle table, the widened input and the
//! accumulator-precision output beyond the output buffer.

use core::cmp::Ordering;
use core::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2};
use eunomia::{Complex, FloatElement, NumericElement};

/// Forward direct DFT, `X_k = Σ_n x_n · exp(-2π i k n / N)`.
///
/// Accumulates in `T::Accumulator` and rounds each output into `T` once
/// (module-level precision contract).
///
/// # Panics
///
/// Panics when `input` is empty.
///
/// # Examples
///
/// ```
/// use apollo_fft::application::execution::kernel::dft_forward;
/// use eunomia::Complex;
///
/// let spectrum = dft_forward(&[Complex::new(1.0_f64, 0.0), Complex::new(2.0, 0.0)]);
/// assert_eq!(spectrum[0], Complex::new(3.0, 0.0));
/// ```
#[must_use]
pub fn dft_forward<T: FloatElement>(input: &[Complex<T>]) -> Vec<Complex<T>> {
    direct_dft::<T, false>(input)
}

/// Inverse direct DFT with `1/N` normalization,
/// `x_n = (1/N) Σ_k X_k · exp(2π i k n / N)`.
///
/// Accumulates and normalizes in `T::Accumulator` and rounds each output into
/// `T` once (module-level precision contract).
///
/// # Panics
///
/// Panics when `input` is empty.
///
/// # Examples
///
/// ```
/// use apollo_fft::application::execution::kernel::dft_inverse;
/// use eunomia::Complex;
///
/// let signal = dft_inverse(&[Complex::new(3.0_f64, 0.0), Complex::new(-1.0, 0.0)]);
/// assert_eq!(signal[0], Complex::new(1.0, 0.0));
/// ```
#[must_use]
pub fn dft_inverse<T: FloatElement>(input: &[Complex<T>]) -> Vec<Complex<T>> {
    direct_dft::<T, true>(input)
}

/// The shared direct-summation body; `INVERSE` selects the twiddle sign and
/// the `1/N` normalization.
///
/// The input is widened into the accumulator once, summed by
/// [`accumulated_dft`], and each output narrowed into `T` once. Only the
/// widening and narrowing depend on `T`; the `O(N²)` body is instantiated per
/// accumulator, so `f32` and the six reduced-precision formats that
/// accumulate in it share one copy.
fn direct_dft<T: FloatElement, const INVERSE: bool>(input: &[Complex<T>]) -> Vec<Complex<T>> {
    assert!(!input.is_empty(), "DFT length must be non-zero");
    let widened: Vec<Complex<T::Accumulator>> = input
        .iter()
        .map(|value| Complex::new(value.re.to_accumulator(), value.im.to_accumulator()))
        .collect();
    accumulated_dft::<T::Accumulator, INVERSE>(&widened)
        .into_iter()
        .map(|sum| Complex::new(T::from_accumulator(sum.re), T::from_accumulator(sum.im)))
        .collect()
}

/// The direct DFT of an input already in the accumulator `A`, with every
/// product, sum and the inverse's `1/N` in `A`.
///
/// The `N` distinct twiddles are generated once into a table indexed by the
/// phase `j = k·n mod N`, so the `N²` inner terms do no trigonometry and no
/// conversion. Each table entry is the value `twiddle` returns for its phase,
/// so the table changes no bit of the result.
fn accumulated_dft<A: FloatElement, const INVERSE: bool>(
    widened: &[Complex<A>],
) -> Vec<Complex<A>> {
    let n = widened.len();
    let length = A::from_count(n);
    let twiddles: Vec<Complex<A>> = (0..n)
        .map(|phase| twiddle::<A, INVERSE>(phase, n))
        .collect();

    (0..n)
        .map(|bin| {
            let zero = <A as NumericElement>::ZERO;
            let mut sum: Complex<A> = Complex::new(zero, zero);
            // `phase = bin·index mod n`; both terms stay below `n`, so the
            // addition cannot overflow for any slice length.
            let mut phase = 0;
            for &term in widened {
                sum += correctly_rounded_product(term, twiddles[phase]);
                phase += bin;
                if phase >= n {
                    phase -= n;
                }
            }
            if INVERSE {
                sum / length
            } else {
                sum
            }
        })
        .collect()
}

/// The complex product with each component rounded once from its exact value:
/// `re = ⟦ac − bd⟧`, `im = ⟦ad + bc⟧`.
///
/// This is Eunomia's `Complex::mul_correctly_rounded`, the product its `*`
/// operator computed through 0.13.3, evaluated through the same provider
/// kernels. Since 0.13.4 `*` rounds each real product first and loses the
/// residual when a component's two products nearly cancel. The method itself
/// is bounded on `Neg`, which `FloatElement::Accumulator` does not name, so
/// the two components call `RealElement::fused_product_difference` and
/// `fused_product_sum` directly. The `−0` addend is the identity of IEEE 754
/// addition, so an exact zero component keeps the sign the product gives it.
fn correctly_rounded_product<A: FloatElement>(left: Complex<A>, right: Complex<A>) -> Complex<A> {
    let negative_zero = A::from_f64(-0.0);
    let factors = [left.re, left.im];
    Complex::new(
        A::fused_product_difference(factors, [right.re, right.im], negative_zero),
        A::fused_product_sum(factors, [right.im, right.re], negative_zero),
    )
}

/// The root of unity `exp(∓2π i · phase / n)`, generated in `f64` from its two
/// integers and rounded once into `A`.
///
/// The angle `θ = 2π · phase / n` is reduced exactly in integers to the
/// quadrant `q` and the offset `s` of `4 · phase = q·n + s`, then folded onto
/// `α ≤ π/4` (module-level precision contract), so the only rounded angle is
/// `α` and the library sine and cosine see no argument above `π/4`.
fn twiddle<A: FloatElement, const INVERSE: bool>(phase: usize, n: usize) -> Complex<A> {
    let (half_turn, doubled) = double_mod(phase, n);
    let (quarter_turn, offset) = double_mod(doubled, n);
    // `(cos, sin)` of the offset angle `(π/2)·s/n ∈ [0, π/2)`. The octant
    // point `2s = n` is `π/4`, whose sine and cosine are both the correctly
    // rounded `1/√2`; taking that one constant keeps `w_{n−j}` the exact
    // conjugate of `w_j` there too.
    let (cos, sin) = match offset.cmp(&(n - offset)) {
        Ordering::Less => {
            let alpha = quarter_angle(offset, n);
            (FloatElement::cos(alpha), FloatElement::sin(alpha))
        }
        Ordering::Equal => (FRAC_1_SQRT_2, FRAC_1_SQRT_2),
        Ordering::Greater => {
            let alpha = quarter_angle(n - offset, n);
            (FloatElement::sin(alpha), FloatElement::cos(alpha))
        }
    };
    // Rotate by `q` quarter turns: `exp(iθ) = i^q · exp(i(π/2)·s/n)`.
    let (cos, sin) = match (half_turn, quarter_turn) {
        (false, false) => (cos, sin),
        (false, true) => (-sin, cos),
        (true, false) => (-cos, -sin),
        (true, true) => (sin, -cos),
    };
    let sin = if INVERSE { sin } else { -sin };
    Complex::new(A::from_f64(cos), A::from_f64(sin))
}

/// `(2·value ≥ n, 2·value mod n)` for `value < n`, without forming `2·value`,
/// which may exceed `usize::MAX` for lengths above `usize::MAX / 2`.
fn double_mod(value: usize, n: usize) -> (bool, usize) {
    let complement = n - value;
    if value >= complement {
        (true, value - complement)
    } else {
        (false, value + value)
    }
}

/// `(π/2) · numerator / n` in `f64`, for `2 · numerator < n`.
fn quarter_angle(numerator: usize, n: usize) -> f64 {
    FRAC_PI_2 * f64::from_count(numerator) / f64::from_count(n)
}

#[cfg(test)]
mod tests;
