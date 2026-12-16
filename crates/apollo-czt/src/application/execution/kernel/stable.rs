//! Internal CZT stability helpers. No public parameter reinterpretation.

use eunomia::Complex64;

#[derive(Clone, Copy)]
struct D(f64, f64);

impl D {
    fn new(x: f64) -> Self {
        Self(x, 0.0)
    }

    fn sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let v = s - a;
        Self(s, (a - (s - v)) + (b - v))
    }

    fn add(self, b: Self) -> Self {
        let s = Self::sum(self.0, b.0);
        Self::sum(s.0, s.1 + self.1 + b.1)
    }

    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }

    fn mul(self, b: Self) -> Self {
        let p = self.0 * b.0;
        let e = self.0.mul_add(b.0, -p) + self.0 * b.1 + self.1 * b.0;
        Self::sum(p, e)
    }

    fn value(self) -> f64 {
        self.0 + self.1
    }
}

#[derive(Clone, Copy)]
struct Z(D, D);

impl Z {
    fn new(z: Complex64) -> Self {
        Self(D::new(z.re), D::new(z.im))
    }

    fn one() -> Self {
        Self::new(Complex64::new(1.0, 0.0))
    }

    fn mul(self, b: Self) -> Self {
        Self(
            self.0.mul(b.0).add(self.1.mul(b.1).neg()),
            self.0.mul(b.1).add(self.1.mul(b.0)),
        )
    }

    fn value(self) -> Complex64 {
        Complex64::new(self.0.value(), self.1.value())
    }
}

// Conservative upper bound on the log of amplification of absolute FFT error.
// The padding covers rounded hypot/ln near unit radius; it does not snap w.
fn log_radius_bound(z: Complex64) -> f64 {
    if (z.re.abs() == 1.0 && z.im == 0.0) || (z.im.abs() == 1.0 && z.re == 0.0) {
        return 0.0;
    }
    z.re.hypot(z.im).ln().abs() + 4.0 * f64::EPSILON
}

/// Select the FFT path only when chirp-related error amplification is bounded.
pub(crate) fn fft_safe(
    input_len: usize,
    output_len: usize,
    start: Complex64,
    ratio: Complex64,
) -> bool {
    let max_index = (input_len.max(output_len) - 1) as f64;
    // Sum of chirp indices `0..=max_index`, the quadratic-exponent weight.
    let triangular = 0.5 * max_index * (max_index + 1.0);
    3.0 * triangular * log_radius_bound(ratio) + (input_len - 1) as f64 * log_radius_bound(start)
        <= 4.0
}

/// Leave exponent headroom for two FFTs and their complex products.
pub(crate) fn input_fft_safe(input: &[Complex64]) -> bool {
    let range = 2.0_f64.powi(-450)..=2.0_f64.powi(450);
    input.iter().all(|z| {
        [z.re, z.im]
            .into_iter()
            .all(|v| v == 0.0 || range.contains(&v.abs()))
    })
}

fn recip(z: Complex64) -> Complex64 {
    // Used only in the guarded chirp builder: squared magnitude is safe.
    let d = z.re.mul_add(z.re, z.im * z.im);
    Complex64::new(z.re / d, -z.im / d)
}

/// Integer triangular chirps: T+(j)+T-(k)-T-(k-j)=jk.
/// The positive and negative kernel offsets are deliberately asymmetric.
pub(crate) fn chirps(
    input_len: usize,
    output_len: usize,
    kernel_len: usize,
    start: Complex64,
    ratio: Complex64,
) -> (Vec<Complex64>, Vec<Complex64>, Vec<Complex64>) {
    let mut chirp_n = Vec::with_capacity(input_len);
    let mut chirp_k = Vec::with_capacity(output_len);
    let mut kernel = vec![Complex64::new(0.0, 0.0); kernel_len];
    let (mut triangular, mut step, mut start_power) = (Z::one(), Z::one(), Z::one());
    let ratio_scaled = Z::new(ratio);
    let start_scaled = Z::new(start);
    for index in 0..input_len.max(output_len) {
        let forward = triangular.mul(step);
        if index < input_len {
            chirp_n.push(forward.value() * recip(start_power.value()));
            if index != 0 {
                kernel[kernel_len - index] = recip(forward.value());
            }
            start_power = start_power.mul(start_scaled);
        }
        if index < output_len {
            chirp_k.push(triangular.value());
            kernel[index] = recip(triangular.value());
        }
        triangular = forward;
        step = step.mul(ratio_scaled);
    }
    (chirp_n, chirp_k, kernel)
}

// Binary exponent of a finite nonzero component, including subnormals.
fn ilogb(x: f64) -> i64 {
    let bits = x.abs().to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64;
    if e != 0 {
        e - 1023
    } else {
        63 - i64::from(bits.leading_zeros()) - 1074
    }
}

// Exact normal/subnormal power of two without libm or reciprocal overflow.
// All callers use exponents in [-1074, 1023].
fn pow2(e: i64) -> f64 {
    if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        f64::from_bits(1_u64 << ((e + 1074) as u32))
    }
}

// Multiply a finite component by 2^e without materializing an infinite scale.
fn scale(x: f64, e: i64) -> f64 {
    if x == 0.0 {
        return x;
    }
    let q = ilogb(x);
    let y = if q < -1022 {
        (x * pow2(54)) * pow2(-q - 54)
    } else {
        x * pow2(-q)
    };
    let target = q.saturating_add(e);
    if target > 1023 {
        return f64::INFINITY.copysign(x);
    }
    if target < -1075 {
        return 0.0_f64.copysign(x);
    }
    if target < -1022 {
        (y * f64::MIN_POSITIVE) * pow2(target + 1022)
    } else {
        y * pow2(target)
    }
}

// Independent component exponents preserve extremely asymmetric complex values.
#[derive(Clone, Copy)]
struct R {
    mant: f64,
    e: i64,
}

impl R {
    fn new(x: f64, e: i64) -> Self {
        if x == 0.0 {
            return Self { mant: x, e: 0 };
        }
        let q = ilogb(x);
        Self {
            mant: scale(x, -q),
            e: e.saturating_add(q),
        }
    }

    fn zero(self) -> bool {
        self.mant == 0.0
    }

    fn neg(self) -> Self {
        Self {
            mant: -self.mant,
            e: self.e,
        }
    }

    fn mul(self, b: Self) -> Self {
        Self::new(self.mant * b.mant, self.e.saturating_add(b.e))
    }

    fn div(self, b: Self) -> Self {
        Self::new(self.mant / b.mant, self.e.saturating_sub(b.e))
    }

    fn add(self, b: Self) -> Self {
        if self.zero() {
            return b;
        }
        if b.zero() {
            return self;
        }
        let e = self.e.max(b.e);
        Self::new(
            scale(self.mant, self.e.saturating_sub(e)) + scale(b.mant, b.e.saturating_sub(e)),
            e,
        )
    }

    fn value(self) -> f64 {
        scale(self.mant, self.e)
    }
}

#[derive(Clone, Copy)]
struct Scaled {
    re: R,
    im: R,
}

impl Scaled {
    fn new(z: Complex64, e: i64) -> Self {
        Self {
            re: R::new(z.re, e),
            im: R::new(z.im, e),
        }
    }

    fn zero() -> Self {
        Self::new(Complex64::new(0.0, 0.0), 0)
    }

    fn mul(self, b: Self) -> Self {
        Self {
            re: self.re.mul(b.re).add(self.im.mul(b.im).neg()),
            im: self.re.mul(b.im).add(self.im.mul(b.re)),
        }
    }

    fn add(self, b: Self) -> Self {
        Self {
            re: self.re.add(b.re),
            im: self.im.add(b.im),
        }
    }

    fn recip(self) -> Self {
        let d = self.re.mul(self.re).add(self.im.mul(self.im));
        Self {
            re: self.re.div(d),
            im: self.im.neg().div(d),
        }
    }

    fn value(self) -> Complex64 {
        Complex64::new(self.re.value(), self.im.value())
    }
}

/// O(NM) range-extended polynomial evaluation. No temporary allocation.
/// Finite input and nonzero finite parameters are required by the caller.
/// This controls range, not intrinsic polynomial cancellation/conditioning.
pub(crate) fn scaled_forward(
    input: &[Complex64],
    output: &mut [Complex64],
    a: Complex64,
    w: Complex64,
) {
    let mut node = Scaled::new(a, 0).recip();
    let step = Scaled::new(w, 0);
    // Trim trailing zero coefficients (including delta at index zero).
    let len = input
        .iter()
        .rposition(|v| v.re != 0.0 || v.im != 0.0)
        .map_or(0, |j| j + 1);
    if len <= 1 {
        output.fill(if len == 0 {
            Complex64::new(0.0, 0.0)
        } else {
            input[0]
        });
        return;
    }
    for out in output {
        let mut y = Scaled::zero();
        for &x in input[..len].iter().rev() {
            y = y.mul(node).add(Scaled::new(x, 0));
        }
        *out = y.value();
        node = node.mul(step);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaling_preserves_binary64_boundaries() {
        for x in [
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1.0,
            f64::MAX,
            -f64::MAX,
        ] {
            assert_eq!(scale(x, 0).to_bits(), x.to_bits());
        }
        assert_eq!(scale(1.0, -1074).to_bits(), 1);
        assert_eq!(scale(1.0, -1075).to_bits(), 0);
        assert_eq!(scale(1.5, -1075).to_bits(), 1);
        assert_eq!(scale(3.0, -1075).to_bits(), 2);
        assert_eq!(scale(f64::MAX, 1), f64::INFINITY);
    }
}
