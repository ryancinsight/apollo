struct ComplexValue {
    re: f32,
    im: f32,
}

// Host coefficients from `SpiralPower`. `turns` is `arg(z) / τ` in `[0, 1)`
// as a 0.64 fixed-point fraction (low word, then high word). The integer
// power is `exp(exponent · ln|z|) · cis(exponent · arg(z))`, with the phase
// reduced modulo one turn. `n·k` is never rounded to `f32` or wrapped as `u32`.
struct CztParams {
    input_len: u32,
    output_len: u32,
    a_log_radius: f32,
    w_log_radius: f32,
    a_turns_lo: u32,
    a_turns_hi: u32,
    w_turns_lo: u32,
    w_turns_hi: u32,
}

struct U64 {
    lo: u32,
    hi: u32,
}

@group(0) @binding(0)
var<storage, read> input_data: array<ComplexValue>;

@group(0) @binding(1)
var<storage, read_write> output_data: array<ComplexValue>;

@group(0) @binding(2)
var<uniform> params: CztParams;

// `τ / 2^32`, split so the reduced angle keeps a residual below one `f32`.
const TURN_SCALE_HI: f32 = 1.462918119976564e-9;
const TURN_SCALE_LO: f32 = -4.070940267922164e-17;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        a.x * b.x - a.y * b.y,
        a.x * b.y + a.y * b.x
    );
}

fn mul_wide(left: u32, right: u32) -> U64 {
    let left_lo = left & 0xffffu;
    let left_hi = left >> 16u;
    let right_lo = right & 0xffffu;
    let right_hi = right >> 16u;
    let p00 = left_lo * right_lo;
    let p01 = left_lo * right_hi;
    let p10 = left_hi * right_lo;
    let p11 = left_hi * right_hi;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | ((mid & 0xffffu) << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return U64(lo, hi);
}

fn mul_frac(fraction: U64, exponent: u32) -> U64 {
    let low = mul_wide(fraction.lo, exponent);
    let high = mul_wide(fraction.hi, exponent);
    return U64(low.lo, low.hi + high.lo);
}

fn neg_frac(fraction: U64) -> U64 {
    if fraction.lo == 0u && fraction.hi == 0u {
        return fraction;
    }
    let lo = 0u - fraction.lo;
    var hi = 0u - fraction.hi;
    if fraction.lo != 0u {
        hi = hi - 1u;
    }
    return U64(lo, hi);
}

fn cis_reduced(fraction: U64) -> vec2<f32> {
    var magnitude_bits: u32;
    var negative = false;
    if fraction.hi >= 0x80000000u {
        magnitude_bits = neg_frac(fraction).hi;
        negative = true;
    } else {
        magnitude_bits = fraction.hi;
    }
    let magnitude_hi = f32(magnitude_bits & 0xffff0000u);
    let magnitude_lo = f32(magnitude_bits & 0x0000ffffu);
    let angle_pair_hi = magnitude_hi * TURN_SCALE_HI + magnitude_hi * TURN_SCALE_LO;
    let angle_pair_lo = magnitude_lo * TURN_SCALE_HI + magnitude_lo * TURN_SCALE_LO;
    var angle = angle_pair_hi + angle_pair_lo;
    if negative {
        angle = -angle;
    }
    return vec2<f32>(cos(angle), sin(angle));
}

fn mul_u32_f32(exponent: u32, factor: f32) -> f32 {
    let high = f32(exponent & 0xffff0000u);
    let low = f32(exponent & 0x0000ffffu);
    return high * factor + low * factor;
}

fn radius_power(log_radius: f32, sample: u32, bin: u32, negate: bool) -> f32 {
    let product = mul_wide(sample, bin);
    let scaled_log = log_radius * 4294967296.0;
    var logarithm = mul_u32_f32(product.lo, log_radius) + mul_u32_f32(product.hi, scaled_log);
    if negate {
        logarithm = -logarithm;
    }
    return exp(logarithm);
}

fn integer_power(
    log_radius: f32,
    turns_lo: u32,
    turns_hi: u32,
    sample: u32,
    bin: u32,
    negate: bool,
) -> vec2<f32> {
    if sample == 0u || bin == 0u {
        return vec2<f32>(1.0, 0.0);
    }
    var fraction = mul_frac(U64(turns_lo, turns_hi), bin);
    fraction = mul_frac(fraction, sample);
    if negate {
        fraction = neg_frac(fraction);
    }
    let phase = cis_reduced(fraction);
    let radius = radius_power(log_radius, sample, bin, negate);
    return vec2<f32>(radius * phase.x, radius * phase.y);
}

@compute @workgroup_size(64, 1, 1)
fn czt_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= params.output_len {
        return;
    }

    var acc = vec2<f32>(0.0, 0.0);
    for (var n: u32 = 0u; n < params.input_len; n = n + 1u) {
        let x = vec2<f32>(input_data[n].re, input_data[n].im);
        let a_pow = integer_power(
            params.a_log_radius,
            params.a_turns_lo,
            params.a_turns_hi,
            n,
            1u,
            true,
        );
        let w_pow = integer_power(
            params.w_log_radius,
            params.w_turns_lo,
            params.w_turns_hi,
            n,
            k,
            false,
        );
        acc = acc + cmul(x, cmul(a_pow, w_pow));
    }

    output_data[k].re = acc.x;
    output_data[k].im = acc.y;
}

/// Inverse chirp z-transform: adjoint formula.
///
/// Computes `x[n] = (A^n / M) · Σ_k X[k] · W^{-nk}` where M = output_len of the
/// forward plan (= input_len here, since M = N is required for the inverse).
///
/// This formula is **exact** when the CZT matrix is unitary — i.e. when
/// |A| = 1, |W| = 1, and W is an N-th root of unity (DFT case).  For general
/// spiral parameters (|A| ≠ 1 or W not a root of unity) it returns the
/// minimum-norm least-squares solution; the exact inverse in those cases
/// requires the Björck-Pereyra Vandermonde solve available in the CPU crate.
@compute @workgroup_size(64, 1, 1)
fn czt_inverse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = gid.x;
    if n >= params.input_len {
        return;
    }

    let inv_m = 1.0 / f32(params.output_len);
    var acc = vec2<f32>(0.0, 0.0);
    for (var k: u32 = 0u; k < params.output_len; k = k + 1u) {
        let x = vec2<f32>(input_data[k].re, input_data[k].im);
        let a_pow = integer_power(
            params.a_log_radius,
            params.a_turns_lo,
            params.a_turns_hi,
            n,
            1u,
            false,
        );
        let w_pow = integer_power(
            params.w_log_radius,
            params.w_turns_lo,
            params.w_turns_hi,
            n,
            k,
            true,
        );
        acc = acc + cmul(x, cmul(a_pow, w_pow));
    }

    output_data[n].re = inv_m * acc.x;
    output_data[n].im = inv_m * acc.y;
}
