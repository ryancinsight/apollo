// The forward FFT is unnormalized. Loading multiplies by the oversampled
// volume to cancel the normalization of Apollo's prepared inverse FFT.
struct ModeParams {
    nx:u32, ny:u32, nz:u32, mx:u32,
    my:u32, mz:u32, pad0:u32, pad1:u32,
}
@group(1) @binding(0) var<uniform> params: ModeParams;
@group(0) @binding(0) var<storage, read> deconv: array<f32>;
@group(0) @binding(1) var<storage, read> coefficients: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> grid_re: array<f32>;
@group(0) @binding(3) var<storage, read_write> grid_im: array<f32>;
@group(0) @binding(4) var<storage, read_write> output_values: array<vec2<f32>>;

// Apollo uses the positive Nyquist bin, including at even lengths.
fn mode_to_grid_idx(k: u32, n: u32, m: u32) -> u32 {
    return select(m-n+k, k, k <= n/2u);
}

// The inverse embedding returns n for a frequency outside the output band.
fn grid_to_mode(g: u32, n: u32, m: u32) -> u32 {
    if g <= n/2u { return g; }
    if g > m-n+n/2u { return g-(m-n); }
    return n;
}
