// Stencils and weights use stable bin order. Apply the permutation only
// to caller-owned samples so both directions see contiguous local records.
struct LocalParams {
    mx: u32, my: u32, mz: u32, width: u32,
    samples: u32, records: u32, beta: f32, normalizer: f32,
}
@group(1) @binding(0) var<uniform> p: LocalParams;
@group(0) @binding(0) var<storage, read> plan: array<u32>;
@group(0) @binding(1) var<storage, read_write> samples: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> re: array<f32>;
@group(0) @binding(3) var<storage, read_write> im: array<f32>;
@group(0) @binding(4) var<storage, read_write> wx: array<f32>;

fn taps(m: u32) -> u32 { return min(2u * p.width, m); }
fn bins(m: u32) -> u32 { return 1u + (m-1u) / p.width; }

// (first, count) for the cyclic interval of bins containing admissible starts.
// A wrapped interval can touch its first bin twice. Clamp to the bin count.
fn neighborhood(g: u32, m: u32) -> vec2<u32> {
    let lo = (g + m + 1u - taps(m)) % m;
    let first = lo / p.width;
    let n = bins(m);
    let after = g / p.width + 1u + select(0u, n, lo > g);
    return vec2<u32>(first, min(n, after - first));
}

fn record(id: u32, rank: u32) -> u32 {
    return p.records + p.samples + 2u * rank * id;
}

// Positive I0 series with term ratio (z/2k)^2. Multiplying by the ratio
// avoids transient overflow near the largest representable normalizer.
fn weight(axis: u32, j: u32, m: u32) -> f32 {
    let fraction = bitcast<f32>(plan[axis+1u]);
    var delta = f32(j+1u) - f32(p.width) - fraction;
    if m < 2u*p.width {
        delta -= round(delta/f32(m))*f32(m);
    }
    let u = delta / f32(p.width);
    // Test membership before rounding the displacement. At e.g. w=2 a
    // strictly interior 2 - 2^-25 rounds to 2, yet I0(0)/I0(beta) is nonzero.
    if j+1u == 2u*p.width && fraction == 0.0 { return 0.0; }
    let z = p.beta * sqrt(max(0.0,1.0-u*u));
    let scaled = 0.25 * z * z;
    var term = 1.0;
    var sum = 1.0;
    for (var k = 1u; k <= 128u; k++) {
        term *= scaled / (f32(k)*f32(k));
        sum += term;
        if term <= 1.1920929e-7 * sum { break; }
    }
    return sum / p.normalizer;
}

@compute @workgroup_size(64)
fn spread(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    if g >= p.mx*p.my*p.mz { return; }
    let sum = gather(g,0u,1u);
    re[g] = sum.x;
    im[g] = sum.y;
}

// Dense bins use one group per cell. Each lane owns a residue class
// modulo 64 within each bin. A fixed binary tree makes the order reproducible.
var<workgroup> partial: array<vec2<f32>,64>;
@compute @workgroup_size(64)
fn cooperative(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(num_workgroups) groups: vec3<u32>,
               @builtin(local_invocation_index) lane: u32) {
    let g = group.x + group.y * groups.x;
    if g >= p.mx*p.my*p.mz { return; }
    partial[lane] = gather(g,lane,64u);
    for (var step = 32u; step > 0u; step >>= 1u) {
        workgroupBarrier();
        if lane < step {
            partial[lane] += partial[lane+step];
        }
    }
    if lane == 0u {
        re[g] = partial[0].x;
        im[g] = partial[0].y;
    }
}
