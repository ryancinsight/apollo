@compute @workgroup_size(64)
fn prepare_weights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if id >= p.samples { return; }
    let count = taps(p.mx);
    for (var j = 0u; j < count; j++) {
        wx[id*count+j] = weight(record(id,1u), j, p.mx);
    }
}

// Both scheduling regimes traverse the same cyclic list of local bins.
fn gather(g: u32, lane: u32, stride: u32) -> vec2<f32> {
    let range = neighborhood(g,p.mx);
    let count = taps(p.mx);
    var sum = vec2<f32>(0.0);
    for (var b = 0u; b < range.y; b++) {
        let bin = (range.x+b) % bins(p.mx);
        let end = plan[bin+1u];
        for (var slot = plan[bin]+lane; slot < end; slot += stride) {
            let id = plan[p.records+slot];
            let j = (g + p.mx - plan[record(slot,1u)]) % p.mx;
            if j < count {
                sum += samples[id] * wx[slot*count+j];
            }
        }
    }
    return sum;
}

@compute @workgroup_size(64)
fn interpolate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if id >= p.samples { return; }
    let first = plan[record(id,1u)];
    let count = taps(p.mx);
    var sum = vec2<f32>(0.0);
    for (var j = 0u; j < count; j++) {
        let g = (first + j) % p.mx;
        sum += vec2<f32>(re[g],im[g]) * wx[id*count+j];
    }
    samples[plan[p.records+id]] = sum;
}
