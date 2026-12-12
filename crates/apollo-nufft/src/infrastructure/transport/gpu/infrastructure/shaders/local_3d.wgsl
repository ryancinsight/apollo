@group(0) @binding(5) var<storage, read_write> wy: array<f32>;
@group(0) @binding(6) var<storage, read_write> wz: array<f32>;

// Three-dimensional axes are powers of two strictly larger than 2w.
@compute @workgroup_size(64)
fn prepare_weights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if id >= p.samples { return; }
    let r = record(id,3u);
    let count = 2u*p.width;
    for (var j = 0u; j < count; j++) {
        let at = id*count+j;
        wx[at] = weight(r, j, p.mx);
        wy[at] = weight(r+2u, j, p.my);
        wz[at] = weight(r+4u, j, p.mz);
    }
}

fn starts(r: u32) -> vec3<u32> {
    return vec3<u32>(plan[r],plan[r+2u],plan[r+4u]);
}

// Both scheduling regimes traverse the same cyclic list of local bins.
fn gather(g: u32, lane: u32, stride: u32) -> vec2<f32> {
    let cell = vec3<u32>(g/(p.my*p.mz), (g/p.mz)%p.my, g%p.mz);
    let mask = vec3<u32>(p.mx,p.my,p.mz) - vec3<u32>(1u);
    let rx = neighborhood(cell.x,p.mx);
    let ry = neighborhood(cell.y,p.my);
    let rz = neighborhood(cell.z,p.mz);
    let count = 2u*p.width;
    var sum = vec2<f32>(0.0);
    for (var x = 0u; x < rx.y; x++) {
        let bx = (rx.x+x) % bins(p.mx);
        for (var y = 0u; y < ry.y; y++) {
            let by = (ry.x+y) % bins(p.my);
            let row = (bx*bins(p.my)+by)*bins(p.mz);
            for (var z = 0u; z < rz.y; z++) {
                let bin = row + (rz.x+z) % bins(p.mz);
                let end = plan[bin+1u];
                for (var slot = plan[bin]+lane; slot < end; slot += stride) {
                    let id = plan[p.records+slot];
                    let j = (cell-starts(record(slot,3u))) & mask;
                    if all(j < vec3<u32>(count)) {
                        let base = slot*count;
                        let w = wx[base+j.x]*wy[base+j.y]*wz[base+j.z];
                        sum += samples[id] * w;
                    }
                }
            }
        }
    }
    return sum;
}

@compute @workgroup_size(64)
fn interpolate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if id >= p.samples { return; }
    let first = starts(record(id,3u));
    let count = 2u*p.width;
    let base = id*count;
    var sum = vec2<f32>(0.0);
    for (var x = 0u; x < count; x++) {
        let ix = (first.x+x) & (p.mx-1u);
        let a = wx[base+x];
        for (var y = 0u; y < count; y++) {
            let iy = (first.y+y) & (p.my-1u);
            let row = (ix*p.my+iy)*p.mz;
            let b = a * wy[base+y];
            for (var z = 0u; z < count; z++) {
                let g = row + ((first.z+z) & (p.mz-1u));
                sum += vec2<f32>(re[g],im[g]) * (b * wz[base+z]);
            }
        }
    }
    samples[plan[p.records+id]] = sum;
}
