// Both layouts are row-major. Axis factors are concatenated x, y, z.
fn scale(x: u32,y: u32,z: u32) -> f32 {
    return deconv[x] * deconv[params.nx+y] * deconv[params.nx+params.ny+z];
}

@compute @workgroup_size(64)
fn extract(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= params.nx*params.ny*params.nz { return; }
    let x = k/(params.ny*params.nz);
    let y = (k/params.nz)%params.ny;
    let z = k%params.nz;
    let ix = mode_to_grid_idx(x,params.nx,params.mx);
    let iy = mode_to_grid_idx(y,params.ny,params.my);
    let iz = mode_to_grid_idx(z,params.nz,params.mz);
    let g = (ix*params.my+iy)*params.mz+iz;
    output_values[k] = vec2<f32>(grid_re[g],grid_im[g]) * scale(x,y,z);
}

@compute @workgroup_size(64)
fn load_modes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    if g >= params.mx*params.my*params.mz { return; }
    let x = grid_to_mode(g/(params.my*params.mz), params.nx, params.mx);
    let y = grid_to_mode((g/params.mz)%params.my, params.ny, params.my);
    let z = grid_to_mode(g%params.mz, params.nz, params.mz);
    var value = vec2<f32>(0.0);
    if x < params.nx && y < params.ny && z < params.nz {
        let k = (x*params.ny+y)*params.nz+z;
        let volume = f32(params.mx)*f32(params.my)*f32(params.mz);
        value = coefficients[k] * (scale(x,y,z)*volume);
    }
    grid_re[g] = value.x;
    grid_im[g] = value.y;
}
