@compute @workgroup_size(64)
fn extract(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= params.nx { return; }
    let g = mode_to_grid_idx(k,params.nx,params.mx);
    output_values[k] = vec2<f32>(grid_re[g], grid_im[g]) * deconv[k];
}

@compute @workgroup_size(64)
fn load_modes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    if g >= params.mx { return; }
    let k = grid_to_mode(g,params.nx,params.mx);
    var value = vec2<f32>(0.0);
    if k < params.nx {
        value = coefficients[k] * (deconv[k] * f32(params.mx));
    }
    grid_re[g] = value.x;
    grid_im[g] = value.y;
}
