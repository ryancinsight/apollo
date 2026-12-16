// Zero extension: evaluate only for available bins, never rescale at edges.
fn detector_weight(f: f32, bin: f32) -> f32 {
    return max(0.0, 1.0 - abs(f - bin));
}
