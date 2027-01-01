//! Reject invalid support and expanded layouts before planning or acquiring storage.
//!
//! Preserve the line length σn. Each volume axis rounds max(σn, 2w+1)
//! upward to a radix-two length. A valid individual axis cannot prove that
//! the product or its complex byte layout fits. Check both before FFT work.
//! Worker-local Mnemosyne leases keep grids, weights and permutations alive
//! only for their consumer. A plan can therefore serve concurrent workers
//! without locking mutable buffers or cloning their contents. Public owned
//! results escape the call and cannot borrow a lease.
use eunomia::Complex64;

pub(super) fn diameter(sigma: usize, width: usize) -> usize {
    assert!(sigma >= 2, "sigma must be >= 2");
    assert!(width >= 2, "kernel_width must be >= 2");
    // Twice a representable width is even, so the final inclusive endpoint fits.
    let diameter = width
        .checked_mul(2)
        .expect("NUFFT kernel diameter overflow");
    core::alloc::Layout::array::<f64>(diameter + 1).expect("NUFFT weights exceed layout limit");
    diameter
}
pub(super) fn check_grid(count: usize) {
    core::alloc::Layout::array::<Complex64>(count).expect("NUFFT grid exceeds layout limit");
}
pub(super) fn check_volume([x, y, z]: [usize; 3]) {
    check_grid(
        apollo_fft::Shape3D::new(x, y, z)
            .expect("NUFFT volume overflow")
            .volume(),
    );
}
