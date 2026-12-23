//! Allocation audit: counting-allocator harness over representative routes.
//!
//! For each representative length/route this prints, as CSV to stdout:
//! plan-construction allocations and bytes, first-execution (cold scratch)
//! allocations and bytes, and steady-state execution allocations and bytes,
//! at f64. A second section repeats the exercise for the ND plans
//! (2-D / 3-D) the crate owns.
//!
//! Run:
//! ```sh
//! cargo run --release -p apollo-fft --bench alloc_audit
//! ```
//! (registered with `harness = false`; it is a report, not a timing bench.)

use apollo_fft::{FftPlan1D, FftPlan2D, FftPlan3D, Shape1D, Shape2D, Shape3D};
use eunomia::Complex64;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn reset() -> (u64, u64) {
    (
        ALLOC_COUNT.swap(0, Ordering::Relaxed),
        ALLOC_BYTES.swap(0, Ordering::Relaxed),
    )
}

fn sig(n: usize) -> Vec<Complex64> {
    (0..n)
        .map(|k| {
            let t = k as f64;
            Complex64::new((0.31 * t).sin(), (0.17 * t).cos())
        })
        .collect()
}

fn audit_1d(route: &str, n: usize) {
    // Plan-build is measured as a caller sees it — each length below is
    // distinct, so caches are cold per length by construction except for
    // shared sub-tables. Executions are split into cold (first run of a
    // direction: lazy tables and thread-local scratch still building) and
    // warm (two further runs of the same direction).
    reset();
    let plan = FftPlan1D::<f64>::new(Shape1D::new(n).expect("audit lengths are >= 2"));
    let (pc, pb) = reset();
    let mut buf = sig(n);
    plan.forward_complex_slice_inplace(&mut buf);
    let (cf, bf) = reset();
    plan.forward_complex_slice_inplace(&mut buf);
    plan.forward_complex_slice_inplace(&mut buf);
    let (wf, bfw) = reset();
    plan.inverse_complex_slice_inplace(&mut buf);
    let (ci, bi) = reset();
    plan.inverse_complex_slice_inplace(&mut buf);
    plan.inverse_complex_slice_inplace(&mut buf);
    let (wi, bwi) = reset();
    println!("1d,{route},{n},{pc},{pb},{cf},{bf},{wf},{bfw},{ci},{bi},{wi},{bwi}");
    std::hint::black_box(&plan);
}

fn main() {
    if let Ok(case) = std::env::var("APOLLO_ND") {
        nd::run(&case);
        return;
    }
    println!("kind,route,n,plan_allocs,plan_bytes,cold_fwd_allocs,cold_fwd_bytes,warm_fwd_allocs,warm_fwd_bytes,cold_inv_allocs,cold_inv_bytes,warm_inv_allocs,warm_inv_bytes");
    audit_1d("pot", 1024);
    audit_1d("pot", 4096);
    audit_1d("pot", 32768);
    audit_1d("composite", 720);
    audit_1d("composite", 336);
    audit_1d("good-thomas", 380);
    audit_1d("good-thomas", 932);
    audit_1d("rader-full", 379);
    audit_1d("rader-bluestein", 167);
    audit_1d("rader-bluestein", 10007);
    audit_1d("bluestein", 361);
    audit_1d("bluestein", 841);

    // ND plans.
    reset();
    let plan2 = FftPlan2D::<f64>::new(Shape2D::new(64, 64).expect("fixed 64x64 grid"));
    let (pc, pb) = reset();
    let mut buf2 = leto::Array2::from_shape_fn([64, 64], |[i, j]| {
        let t = (i * 64 + j) as f64;
        Complex64::new((0.31 * t).sin(), (0.17 * t).cos())
    });
    plan2.forward_complex_inplace(&mut buf2);
    let (c1, b1) = reset();
    plan2.forward_complex_inplace(&mut buf2);
    plan2.forward_complex_inplace(&mut buf2);
    let (c2, b2) = reset();
    println!("2d,grid,4096,{pc},{pb},{c1},{b1},{c2},{b2},0,0,0,0");
    std::hint::black_box(&plan2);

    reset();
    let plan3 = FftPlan3D::<f64>::new(Shape3D::new(32, 32, 32).expect("fixed 32x32x32 grid"));
    let (pc, pb) = reset();
    let mut buf3 = leto::Array3::from_shape_fn([32, 32, 32], |[i, j, k]| {
        let t = (i * 1024 + j * 32 + k) as f64;
        Complex64::new((0.31 * t).sin(), (0.17 * t).cos())
    });
    plan3.forward_complex_inplace(&mut buf3);
    let (c1, b1) = reset();
    plan3.forward_complex_inplace(&mut buf3);
    plan3.forward_complex_inplace(&mut buf3);
    let (c2, b2) = reset();
    println!("3d,grid,32768,{pc},{pb},{c1},{b1},{c2},{b2},0,0,0,0");
    std::hint::black_box(&plan3);
}

#[path = "alloc_audit/nd.rs"]
mod nd;
