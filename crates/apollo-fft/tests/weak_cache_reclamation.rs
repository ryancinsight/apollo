//! Verifies weak-indexed FFT caches drop expired entries from global and
//! thread-local maps so `ArcInner<[T]>` payloads are actually freed.

use apollo_fft::{clear_plan_caches, release_thread_local_scratch, FftPlan1D, Shape1D};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

struct TrackingAllocator;

static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);

// SAFETY: Every method delegates to `System` unchanged while recording the
// signed live byte balance across allocations, reallocations, and frees.
unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            LIVE_BYTES.fetch_add(layout.size().cast_signed(), Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            LIVE_BYTES.fetch_add(layout.size().cast_signed(), Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let next = unsafe { System.realloc(ptr, layout, new_size) };
        if !next.is_null() {
            let delta = new_size
                .cast_signed()
                .wrapping_sub(layout.size().cast_signed());
            LIVE_BYTES.fetch_add(delta, Ordering::Relaxed);
        }
        next
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size().cast_signed(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;

#[test]
fn expired_weak_fft_tables_reclaim_live_bytes() {
    // Prime one-time runtime/cache statics before recording the baseline.
    let warmup = FftPlan1D::<f64>::new(Shape1D::new(8).expect("valid shape"));
    drop(warmup);
    clear_plan_caches();
    release_thread_local_scratch();
    let baseline = LIVE_BYTES.load(Ordering::Relaxed);

    // 1 << 18 Complex64 twiddles exceed the 512 KiB strong pow2 cap,
    // and 131_071 is a large prime exercising Rader/Bluestein weak caches.
    // On macOS ARM the combined plan peak is ~1 MiB (vs >= 4 MiB on x86-64).
    let plans: Vec<_> = [1 << 18, 131_071]
        .into_iter()
        .map(|len| FftPlan1D::<f64>::new(Shape1D::new(len).expect("valid shape")))
        .collect();
    let peak = LIVE_BYTES.load(Ordering::Relaxed);
    let allocated = peak - baseline;
    drop(plans);
    assert!(
        allocated >= 512 * 1024,
        "expected large plans to allocate >= 512 KiB (baseline={baseline}, peak={peak})"
    );

    clear_plan_caches();
    for len in [128, 1009] {
        let plan = FftPlan1D::<f64>::new(Shape1D::new(len).expect("valid shape"));
        drop(plan);
    }
    clear_plan_caches();
    release_thread_local_scratch();

    let after = LIVE_BYTES.load(Ordering::Relaxed);
    let retained = after - baseline;
    assert!(
        retained < 256 * 1024 && retained * 4 < allocated,
        "expired weak FFT table payloads stayed allocated (baseline={baseline}, peak={peak}, after={after}, allocated={allocated}, retained={retained})"
    );
}
