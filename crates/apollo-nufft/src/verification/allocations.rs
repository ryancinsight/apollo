//! Per-thread counts for public CPU and GPU verification.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static ALLOCATION_COUNT: Cell<Option<usize>> = const { Cell::new(None) };
}

fn note_allocation() {
    let _ = ALLOCATION_COUNT.try_with(|counter| {
        if let Some(count) = counter.get() {
            counter.set(Some(count + 1));
        }
    });
}

pub(crate) fn count_allocations<R>(operation: impl FnOnce() -> R) -> (R, usize) {
    ALLOCATION_COUNT.with(|counter| counter.set(Some(0)));
    let result = operation();
    let count = ALLOCATION_COUNT
        .with(|counter| counter.replace(None))
        .unwrap_or(0);
    (result, count)
}

struct CountingAllocator;

// SAFETY: every operation delegates unchanged to the system allocator; the
// thread-local counter observes calls without changing pointer semantics.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note_allocation();
        // SAFETY: forwarded unchanged to the system allocator under the caller's `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `pointer` came from `alloc` with this `layout`.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;
