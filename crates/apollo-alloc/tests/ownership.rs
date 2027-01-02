//! This integration binary owns the process-wide hooks and keeps the system allocator.
use std::ffi::c_void;
use std::num::NonZeroU8;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use apollo_alloc::LaneBuffer;
use tracing::info_span;
use tracing_subscriber::fmt::format::FmtSpan;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static RELEASES: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);
static RELEASED: AtomicUsize = AtomicUsize::new(0);
static REQUEST: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn allocated(ptr: *mut c_void, bytes: usize) {
    BASE.store(ptr.addr(), Relaxed);
    REQUEST.store(bytes, Relaxed);
    ALLOCATIONS.fetch_add(1, Relaxed);
}

unsafe extern "C" fn released(ptr: *mut c_void, _: usize) {
    RELEASED.store(ptr.addr(), Relaxed);
    RELEASES.fetch_add(1, Relaxed);
}

struct Hooks;

impl Drop for Hooks {
    fn drop(&mut self) {
        mnemosyne::register_alloc_hook(None);
        mnemosyne::register_free_hook(None);
    }
}

#[test]
fn lane_storage_returns_to_its_provider_across_threads() {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .without_time()
        .with_span_events(FmtSpan::FULL)
        .finish();
    let _trace = tracing::subscriber::set_default(subscriber);
    let (_hooks, values) = info_span!("arrange").in_scope(|| {
        mnemosyne::register_alloc_hook(Some(allocated));
        mnemosyne::register_free_hook(Some(released));
        (Hooks, [NonZeroU8::MIN, NonZeroU8::MAX])
    });
    for (index, lane) in [0, 512, 4095].into_iter().enumerate() {
        let _case =
            info_span!("lane", lane, element = std::any::type_name::<NonZeroU8>()).entered();
        let buffer = info_span!("act").in_scope(|| LaneBuffer::from_slice(&values, lane));
        let base = buffer.addr() - lane;
        info_span!("assert").in_scope(|| {
            assert_eq!(buffer.as_slice(), values);
            assert_eq!(base % 4096, 0);
            assert_eq!(ALLOCATIONS.load(Relaxed), index + 1);
            assert_eq!(BASE.load(Relaxed), base);
            assert_eq!(REQUEST.load(Relaxed), 4096 + values.len());
            assert_eq!(RELEASES.load(Relaxed), index);
        });
        info_span!("act").in_scope(|| {
            std::thread::spawn(move || drop(buffer))
                .join()
                .expect("release thread");
        });
        // Joining the sole writer synchronizes the relaxed hook observations.
        info_span!("assert").in_scope(|| {
            assert_eq!(RELEASES.load(Relaxed), index + 1);
            assert_eq!(RELEASED.load(Relaxed), base);
        });
    }
    let empty = info_span!("act").in_scope(|| LaneBuffer::<u64>::zeros(0, 4088));
    info_span!("assert").in_scope(|| {
        assert_eq!(empty.addr(), BASE.load(Relaxed) + 4088);
        assert_eq!(REQUEST.load(Relaxed), 4096);
        assert_eq!(ALLOCATIONS.load(Relaxed), 4);
        assert_eq!(RELEASES.load(Relaxed), 3);
        drop(empty);
        assert_eq!(RELEASED.load(Relaxed), BASE.load(Relaxed));
        assert_eq!(RELEASES.load(Relaxed), 4);
    });

    // A live buffer can outlast the allocating thread's local cache.
    let after_exit = info_span!("act").in_scope(|| {
        std::thread::spawn(|| LaneBuffer::<u64>::zeros(17, 2048))
            .join()
            .expect("allocation thread")
    });
    info_span!("assert").in_scope(|| {
        assert_eq!(after_exit.as_slice(), &[0; 17]);
        let base = after_exit.addr() - 2048;
        assert_eq!(BASE.load(Relaxed), base);
        assert_eq!(ALLOCATIONS.load(Relaxed), 5);
        assert_eq!(RELEASES.load(Relaxed), 4);
        drop(after_exit);
        assert_eq!(RELEASED.load(Relaxed), base);
        assert_eq!(RELEASES.load(Relaxed), 5);
    });
    check_wide();
}

#[derive(Clone, Copy)]
#[repr(align(4194304))]
struct Wide;

fn check_wide() {
    for (index, values) in [&[][..], &[Wide, Wide][..]].into_iter().enumerate() {
        let buffer = info_span!("act").in_scope(|| LaneBuffer::from_slice(values, 0));
        info_span!("assert").in_scope(|| {
            assert_eq!(buffer.as_slice().len(), values.len());
            assert_eq!(buffer.addr() % align_of::<Wide>(), 0);
            let base = BASE.load(Relaxed);
            assert!(buffer.addr() - base < REQUEST.load(Relaxed));
            assert_eq!(ALLOCATIONS.load(Relaxed), index + 6);
            drop(buffer);
            assert_eq!(RELEASES.load(Relaxed), index + 6);
            assert_eq!(RELEASED.load(Relaxed), base);
        });
    }
}
