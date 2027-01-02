//! Regression tests verifying unlocked construction and panic safety in
//! [`SharedPlans::get_or_build`] (#882).

use super::{SharedPlans, SHARED_CAPACITY};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{mpsc, Arc};
use std::time::Duration;

#[test]
fn panic_during_build_does_not_evict_existing_entries() {
    let shared = SharedPlans::<usize, usize>::new();
    for key in 0..SHARED_CAPACITY {
        shared.get_or_build(key, || key);
    }
    assert_eq!(shared.len(), SHARED_CAPACITY);

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let _ = shared.get_or_build(SHARED_CAPACITY + 1, || panic!("simulated build panic"));
    }));
    assert!(outcome.is_err(), "panic must propagate to caller");
    assert_eq!(shared.len(), SHARED_CAPACITY);
    for key in 0..SHARED_CAPACITY {
        assert!(shared.holds(key), "key {key} was evicted by a failed build");
    }
}

#[test]
fn concurrent_miss_does_not_block_read_hit_for_other_key() {
    let shared = Arc::new(SharedPlans::<usize, usize>::new());
    let cached = shared.get_or_build(100, || 100);

    let (entered_tx, entered_rx) = mpsc::sync_channel::<()>(0);
    let (release_tx, release_rx) = mpsc::sync_channel::<()>(0);
    let worker_shared = Arc::clone(&shared);
    let worker = std::thread::spawn(move || {
        worker_shared.get_or_build(200, || {
            entered_tx.send(()).expect("signal build entry");
            release_rx.recv().expect("wait for main read hit");
            200
        })
    });

    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("worker entered build()");
    let hit = shared.get_or_build(100, || panic!("cached key 100 must hit without building"));
    assert!(Arc::ptr_eq(&cached, &hit));
    assert!(shared.holds(100));

    release_tx.send(()).expect("release worker build()");
    let built = worker.join().expect("worker finishes");
    assert_eq!(*built.plan, 200);
    assert!(shared.holds(200));
}

#[test]
fn concurrent_miss_does_not_evict_when_other_thread_inserts_same_key() {
    let shared = Arc::new(SharedPlans::<usize, usize>::new());
    for key in 0..SHARED_CAPACITY {
        shared.get_or_build(key, || key);
    }

    let (entered_tx, entered_rx) = mpsc::sync_channel::<()>(0);
    let (release_tx, release_rx) = mpsc::sync_channel::<()>(0);
    let worker_shared = Arc::clone(&shared);
    let worker = std::thread::spawn(move || {
        worker_shared.get_or_build(SHARED_CAPACITY + 10, || {
            entered_tx.send(()).expect("signal build entry");
            release_rx.recv().expect("wait for winner insert");
            999
        })
    });

    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("worker entered build()");
    let winner = shared.get_or_build(SHARED_CAPACITY + 10, || 111);
    assert_eq!(shared.len(), SHARED_CAPACITY);

    release_tx.send(()).expect("release loser build()");
    let loser = worker.join().expect("worker finishes");
    assert!(
        Arc::ptr_eq(&winner, &loser),
        "loser must return winner slot"
    );
    assert_eq!(*loser.plan, 111);
    assert_eq!(shared.len(), SHARED_CAPACITY);
}
