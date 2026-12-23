//! Retention contract for the stateless route's four-step state cache.

use super::super::state::cached_state;
use std::sync::Arc;

#[test]
fn stateless_route_state_is_retained_per_length() {
    // The ND lane passes and the plan-free entry points reach four-step
    // through `four_step_fft`, which has no plan to hold the state. Before
    // the cache existed, every call constructed a fresh state (and rebuilt
    // its decomposition tables); the cache must hand back the same object.
    let first = cached_state::<f64>(256);
    let second = cached_state::<f64>(256);
    assert!(
        Arc::ptr_eq(&first, &second),
        "length-256 f64 state must be retained across stateless calls"
    );

    let other_len = cached_state::<f64>(512);
    assert!(
        !Arc::ptr_eq(&first, &other_len),
        "distinct lengths retain distinct states"
    );

    let reduced = cached_state::<f32>(256);
    let reduced_again = cached_state::<f32>(256);
    assert!(Arc::ptr_eq(&reduced, &reduced_again));
}

#[test]
fn oversized_state_is_constructed_per_call() {
    // Above the retention bound the state is the plan route's business; the
    // stateless cache must not retain unbounded tables per thread.
    let first = cached_state::<f64>(8192);
    let second = cached_state::<f64>(8192);
    assert!(
        !Arc::ptr_eq(&first, &second),
        "length-8192 state must not be retained by the stateless cache"
    );
}
