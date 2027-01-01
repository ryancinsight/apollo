//! Public quiescence contract for both CPU storage families.
use apollo_fft::{release_thread_local_scratch, CpuElement};
use eunomia::Complex64;

fn fill<T: CpuElement + PartialEq + std::fmt::Debug>(a: T, b: T) {
    T::with_scratch(17, 31, |input, output| {
        input.fill(a);
        output.fill(b);
        release_thread_local_scratch();
        assert_eq!(input, &[a; 17]);
        assert_eq!(output, &[b; 31]);
    });
}

fn verify(release: fn()) {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .without_time()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    tracing::info_span!("arrange").in_scope(|| {
        release_thread_local_scratch();
        fill(-7.0_f64, 2.5);
        fill(Complex64::new(2., -3.), Complex64::new(-5., 7.));
        // The release inside the complex borrow may reclaim idle real buffers.
        f64::with_scratch(17, 31, |input, output| {
            input[16] = 9.;
            output[30] = -input[16];
            assert_eq!(output[30], -9.);
        });
        std::thread::spawn(release).join().expect("remote release");
        for (input, output) in [f64::scratch_capacities(), Complex64::scratch_capacities()] {
            assert!(input >= 17 && output >= 31);
        }
    });
    tracing::info_span!("act").in_scope(release);
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(f64::scratch_capacities(), (0, 0));
        assert_eq!(Complex64::scratch_capacities(), (0, 0));
    });
}

#[test]
fn explicit_release_preserves_live_and_remote_borrows() {
    verify(release_thread_local_scratch);
}

#[test]
fn worker_idle_reclaims_both_element_families() {
    assert!(apollo_fft::thread_local_scratch_hook_registered());
    verify(moirai::run_idle_hooks);
}
