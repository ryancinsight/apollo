//! Public buffered inverse admission before device dispatch.
use super::support::backend;
use crate::{FrameLength, FramePlan, FramedExecution, HopLength, StftWgpuPlan};
use apollo_fft::WgpuError;
use mnemosyne::counting::{measure, CountingAllocator};

#[global_allocator]
static HOST: CountingAllocator<std::alloc::System> = CountingAllocator::new(std::alloc::System);

#[test]
fn repeated_rejection_allocates_only_the_diagnostic() {
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let Some(backend) = backend() else { return };
    let (plan, mut buffers, input) = tracing::info_span!("arrange").in_scope(|| {
        let plan = StftWgpuPlan::new(FramePlan::new(
            FrameLength::new(512).expect("frame"),
            HopLength::new(512).expect("hop"),
        ));
        let mut buffers = backend
            .make_buffers(&plan, 1024)
            .expect("forward-only geometry");
        let mut signal = vec![0.0; 1024];
        signal[256] = 1.0;
        backend
            .execute_forward_with_buffers(&plan, &signal, &mut buffers)
            .expect("forward");
        let input = buffers.fwd_output().to_vec();
        (plan, buffers, input)
    });
    assert_eq!(buffers.inverse_admitted, None);
    let (first, (second, cost)) = tracing::info_span!("act").in_scope(|| {
        let mut run = || {
            backend
                .execute_inverse_with_buffers(&plan, &input, 1024, &mut buffers)
                .expect_err("uncovered samples")
        };
        (run(), measure(run))
    });
    let mismatch = tracing::info_span!("act", case = "short spectrum").in_scope(|| {
        backend
            .execute_inverse_with_buffers(&plan, &input[1..], 1024, &mut buffers)
            .expect_err("length mismatch wins over cached rejection")
    });
    let _assert = tracing::info_span!("assert").entered();
    assert!(matches!(mismatch, WgpuError::InvalidPlan {message} if message.contains("geometry")));
    let (WgpuError::InvalidPlan { message: a }, WgpuError::InvalidPlan { message: b }) =
        (first, second)
    else {
        panic!("wrong rejection")
    };
    assert_eq!(buffers.inverse_admitted, Some(false));
    assert!(a.contains("overlap-add"));
    assert_eq!(a, b);
    assert_eq!(buffers.fwd_output(), input);
    assert!(buffers.inv_output().iter().all(|&x| x == 0.0));
    assert_eq!(cost.bytes_allocated, b.capacity());
    assert_eq!(cost.deallocations, 0);
}
