//! Calling-thread allocation accounting and test tracing.
use mnemosyne::counting::CountingAllocator;
use std::alloc::System;

#[global_allocator]
static HOST: CountingAllocator<System> = CountingAllocator::new(System);

pub(super) fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}
