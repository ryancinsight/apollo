//! Apollo's WGPU dense complex FFT planning and dispatch.

mod chirp;
mod dispatch;
mod kernel;
mod pipelines;
mod plan;
mod scalar;
mod seam;
mod sizing;
mod strategy;
mod twiddle;

pub use scalar::WgpuFftScalar;
pub use seam::{WgpuFftOps, WgpuPreparedFft};
pub use sizing::WgpuFftRequirements;

pub use super::fft::{
    plan_fft, plan_fft_axes, plan_fft_shape, FftDirection, FftLimit, FftOperands, FftOps, FftPlan,
    FftResource,
};

#[cfg(test)]
fn run_cases(cases: &[(&str, fn())]) {
    let failures: Vec<_> = cases
        .iter()
        .filter_map(|(name, case)| std::panic::catch_unwind(case).is_err().then_some(*name))
        .collect();
    assert!(
        failures.is_empty(),
        "FFT cases failed: {}",
        failures.join(", ")
    );
}
