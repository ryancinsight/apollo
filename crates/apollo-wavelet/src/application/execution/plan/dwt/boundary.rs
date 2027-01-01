use super::DwtPlan;
use crate::domain::contracts::error::{WaveletError, WaveletResult};

pub(crate) fn validate_dwt_output_shapes(
    plan: &DwtPlan,
    approximation_len: usize,
    details_len: usize,
) -> WaveletResult<()> {
    let expected_approximation_len = plan.len() >> plan.levels();
    let expected_details_len = plan.len() - expected_approximation_len;
    if approximation_len != expected_approximation_len || details_len != expected_details_len {
        return Err(WaveletError::CoefficientShapeMismatch);
    }
    Ok(())
}
