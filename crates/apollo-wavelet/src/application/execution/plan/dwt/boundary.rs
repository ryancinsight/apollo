use super::DwtPlan;
use crate::domain::contracts::error::{WaveletError, WaveletResult};
use crate::CwtPlan;
use leto::Array2;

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

pub(crate) fn validate_cwt_output_shape<T>(
    plan: &CwtPlan,
    output: &Array2<T>,
) -> WaveletResult<()> {
    if output.shape()[0] == plan.scales().len() && output.shape()[1] == plan.len() {
        Ok(())
    } else {
        Err(WaveletError::CoefficientShapeMismatch)
    }
}
