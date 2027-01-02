use super::boundary::{validate_cwt_output_shape, validate_dwt_output_shapes};
use super::{DwtLetoCoefficients, DwtPlan};
use crate::domain::contracts::error::{WaveletError, WaveletResult};
use crate::CwtPlan;
use apollo_fft::CpuElement;
use apollo_fft::{CpuStorage, PrecisionProfile, F16};
use leto::Array2;

impl DwtPlan {
    /// Execute a multilevel forward DWT for `f64`, `f32`, or mixed `F16` storage.
    ///
    /// The owner kernel remains the `f64` orthogonal filter bank. Typed paths
    /// convert represented input into owner arithmetic and quantize once when
    /// writing caller-owned approximation/detail buffers. `details` is one
    /// flat buffer, finest level first, in the halving shape `(len, levels)`
    /// fixes — the same layout [`crate::DwtCoefficients`] derives its level slices
    /// from, so no per-level heap row exists on this path.
    pub fn forward_typed_into<T: WaveletStorage>(
        &self,
        signal: &[T],
        approximation: &mut [T],
        details: &mut [T],
        profile: PrecisionProfile,
    ) -> WaveletResult<()> {
        T::forward_dwt_into(self, signal, approximation, details, profile)
    }

    /// Execute a multilevel forward DWT from typed Leto signal storage.
    pub fn forward_leto_typed<T: WaveletStorage>(
        &self,
        signal: leto::ArrayView1<'_, T>,
        profile: PrecisionProfile,
    ) -> WaveletResult<DwtLetoCoefficients<T>> {
        profile.ensure_matches(T::PROFILE, || WaveletError::PrecisionMismatch)?;
        self.forward_levels(signal)
    }

    /// Execute inverse multilevel DWT for `f64`, `f32`, or mixed `F16` storage.
    ///
    /// `details` is the same flat, finest-first buffer `forward_typed_into`
    /// writes.
    pub fn inverse_typed_into<T: WaveletStorage>(
        &self,
        approximation: &[T],
        details: &[T],
        output: &mut [T],
        profile: PrecisionProfile,
    ) -> WaveletResult<()> {
        T::inverse_dwt_into(self, approximation, details, output, profile)
    }

    /// Execute inverse multilevel DWT from typed Leto-backed coefficients.
    pub fn inverse_leto_typed<T: WaveletStorage>(
        &self,
        coefficients: &DwtLetoCoefficients<T>,
        profile: PrecisionProfile,
    ) -> WaveletResult<leto::Array<T, leto::MnemosyneStorage<T>, 1>> {
        profile.ensure_matches(T::PROFILE, || WaveletError::PrecisionMismatch)?;
        self.validate_levels(coefficients)?;
        f64::with_output_scratch(self.len(), |signal| {
            self.inverse_levels(coefficients, signal);
            Ok(leto::Array::from_mnemosyne_shape_fn([self.len()], |[i]| {
                T::from_cpu(signal[i])
            }))
        })
    }
}

/// Real storage accepted by typed wavelet paths.
pub trait WaveletStorage: CpuStorage {
    /// Execute typed forward DWT into caller-owned buffers. `details` is one
    /// flat, finest-level-first buffer of length `plan.len() - (plan.len()
    /// >> plan.levels())`.
    fn forward_dwt_into(
        plan: &DwtPlan,
        signal: &[Self],
        approximation: &mut [Self],
        details: &mut [Self],
        profile: PrecisionProfile,
    ) -> WaveletResult<()> {
        profile.ensure_matches(Self::PROFILE, || WaveletError::PrecisionMismatch)?;
        validate_dwt_output_shapes(plan, approximation.len(), details.len())?;
        if signal.len() != plan.len() {
            return Err(WaveletError::LengthMismatch);
        }
        plan.forward_flat(signal, approximation, details);
        Ok(())
    }

    /// Execute typed inverse DWT into a caller-owned signal buffer. `details`
    /// is the same flat, finest-level-first buffer `forward_dwt_into` writes.
    fn inverse_dwt_into(
        plan: &DwtPlan,
        approximation: &[Self],
        details: &[Self],
        output: &mut [Self],
        profile: PrecisionProfile,
    ) -> WaveletResult<()> {
        profile.ensure_matches(Self::PROFILE, || WaveletError::PrecisionMismatch)?;
        validate_dwt_output_shapes(plan, approximation.len(), details.len())?;
        if output.len() != plan.len() {
            return Err(WaveletError::LengthMismatch);
        }
        f64::with_output_scratch(plan.len(), |signal| {
            plan.inverse_flat(approximation, details, signal);
            for (slot, &value) in output.iter_mut().zip(signal.iter()) {
                *slot = Self::from_cpu(value);
            }
        });
        Ok(())
    }

    /// Execute typed CWT into caller-owned storage.
    fn transform_cwt_into(
        plan: &CwtPlan,
        signal: &[Self],
        output: &mut Array2<Self>,
        profile: PrecisionProfile,
    ) -> WaveletResult<()> {
        profile.ensure_matches(Self::PROFILE, || WaveletError::PrecisionMismatch)?;
        validate_cwt_output_shape(plan, output)?;
        if signal.len() != plan.len() {
            return Err(WaveletError::LengthMismatch);
        }
        let signal64: Vec<f64> = signal.iter().copied().map(CpuStorage::to_cpu).collect();
        let coefficients = plan.transform(&signal64)?;
        for (slot, value) in output
            .as_slice_mut()
            .expect("contiguous output")
            .iter_mut()
            .zip(coefficients.values().iter().copied())
        {
            *slot = Self::from_cpu(value);
        }
        Ok(())
    }
}

impl WaveletStorage for f64 {
    fn inverse_dwt_into(
        plan: &DwtPlan,
        approximation: &[Self],
        details: &[Self],
        output: &mut [Self],
        profile: PrecisionProfile,
    ) -> WaveletResult<()> {
        profile.ensure_matches(Self::PROFILE, || WaveletError::PrecisionMismatch)?;
        validate_dwt_output_shapes(plan, approximation.len(), details.len())?;
        if output.len() != plan.len() {
            return Err(WaveletError::LengthMismatch);
        }
        plan.inverse_flat(approximation, details, output);
        Ok(())
    }

    fn transform_cwt_into(
        plan: &CwtPlan,
        signal: &[Self],
        output: &mut Array2<Self>,
        profile: PrecisionProfile,
    ) -> WaveletResult<()> {
        profile.ensure_matches(Self::PROFILE, || WaveletError::PrecisionMismatch)?;
        validate_cwt_output_shape(plan, output)?;
        if signal.len() != plan.len() {
            return Err(WaveletError::LengthMismatch);
        }
        let coefficients = plan.transform(signal)?;
        output.assign(&coefficients.values().view());
        Ok(())
    }
}

impl WaveletStorage for f32 {}

impl WaveletStorage for F16 {}
