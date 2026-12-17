//! Reusable Mellin plan metadata surface.

use crate::domain::contracts::error::{MellinError, MellinResult};
use crate::domain::metadata::scale::MellinScaleConfig;
use crate::infrastructure::kernel::resample::{
    calculate_log_resample, log_frequency_spectrum, mellin_moment,
};
use apollo_fft::{CpuStorage, PrecisionProfile, F16};
use eunomia::Complex64;
/// Dense Mellin log-frequency spectrum.
#[derive(Debug, Clone, PartialEq)]
pub struct MellinSpectrum {
    values: Vec<Complex64>,
}

impl MellinSpectrum {
    /// Create spectrum storage from computed values.
    #[must_use]
    pub fn new(values: Vec<Complex64>) -> Self {
        Self { values }
    }

    /// Borrow spectrum coefficients.
    #[must_use]
    pub fn values(&self) -> &[Complex64] {
        &self.values
    }

    /// Return coefficient count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Return true when no coefficients are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// Reusable Mellin transform plan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MellinPlan {
    config: MellinScaleConfig,
}

impl MellinPlan {
    /// Create a validated Mellin transform plan.
    pub fn new(samples: usize, scales: crate::ScaleInterval) -> MellinResult<Self> {
        Ok(Self {
            config: MellinScaleConfig::new(samples, scales)?,
        })
    }

    /// Return the validated scale configuration.
    #[must_use]
    pub const fn config(self) -> MellinScaleConfig {
        self.config
    }

    /// Resample an input signal onto this plan's logarithmic scale grid.
    pub fn forward_resample(
        &self,
        signal: &[f64],
        signal_domain: crate::ScaleInterval,
        output: &mut [f64],
    ) -> MellinResult<()> {
        let signal_min = signal_domain.min_base();
        let signal_max = signal_domain.max_base();
        validate_signal_domain(signal, signal_min, signal_max)?;
        validate_output_len(output.len(), self.config.samples())?;

        calculate_log_resample(
            signal,
            signal_min,
            signal_max,
            output,
            self.config.min_scale_base(),
            self.config.max_scale_base(),
        );

        Ok(())
    }

    /// Resample a Leto 1D view onto this plan's logarithmic scale grid.
    ///
    /// C-contiguous views borrow directly; strided views copy once into
    /// logical order before reusing the canonical slice resampling path.
    pub fn forward_resample_leto(
        &self,
        signal: leto::ArrayView1<'_, f64>,
        signal_domain: crate::ScaleInterval,
    ) -> MellinResult<leto::Array<f64, leto::MnemosyneStorage<f64>, 1>> {
        let signal = apollo_leto_interop::view_cow(&signal);
        let mut output = vec![0.0; self.config.samples()];
        self.forward_resample(&signal, signal_domain, &mut output)?;
        apollo_leto_interop::try_array1_from_slice(&output).ok_or(MellinError::LengthMismatch)
    }

    /// Resample typed input onto the logarithmic scale grid into caller-owned storage.
    ///
    /// The owner implementation remains the `f64` log-resampling kernel.
    /// Lower storage profiles convert input once into `f64` and quantize once
    /// when writing the caller-owned output.
    pub fn forward_resample_typed_into<T: MellinStorage>(
        &self,
        signal: &[T],
        signal_domain: crate::ScaleInterval,
        output: &mut [T],
        profile: PrecisionProfile,
    ) -> MellinResult<()> {
        T::forward_resample_into(self, signal, signal_domain, output, profile)
    }

    /// Resample typed Leto input onto this plan's logarithmic scale grid.
    pub fn forward_resample_leto_typed<T: MellinStorage>(
        &self,
        signal: leto::ArrayView1<'_, T>,
        signal_domain: crate::ScaleInterval,
        profile: PrecisionProfile,
    ) -> MellinResult<leto::Array<T, leto::MnemosyneStorage<T>, 1>> {
        let signal = apollo_leto_interop::view_cow(&signal);
        let mut output = vec![T::from_cpu(0.0); self.config.samples()];
        self.forward_resample_typed_into(&signal, signal_domain, &mut output, profile)?;
        apollo_leto_interop::try_array1_from_slice(&output).ok_or(MellinError::LengthMismatch)
    }

    /// Evaluate the real Mellin moment `M(s) = int f(r) r^(s-1) dr`.
    pub fn moment(
        &self,
        signal: &[f64],
        signal_domain: crate::ScaleInterval,
        exponent: crate::MellinExponent,
    ) -> MellinResult<f64> {
        let signal_min = signal_domain.min_base();
        let signal_max = signal_domain.max_base();
        let exponent = exponent.base();
        validate_signal_domain(signal, signal_min, signal_max)?;
        if !exponent.is_finite() {
            return Err(MellinError::InvalidExponent);
        }
        Ok(mellin_moment(signal, signal_min, signal_max, exponent))
    }

    /// Evaluate a real Mellin moment from a Leto 1D view.
    pub fn moment_leto(
        &self,
        signal: leto::ArrayView1<'_, f64>,
        signal_domain: crate::ScaleInterval,
        exponent: crate::MellinExponent,
    ) -> MellinResult<f64> {
        let signal = apollo_leto_interop::view_cow(&signal);
        self.moment(&signal, signal_domain, exponent)
    }

    /// Evaluate the real Mellin moment for typed input storage.
    pub fn moment_typed<T: MellinStorage>(
        &self,
        signal: &[T],
        signal_domain: crate::ScaleInterval,
        exponent: crate::MellinExponent,
        profile: PrecisionProfile,
    ) -> MellinResult<f64> {
        T::moment(self, signal, signal_domain, exponent, profile)
    }

    /// Evaluate a real Mellin moment from typed Leto input storage.
    pub fn moment_leto_typed<T: MellinStorage>(
        &self,
        signal: leto::ArrayView1<'_, T>,
        signal_domain: crate::ScaleInterval,
        exponent: crate::MellinExponent,
        profile: PrecisionProfile,
    ) -> MellinResult<f64> {
        let signal = apollo_leto_interop::view_cow(&signal);
        self.moment_typed(&signal, signal_domain, exponent, profile)
    }

    /// Compute the direct log-frequency Mellin spectrum over this plan's scale grid.
    pub fn forward_spectrum(
        &self,
        signal: &[f64],
        signal_domain: crate::ScaleInterval,
    ) -> MellinResult<MellinSpectrum> {
        let mut log_samples = vec![0.0; self.config.samples()];
        self.forward_resample(signal, signal_domain, &mut log_samples)?;
        Ok(MellinSpectrum::new(log_frequency_spectrum(
            &log_samples,
            self.config.min_scale_base().ln(),
            self.config.max_scale_base().ln(),
        )))
    }

    /// Compute the direct log-frequency Mellin spectrum from a Leto 1D view.
    pub fn forward_spectrum_leto(
        &self,
        signal: leto::ArrayView1<'_, f64>,
        signal_domain: crate::ScaleInterval,
    ) -> MellinResult<leto::Array<Complex64, leto::MnemosyneStorage<Complex64>, 1>> {
        let signal = apollo_leto_interop::view_cow(&signal);
        let spectrum = self.forward_spectrum(&signal, signal_domain)?;
        apollo_leto_interop::try_array1_from_slice(spectrum.values())
            .ok_or(MellinError::LengthMismatch)
    }

    /// Compute the direct log-frequency Mellin spectrum for typed input storage.
    pub fn forward_spectrum_typed<T: MellinStorage>(
        &self,
        signal: &[T],
        signal_domain: crate::ScaleInterval,
        profile: PrecisionProfile,
    ) -> MellinResult<MellinSpectrum> {
        T::forward_spectrum(self, signal, signal_domain, profile)
    }

    /// Compute the direct log-frequency Mellin spectrum from typed Leto input storage.
    pub fn forward_spectrum_leto_typed<T: MellinStorage>(
        &self,
        signal: leto::ArrayView1<'_, T>,
        signal_domain: crate::ScaleInterval,
        profile: PrecisionProfile,
    ) -> MellinResult<leto::Array<Complex64, leto::MnemosyneStorage<Complex64>, 1>> {
        let signal = apollo_leto_interop::view_cow(&signal);
        let spectrum = self.forward_spectrum_typed(&signal, signal_domain, profile)?;
        apollo_leto_interop::try_array1_from_slice(spectrum.values())
            .ok_or(MellinError::LengthMismatch)
    }

    /// Recover the time-domain signal from a log-frequency Mellin spectrum.
    ///
    /// # Mathematical contract
    ///
    /// The forward spectrum computes `F[k] = du · DFT{g}[k]` where
    /// `g[n] = f(exp(u_n))` and `u_n = ln(min_scale) + n·du`.
    /// The inverse applies `g[n] = (1/(N·du)) · Σ_k F[k] exp(2πi·kn/N)` then
    /// linearly resamples the log-domain result back onto
    /// `[output_min, output_max]` at `output.len()` equally spaced points.
    ///
    /// # Errors
    ///
    /// Returns `MellinError::SpectrumLengthMismatch` when `spectrum.len()`
    /// differs from `self.config.samples()`.  Returns
    /// `MellinError::InvalidSignalBound` when `output_min` or `output_max`
    /// are not finite and positive, or `MellinError::InvalidSignalOrder` when
    /// `output_min >= output_max`.
    pub fn inverse_spectrum(
        &self,
        spectrum: &MellinSpectrum,
        output_domain: crate::ScaleInterval,
        output: &mut [f64],
    ) -> MellinResult<()> {
        let output_min = output_domain.min_base();
        let output_max = output_domain.max_base();
        if spectrum.len() != self.config.samples() {
            return Err(MellinError::SpectrumLengthMismatch);
        }
        if output.is_empty() {
            return Err(MellinError::EmptySignal);
        }

        let log_min = self.config.min_scale_base().ln();
        let log_max = self.config.max_scale_base().ln();

        let log_samples = crate::infrastructure::kernel::resample::inverse_log_frequency_spectrum(
            spectrum.values(),
            log_min,
            log_max,
        );

        crate::infrastructure::kernel::resample::exp_resample(
            &log_samples,
            log_min,
            log_max,
            output,
            output_min,
            output_max,
        );

        Ok(())
    }

    /// Recover an output signal from a Mellin spectrum into a Mnemosyne-backed Leto array.
    pub fn inverse_spectrum_leto(
        &self,
        spectrum: &MellinSpectrum,
        output_domain: crate::ScaleInterval,
        output_len: usize,
    ) -> MellinResult<leto::Array<f64, leto::MnemosyneStorage<f64>, 1>> {
        let mut output = vec![0.0; output_len];
        self.inverse_spectrum(spectrum, output_domain, &mut output)?;
        apollo_leto_interop::try_array1_from_slice(&output).ok_or(MellinError::LengthMismatch)
    }

    /// Recover an output signal from a Leto spectrum view.
    pub fn inverse_spectrum_from_leto(
        &self,
        spectrum: leto::ArrayView1<'_, Complex64>,
        output_domain: crate::ScaleInterval,
        output_len: usize,
    ) -> MellinResult<leto::Array<f64, leto::MnemosyneStorage<f64>, 1>> {
        let spectrum = apollo_leto_interop::view_cow(&spectrum);
        self.inverse_spectrum_leto(
            &MellinSpectrum::new(spectrum.into_owned()),
            output_domain,
            output_len,
        )
    }
}

/// Real storage accepted by typed Mellin input and log-resample output paths.
pub trait MellinStorage: CpuStorage {
    /// Resample typed input into caller-owned typed output.
    fn forward_resample_into(
        plan: &MellinPlan,
        signal: &[Self],
        signal_domain: crate::ScaleInterval,
        output: &mut [Self],
        profile: PrecisionProfile,
    ) -> MellinResult<()> {
        let signal_min = signal_domain.min_base();
        let signal_max = signal_domain.max_base();
        profile.ensure_matches(Self::PROFILE, || MellinError::PrecisionMismatch)?;
        validate_signal_domain_typed(signal, signal_min, signal_max)?;
        validate_output_len(output.len(), plan.config.samples())?;
        let input64: Vec<f64> = signal.iter().copied().map(CpuStorage::to_cpu).collect();
        let mut output64 = vec![0.0_f64; plan.config.samples()];
        plan.forward_resample(&input64, signal_domain, &mut output64)?;
        for (slot, value) in output.iter_mut().zip(output64.into_iter()) {
            *slot = Self::from_cpu(value);
        }
        Ok(())
    }

    /// Evaluate a real Mellin moment from typed input storage.
    fn moment(
        plan: &MellinPlan,
        signal: &[Self],
        signal_domain: crate::ScaleInterval,
        exponent: crate::MellinExponent,
        profile: PrecisionProfile,
    ) -> MellinResult<f64> {
        profile.ensure_matches(Self::PROFILE, || MellinError::PrecisionMismatch)?;
        let signal_min = signal_domain.min_base();
        let signal_max = signal_domain.max_base();
        validate_signal_domain_typed(signal, signal_min, signal_max)?;
        let input64: Vec<f64> = signal.iter().copied().map(CpuStorage::to_cpu).collect();
        plan.moment(&input64, signal_domain, exponent)
    }

    /// Compute a log-frequency Mellin spectrum from typed input storage.
    fn forward_spectrum(
        plan: &MellinPlan,
        signal: &[Self],
        signal_domain: crate::ScaleInterval,
        profile: PrecisionProfile,
    ) -> MellinResult<MellinSpectrum> {
        let signal_min = signal_domain.min_base();
        let signal_max = signal_domain.max_base();
        profile.ensure_matches(Self::PROFILE, || MellinError::PrecisionMismatch)?;
        validate_signal_domain_typed(signal, signal_min, signal_max)?;
        let input64: Vec<f64> = signal.iter().copied().map(CpuStorage::to_cpu).collect();
        plan.forward_spectrum(&input64, signal_domain)
    }
}

impl MellinStorage for f64 {
    fn forward_resample_into(
        plan: &MellinPlan,
        signal: &[Self],
        signal_domain: crate::ScaleInterval,
        output: &mut [Self],
        profile: PrecisionProfile,
    ) -> MellinResult<()> {
        profile.ensure_matches(Self::PROFILE, || MellinError::PrecisionMismatch)?;
        plan.forward_resample(signal, signal_domain, output)
    }

    fn moment(
        plan: &MellinPlan,
        signal: &[Self],
        signal_domain: crate::ScaleInterval,
        exponent: crate::MellinExponent,
        profile: PrecisionProfile,
    ) -> MellinResult<f64> {
        profile.ensure_matches(Self::PROFILE, || MellinError::PrecisionMismatch)?;
        plan.moment(signal, signal_domain, exponent)
    }

    fn forward_spectrum(
        plan: &MellinPlan,
        signal: &[Self],
        signal_domain: crate::ScaleInterval,
        profile: PrecisionProfile,
    ) -> MellinResult<MellinSpectrum> {
        profile.ensure_matches(Self::PROFILE, || MellinError::PrecisionMismatch)?;
        plan.forward_spectrum(signal, signal_domain)
    }
}

impl MellinStorage for f32 {}

impl MellinStorage for F16 {}

mod gpu_storage_sealed {
    pub trait Sealed {}

    impl Sealed for f32 {}
    impl Sealed for apollo_fft::F16 {}
}

/// Input storage admitted by the concrete `f32` Mellin accelerator.
///
/// Native [`f32`] input is borrowed through the host boundary. `F16` input is
/// explicitly converted into a reusable `f32` workspace. [`f64`] is excluded
/// so a high-accuracy CPU input cannot silently narrow before dispatch.
///
/// ```compile_fail
/// use apollo_mellin::MellinGpuStorage;
///
/// fn require_gpu_storage<T: MellinGpuStorage>() {}
/// require_gpu_storage::<f64>();
/// ```
pub trait MellinGpuStorage: MellinStorage + gpu_storage_sealed::Sealed {
    /// Convert host input into the concrete accelerator representation.
    fn to_gpu(self) -> f32;

    /// Borrow native concrete storage when no host conversion is required.
    fn as_gpu_slice(values: &[Self]) -> Option<&[f32]>;
}

impl MellinGpuStorage for f32 {
    fn to_gpu(self) -> f32 {
        self
    }

    fn as_gpu_slice(values: &[Self]) -> Option<&[f32]> {
        Some(values)
    }
}

impl MellinGpuStorage for F16 {
    fn to_gpu(self) -> f32 {
        self.to_f32()
    }

    fn as_gpu_slice(_: &[Self]) -> Option<&[f32]> {
        None
    }
}

fn validate_output_len(actual: usize, expected: usize) -> MellinResult<()> {
    if actual != expected {
        return Err(MellinError::LengthMismatch);
    }
    Ok(())
}

fn validate_signal_domain(signal: &[f64], signal_min: f64, signal_max: f64) -> MellinResult<()> {
    if signal.is_empty() {
        return Err(MellinError::EmptySignal);
    }
    if !signal_min.is_finite() || !signal_max.is_finite() || signal_min <= 0.0 || signal_max <= 0.0
    {
        return Err(MellinError::InvalidSignalBound);
    }
    if signal_min >= signal_max {
        return Err(MellinError::InvalidSignalOrder);
    }
    Ok(())
}

fn validate_signal_domain_typed<T>(
    signal: &[T],
    signal_min: f64,
    signal_max: f64,
) -> MellinResult<()> {
    if signal.is_empty() {
        return Err(MellinError::EmptySignal);
    }
    if !signal_min.is_finite() || !signal_max.is_finite() || signal_min <= 0.0 || signal_max <= 0.0
    {
        return Err(MellinError::InvalidSignalBound);
    }
    if signal_min >= signal_max {
        return Err(MellinError::InvalidSignalOrder);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use eunomia::assert_abs_diff_eq;

    #[test]
    fn typed_paths_support_f64_f32_and_mixed_f16_storage() {
        let plan = MellinPlan::new(
            5,
            crate::ScaleInterval::new(1.0, 4.0).expect("valid scale interval"),
        )
        .expect("plan");
        let signal64 = [1.0_f64, 1.5, 2.25, 3.0, 4.0];
        let mut expected = [0.0_f64; 5];
        plan.forward_resample(
            &signal64,
            crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
            &mut expected,
        )
        .expect("resample");

        let mut out64 = [0.0_f64; 5];
        plan.forward_resample_typed_into(
            &signal64,
            crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
            &mut out64,
            PrecisionProfile::HIGH_ACCURACY_F64,
        )
        .expect("typed f64 resample");
        for (actual, expected) in out64.iter().zip(expected.iter()) {
            assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
        }

        let signal32 = signal64.map(|value| value as f32);
        let represented32: Vec<f64> = signal32.iter().map(|value| f64::from(*value)).collect();
        let mut expected32 = [0.0_f64; 5];
        plan.forward_resample(
            &represented32,
            crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
            &mut expected32,
        )
        .expect("represented f32 resample");
        let mut out32 = [0.0_f32; 5];
        plan.forward_resample_typed_into(
            &signal32,
            crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
            &mut out32,
            PrecisionProfile::LOW_PRECISION_F32,
        )
        .expect("typed f32 resample");
        for (actual, expected) in out32.iter().zip(expected32.iter()) {
            assert!((f64::from(*actual) - *expected).abs() < 1.0e-5);
        }

        let signal16 = signal64.map(|value| F16::from_f32(value as f32));
        let represented16: Vec<f64> = signal16
            .iter()
            .map(|value| f64::from(value.to_f32()))
            .collect();
        let mut expected16 = [0.0_f64; 5];
        plan.forward_resample(
            &represented16,
            crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
            &mut expected16,
        )
        .expect("represented F16 resample");
        let mut out16 = [F16::from_f32(0.0); 5];
        plan.forward_resample_typed_into(
            &signal16,
            crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
            &mut out16,
            PrecisionProfile::MIXED_PRECISION_F16_F32,
        )
        .expect("typed F16 resample");
        for (actual, expected) in out16.iter().zip(expected16.iter()) {
            let quantization_bound = expected.abs() * 2.0_f64.powi(-10) + 2.0_f64.powi(-14);
            assert!((f64::from(actual.to_f32()) - *expected).abs() <= quantization_bound);
        }
    }

    #[test]
    fn typed_moment_and_spectrum_match_represented_owner_paths() {
        let plan = MellinPlan::new(
            8,
            crate::ScaleInterval::new(1.0, 4.0).expect("valid scale interval"),
        )
        .expect("plan");
        let signal32 = [2.0_f32; 65];
        let represented: Vec<f64> = signal32.iter().map(|value| f64::from(*value)).collect();
        let expected_moment = plan
            .moment(
                &represented,
                crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
                crate::MellinExponent::new(1.0).expect("exponent"),
            )
            .expect("moment");
        let actual_moment = plan
            .moment_typed(
                &signal32,
                crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
                crate::MellinExponent::new(1.0).expect("exponent"),
                PrecisionProfile::LOW_PRECISION_F32,
            )
            .expect("typed moment");
        assert_abs_diff_eq!(actual_moment, expected_moment, epsilon = 1.0e-12);

        let expected_spectrum = plan
            .forward_spectrum(
                &represented,
                crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
            )
            .expect("spectrum");
        let actual_spectrum = plan
            .forward_spectrum_typed(
                &signal32,
                crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
                PrecisionProfile::LOW_PRECISION_F32,
            )
            .expect("typed spectrum");
        for (actual, expected) in actual_spectrum
            .values()
            .iter()
            .zip(expected_spectrum.values().iter())
        {
            assert_abs_diff_eq!(actual.re, expected.re, epsilon = 1.0e-12);
            assert_abs_diff_eq!(actual.im, expected.im, epsilon = 1.0e-12);
        }
    }

    #[test]
    fn typed_path_rejects_profile_storage_mismatch() {
        let plan = MellinPlan::new(
            4,
            crate::ScaleInterval::new(1.0, 2.0).expect("valid scale interval"),
        )
        .expect("plan");
        let signal = [1.0_f32, 2.0, 3.0, 4.0];
        let mut output = [0.0_f32; 4];
        assert!(matches!(
            plan.forward_resample_typed_into(
                &signal,
                crate::ScaleInterval::new(1.0, 2.0).expect("scale"),
                &mut output,
                PrecisionProfile::HIGH_ACCURACY_F64
            ),
            Err(MellinError::PrecisionMismatch)
        ));
    }

    #[test]
    fn leto_resample_matches_slice_reference() {
        let plan = MellinPlan::new(
            5,
            crate::ScaleInterval::new(1.0, 4.0).expect("valid scale interval"),
        )
        .expect("plan");
        let signal = vec![1.0_f64, 1.5, 2.25, 3.0, 4.0];
        let input = leto::Array1::from_shape_vec([5], signal.clone()).expect("leto input");
        let mut expected = vec![0.0; 5];
        plan.forward_resample(
            &signal,
            crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
            &mut expected,
        )
        .expect("slice resample");

        let actual = plan
            .forward_resample_leto(
                input.view(),
                crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
            )
            .expect("leto resample");
        let actual = actual.view();
        let actual = actual.as_slice().expect("contiguous leto output");

        for (actual, expected) in actual.iter().zip(expected.iter()) {
            assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
        }
    }

    #[test]
    fn leto_strided_resample_matches_slice_reference() {
        let plan = MellinPlan::new(
            5,
            crate::ScaleInterval::new(1.0, 4.0).expect("valid scale interval"),
        )
        .expect("plan");
        let backing = vec![1.0_f64, 99.0, 1.5, 99.0, 2.25, 99.0, 3.0, 99.0, 4.0, 99.0];
        let input = leto::Array1::from_shape_vec([10], backing).expect("leto input");
        let strided = input.view().slice(&[(0, 10, 2)]).expect("strided view");
        let signal = [1.0_f64, 1.5, 2.25, 3.0, 4.0];
        let mut expected = vec![0.0; 5];
        plan.forward_resample(
            &signal,
            crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
            &mut expected,
        )
        .expect("slice resample");

        let actual = plan
            .forward_resample_leto(strided, crate::ScaleInterval::new(1.0, 4.0).expect("scale"))
            .expect("leto resample");
        let actual = actual.view();
        let actual = actual.as_slice().expect("contiguous leto output");

        for (actual, expected) in actual.iter().zip(expected.iter()) {
            assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
        }
    }

    #[test]
    fn leto_typed_resample_matches_typed_slice_reference() {
        let plan = MellinPlan::new(
            5,
            crate::ScaleInterval::new(1.0, 4.0).expect("valid scale interval"),
        )
        .expect("plan");
        let signal = vec![1.0_f32, 1.5, 2.25, 3.0, 4.0];
        let input = leto::Array1::from_shape_vec([5], signal.clone()).expect("leto input");
        let mut expected = vec![0.0_f32; 5];
        plan.forward_resample_typed_into(
            &signal,
            crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
            &mut expected,
            PrecisionProfile::LOW_PRECISION_F32,
        )
        .expect("typed slice resample");

        let actual = plan
            .forward_resample_leto_typed(
                input.view(),
                crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
                PrecisionProfile::LOW_PRECISION_F32,
            )
            .expect("typed leto resample");
        let actual = actual.view();
        let actual = actual.as_slice().expect("contiguous leto output");

        for (actual, expected) in actual.iter().zip(expected.iter()) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn leto_moment_and_spectrum_match_slice_reference() {
        let plan = MellinPlan::new(
            8,
            crate::ScaleInterval::new(1.0, 4.0).expect("valid scale interval"),
        )
        .expect("plan");
        let signal = vec![2.0_f64; 65];
        let input = leto::Array1::from_shape_vec([65], signal.clone()).expect("leto input");
        let expected_moment = plan
            .moment(
                &signal,
                crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
                crate::MellinExponent::new(1.0).expect("exponent"),
            )
            .expect("moment");
        let actual_moment = plan
            .moment_leto(
                input.view(),
                crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
                crate::MellinExponent::new(1.0).expect("exponent"),
            )
            .expect("leto moment");
        assert_abs_diff_eq!(actual_moment, expected_moment, epsilon = 1.0e-12);

        let expected_spectrum = plan
            .forward_spectrum(&signal, crate::ScaleInterval::new(1.0, 4.0).expect("scale"))
            .expect("spectrum");
        let actual_spectrum = plan
            .forward_spectrum_leto(
                input.view(),
                crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
            )
            .expect("leto spectrum");
        let actual_spectrum = actual_spectrum.view();
        let actual_spectrum = actual_spectrum.as_slice().expect("contiguous spectrum");

        for (actual, expected) in actual_spectrum
            .iter()
            .zip(expected_spectrum.values().iter())
        {
            assert_abs_diff_eq!(actual.re, expected.re, epsilon = 1.0e-12);
            assert_abs_diff_eq!(actual.im, expected.im, epsilon = 1.0e-12);
        }
    }

    #[test]
    fn leto_inverse_spectrum_matches_slice_reference() {
        let plan = MellinPlan::new(
            8,
            crate::ScaleInterval::new(1.0, 4.0).expect("valid scale interval"),
        )
        .expect("plan");
        let signal = vec![2.0_f64; 65];
        let spectrum = plan
            .forward_spectrum(&signal, crate::ScaleInterval::new(1.0, 4.0).expect("scale"))
            .expect("spectrum");
        let mut expected = vec![0.0; 65];
        plan.inverse_spectrum(
            &spectrum,
            crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
            &mut expected,
        )
        .expect("slice inverse");

        let actual = plan
            .inverse_spectrum_leto(
                &spectrum,
                crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
                65,
            )
            .expect("leto inverse");
        let actual = actual.view();
        let actual = actual.as_slice().expect("contiguous inverse");

        for (actual, expected) in actual.iter().zip(expected.iter()) {
            assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
        }

        let spectrum_array =
            leto::Array1::from_shape_vec([spectrum.len()], spectrum.values().to_vec())
                .expect("leto spectrum");
        let from_leto = plan
            .inverse_spectrum_from_leto(
                spectrum_array.view(),
                crate::ScaleInterval::new(1.0, 4.0).expect("scale"),
                65,
            )
            .expect("leto spectrum inverse");
        let from_leto = from_leto.view();
        let from_leto = from_leto.as_slice().expect("contiguous inverse");
        for (actual, expected) in from_leto.iter().zip(expected.iter()) {
            assert_abs_diff_eq!(actual, expected, epsilon = 1.0e-12);
        }
    }
}
