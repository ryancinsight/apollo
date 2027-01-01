use super::{DwtLetoCoefficients, DwtPlan};
use crate::domain::contracts::error::{WaveletError, WaveletResult};
use crate::domain::spectrum::coefficients::{detail_level_bounds, DwtCoefficients};
use crate::infrastructure::kernel::discrete::synthesize;
use apollo_fft::{CpuElement, CpuStorage};

impl DwtPlan {
    /// Execute inverse multilevel DWT.
    pub fn inverse(&self, coefficients: &DwtCoefficients) -> WaveletResult<Vec<f64>> {
        if coefficients.len() != self.len() || coefficients.levels() != self.levels() {
            return Err(WaveletError::CoefficientShapeMismatch);
        }
        let mut output = vec![0.0; self.len()];
        self.inverse_flat(
            coefficients.approximation(),
            coefficients.details(),
            &mut output,
        );
        Ok(output)
    }

    /// Execute inverse multilevel DWT from Leto-backed coefficients.
    pub fn inverse_leto(
        &self,
        coefficients: &DwtLetoCoefficients<f64>,
    ) -> WaveletResult<leto::Array<f64, leto::MnemosyneStorage<f64>, 1>> {
        self.validate_levels(coefficients)?;
        let mut output = leto::Array::from_mnemosyne_shape_fn([self.len()], |_| 0.0);
        self.inverse_levels(
            coefficients,
            output
                .as_slice_mut()
                .ok_or(WaveletError::CoefficientShapeMismatch)?,
        );
        Ok(output)
    }

    pub(super) fn validate_levels<T>(&self, c: &DwtLetoCoefficients<T>) -> WaveletResult<()> {
        if c.len() != self.len() || c.levels() != self.levels() {
            return Err(WaveletError::CoefficientShapeMismatch);
        }
        if c.approximation().shape()[0] == 0 || c.details().iter().any(|d| d.shape()[0] == 0) {
            return Err(WaveletError::EmptySignal);
        }
        if c.details().len() != self.levels()
            || c.approximation().shape()[0] != self.len() >> self.levels()
            || c.details()
                .iter()
                .enumerate()
                .any(|(i, d)| d.shape()[0] != self.len() >> (i + 1))
        {
            return Err(WaveletError::CoefficientShapeMismatch);
        }
        Ok(())
    }

    pub(super) fn inverse_levels<T: CpuStorage>(
        &self,
        c: &DwtLetoCoefficients<T>,
        output: &mut [f64],
    ) {
        self.reconstruct(
            c.approximation().iter().copied().map(T::to_cpu),
            |i| c.details()[i].iter().copied().map(T::to_cpu),
            output,
        );
    }

    pub(super) fn inverse_flat<T: CpuStorage>(&self, a: &[T], d: &[T], output: &mut [f64]) {
        self.reconstruct(
            a.iter().copied().map(T::to_cpu),
            |i| {
                let (start, end) = detail_level_bounds(self.len(), i);
                d[start..end].iter().copied().map(T::to_cpu)
            },
            output,
        );
    }

    /// Reconstruct coarsest first. Level i produces N/2^i samples, so the
    /// largest nonfinal destination has N/2 slots. Starting in the caller
    /// buffer for odd depth leaves the final stage there for either parity.
    fn reconstruct<I: Iterator<Item = f64>>(
        &self,
        a: I,
        detail: impl Fn(usize) -> I,
        output: &mut [f64],
    ) {
        let first = self.levels() - 1;
        if first == 0 {
            synthesize(a.zip(detail(0)), self.wavelet(), output);
            return;
        }
        f64::with_input_scratch(self.len() / 2, |scratch| {
            let (mut current, mut next) = if first % 2 == 0 {
                (&mut *output, scratch)
            } else {
                (scratch, &mut *output)
            };
            let mut width = self.len() >> first;
            synthesize(a.zip(detail(first)), self.wavelet(), &mut current[..width]);
            for i in (0..first).rev() {
                synthesize(
                    current[..width].iter().copied().zip(detail(i)),
                    self.wavelet(),
                    &mut next[..2 * width],
                );
                width *= 2;
                std::mem::swap(&mut current, &mut next);
            }
        });
    }
}
