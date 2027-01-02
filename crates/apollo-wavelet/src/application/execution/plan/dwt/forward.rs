use super::{DwtLetoCoefficients, DwtPlan};
use crate::domain::contracts::error::{WaveletError, WaveletResult};
use crate::domain::spectrum::coefficients::DwtCoefficients;
use crate::infrastructure::kernel::discrete::analyze;
use apollo_fft::{CpuElement, CpuStorage};

impl DwtPlan {
    /// Execute a multilevel forward DWT.
    pub fn forward(&self, signal: &[f64]) -> WaveletResult<DwtCoefficients> {
        if signal.len() != self.len() {
            return Err(WaveletError::LengthMismatch);
        }
        let width = self.len() >> self.levels();
        let mut approximation = vec![0.0; width];
        let mut details = vec![0.0; self.len() - width];
        self.forward_flat(signal, &mut approximation, &mut details);
        DwtCoefficients::new(self.len(), self.levels(), approximation, details)
    }

    /// Borrow the Leto view in logical order and write Mnemosyne-backed bands.
    pub fn forward_leto(
        &self,
        signal: leto::ArrayView1<'_, f64>,
    ) -> WaveletResult<DwtLetoCoefficients<f64>> {
        self.forward_levels(signal)
    }

    pub(super) fn forward_levels<T: CpuStorage>(
        &self,
        signal: leto::ArrayView1<'_, T>,
    ) -> WaveletResult<DwtLetoCoefficients<T>> {
        if signal.shape()[0] == 0 {
            return Err(WaveletError::EmptySignal);
        }
        if signal.shape()[0] != self.len() {
            return Err(WaveletError::LengthMismatch);
        }
        let band =
            |width: usize| leto::Array::from_mnemosyne_shape_fn([width], |_| T::from_cpu(0.0));
        let mut approximation = band(self.len() >> self.levels());
        let mut details: Vec<_> = (1..=self.levels()).map(|i| band(self.len() >> i)).collect();
        let low = approximation.as_slice_mut().expect("new contiguous band");
        let rows = details
            .iter_mut()
            .map(|row| row.as_slice_mut().expect("new contiguous band"));
        if let Some(src) = signal.as_slice() {
            self.decompose(|i| src[i].to_cpu(), low, rows);
        } else {
            self.decompose(
                |i| {
                    signal
                        .get([i])
                        .expect("periodic index within validated view")
                        .to_cpu()
                },
                low,
                rows,
            );
        }
        Ok(DwtLetoCoefficients::new(
            self.len(),
            self.levels(),
            approximation,
            details,
        ))
    }

    pub(super) fn forward_flat<T: CpuStorage>(
        &self,
        signal: &[T],
        low: &mut [T],
        mut details: &mut [T],
    ) {
        let rows = (1..=self.levels()).map(|i| {
            details
                .split_off_mut(..self.len() >> i)
                .expect("validated telescoping detail lengths")
        });
        self.decompose(|i| signal[i].to_cpu(), low, rows);
    }

    /// Only nonfinal approximations need workspace. The two largest have
    /// lengths N/2 and N/4. Every subsequent destination is a smaller
    /// prefix of the other buffer. Quantize only the returned bands.
    fn decompose<'a, T: CpuStorage>(
        &self,
        input: impl Fn(usize) -> f64,
        low: &mut [T],
        mut rows: impl Iterator<Item = &'a mut [T]>,
    ) {
        let first = rows.next().expect("positive level count");
        if self.levels() == 1 {
            analyze(input, self.wavelet(), low, first);
            return;
        }
        let half = self.len() / 2;
        let second = if self.levels() > 2 { half / 2 } else { 0 };
        f64::with_scratch(half, second, |a, b| {
            analyze(input, self.wavelet(), a, first);
            let (mut current, mut next) = (a, b);
            for row in rows {
                let width = row.len();
                let read = |i| current[i];
                if width == low.len() {
                    analyze(read, self.wavelet(), low, row);
                    return;
                }
                analyze(read, self.wavelet(), &mut next[..width], row);
                std::mem::swap(&mut current, &mut next);
            }
        });
    }
}
