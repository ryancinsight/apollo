//! One prepared signal per call. Dense rows are independent Moirai tasks.
//! A checked Leto iterator streams non-dense destinations in logical order.
use super::{CwtPlan, WaveletError, WaveletResult};
use crate::infrastructure::kernel::continuous::{
    coefficient,
    convolution::{with_spectrum, write_row, FFT_CWT_LEN_THRESHOLD},
};
use apollo_fft::{Complex64, CpuStorage};
use leto::Array2;

enum Signal<'a> {
    Direct(&'a [f64]),
    Spectrum(&'a [Complex64]),
}

impl CwtPlan {
    fn prepared<T: CpuStorage>(
        &self,
        input: impl Iterator<Item = T>,
        run: impl FnOnce(Signal<'_>),
    ) {
        if self.len < FFT_CWT_LEN_THRESHOLD {
            let mut samples = [0.0; FFT_CWT_LEN_THRESHOLD - 1];
            for (slot, sample) in samples.iter_mut().zip(input) {
                *slot = sample.to_cpu();
            }
            run(Signal::Direct(&samples[..self.len]));
        } else {
            with_spectrum(self.len, input, |bins| run(Signal::Spectrum(bins)));
        }
    }

    fn row<'a, T: CpuStorage>(
        &self,
        signal: &Signal<'_>,
        index: usize,
        output: impl Iterator<Item = &'a mut T>,
    ) {
        let scale = self.scales[index].value();
        match signal {
            Signal::Direct(samples) => {
                for (shift, slot) in output.enumerate() {
                    *slot = T::from_cpu(coefficient(samples, self.wavelet, scale, shift));
                }
            }
            Signal::Spectrum(bins) => write_row(bins, self.len, self.wavelet, scale, output),
        }
    }

    pub(super) fn dense<T: CpuStorage>(&self, input: impl Iterator<Item = T>, output: &mut [T]) {
        self.prepared(input, |signal| {
            moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
                output,
                self.len,
                |i, row| self.row(&signal, i, row.iter_mut()),
            );
        });
    }

    pub(crate) fn write_matrix<T: CpuStorage>(
        &self,
        input: &[T],
        output: &mut Array2<T>,
    ) -> WaveletResult<()> {
        if output.shape() != [self.scales.len(), self.len] {
            return Err(WaveletError::CoefficientShapeMismatch);
        }
        if input.len() != self.len {
            return Err(WaveletError::LengthMismatch);
        }
        if let Some(values) = output.as_slice_mut() {
            self.dense(input.iter().copied(), values);
        } else {
            // Validation precedes the first write. Each scale consumes exactly
            // N logical slots, so padding never becomes a sample.
            let mut slots = output
                .try_iter_mut()
                .map_err(|_| WaveletError::CoefficientShapeMismatch)?;
            self.prepared(input.iter().copied(), |signal| {
                for i in 0..self.scales.len() {
                    self.row(&signal, i, slots.by_ref().take(self.len));
                }
            });
        }
        Ok(())
    }
}
