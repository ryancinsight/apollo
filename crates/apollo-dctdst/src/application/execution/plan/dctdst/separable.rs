//! Shared 2D and 3D separable DCT/DST execution helpers (#884).

use super::DctDstPlan;
use crate::domain::contracts::error::{DctDstError, DctDstResult};
use leto::{Array, ArrayView2, ArrayView3, MnemosyneStorage, Storage, StorageMut};
use mnemosyne::scratch::ScratchPool;

thread_local! {
    static SEPARABLE_STAGE_SCRATCH: ScratchPool<f64> = const { ScratchPool::new() };
    static SEPARABLE_LINE_IN_SCRATCH: ScratchPool<f64> = const { ScratchPool::new() };
    static SEPARABLE_LINE_OUT_SCRATCH: ScratchPool<f64> = const { ScratchPool::new() };
}

/// Direction of a separable 1D-per-axis transform pass.
#[derive(Clone, Copy)]
pub(crate) enum TransformDirection {
    Forward,
    Inverse,
}

impl TransformDirection {
    #[inline]
    fn apply(self, plan: &DctDstPlan, input: &[f64], output: &mut [f64]) -> DctDstResult<()> {
        match self {
            Self::Forward => plan.forward_into(input, output),
            Self::Inverse => plan.inverse_into(input, output),
        }
    }
}

/// Release this module's thread-local 2D/3D separable scratch pools on the
/// calling thread.
pub(crate) fn release_separable_scratch() {
    SEPARABLE_STAGE_SCRATCH.with(|pool| pool.release());
    SEPARABLE_LINE_IN_SCRATCH.with(|pool| pool.release());
    SEPARABLE_LINE_OUT_SCRATCH.with(|pool| pool.release());
}

#[cfg(test)]
pub(crate) fn separable_scratch_capacities() -> (usize, usize, usize) {
    SEPARABLE_STAGE_SCRATCH.with(|stage| {
        SEPARABLE_LINE_IN_SCRATCH.with(|line_in| {
            SEPARABLE_LINE_OUT_SCRATCH
                .with(|line_out| (stage.capacity(), line_in.capacity(), line_out.capacity()))
        })
    })
}

fn with_line_scratch<R>(
    n: usize,
    f: impl FnOnce(&mut [f64], &mut [f64]) -> DctDstResult<R>,
) -> DctDstResult<R> {
    SEPARABLE_LINE_IN_SCRATCH.with(|in_pool| {
        in_pool.with_scratch(n, |line_in| {
            SEPARABLE_LINE_OUT_SCRATCH
                .with(|out_pool| out_pool.with_scratch(n, |line_out| f(line_in, line_out)))
        })
    })
}

fn with_3d_scratch<R>(
    stage_len: usize,
    n: usize,
    f: impl FnOnce(&mut [f64], &mut [f64], &mut [f64]) -> DctDstResult<R>,
) -> DctDstResult<R> {
    SEPARABLE_STAGE_SCRATCH.with(|stage_pool| {
        stage_pool.with_scratch(stage_len, |stage| {
            with_line_scratch(n, |line_in, line_out| f(stage, line_in, line_out))
        })
    })
}

impl DctDstPlan {
    pub(crate) fn transform_2d_leto(
        &self,
        input: ArrayView2<'_, f64>,
        dir: TransformDirection,
    ) -> DctDstResult<Array<f64, MnemosyneStorage<f64>, 2>> {
        let n = self.len();
        if input.shape() != [n, n] {
            return Err(DctDstError::LengthMismatch);
        }
        let mut output = Array::<f64, MnemosyneStorage<f64>, 2>::zeros_mnemosyne([n, n]);
        self.run_2d_with_reader(n, dir, input.as_slice(), |i, j| input[[i, j]], &mut output)?;
        Ok(output)
    }

    pub(crate) fn transform_2d_into<S: Storage<f64>, SO: StorageMut<f64>>(
        &self,
        input: &Array<f64, S, 2>,
        output: &mut Array<f64, SO, 2>,
        dir: TransformDirection,
    ) -> DctDstResult<()> {
        let n = self.len();
        if input.shape() != [n, n] || output.shape() != [n, n] {
            return Err(DctDstError::LengthMismatch);
        }
        self.run_2d_with_reader(n, dir, None, |i, j| input[[i, j]], output)
    }

    pub(crate) fn transform_3d_leto(
        &self,
        input: ArrayView3<'_, f64>,
        dir: TransformDirection,
    ) -> DctDstResult<Array<f64, MnemosyneStorage<f64>, 3>> {
        let n = self.len();
        if input.shape() != [n, n, n] {
            return Err(DctDstError::LengthMismatch);
        }
        let mut output = Array::<f64, MnemosyneStorage<f64>, 3>::zeros_mnemosyne([n, n, n]);
        self.run_3d_with_reader(
            n,
            dir,
            input.as_slice(),
            |i, j, k| input[[i, j, k]],
            &mut output,
        )?;
        Ok(output)
    }

    pub(crate) fn transform_3d_into<S: Storage<f64>, SO: StorageMut<f64>>(
        &self,
        input: &Array<f64, S, 3>,
        output: &mut Array<f64, SO, 3>,
        dir: TransformDirection,
    ) -> DctDstResult<()> {
        let n = self.len();
        if input.shape() != [n, n, n] || output.shape() != [n, n, n] {
            return Err(DctDstError::LengthMismatch);
        }
        self.run_3d_with_reader(n, dir, None, |i, j, k| input[[i, j, k]], output)
    }

    fn run_2d_with_reader<SO: StorageMut<f64>>(
        &self,
        n: usize,
        dir: TransformDirection,
        dense_input: Option<&[f64]>,
        read_elem: impl Fn(usize, usize) -> f64,
        output: &mut Array<f64, SO, 2>,
    ) -> DctDstResult<()> {
        with_line_scratch(n, |line_in, line_out| {
            // Pass 1 (rows): input -> output (borrowing dense rows directly).
            for i in 0..n {
                if let Some(src) = dense_input {
                    let row = i * n;
                    dir.apply(self, &src[row..row + n], line_out)?;
                } else {
                    for (j, slot) in line_in.iter_mut().enumerate() {
                        *slot = read_elem(i, j);
                    }
                    dir.apply(self, line_in, line_out)?;
                }
                for (j, &val) in line_out.iter().enumerate() {
                    output[[i, j]] = val;
                }
            }

            // Pass 2 (columns): output -> output, eliminating the n^2 staging buffer.
            for j in 0..n {
                for (i, slot) in line_in.iter_mut().enumerate() {
                    *slot = output[[i, j]];
                }
                dir.apply(self, line_in, line_out)?;
                for (i, &val) in line_out.iter().enumerate() {
                    output[[i, j]] = val;
                }
            }

            Ok(())
        })
    }

    fn run_3d_with_reader<SO: StorageMut<f64>>(
        &self,
        n: usize,
        dir: TransformDirection,
        dense_input: Option<&[f64]>,
        read_elem: impl Fn(usize, usize, usize) -> f64,
        output: &mut Array<f64, SO, 3>,
    ) -> DctDstResult<()> {
        let stage_len = n
            .checked_mul(n)
            .and_then(|sq| sq.checked_mul(n))
            .ok_or(DctDstError::LengthMismatch)?;
        with_3d_scratch(stage_len, n, |stage, line_in, line_out| {
            // Pass 1 (z axis): input -> output (borrowing dense fibers directly).
            for i in 0..n {
                for j in 0..n {
                    if let Some(src) = dense_input {
                        let base = (i * n + j) * n;
                        dir.apply(self, &src[base..base + n], line_out)?;
                    } else {
                        for (k, slot) in line_in.iter_mut().enumerate() {
                            *slot = read_elem(i, j, k);
                        }
                        dir.apply(self, line_in, line_out)?;
                    }
                    for (k, &val) in line_out.iter().enumerate() {
                        output[[i, j, k]] = val;
                    }
                }
            }

            // Pass 2 (y axis): output -> single pooled stage buffer.
            for i in 0..n {
                for k in 0..n {
                    for (j, slot) in line_in.iter_mut().enumerate() {
                        *slot = output[[i, j, k]];
                    }
                    dir.apply(self, line_in, line_out)?;
                    for (j, &val) in line_out.iter().enumerate() {
                        stage[(i * n + j) * n + k] = val;
                    }
                }
            }

            // Pass 3 (x axis): stage -> output.
            for j in 0..n {
                for k in 0..n {
                    for (i, slot) in line_in.iter_mut().enumerate() {
                        *slot = stage[(i * n + j) * n + k];
                    }
                    dir.apply(self, line_in, line_out)?;
                    for (i, &val) in line_out.iter().enumerate() {
                        output[[i, j, k]] = val;
                    }
                }
            }

            Ok(())
        })
    }
}
