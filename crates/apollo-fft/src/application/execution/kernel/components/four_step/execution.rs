use super::state::{Decomposition, FourStepState};
use super::PARALLEL_ROW_THRESHOLD;
use crate::application::execution::kernel::mixed_radix::MixedRadixScalar;
use crate::application::execution::layout::{layout_failure, square_failure};

/// Chunk length (in complex samples) for parallel `radix2_split` gather/combine.
const SPLIT_CHUNK: usize = 2048;

fn combine_chunk<F: MixedRadixScalar<Complex = eunomia::Complex<F>>, const INVERSE: bool>(
    even_c: &[F::Complex],
    odd_c: &[F::Complex],
    tw_c: &[F::Complex],
    low_c: &mut [F::Complex],
    high_c: &mut [F::Complex],
) {
    high_c.copy_from_slice(odd_c);
    if INVERSE {
        F::pointwise_mul_conj(high_c, tw_c);
    } else {
        F::pointwise_mul(high_c, tw_c);
    }
    for ((low, high), &e) in low_c.iter_mut().zip(high_c.iter_mut()).zip(even_c.iter()) {
        let rotated = *high;
        *low = e + rotated;
        *high = e - rotated;
    }
}

/// In-place four-step FFT for large power-of-two lengths.
/// One radix-2 decimation in time, delegating both halves to the route above.
///
/// `X[k] = E[k] + W_N^k O[k]` and `X[k + N/2] = E[k] - W_N^k O[k]`, with `E`
/// and `O` the transforms of the even- and odd-indexed samples. Both halves
/// are even powers of two, which is exactly the shape the batched planar
/// kernel wants, so an odd power pays one gather, two fast halves, and one
/// combining pass rather than falling to a slower route entirely.
#[cfg(not(test))]
fn radix2_split<F: MixedRadixScalar<Complex = eunomia::Complex<F>>, const INVERSE: bool>(
    child: &FourStepState<F>,
    twiddles: &std::sync::OnceLock<std::sync::Arc<[F::Complex]>>,
    data: &mut [F::Complex],
    scratch: &mut [F::Complex],
) {
    radix2_split_impl::<F, INVERSE>(child, twiddles, data, scratch);
}

#[cfg(test)]
pub(super) fn radix2_split<
    F: MixedRadixScalar<Complex = eunomia::Complex<F>>,
    const INVERSE: bool,
>(
    child: &FourStepState<F>,
    twiddles: &std::sync::OnceLock<std::sync::Arc<[F::Complex]>>,
    data: &mut [F::Complex],
    scratch: &mut [F::Complex],
) {
    radix2_split_impl::<F, INVERSE>(child, twiddles, data, scratch);
}

fn radix2_split_impl<F: MixedRadixScalar<Complex = eunomia::Complex<F>>, const INVERSE: bool>(
    child: &FourStepState<F>,
    twiddles: &std::sync::OnceLock<std::sync::Arc<[F::Complex]>>,
    data: &mut [F::Complex],
    scratch: &mut [F::Complex],
) {
    let n = data.len();
    let half = n / 2;
    let parallel = n >= PARALLEL_ROW_THRESHOLD;
    // The forward stage-major table ends with the length-`n` stage, whose
    // `n / 2` entries are `W_N^j` in order; earlier stages occupy `n / 2 - 1`
    // slots. The inverse conjugates each entry at the multiply rather than
    // caching a second table of `n - 1` entries: the inverse table's entries
    // are exactly these conjugated (`inverse_table_is_conjugate_of_forward`).
    let twiddles = twiddles.get_or_init(|| F::cached_twiddle_fwd(n));
    let combine = &twiddles[half - 1..n - 1];

    let (gathered, child_scratch) = scratch.split_at_mut(n);
    let (even, odd) = gathered.split_at_mut(half);
    if parallel {
        moirai::for_each_chunk_pair_mut_enumerated_with::<moirai::Parallel, _, _, _>(
            even,
            odd,
            SPLIT_CHUNK,
            |chunk_idx, even_c, odd_c| {
                let base = chunk_idx * SPLIT_CHUNK * 2;
                let src = &data[base..base + even_c.len() * 2];
                for (j, pair) in src.chunks_exact(2).enumerate() {
                    even_c[j] = pair[0];
                    odd_c[j] = pair[1];
                }
            },
        );
    } else {
        for (j, pair) in data.chunks_exact(2).enumerate() {
            even[j] = pair[0];
            odd[j] = pair[1];
        }
    }
    child.execute::<INVERSE, false>(even, child_scratch);
    child.execute::<INVERSE, false>(odd, child_scratch);

    let (low, high) = data.split_at_mut(half);
    if parallel {
        moirai::for_each_chunk_pair_mut_enumerated_with::<moirai::Parallel, _, _, _>(
            low,
            high,
            SPLIT_CHUNK,
            |chunk_idx, low_c, high_c| {
                let base = chunk_idx * SPLIT_CHUNK;
                let end = base + low_c.len();
                combine_chunk::<F, INVERSE>(
                    &even[base..end],
                    &odd[base..end],
                    &combine[base..end],
                    low_c,
                    high_c,
                );
            },
        );
    } else {
        for (chunk_idx, (low_c, high_c)) in low
            .chunks_mut(SPLIT_CHUNK)
            .zip(high.chunks_mut(SPLIT_CHUNK))
            .enumerate()
        {
            let base = chunk_idx * SPLIT_CHUNK;
            let end = base + low_c.len();
            combine_chunk::<F, INVERSE>(
                &even[base..end],
                &odd[base..end],
                &combine[base..end],
                low_c,
                high_c,
            );
        }
    }
}

const TILE: usize = 16;

pub(super) fn multiply_transpose_band<
    F: MixedRadixScalar<Complex = eunomia::Complex<F>>,
    const INVERSE: bool,
>(
    scratch: &[F::Complex],
    tw_matrix: &[F::Complex],
    out_band: &mut [F::Complex],
    kk: usize,
    n1: usize,
    n2: usize,
) {
    let k_len = out_band.len() / n2;
    debug_assert_eq!(out_band.len(), k_len * n2);
    debug_assert!(kk + k_len <= n1);
    for j in (0..n2).step_by(TILE) {
        let j_end = (j + TILE).min(n2);
        for r in j..j_end {
            let src_row = r * n1;
            for dc in 0..k_len {
                let src_idx = src_row + kk + dc;
                // SAFETY: r < n2 and kk + dc < n1 bound src_idx by n.
                let val = unsafe { *scratch.get_unchecked(src_idx) };
                // SAFETY: the cached matrix has n entries in the same
                // n2-by-n1 layout as scratch.
                let tw = unsafe { *tw_matrix.get_unchecked(src_idx) };
                let tw = if INVERSE { tw.conj() } else { tw };
                // SAFETY: dc < k_len and r < n2 bound dc * n2 + r by out_band.len().
                unsafe { *out_band.get_unchecked_mut(dc * n2 + r) = val * tw };
            }
        }
    }
}

/// Transforms using a caller-owned workspace for the complete decomposition.
///
/// The workspace remains disjoint from `data` and may contain arbitrary values;
/// every used element is written before it is read. Normalization applies once
/// after all decomposition stages.
///
/// # Panics
///
/// Panics before mutating `data` if the length is inadmissible, the workspace
/// requirement is unrepresentable, or `scratch` is too short.
pub(crate) fn four_step_fft<
    F: MixedRadixScalar<Complex = eunomia::Complex<F>> + super::state::FourStepStateCache,
    const INVERSE: bool,
    const NORMALIZE: bool,
>(
    data: &mut [F::Complex],
    scratch: &mut [F::Complex],
) {
    // The stateless route retains its state per thread (see
    // `state::cached_state`); constructing it here per call rebuilt the
    // decomposition tables on every transform.
    super::state::cached_state::<F>(data.len()).execute::<INVERSE, NORMALIZE>(data, scratch);
}

impl<F: MixedRadixScalar<Complex = eunomia::Complex<F>>> FourStepState<F> {
    pub(crate) fn execute<const INVERSE: bool, const NORMALIZE: bool>(
        &self,
        data: &mut [F::Complex],
        scratch: &mut [F::Complex],
    ) {
        assert_eq!(
            data.len(),
            self.len,
            "invariant: four-step state length matches its transform"
        );
        let required = super::scratch_len(self.len)
            .expect("invariant: four-step length admits a representable workspace");
        assert!(
            scratch.len() >= required,
            "four-step workspace requires {required} elements, received {}",
            scratch.len()
        );
        decompose::<F, INVERSE>(self, data, &mut scratch[..required]);
        if INVERSE && NORMALIZE {
            F::normalize(data, self.len);
        }
    }
}

fn decompose<F: MixedRadixScalar<Complex = eunomia::Complex<F>>, const INVERSE: bool>(
    state: &FourStepState<F>,
    data: &mut [F::Complex],
    scratch: &mut [F::Complex],
) {
    let n = data.len();
    let (n1, n2, rows, tw_matrix) = match &state.decomposition {
        Decomposition::Planar(planar) => {
            planar.execute::<INVERSE>(data, scratch);
            return;
        }
        Decomposition::Odd { child, combine } => {
            radix2_split::<F, INVERSE>(child, combine, data, scratch);
            return;
        }
        Decomposition::Matrix {
            first_len,
            second_len,
            rows,
            matrix,
        } => (
            *first_len,
            *second_len,
            FourStepState::<F>::row_tables::<INVERSE>(rows, *first_len, *second_len),
            matrix.get_or_init(|| F::cached_four_step_twiddles(*first_len, *second_len)),
        ),
    };

    #[cfg(test)]
    super::profile::observe_buffers(data, scratch, n1, n2);

    let tw1 = &rows.first;
    let tw2 = &rows.second;

    let parallel = n >= PARALLEL_ROW_THRESHOLD;

    // Step 1: transpose data (N1 × N2 logical) → scratch (N2 × N1 layout).
    #[cfg(test)]
    let phase = super::profile::Phase::FirstTranspose.start();
    if let Err(error) = F::transpose_complex_matrices(data, scratch, 1, n1, n2) {
        layout_failure(
            error,
            "invariant: FourStep factors exactly cover source and transpose workspace",
        );
    }
    #[cfg(test)]
    drop(phase);

    // Step 2: N2 independent FFTs of length N1 on contiguous rows of scratch.
    // The corresponding rows in data are inactive and provide Stockham scratch.
    #[cfg(test)]
    let phase = super::profile::Phase::FirstRows.start();
    if parallel {
        moirai::for_each_chunk_pair_mut_enumerated_with::<moirai::Parallel, _, _, _>(
            scratch,
            data,
            n1,
            |_, row, row_scratch| {
                F::stockham_forward(row, row_scratch, tw1.as_ref());
            },
        );
    } else {
        for (i, row) in scratch.chunks_exact_mut(n1).enumerate() {
            let row_scratch = &mut data[i * n1..(i + 1) * n1];
            F::stockham_forward(row, row_scratch, tw1.as_ref());
        }
    }

    #[cfg(test)]
    drop(phase);

    // Step 3: multiply by W_N^{j·k} (cached) and transpose scratch → data.
    // Source layout: scratch[j * n1 + k] for j in 0..n2, k in 0..n1.
    // tw_matrix[j * n1 + k] = W_N^{j·k}.
    // Destination: data[k * n2 + j] giving N1 rows of N2 elements for step 4.
    #[cfg(test)]
    let phase = super::profile::Phase::MultiplyTranspose.start();
    if parallel {
        moirai::for_each_chunk_mut_enumerated_with::<moirai::Parallel, _, _>(
            data,
            TILE * n2,
            |band_idx, out_band| {
                multiply_transpose_band::<F, INVERSE>(
                    scratch,
                    tw_matrix,
                    out_band,
                    band_idx * TILE,
                    n1,
                    n2,
                );
            },
        );
    } else {
        for (band_idx, out_band) in data.chunks_mut(TILE * n2).enumerate() {
            multiply_transpose_band::<F, INVERSE>(
                scratch,
                tw_matrix,
                out_band,
                band_idx * TILE,
                n1,
                n2,
            );
        }
    }
    #[cfg(test)]
    drop(phase);

    // Step 4: N1 independent FFTs of length N2 on contiguous rows of data.
    // The corresponding rows in scratch are inactive and provide Stockham scratch.
    #[cfg(test)]
    let phase = super::profile::Phase::SecondRows.start();
    if parallel {
        moirai::for_each_chunk_pair_mut_enumerated_with::<moirai::Parallel, _, _, _>(
            data,
            scratch,
            n2,
            |_, row, row_scratch| {
                F::stockham_forward(row, row_scratch, tw2.as_ref());
            },
        );
    } else {
        for (i, row) in data.chunks_exact_mut(n2).enumerate() {
            let row_scratch = &mut scratch[i * n2..(i + 1) * n2];
            F::stockham_forward(row, row_scratch, tw2.as_ref());
        }
    }
    #[cfg(test)]
    drop(phase);

    // Step 5: restore natural-order N1×N2 row-major output.
    // After step 4, data[k1*n2 + k2] = X[k2*n1 + k1] (bit-reversal permuted).
    // A final transpose maps this to data[k2*n1 + k1] = X[k2*n1 + k1].
    // When N1 == N2 (k even) use in-place square transpose.
    #[cfg(test)]
    let phase = super::profile::Phase::FinalTranspose.start();
    if n1 == n2 {
        if let Err(error) = F::transpose_square_inplace(data, n1) {
            square_failure(
                error,
                "invariant: equal FourStep factors exactly cover the transform storage",
            );
        }
    } else {
        if let Err(error) = F::transpose_complex_matrices(data, scratch, 1, n1, n2) {
            layout_failure(
                error,
                "invariant: FourStep factors exactly cover source and transpose workspace",
            );
        }
        data.copy_from_slice(scratch);
    }
    #[cfg(test)]
    drop(phase);
}
