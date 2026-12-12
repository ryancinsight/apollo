# Deterministic periodic gridding for [Apollo #783](https://github.com/ryancinsight/apollo/issues/783)

The reusable workspace owns a coordinate plan for one ordered slice. Compare
each finite coordinate on entry, including changes in length. Store the original
slice by value. A cache miss builds and uploads a stable counting permutation
and records a separable weight pass. Commit the cache key only after successful
submission. An invalid input leaves the old plan intact. A transfer failure
invalidates the key. Values, modes and outputs never enter the key.

For an axis of length m let t be the periodic coordinate in grid units and w
the integer half-width. The open interval (t-w,t+w) contains only integers
among floor(t)+1-w through floor(t)+w. At an integer t the final weight
vanishes. Start at the first residue and use K=min(m,2w) consecutive distinct
residues. For m<2w evaluate each cell once at its nearest periodic displacement,
preserving the prior small-grid convention. Use the physical f64 period for
host reduction before extracting an integer start and a bounded f32 fraction.
An absolute grid coordinate rounded to f32 would lose fractional bits as m
grows. All device weights, gridding and FFT arithmetic remain f32.

Bin by the vector of first residues with side w. For cell g, admissible starts
lie in [g-K+1,g] modulo m. Split a wrapped interval at the seam, visit each
intersecting bin once (including a short last bin), and filter candidates by
the exact modular distance < K. A sample reaches at most K+w-1 cells per
axis before filtering. Each cell visits a bounded number of bins per axis.
This gives O(M + S (2w)^d) work. One writer per cell, fixed cyclic bin
order and stable sample order within each bin avoid CAS retries and
schedule-dependent floating point sums. Clustered samples can still leave
few active lanes. A GPU sort would repeat work for data already on the host.
A cell-wise adjacency list would store O(S (2w)^d) indices.

Type-2 walks the Cartesian product of the same K residues and reads exactly
the same rounded real weights as Type-1. With G the resulting real matrix,
P mode selection, D real deconvolution and F the unnormalized forward FFT,
A = D P F G and A* = Gᵀ F* Pᵀ D. Scaling the inverse by the grid volume
preserves [#507](https://github.com/ryancinsight/apollo/pull/507). Apollo owns
the schedule, shaders and dense FFT. Hephaestus owns buffers, bindings, command
recording, submission and transfers as in [#782](https://github.com/ryancinsight/apollo/pull/782).

Verify support against exhaustive periodic distances, both directions against
independent signed Fourier sums, repeated and changed inputs, rejected inputs,
allocation reuse, byte counts and native end-to-end timing including readback.

## Scheduling and storage

The in-place permutation puts records and weights in stable bin order. Only
sample values need indirect addressing. A bin with at least 64 samples can
fill a whole workgroup. At that occupancy the spread switches from one lane
per cell to one 64-lane group per cell. Each lane sums its congruence class
within each bin. A six-level shared-memory tree combines them in fixed order.
The peak bin size depends on the points, never on spare workspace capacity.
Both paths use a single final writer. The choice trades extra barriers and
idle lanes in sparse neighborhoods for shorter serial reductions in dense
ones. Device scheduling cannot permute the additions. Different devices and
the old exhaustive order can round differently.

Let C=max(1,capacity), B=product(ceil(m_i/w)), K_i=min(2w,m_i). The
metadata uses H=4(B+1+(1+2d)C) bytes on each side. The retained point key
adds 4dC host bytes. Device weights add 4C sum(K_i) bytes across d bindings.
These are logical payloads excluding parameters, allocator padding, FFT,
modes, grids, sample values, readback and driver storage. Only the active
prefix is uploaded on a miss. Host work is O(S+B) on a miss and O(S) for
a hit. Preparation and interpolation launch for capacity with an early exit
above S. Readback copies only the requested results.

## Native qualification

Run the following on a hardware adapter. For baseline comparison copy the
same example and its Cargo example stanza to revision 0aeb9fcf. Run the
large cases on the local version only. They use an independent single-mode
reference to avoid an exhaustive 262 billion-term sum.

```sh
HEPHAESTUS_WGPU_REQUIRE_DEVICE=1 cargo nextest run --release --locked -p apollo-nufft --all-features
cargo run --release --locked -p apollo-nufft --features wgpu --example local_gridding
cargo run --release --locked -p apollo-nufft --features wgpu --example local_gridding -- --scale
```

On Apple M4 Max, Metal, Rust 1.97.0, σ=2 and w=6, the following are
end-to-end milliseconds including transfers, FFT and readback. Each entry
is the median of six run medians. Each run discards one warm-up and times
11 calls. Order was ABBA, BAAB, ABBA with A the baseline. Shared-host load
varied. In the first row the run medians ranged from 1.897 to 3.615 ms
before and 0.241 to 0.763 ms after. The direct column uses the candidate's
public direct call, which includes allocation. Replanning changes one
point per call. One-shot execution constructs a workspace on every call.

| Shape and samples | Direction | Old warm | Local warm | Replan | Old one-shot | Local one-shot | Direct |
|---|---|---:|---:|---:|---:|---:|---:|
| 1024, 10000 spread out | 1 | 2.769 | 0.363 | 0.722 | 10.122 | 8.375 | 2.222 |
| | 2 | 0.895 | 0.259 | 0.511 | 9.035 | 8.173 | 0.561 |
| 1024, 10000 in one cell | 1 | 13.474 | 0.307 | 0.663 | 21.209 | 8.551 | 2.797 |
| | 2 | 0.430 | 0.199 | 0.333 | 7.956 | 8.247 | 0.607 |
| 16³, 2048 | 1 | 4.226 | 0.675 | 1.790 | 12.663 | 9.481 | 2.011 |
| | 2 | 24.568 | 0.688 | 0.795 | 32.941 | 10.242 | 2.556 |

All warm medians improved. Setup still dominates one-shot execution, and
clustered one-shot Type-2 increased by 0.291 ms. The 1024-point dispersed
fixture gives 169952 bin candidates, 120000 tap slots and 119687 nonzero
weights because 313 samples are on cells. The old path visited 20480000
pairs per direction. These counts do not predict wall time directly.

The first three rows below compare every output with independent f64 Fourier
sums, using the positive Nyquist convention. The adjoint residual divides
the absolute complex inner-product difference by
‖Ac‖‖f‖ + ‖c‖‖A*f‖ using reference output norms. The final two rows use
one 11-call timing run each. They compare Type-1 at (1,-2,3), all Type-2
samples for that mode, and the corresponding inner products scaled by
2S times the coefficient magnitude. Memory columns use C=S.

| Shape and samples | Type-1 relative error | Type-2 relative L2 | Adjoint | Host plan bytes | Device plan bytes |
|---|---:|---:|---:|---:|---:|
| 1024, 10000 spread out | 5.76e-7 | 1.29e-6 | 1.12e-9 | 161372 | 601372 |
| 1024, 10000 in one cell | 1.25e-5 | 2.33e-6 | 5.90e-10 | 161372 | 601372 |
| 16³, 2048 | 1.17e-5 | 2.41e-6 | 7.08e-9 | 82788 | 353124 |
| 32³, 100000 | 3.12e-7 | 1.21e-6 | 1.82e-7 | 4005328 | 17205328 |
| 64³, 1000000 | 1.88e-7 | 1.27e-6 | 3.16e-7 | 40042596 | 172042596 |

The 32³ medians were 18.82 and 2.54 ms for Type-1 and Type-2. The 64³
medians were 206.10 and 20.72 ms. Ordering the tables by bin reduced
these from 725.26 and 57.13 ms in the intermediate local implementation.
The macOS time utility reported 168607744 bytes maximum RSS and 534381336
bytes peak process footprint for the complete scale run. Neither is a
measurement of dedicated GPU memory. No hardware occupancy counters were
sampled. Timings qualify this host only.
