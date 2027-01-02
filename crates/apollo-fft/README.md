# Apollo FFT

`apollo-fft` owns Apollo's dense CPU Fourier transform implementation, shared
shape and precision contracts, plan caches, and the generic WGPU transform
scaffold used by sibling transform crates.

## Architecture

```text
src/
  domain/          backend, error, precision, and shape contracts
  application/     CPU FFT plans, kernels, and cache orchestration
  infrastructure/  CPU/CUDA transport and generic transform infrastructure
```

The crate is the single source of truth for Apollo's one-, two-, and
three-dimensional CPU FFT plans. NUFFT and sparse Fourier logic live in their
own crates. Dense WGPU FFT algorithms and resources live in Hephaestus.

## Mathematical contract

The forward complex FFT computes

```text
X[k] = sum_n x[n] exp(-2*pi*i*k*n/N)
```

The inverse uses the positive exponent and applies Apollo's selected
normalization. The CPU strategy selects radix, mixed-radix, Rader, or
Bluestein construction from the validated shape. Direct DFT kernels remain
reference surfaces for verification rather than production fallbacks.

Two- and three-dimensional plans execute separable axis passes, each also
public as a single-axis transform (`forward_axis_complex_inplace` and its
inverse and Leto forms). C-dense Leto
views, including offset views, operate on their backing block. Fortran-dense
and general strided views assign once into reusable logical C-order staging,
transform, and assign back; warmed staging allocates nothing. Row and
depth-axis passes operate on chunks through Moirai, while non-contiguous axes
transpose through Leto Ops into reusable caller-thread scratch. Generic
FourStep's pure-copy transposes use Leto Ops through the static `ComplexLayout`
scalar role: square output transposes
operate in place, and out-of-place passes use exact borrowed matrix slices.
FourStep lanes beyond 1024 borrow the inactive transpose buffer as workspace;
workers release their borrows at the join and retain no FFT scratch when idle.
Leto selects exact Hermes
register tiles for supported high-count small-matrix batches and retains its
generic allocation-free assignment elsewhere.

The typed CPU plan surface supports f64 storage/compute, f32 storage/compute,
and mixed f16 storage with f32 compute. Caller-owned output and scratch paths
avoid repeated result and workspace allocation.

## Cross-backend reproducibility

Backend arms are **not bit-identical**, by design. The AVX/FMA Stockham arm
contracts multiply-adds (`fmaddsub`) where the portable scalar arm keeps
multiplication and addition separate, so the same transform computed by two
different arms — on one host, or on hosts with different feature sets — can
differ in the last bits. Results from a single arm are deterministic; results
across arms are related by a bound, not by equality.

The contract is the bound. For a transform of length `n`, the divergence
between any two CPU backend arms satisfies

```text
max |a - b| <= 64 * log2(n) * eps * peak
```

where `eps` is the compute precision's machine epsilon and `peak` is the
largest output magnitude. The bit-parity probe
(`stockham::bit_parity_probe`) asserts this bound in CI for the scalar, AVX,
and AVX-512 arms and fails — rather than silently passing — on an x86_64
host without AVX+FMA. Measured on Linux x86_64 (AVX2 + AVX-512 + FMA,
2026-12-27) the bound held with roughly 300x headroom: the worst
error/bound ratio over 80 arm/size/seed rows was 3.2e-3, and the AVX-512
arm was bitwise identical to the AVX arm on every measured row, so that
host has two distinct results (scalar, SIMD), not three.

Apollo exposes no public backend selector: a caller cannot request the
portable arm's result through the public API. A consumer that needs
bit-identical results across hosts must treat the bound above — not
equality — as the reproducibility guarantee.

## Plan caches

The free functions (`fft_1d_slice`, `fft_2d_array`, and the rest) reuse plans
from per-scalar, per-dimension caches: a process-wide table of at most 64
shapes that evicts the least recently used, and a four-shape ring per thread
that keeps a repeated or alternating shape lock-free and allocation-free.
Recency is measured at the granularity of misses -- a ring hit costs no
atomic read-modify-write, so plans used since the last plan was built carry
the same stamp, and among those the table evicts one no ring holds.
`clear_plan_caches()` releases every cached plan no caller holds; each of
another thread's rings releases on that thread's next lookup through it
(ADR 0068).

## Accelerator boundary

Use `hephaestus_wgpu::WgpuFftOps` for dense WGPU FFT execution. Consumers pair
typed split-complex device buffers with a Leto `Layout<R>` through
`hephaestus_core::FftOperands`, then retain the returned prepared plan. Apollo
does not expose a WGPU FFT facade, shaders, staging workspace, or native-f16
feature.

The `wgpu` feature remains because sibling Apollo transform crates share the
generic `WgpuTransformBackend`, plan, storage, and error contracts from this
crate. Those contracts do not implement dense FFT arithmetic. The independent
CUDA plan remains governed by ADR 0030.

## Verification

Tests cover analytical transforms, direct-DFT differential equality within
derived finite-precision bounds, inverse roundtrips, Parseval-style identities,
linearity, caller-owned output paths, scalar instantiations, Leto layout
preservation, and separable two- and three-dimensional execution. Accelerator
FFT conformance and rank coverage are verified in Hephaestus; Apollo validation
adds a direct Hephaestus-versus-Apollo CPU differential.
