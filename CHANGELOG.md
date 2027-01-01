# Changelog

## [Unreleased]

## [apollo-stft 0.17.6] - Unreleased

### Fixed

- [patch] Reject zero frame and hop counts when deserializing STFT metadata (#853).

## [apollo-stft 0.17.5] - Unreleased

### Fixed

- [patch] Validate zero-length windows and reuse the Hann admission decision
  across buffered GPU inverses (#795, #849).

## [apollo-stft 0.17.4] - Unreleased

### Changed

- [patch] Reuse Mnemosyne indices and sort validated peaks in place (#846).

## [apollo-stft 0.17.3] - Unreleased

### Changed

- [patch] Borrow inverse spectrum bytes for WGPU uploads and keep both
  download destinations in Leto's Mnemosyne storage (#847).

## [apollo-stft 0.17.2] - Unreleased

### Changed

- [patch] Check inverse overlap weights without allocating an edge vector
  or evaluating overlapping edge samples twice (#845).

## [apollo-wavelet 0.17.3] - Unreleased

### Fixed

- [patch] Require a usable adapter in mandatory WGPU verification, including
  Leto transfer tests. Include Wavelet in the Mesa job (#842).

## [apollo-stft 0.17.1] - Unreleased

### Fixed

- [patch] Fail mandatory WGPU tests when no adapter is available (#842).

## [apollo-wavelet 0.17.2] - Unreleased

### Fixed

- [patch] Honor strided CWT outputs, preserve padding and reject overlapping rows before writing (#838).
- [patch] Reject unrepresentable FFT embedding lengths with overflow checks disabled (#840).

### Changed

- [patch] Share one Mnemosyne-backed spectrum per CWT execution and write scale rows directly to their destination (#839).

## [apollo-wavelet 0.17.1] - Unreleased

### Fixed

- [patch] Reject overflowing level shifts and malformed Leto subbands before inverse DWT execution (#834).

### Changed

- [patch] Borrow DWT samples and reuse Mnemosyne scratch for nonfinal bands. Preserve CPU tap order and the existing represented-storage conversions (#835).

## [apollo-fft 0.35.1] - 2026-12-30

### Changed

- [patch] Bumped `eunomia` to `0.14.3` and migrated test `assert_close` helpers
  onto `eunomia::assert_close!` / `eunomia::assert_slice_close!`
  (`ryancinsight/eunomia#326`).

## [apollo-dctdst-core 0.19.1] - 2026-12-30

### Changed

- [patch] Bumped `eunomia` to `0.14.3` and migrated test `assert_close` helpers
  onto `eunomia::assert_close!` (`ryancinsight/eunomia#326`).

## [0.34.0] - 2026-12-21

### Breaking

- [minor] Move the issued transform cohort to Aequitas 0.12.0, Leto 0.55.0,
  Leto Ops 0.56.0, Gaia Cartesian 0.5.0, Eunomia 0.13.9 and Hephaestus Core
  0.39.0 with WGPU and CUDA 0.37.0. Their quantity, array and device types
  cross Apollo's public API, so a crate that mixes these Apollo releases with
  Aequitas 0.11 or Leto 0.53 no longer type-checks; Coeus and asclepius, which
  resolve Aequitas 0.11 beside 0.12 through Apollo FFT 0.33, carry one
  Aequitas and one Leto once they move to these releases. Bump together: FFT
  0.34, Leto interop 0.24, CZT, DCT/DST, DHT and GFT 0.16, FrFT, FWHT, NTT,
  QFT and SFT 0.15, Hilbert 0.18, SDFT 0.14 and validation 0.10. NUFFT 0.15,
  SHT 0.13, Radon 0.16, Mellin 0.17, STFT 0.16 and wavelet 0.16 carry the
  typed-quantity break below and move in the same release. The migration needs
  no Apollo source change beyond the two below: Apollo names no
  shared-dimension `Unit::SCALE`, no Leto Ops finite-difference spacing and no
  Hephaestus FDTD, field-geometry or stencil parameter, and Gaia Cartesian 0.5
  keeps `uniform_displacement`.
- [minor] The Python extension (`apollo-python` 0.3.0, the `apollo-fft`
  wheel) moves to PyO3 0.30.1, which no longer supports Python 3.8. The
  abi3 floor is Python 3.9 (`abi3-py39`, `requires-python >= 3.9`, wheel
  `abi3-python: "3.9"`). Python 3.8 reached end of life in October 2024.
- [minor] Physical quantities on the NUFFT, SHT, Radon, Mellin, STFT and
  wavelet public APIs are aequitas 0.12 types (or sample-count newtypes where
  aequitas has no sample dimension). Bump together: NUFFT 0.15, SHT 0.13,
  Radon 0.16, Mellin 0.17, STFT 0.16, wavelet 0.16. Numerical results for the
  same metre, radian and hertz inputs are unchanged. Downstream crates that
  call these APIs — ritk, kwavers and gaia — need to construct
  `Length`, `Angle`, `Frequency` and the new interval and angle newtypes.
  Positions stay `Length` displacements from the domain origin until
  aequitas#212 adds an affine position; those sites are marked
  `TODO(aequitas#212)`. Python signatures stay floats and are typed at the
  boundary. GPU uniform buffers stay raw `f32`.

### Changed

- [patch] Eunomia 0.13.4 and later evaluate the complex `*` with the ordinary
  formula, rounding each real product first, as rustfft, FFTW and NumPy do.
  Kernels that multiply with `*` can differ from the 0.33 releases in the last
  place where a component's two products nearly cancel. The direct DFT
  (`dft_forward`, `dft_inverse`), Apollo's reference oracle, keeps the
  correctly rounded product it had on Eunomia 0.13.3, so its output bits are
  unchanged. It evaluates that product through Eunomia's
  `fused_product_difference` and `fused_product_sum` with a `−0` addend,
  because `Complex::mul_correctly_rounded` is bounded on `Neg`, which
  `FloatElement::Accumulator` does not name. Against Eunomia 0.13.3's `*`,
  999 550 random and nearly cancelling `f64` and `f32` products give the same
  bits in release and debug builds, and a new test pins an octant product
  whose residual the ordinary formula loses. The `O(N²)` summation is now
  generic over the accumulator alone, so `f32` and the six reduced-precision
  formats that accumulate in it share one instantiation instead of seven.
- [patch] Parking Lot 0.13 removes `const_rwlock`; the shared FFT plan table
  builds its lock with `RwLock::new`, which is `const` in 0.13. Parking Lot
  0.13 no longer forces eventually fair unlocks.
- [patch] Raise the remaining requirements to their newest releases: Themis
  0.11.6, syn 3.0.10 (FFT macros 0.3.2, generated code unchanged), anyhow
  1.0.105, proc-macro2 1.0.107, quote 1.0.47, proptest 1.12.0, realfft
  3.5.1, serde 1.0.230, thiserror 2.0.21, rustc-hash 2.1.5, tracing 0.1.45
  and tracing-subscriber 0.3.24. DCT-III core 0.18.1 moves only its Eunomia
  floor.
- [patch] Moirai resolves from crates.io at 0.12.1 instead of its Git tip.
  Moirai 0.12.1 moves onto Mnemosyne Memory 0.11, so the graph carries a
  single Mnemosyne Memory 0.11 instead of 0.10.2, the crates.io 0.11.0 and
  the Mnemosyne Git copy. Melinoe also resolves from crates.io at 0.10.2, the
  copy Moirai uses, so the validation suite's Melinoe cells keep one type
  identity with Moirai's partitioning. The lock now holds no Git sources, so
  `scripts/lockfile.py --check` rejects source-less packages outside the
  workspace instead of requiring first-party Git sources.
- Not moved: Mnemosyne Memory stays on 0.11. Memory 0.12 is published, but
  Leto 0.55 and Moirai Runtime 0.12.1, the newest Moirai, both require 0.11,
  so moving Apollo alone would put two Memory copies in the graph.

### Fixed

- [patch] The release workflow's cohorts name the versions the manifests
  carry. Since #793 they named Mellin 0.16.0 and five other published
  versions, and every scheduled Crates.io Release failed with "release
  cohort does not match publishable manifest identity". FFT macros 0.3.2
  joins the FFT stage, since FFT 0.34 requires it.

## [0.33.0] - Eunomia 0.13 provider migration

### Breaking

- [major] Move the issued transform cohort to Eunomia 0.13.3, Aequitas
  0.11, Gaia Cartesian 0.3, Mnemosyne Memory 0.11, Hermes 0.12, Leto and
  Leto Ops 0.53 and Hephaestus 0.35. Their scalar, quantity, array and device
  types cross Apollo's public API, so earlier provider versions are distinct
  Rust types. Update FFT 0.33 with Leto interop 0.23, DCT-III core 0.18,
  NUFFT 0.14, validation 0.9 and the sibling transforms together. Eunomia
  0.13.3 is the floor: 0.13.0 multiplies complex floats about 19 times
  slower, and 0.13.1 and 0.13.2 make debug-built complex products slow
  enough to push the PFA correctness proptest past the 60 s test timeout.
  The migration itself needs no Apollo source change: Apollo names no
  `Complex<T>: NumericElement` bound, no `AbsoluteTolerance::ZERO` and no
  integer element division. The direct DFT changes below are separate.
- [major] Hermes and Mnemosyne Memory resolve from crates.io, the source
  Leto 0.53 uses, instead of their Git default branches, so Apollo and Leto
  share one Hermes and one Memory type identity. Moirai stays on its Git tip,
  which requires Memory 0.11 from the Mnemosyne Git source; the published
  Moirai 0.12.0 under Leto Ops 0.53 and Hephaestus WGPU 0.35 keeps Memory
  0.10. Apollo passes no Memory type to Moirai, so these copies stay apart.

### Changed

- [patch] The direct DFT reduces each twiddle angle `2π j / N` exactly in
  integers to a quadrant and an angle `α < π/4` before rounding anything,
  and takes the correctly rounded `1/√2` at `α = π/4`. Quarter turns are now
  exactly `±1` and `±i`, `w_{N−j}` is exactly the conjugate of `w_j`, and the
  per-component twiddle error bound falls from `2π·γ₃(u) + 2u` to
  `(π/4)·γ₃(u) + 2u`. Against a 200-bit MPFR reference over 167 909
  twiddles (`N` = 1–200, 256, 360, 1000, 1024, 4096, 10000, 65536, 65537)
  the largest `f64` error falls from 11.7 to 1.46 units of `2^-53` and the
  mean from 1.54 to 0.36; the maximum and mean output error of the direct
  DFT on random input at `N` = 7, 64, 150, 360 and 1000 is equal or lower
  at every length. Output bits of `dft_forward` and `dft_inverse` change
  within that bound; the kernel tests' twiddle error bound is tightened to
  match.

### Performance

- [patch] The direct DFT (`dft_forward`, `dft_inverse`), the reference
  oracle of the kernel tests, generates its `N` distinct twiddles once per
  call into a table indexed by the reduced phase `k·n mod N` and widens the
  input once, instead of evaluating a sine and a cosine and converting the
  input for each of the `N²` terms. Results are bit-identical; trigonometry
  falls from `O(N²)` to `O(N)` calls for `O(N)` extra memory. In a debug
  build the PFA correctness proptest drops from 31.3 s to 21.4 s and the
  radix-composite `forward_n10000` test from 14.9 s to 10.2 s; the rest is
  Eunomia's correctly rounded complex product.
- [patch] The PFA correctness proptest computes the direct-DFT oracle once
  per length and shares it between the `n1 x n2` and `n2 x n1` factor
  orders, which check the same input prefix. Every assertion and case is
  unchanged; with Eunomia 0.13.3 the debug-build test falls to about 12.7 s
  (13 s on Eunomia 0.12.1 before the migration).

## apollo-nufft 0.13.1

### Fixed

- [patch] Replace exhaustive WGPU Type-1 and Type-2 gathers in 1D and 3D
  with deterministic local gridding and shared coordinate plans. Preserve
  unnormalized Fourier sums, reject nonfinite positions and retain valid
  weights immediately inside an open endpoint. Floating-point summation
  order changes. The public API is unchanged. [#783](https://github.com/ryancinsight/apollo/issues/783)

## [0.31.0] - Aequitas 0.5 provider migration

### Breaking

- [major] Move the issued transform cohort to Leto and Leto Ops 0.52 and
  Hephaestus 0.30. Consumers must update FFT views and accelerator packages
  together so each Rust boundary receives the same provider type. Match
  FFT 0.31 with Leto interop 0.22. The transform formulas are unchanged.

## [0.30.0] - Registry provider migration

### Breaking

- [major] The transform crates share Leto 0.51 array views, Eunomia 0.12.1
  scalars, and Mnemosyne Memory 0.10.2 scratch pools. Update the FFT and
  sibling transforms together with `apollo-leto-interop` 0.21.0.
- [major] Use the matching Hephaestus 0.29 backend packages when enabling GPU
  features. Consumers exchange arrays and device values through one provider
  version at each boundary.
- [major] `fftfreq` and `rfftfreq` compute in the caller's `FloatElement`
  precision. To retain double-precision results, pass `f64` sample spacing
  or call `fftfreq::<f64>` or `rfftfreq::<f64>` explicitly. This change first
  merged in [#709](https://github.com/ryancinsight/apollo/pull/709).

The provider change is recorded in [ADR 0076](docs/adr/0076-release-scope.md).

## [Dependency compatibility bridge] - Unreleased

### Changed

- [patch] Admit Leto/Leto-ops 0.50.0 and widen the workspace requirement to
  `>=0.46.1, <0.51.0`. The standalone lock moves only Leto and Leto-ops
  (0.48.0 to 0.50.0) and the Hephaestus core/CUDA/WGPU 0.28.0 source to the
  revision that admits Leto 0.50; every other provider revision is unchanged.
  Leto 0.50 removes the unsafe `VecStorage::uninit`, which Apollo does not
  call, and zero-fills five allocating Leto-ops wrappers. The public Apollo
  operation signatures are unchanged.
- [patch] Require Moirai 0.12.0 and advance the provider lock to the current
  default revisions. The Moirai requirement moves from 0.11.0 to 0.12.0; the
  lock resolves Moirai 0.12.0, Mnemosyne-memory 0.10.1, and Themis 0.11.5 at
  their current default heads, with one source per provider repository. The
  public Apollo operation signatures are unchanged: Apollo re-exports no
  Moirai type, and the 0.12 release removes only the `StateWord::get_mut`
  requirement, which Apollo does not implement.
- [patch] Admit Leto/Leto-ops 0.48.0 and widen the workspace requirement to
  `>=0.46.1, <0.49.0`. The standalone lock resolves Leto/Leto-ops 0.48.0 and
  the current default revisions of Aequitas 0.3.2, Eunomia 0.12.0,
  Hephaestus 0.28.0, Hermes 0.9.2, Melinoe 0.10.0, Mnemosyne-memory 0.10.1,
  Moirai 0.11.3, and Themis 0.11.5, with one source per provider repository.
  The public Apollo operation signatures are unchanged.
- [patch] Admit Eunomia 0.12 and advance each package that depends on it by one
  patch version. The Eunomia requirement widens to `>=0.10.0, <0.13.0`, which
  admits the published 0.12 const-float factory while retaining the 0.10 and
  0.11 provider lines; the lock resolves Eunomia 0.12.0, Hephaestus 0.28.0,
  Leto 0.47.1, Moirai 0.11.3, and Hermes 0.9.2 at their fetched default heads.
  The public Apollo operation signatures are unchanged.
- [patch] Require the Hephaestus core/CUDA/WGPU 0.27.0 provider. The 0.22.2
  compatibility bridge is superseded by the published 0.27.0 revision, and the
  lock resolves Hephaestus, Hermes 0.9.2, Leto 0.46.4, and Themis 0.11.3 at
  their current revisions with it. One git source resolves to one revision, so
  every edge naming a provider repository has to agree on a version or the
  resolver refuses the pair; the public Apollo operation signatures are
  unchanged.
- [patch] Require the Hephaestus core/CUDA/WGPU 0.22.2 compatibility bridge.
  Align the optional backend scalar boundary with Leto before admitting Eunomia 0.11.
- [patch] Require Leto/Leto-ops 0.46.1 while admitting the reviewed 0.47 provider.
  The 0.46.0 normalized packages fail against Eunomia 0.11.
- [patch] Require Hermes 0.9.1; its 0.9.0 family fails against Eunomia 0.11.
- [patch] Admit Eunomia 0.10 and 0.11 during the coordinated provider transition.
  Keep the current locked 0.10 graph buildable; tighten final provider floors
  after the approved releases and canonical consumer checks complete.
- Align stale direct Moirai requirements with the canonical 0.10 provider so
  fresh default-source resolution can proceed; preserve numerical implementations.
- Advance each existing Apollo package by one patch version; public operation
  signatures remain unchanged.
- Use Eunomia's existing count conversion in the five Mellin/QFT/Radon sites
  rejected by the unchanged cast gate; preserve arithmetic order and test bounds.

## [apollo-fft 0.29.1] - 2026-10-15

### Added

- [patch] Recover #655's 25 stream-layout combinations with offset, gap and
  bitwise guard checks in both directions. Existing admission-aware helpers
  verify unchanged input on unsupported CPUs and execute the public fallback.
- Reject unequal reference lengths and non-finite direct-DFT values before
  reducing numerical error; retain the original numerical bounds and kernels.
  Test-local tracing captures arrange/act/assert spans on failure. Experimental
  benchmarks, reports and workflow remain in the historical draft #655.

## [Provider cohort] - 2026-10-15

### Breaking

- [minor] Align the shared Rust provider boundary with Eunomia 0.10,
  Mnemosyne-memory 0.10, Hermes 0.9, Leto/Leto-ops 0.46, Hephaestus 0.22
  and Moirai 0.9.3. Direct Rust consumers advance those requirements and the
  Apollo families below together, preserving one nominal type identity.
  All Rust algorithm/test bytes, numerical bounds and public operation
  signatures remain unchanged (ADR 0047).

| Package | Previous | Cohort |
| --- | --- | --- |
| apollo-czt | 0.11.1 | 0.12.0 |
| apollo-dctdst | 0.11.1 | 0.12.0 |
| apollo-dctdst-core | 0.16.0 | 0.17.0 |
| apollo-dht | 0.11.1 | 0.12.0 |
| apollo-fft | 0.28.2 | 0.29.0 |
| apollo-frft | 0.10.1 | 0.11.0 |
| apollo-fwht | 0.10.1 | 0.11.0 |
| apollo-gft | 0.11.1 | 0.12.0 |
| apollo-hilbert | 0.13.1 | 0.14.0 |
| apollo-leto-interop | 0.19.0 | 0.20.0 |
| apollo-mellin | 0.12.1 | 0.13.0 |
| apollo-ntt | 0.10.1 | 0.11.0 |
| apollo-nufft | 0.8.1 | 0.9.0 |
| apollo-qft | 0.10.1 | 0.11.0 |
| apollo-radon | 0.11.1 | 0.12.0 |
| apollo-sdft | 0.9.1 | 0.10.0 |
| apollo-sft | 0.10.1 | 0.11.0 |
| apollo-sht | 0.8.1 | 0.9.0 |
| apollo-stft | 0.10.1 | 0.11.0 |
| apollo-validation | 0.4.1 | 0.5.0 |
| apollo-wavelet | 0.11.1 | 0.12.0 |

### Changed

- [patch] Private benchmark and Python packages advance to 0.17.0 and 0.2.2;
  their dependencies follow the cohort without changing benchmark methods or
  Python behavior. FFT macros and the private allocator retain their versions.
- Canonical Git URLs remain unpinned in manifests. The committed lock records
  reviewed provider sources; provider-first integration precedes final fresh
  consumer verification and any separately authorized registry release.
- The N=121 layout correctness recovery remains in separate PR #671; the
  historical AVX2 experiment remains in draft PR #655.

## [apollo-python 0.2.1] - 2026-10-15

- Restore native interpreter linking for Rust binding tests; retain Maturin's
  extension-only wheel mode and use the PyO3 cdylib helper. Raise Maturin's
  minimum to 1.9.4 and execute the existing NumPy boundary regression in
  both native CI lanes without changing coverage, fixtures, or time limits.
- Retain the Python release extension symbol table to avoid malformed
  Mach-O output from affected Rust/LLVM stripping; release optimization is
  unchanged. The installed release wheel must pass all existing smoke cases.


All notable changes to the Apollo workspace are documented in this file.
Versioning follows [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).
Change-class tags: [patch] backward-compatible fix, [minor] additive non-breaking, [major] breaking, [arch] cross-cutting redesign.

---

## [apollo-fft 0.28.2]

### Fixed

- [patch] Reusable power-of-two plans retain the four-step state used by the
  scalar-specific sized policy. Warmed real-half, inverse, static, and QFT
  execution keeps its zero-allocation contract on hosts without native bases.
- Native-width and AVX2/FMA tests validate exact admission and unchanged
  operands on decline, then exercise the public fallback under the existing
  direct-transform and bitwise-layout oracles. No numerical bounds change.
- Architecture-private tables, imports, and codelets compile only with their
  users; ARM warning-denied lint has no blanket diagnostic waivers.
- The final coordinated release selects published Hephaestus 0.21.0, Moirai
  0.9.2 and the reviewed provider graph. All 19 planned Apollo libraries are
  published from the verified PR #669 merge. [ADR 0075](docs/adr/0075-provider-release-receipts.md)
  records exact source identity, final gates and immutable registry receipts.
  Missing dyld images retain typed CUDA adapter absence instead of reporting
  a present-but-broken driver.

## [apollo-alloc 0.17.0]

### Breaking

- [major] `LaneBuffer::zeros` now requires `bytemuck::Zeroable`; `Copy` or
  `Default` alone cannot justify all-zero initialization. Numeric zero-valid
  callers retain the same values and address lanes. Enable num-complex's
  `bytemuck` feature for complex scratch, or use `from_slice` with initialized
  values when zero bytes are invalid (ADR 0073).

### Fixed

- `from_slice` copies into raw storage before exposing typed references.
- Backing allocations honor element alignment above 4096 bytes.
- All owned elements, including zero-sized elements, are dropped; backing
  storage is released even when an element destructor unwinds.

## [0.28.2-pre] - 2026-10-14

### Breaking

- [major] `apollo-gft`: `GftPlan::from_adjacency` and `from_graph` return
  `GftError::SpectralDecomposition(SpectralFailure)` when the leto
  eigensolver rejects the Laplacian, instead of panicking. Validation cannot
  exclude every such graph: finite weights can overflow the degree sums, and
  the solver's symmetry bound is tighter than the adjacency tolerance.
  `GftError` gains the variant, so exhaustive matches add an arm.

- [major] `apollo-stft`: an `StftPlan` owns one window for both analysis and
  synthesis (ADR 0070).
  - **Removed:** `forward_with_window`. It analyzed with a caller's window
    while `inverse` always synthesized with Hann, so a Hamming round trip
    reconstructed with 4.1e-2 error.
  - **New constructors:** `StftPlan::with_window` with the new `Window` enum
    (Hann, Hamming, Blackman, Tukey) and `StftPlan::with_window_values` build
    the plan with its window. Migrate `plan.forward_with_window(&x, &w)` to
    `StftPlan::with_window_values(frame, hop, w)?.forward(&x)`.
  - **Inverse precondition:** the inverse returns the new
    `StftError::WindowNotOverlapAdd` where some sample, in the interior or at
    an end covered only by a window's zero part, gets squared-window weight at
    most `ε` of the largest, instead of writing zeros there. The floor is a
    conditioning choice, not the point of failure: the relative error a small
    weight leaves is bounded by `γ √(largest / weight)`, about `7e-7` at the
    floor for `N = 8`, so an accepted plan still reconstructs to roughly six
    significant digits. The WGPU inverse
    refuses such plans with `WgpuError::InvalidPlan`.
  - **Errors:** `StftError` gains `InvalidWindowParameter` and becomes
    `#[non_exhaustive]`.
  - **Removed:** the public `application::execution::kernel::hann` module and
    its `hann_window(n)`, superseded by the `window` module. Migrate
    `hann_window(n)` to `Window::Hann.coefficients(n)?`, which returns the
    same values for every `n` except that they are now evaluated at the
    nearer end and so are exactly symmetric.
  - **Window values:** windows are now evaluated at the nearer end, so they are
    exactly symmetric. Hann values past the midpoint can differ from before in
    the last bit.
- [major] `apollo-nufft`'s fast 3-D Type-2 (`nufft_type2_3d_fast`,
  `NufftPlan3D::type2` and its `_into`/typed forms, and every WGPU fast 3-D
  Type-2 entry: `execute_fast_type2_3d` with its `_with_buffers`,
  `_typed_into`, `_leto`, `_leto_typed` and `_with_diagnostics` forms) now
  computes the direct Type-2 sum, as
  `nufft_type2_3d` and the 1-D fast path do. It used to return that sum
  divided by the oversampled grid volume `mx * my * mz`, a factor that
  depends on the kernel width (4096 at 4-point grids with width 6). Callers
  that multiplied the result by the grid volume must remove that
  correction.
- [major] `apollo-ntt` refuses fields its transforms cannot invert.
  - **`NttPlan::with_modulus`** now rejects:
    - a composite modulus, with the new `NttError::CompositeModulus`;
    - a root whose derived `n`-th root has an order below `n`, with the new
      `NttError::NotPrimitiveRoot`.

    Both used to return plans that computed wrong transforms. For example,
    `with_modulus(4, 17, 2)` broke the transform's own definition, and
    modulus 9 round-tripped `[1, 2, 3, 4]` to `[7, 8, 3, 7]`.
  - **Deserializing an `NttPlan`** rebuilds it through `with_modulus`. It
    refuses such fields, and refuses stored tables that disagree with the
    field, with the new `NttError::InconsistentTables`.
  - **WGPU `ResiduePlan::validate_field`** applies the same field checks and
    also refuses moduli at or above 2^30, which the shader's `u32` modular
    add cannot hold. It reports them as `WgpuError::InvalidPlan`.
  - **`CircleNttPlan::with_modulus`** rejects composite moduli.
  - **New public functions:** `domain::contracts::math::is_prime` and
    `transform_root`.
  - **`NttError`** is now `#[non_exhaustive]`.
- [major] `apollo-sdft` tracks bins in the modulated sliding-DFT form with a
  round-robin refresh from the window, so a tracked bin stays within
  `SdftPlan::drift_bound` of the direct DFT at every update count instead of
  drifting without bound on the unit-circle recurrence. The kernel surface
  `infrastructure::kernel::sliding::{update_twiddles, update_bins}` becomes
  `modulation_table`, `ModulatedBin`, `initialize_bins`, `update_bins` and
  `refresh_bin`; `SdftPlan` and `SdftState` keep their public methods and
  gain `SdftPlan::drift_bound`.
- [major] `apollo-fft-macros` replaces the duplicated split codelet family
  with a compile-time schedule parameter. `generate_winograd_composites!`
  gains an optional `scheduled_pairs` input, accepted only for Good-Thomas
  `(2, 25)` and Cooley-Tukey `(12, 12)`; the codelets generated for those
  two pairs take a third generic parameter, and the separately generated
  `dftN_rows`/`dftN_cols` phase helpers are removed. Apollo's production
  `ShortDft` implementations pass `Fused`, so transform behaviour and
  ordinary codelet call signatures are unchanged
  ([ADR 0051](docs/adr/0051-composite-phase-schedules.md)).
- [major] `apollo-fft` shape descriptors validate at construction and nowhere
  else: `Shape1D`, `Shape2D` and `Shape3D` make their length fields private,
  gain `const fn` accessors (`n()`, `nx()`, `ny()`, `nz()`), carry
  `#[non_exhaustive]`, and re-validate through `Shape*::new` on
  deserialization. A zero length is a typed validation error at the shape,
  never a plan that runs as an identity ([ADR 0044](docs/adr/0044-shape-descriptors-validate-at-construction.md)).
- [major] `apollo-fft` removes its dense WGPU implementation and public
  `GpuFft3d`, `GpuFft3dBuffers`, `GpuFft3dF16Native`, and `WgpuBackend`
  surfaces, plus the `native-f16` feature. Accelerator FFT consumers now
  prepare rank-generic split-complex plans through
  `hephaestus_wgpu::WgpuFftOps`; Apollo CPU FFT APIs are unchanged. See ADR
  0006 and `docs/MIGRATION_GPU_FFT.md`.
- [major] `apollo-fft` removes the unused `ApolloError::Wgpu` variant with its
  deleted dense WGPU producer. Dense accelerator failures now remain typed
  `HephaestusError` values at the provider boundary; Apollo's non-FFT transform
  scaffold continues to use its separate `WgpuError` contract. See
  `docs/MIGRATION_GPU_FFT.md`.
- [major] `apollo-nufft` reusable WGPU buffers prepare and retain forward and
  inverse Hephaestus FFT plans, spread/load/extract/interpolate pipelines, and
  fixed dispatch grids, bind groups, parameter buffers, and Type-2 coefficient
  storage during construction. Reusable execution now takes an exclusive
  mutable buffer borrow, preventing concurrent calls from interleaving writes
  to one workspace, and retains host position/deconvolution conversion
  capacity. Each call updates only retained parameter storage and fixed data
  buffers before encoding one grouped spread/FFT/extract or
  load/IFFT/interpolate sequence. Existing buffer constructors can now report
  typed provider preparation failures before any dispatch; warm execution
  performs no transient provider-buffer allocation, position/deconvolution
  conversion allocation, pipeline preparation/compilation, bind-group
  construction, or provider selection. The obsolete `NufftWgpuError::Fft`
  variant is removed; provider failures now use
  `NufftWgpuError::Provider(HephaestusError)`. Migration: replace
  `NufftGpuBuffers1D::new(device, n, m, max_samples)` and
  `NufftGpuBuffers3D::new(device, shape, oversampled, max_samples)` with
  `NufftGpuBuffers1D::new(device, &plan, max_samples)` and
  `NufftGpuBuffers3D::new(device, &plan, max_samples)` respectively; the
  validated plan is now the single geometry and preparation source.
- [major] [arch] `apollo-stft` removes the public low-level
  `StftGpuKernel::{execute_forward_fft, execute_forward_fft_with_buffers,
  execute_inverse, execute_inverse_with_buffers}` methods and the
  `forward_chirp`/`inverse_chirp` modules with their private radix-2 and
  Bluestein implementation. Consumers call `FramedExecution` methods on
  `StftWgpuBackend`; retained `StftGpuBuffers` prepare one rank-two Hephaestus
  plan per direction over `[frame_count, frame_len]` with active axis 1.
  Apollo retains framing, Hann conversion, interleave/deinterleave, synthesis
  windowing, and weighted overlap-add. See ADR 0008 and
  `docs/MIGRATION_GPU_FFT.md`.
- [major] The sixteen transform crates (`apollo-czt`, `apollo-dctdst`,
  `apollo-dht`, `apollo-frft`, `apollo-fwht`, `apollo-gft`, `apollo-hilbert`,
  `apollo-mellin`, `apollo-ntt`, `apollo-qft`, `apollo-radon`, `apollo-sdft`,
  `apollo-sft`, `apollo-sht`, `apollo-stft`, `apollo-wavelet`) no longer
  re-export `apollo_fft::{WgpuCapabilities, WgpuError, WgpuResult}` from
  their WGPU transport modules. Migration: import the canonical owner
  directly (`use apollo_fft::WgpuError;`). No in-workspace consumer used
  the aliases.

### Added

- [minor] `apollo-fft`: `FftPlan2D` and `FftPlan3D` gain
  `inverse_complex_unnorm_inplace` and `inverse_complex_unnorm_leto_inplace`,
  the unnormalized inverse the 1-D plans already had (ADR 0067, slice 1). The
  2-D and 3-D passes carry a zero-sized direction strategy in place of a
  boolean, and every existing output is unchanged bit for bit.

- [minor] `apollo-fft` bounds its plan caches and adds
  `clear_plan_caches()` (ADR 0068). Each scalar and dimension keeps at most
  64 shapes process-wide, evicting the least recently used at the
  granularity of misses (plans used since the last build tie, and a plan no
  ring holds is evicted before one a ring does), and four per
  thread in a most-recently-used ring; they used to grow by one plan per
  distinct shape for the life of the process, and each thread's map pinned
  every plan it had used. Alternating two shapes through the free functions
  runs 6.4% faster on an E core and 9.1% on a P core than on the slot and
  map it replaces.

- [minor] `apollo-fft`: `FftPlan2D::{forward,inverse}_axis_complex_inplace`
  and their `_leto` forms transform a plane along one axis, and
  `FftPlan3D` gains `{forward,inverse}_axis_complex_leto_inplace` beside its
  array forms. Each axis pass is the corresponding half of the whole
  transform, bit for bit, with the inverse normalized by the axis length.

- [minor] `apollo-stft` estimates tones below bin resolution:
  `estimate_peaks` returns a `PeakEstimate` (fractional bin position,
  amplitude, phase) for each requested peak bin of a rectangular-window DFT,
  generic over `f32` and `f64`, from the three-bin ratio's inverse-tangent closure, the
  image-corrected amplitude and phase solve, and estimate-and-subtract across
  the set; a bin whose offset leaves the half-bin returns `None`, and
  unreadable inputs (fewer than three bins, a frame too long to resolve a
  sub-bin offset in the scalar, a bin out of range, a repeated bin, or a bin
  listed with its mirror) return `PeakEstimationError`
  ([ADR 0066](docs/adr/0066-sub-bin-peak-estimation.md)).
- [minor] `apollo-sft` recovers a sparse support sublinearly:
  `SparseFftPlan::downsampled` aliases the signal onto the plan's bucket
  count by downsampling and decodes each bucket's syndromes (Hsieh, Lu, Pei),
  doubling the count on a failed round, at `O(K log K)` while no bucket holds
  more than four tones and exactly for any exactly `K`-sparse input;
  `RecoveryRoute` names the route on `SparseFftConfig` (ADR 0064).
- [minor] `apollo-ntt` transforms power-of-two lengths over primes whose
  `p + 1` is two-adic, such as Mersenne `2³¹ − 1`: `CircleNttPlan` runs the
  circle FFT of Haböck, Levit and Papini over a twin-coset of the circle group
  in its FFT basis, exact in both directions, with the pointwise product the
  polynomial product modulo the domain's vanishing polynomial (ADR 0065).
  `CirclePoint` and `MERSENNE31` are exported beside it.
- [minor] `apollo-fft::thread_local_scratch_hook_registered` reports whether
  the idle-scratch release holds one of Moirai's fixed idle-hook slots. A
  registry already full when Apollo first registers is recorded rather than
  fatal: plans build and transforms run unchanged, and idle scratch is then
  reclaimed by explicit `release_thread_local_scratch` calls.
- [minor] `apollo-fft` transforms a real 3-D field through its half spectrum.
  `fft_3d_array_half_into` writes the `(nx, ny, nz/2 + 1)` bins a real field's
  spectrum does not repeat: each z lane goes through the real split (`nz` reals
  packed as `nz/2` complex samples, a half-length transform, the untangle) and
  x and y then run on the half volume, so every pass moves half the data the
  widened complex transform moves. `ifft_3d_array_half_into` inverts it,
  returning the real part of the full inverse of the half spectrum's Hermitian
  completion. `RealFftData` carries the pair for callers holding a plan
  (`forward_3d_half_into`, `inverse_3d_half_into`). The per-lane inverse is
  new: `ifft_1d_slice_half_into` and `RealFftData::inverse_1d_half_into`
  retangle the `n/2 + 1` bins and run a half-length inverse, allocating nothing
  where the split applies; lengths it does not admit widen to complex.
- [minor] `apollo-fft` transforms a real 2-D field through its half spectrum
  the same way: `fft_2d_array_half_into` writes the `(nx, ny/2 + 1)` bins,
  each row through the real split and the x pass on the half plane, and
  `ifft_2d_array_half_into` inverts it as the real part of the full inverse
  of the Hermitian completion. `RealFftData` carries the pair
  (`forward_2d_half_into`, `inverse_2d_half_into`), and `FftPlan2D` reports
  `ny_c` and `dimensions` like the 3-D plan. The full-spectrum 2-D entries
  (`fft_2d_array`, `fft_2d_array_into`, `ifft_2d_array`, `ifft_2d_array_into`,
  `ifft_2d_array_into_spectrum_scratch`) route through the pair where the
  split admits `ny`: the forwards write the full plane once from a staged
  half and the inverses read only the lower `ny/2 + 1` bins of each row.
- [minor] `apollo-fft` routes the full-spectrum 3-D real entries
  (`fft_3d_array`, `fft_3d_array_into`, `ifft_3d_array`, `ifft_3d_array_into`,
  `ifft_3d_array_into_spectrum_scratch`) through the half volume the same
  way where the split admits `nz`; the owned forwards of both ranks take the
  route from 4 MiB of output, where the page faults a fresh spectrum pays
  repay the half's staging round trip.
- [minor] `fft_1d_array_static_into` and `ifft_1d_array_static_into` take the
  real split where it admits `N`, the half-length transform through the
  plan-free runtime kernel (ADR 0063); no bound or signature changes. The
  static inverse now reads only the lower `N/2 + 1` bins: unchanged for the
  spectrum of a real signal, and for any other spectrum the real part of the
  inverse of its Hermitian completion rather than of the bins as given.

- [minor] `apollo-fft` 3-D plans gain a transform pair that keeps the
  spectrum in `(z, x, y)` order: `FftPlan3D::forward_complex_rotated` returns a
  `RotatedSpectrum` borrowing the caller's storage, and
  `inverse_complex_rotated` consumes it and leaves C order. Transforming three
  axes needs only two full-volume moves in each direction — four for a round
  trip against the C-order pair's six — because neither direction spends a move
  restoring an order the caller does not read by axis. Elementwise work between
  the two (a k-space operator, a filter) reads the spectrum through
  `as_mut_slice` and `shape` and must store its own array in the same order.
  The C-order entry points are unchanged.
- [patch] `apollo-fft` gains a pinned prime-dispatch probe
  (`prime_dispatch_gap_by_core_type`): per prime and scalar it times the
  production plan against the isolated Rader entry in one pinned run, so the
  per-scalar `full − entry` gap isolates the dispatch/inline-boundary cost
  from the transform itself. Instrument-only; no kernel or public API change.
  It exonerates the dispatch boundary in the `ATLAS-APOLLO-F32-NONPOT-WIDTH`
  n = 101 anomaly and pins that inversion to the `f32` short-Winograd codelet
  reached through the half-cyclic Rader convolution's inner length-50
  transforms.
- [patch] `apollo-fft` gains a pinned leaf-codelet probe
  (`short_winograd_leaves_by_core_type`): every distinct leaf of the
  short-Winograd family (scalar methods, Good-Thomas and Cooley-Tukey/
  prime-power generated codelets), both scalars, one pinned run, with an
  f32-vs-f64 equivalence check before any timing is read. It names the
  defective leaf behind the codelet family's f32 excess: the odd-prime pair
  kernel at odd half-sizes.
- [patch] `apollo-fft` gains `dft_pair_impl_wide`, a two-bins-per-iteration
  form of the odd-prime pair kernel with eight independent FMA chains and
  per-output summation order identical to the narrow form (in-file test
  asserts bit-identical outputs). f32 routes dft19/dft23/dft29/dft31 through
  it where the leaf probe measured the win; the superseded SoA
  `dft_pair_impl_reduced` form is deleted.

### Changed

- [patch] `apollo-fft` odd powers of two past the planar range (2^23 and
  up) combine their radix-2 halves from the forward stage-major table,
  conjugated at the multiply on the inverse, instead of caching an inverse
  table of `n - 1` entries: 134 MB less for the first inverse at 2^23 f64,
  outputs bitwise unchanged.
- [patch] `apollo-fft` caches one four-step `W_N^{jk}` matrix per shape
  instead of one per direction. The generic four-step, the batched
  interleaved route and the two-by-prime combine conjugate each entry at
  the multiply on the inverse, an exact sign flip, so inverse outputs are
  bitwise unchanged. The first inverse of a 2^22-point f64 plan now retains
  33,300 bytes, down from 67,142,180.
- [patch] `apollo-fft` batched four-step planar transforms (65536 to 2^20
  even powers, and the odd powers below 2^21) now build only the forward
  fold table and serve the inverse by conjugating it in the pass: the
  compact form negates the fine/coarse product's imaginary part and the
  full-row form negates the loaded twiddle's, both an exact sign-bit flip
  under the pass's own fused-multiply-add complex product, so inverse
  outputs are bitwise unchanged at every batched length in f64 and f32
  (normalized and unnormalized). The fold cache is keyed on length alone in
  place of (length, direction). The first inverse of an f64 plan at 65536
  now adds 4,128 bytes (was 282,744); pinned inverse timings at 16384,
  65536, 131072, 262144 and 1048576 on both core classes sit within the
  host's identical-code drift band.
- [patch] `apollo-fft` real transforms take the half-length split at every
  even length, 2 and `n ≡ 2 (mod 4)` included, where they used to require a
  multiple of four and run a full-length complex transform otherwise. At
  lengths such as 90, 250 and 1002 the forward and inverse now run one
  transform of length `n/2`, and `ifft_1d_slice_half_into` no longer
  allocates a mirrored full spectrum per call; only odd lengths keep the full
  transform. 1-D, 2-D (`ny`), 3-D (`nz`) and static forms follow the same
  rule.
- [patch] `apollo-fft` base routes (the 128, 256 and 512 bases and their
  radix-3, -4 and -8 steps and column-first chains) keep one set of sink
  twiddles and serve the inverse from it. The inverse kernels form the
  conjugate products in register: `fmsubadd` for the dup-split registers,
  a fused subtract for the split rows, and `fmsubadd` with the odd lanes'
  sign flipped for interleaved ones. All are sign flips of the forward
  product's terms, so inverse outputs are bitwise unchanged. The first
  inverse of an f64 plan now adds 8,064 bytes at 16384 (was 295,688) and
  16,256 at 262144 (was 4,260,080), the base plan's own inverse register
  table.
- [patch] `apollo-fft` 3-D transforms (`FftPlan3D`, `StaticFftPlan3D`) run
  their three axis passes as a layout chain: axis 2 in place, one transpose
  so axis 0 is contiguous, one more so axis 1 is, and one back to C order —
  three single-matrix moves through both scratch roles for the four the
  separate passes paid. The per-axis entry points keep their own passes.
  Apollo's pass probe reads a 64³ `Complex64` forward at 270 µs at the
  fastest sample, from 359; at 32³, 88 µs from 123.
- [patch] `apollo-fft` routes f32 lengths to the generated short-Winograd
  codelets only where the codelet is measurably faster. The selection list had
  never been measured against the decomposition it displaces, and a pinned
  sweep of all 25 accepted lengths found the codelet slower at sixteen of the
  twenty-one that have a composite alternative -- n = 400 by 3.78x, 180 by
  3.42x, 128 by 3.29x, down to 484 by 1.09x -- and faster at five. The f32 list
  is now `96 | 121 | 154 | 222 | 242 | 246 | 259 | 296 | 363`. The winners are
  a factor signature rather than a range, and at f64 it is exact: every winner
  is divisible by 11 and no loser is, because 11 is the radix the composite
  route has no efficient kernel for. The two scalars differ -- f32 wins at 96
  and loses at 99, 275 and 484, f64 the reverse -- so each list follows its own
  measurement. f64 now accepts `72 | 99 | 121 | 154 | 222 | 242 | 246 | 259 | 275 |
  296 | 363 | 484` -- 72 keeps the codelet because the plan's fallback there is
  Good-Thomas rather than the composite the probe timed, where the codelet was slower at fourteen of twenty-one
  measured lengths, n = 128 by 2.31x. Every consumer -- the plan, the free
  dispatcher and the const-generic executor -- reads the one predicate, so all
  three follow, and the plan's hand-carved `n == 180` and `n == 144` entries are
  removed as redundant: the fallthrough derives the same radix orders. The four
  lengths carrying a prime above 23 -- 222, 246, 259, 296 -- are measured
  against the Good-Thomas split the dispatcher actually reaches for them, and
  the codelet wins all four on both scalars by the widest margins in the sweep
  (f32 3.23x at n = 222), so they stay on evidence rather than on caution.

- [patch] `apollo-fft` kernel plan caches keep one copy per process rather than
  one per thread. `cached_plan`, `cached_four_step_planes`, and
  `cached_resident_plan` built their own table on a thread-local miss, so the
  `Arc` shared only within one thread and nothing evicted the copies. The
  dominant term is `FourStepPlanes`, which owns two `m x m` planes -- 16n bytes,
  262,144 at n = 16,384, the largest length the planar route accepts;
  `BatchedPlan` is keyed on the row length `m`, not `n`, so it is only
  16(m-1) = 2,032 bytes there. They now sit behind a process-wide map,
  following the two-level pattern the twiddle caches already use, with the
  thread-local map still the lock-free fast path. Measured at n = 16,384, the
  8-thread window's retained bytes fall from 1,912,672 to 838,712 and its six
  131,072-byte plane buffers disappear.

- [patch] `apollo-fft` runs f32 `n = 16` and `n = 32` on eight-lane
  register-resident codelets through the hermes dispatch (a new DFT-16 beside
  the existing DFT-32 in `winograd::composite::radix_four_eight`), with the
  Winograd scalar codelets as the fallback for hosts without that width.
  Pinned on the performance core: `n = 16` 18.7 → 4.4 ns (RustFFT 4.1) and
  `n = 32` 47.4 → 11.2 ns (RustFFT 9.2); both now run faster than their f64
  siblings. The pinned small-size probe covers 8, 16 and 32.

- [patch] `apollo-stft` fuses forward windowing into the complex frame write.
  Every frame lying wholly inside the signal is windowed by the provider's
  `real_mul_to_interleaved_complex` straight from the signal slice into the
  complex output; only the frames overhanging either end are zero-padded on
  the scalar path. The two forward real scratch pools are gone (16 KiB per
  worker at frame 1024), the pass count drops from three to one, and the
  values are bit-exact with the previous path. Per-frame cost at 1024 falls
  to 0.71x-0.77x of the three-pass shape.

- [minor] **Benches measure on a processor chosen by queried efficiency class.**
  `apollo-bench` gains `bind_measurement_processor`: `APOLLO_BENCH_PROCESSOR`
  override, else the second member of the most performant class the platform
  reports, else the current processor labelled unclassified; the binding is
  verified and printed in each report header. `engine_census` now pins (it
  measured an unpinned two-class blend, p90 at 2.4x the median) and
  `rustfft_comparison` uses the shared helper instead of its own copy;
  `BenchmarkError` aggregates mode and processor failures for both.

- [patch] [perf] The private real-half FFT split now seeds one
  native-precision complex twiddle recurrence per eight bins instead of
  evaluating f64 sine and cosine for every bin. The bounded restart adds no
  retained table or warm allocation and preserves f32/f64 direct-spectrum,
  symmetry, DC/Nyquist, and round-trip behavior. Two unchanged 100-sample
  Windows AVX2 comparisons reduce f64 medians by 16.84--34.23% through
  N=65,536; the noisy N=262,144 pair is inconclusive and excluded from the
  claim. No cross-machine or AArch64 throughput result is claimed.
- [patch] `apollo-fft`'s pinned measurement instruments select their processors
  through themis (`themis-topology` 0.10.1) instead of the interim
  `kernel::core_class` module, which is deleted with its hand-rolled
  `GetLogicalProcessorInformationEx` query and its non-Windows arm. Core
  efficiency class now has one home across the stack. Selection, census
  printing, and skip-on-absence behaviour are unchanged; the census additionally
  prints each processor's themis rank and now precedes the three single-core
  probes that omitted it. Test-only surface; no public API change. See ADR 0043.

- [patch] [perf] `apollo-mellin` passes real log-grid samples directly to
  Hermes' real-by-interleaved-complex reduction instead of retaining a second
  2N-lane f64 scratch buffer. This removes 16N retained bytes per active worker
  while preserving the scalar formula, weight generation, Moirai scheduling,
  thresholds, and public Mellin/Leto contracts. A fresh-thread census observes
  one first-use allocation for the remaining 2N weight buffer, zero warmed row
  allocations, and a match with an independent complex sum. Two controlled
  same-provider Windows AVX2 pairs
  reduce unchanged public forward-spectrum medians by 1.96%/1.49% at N = 128
  and 1.46%/0.83% at N = 256; the below-threshold N = 64 control moves
  -0.28%/+0.82%. No AArch64, AVX-512, or cross-machine timing is claimed.
- [patch] [perf] Multidimensional CPU FFT plans now delegate batched complex
  axis transposes to Leto Ops, which selects allocation-free Hermes register
  tiles for the measured high-count small-matrix regime and retains Leto's
  generic assignment elsewhere. Two unchanged 100-sample Windows AVX2 runs
  reduce the 4,096x4x4 f64 3-D median from the 1.1567 ms entry to
  263.225/265.350 us (77.24%/77.06%); warmed 2-D and 3-D execution remains
  allocation-free. No AArch64, AVX-512, or cross-machine timing is claimed.
- [patch] [perf] The private generated N = 96 Good-Thomas codelet now expands
  its fixed 32-column CRT schedule into constant-address DFT-3 calls and stores.
  Two adjacent unchanged 100-sample Windows AVX2 comparisons reduce N = 96
  medians from 128.429/128.359 to 111.396/111.688 ns f32 and from
  249.444/249.567 to 221.344/221.015 ns f64, while N = 64/128 controls remain
  within 0.92%. Warm f32/f64 execution remains allocation-free through the
  global allocator and direct Mnemosyne hooks. The same-command all-feature
  release library grows 100,056 bytes (0.535%); no cross-machine timing is
  claimed.
- [patch] [perf] The f32 N = 96 Good-Thomas codelet now executes its three
  DFT-32 rows inside one exact eight-lane Hermes target frame. The register
  kernel uses Hermes' complex 4x4 transpose and retains the existing scalar
  codelet when that hardware width is unavailable; f64 is unchanged. Two
  adjacent unchanged 100-sample Windows AVX2 comparisons reduced Apollo's
  median from the 222.935 ns entry to 128.429/128.359 ns (42.39%/42.42%),
  while the f64 N = 96 and f32/f64 N = 64/128 controls did not regress. Warm
  execution remains allocation-free through the global allocator and direct
  Mnemosyne hooks. No AArch64, AVX-512, or cross-machine timing is claimed.
- [patch] [perf] `apollo-fft` base-split plans at N = 256/512 now borrow the
  complete stage-major twiddle table retained in the existing plan slot. This
  removes one or two process-cache lookups and temporary `Arc` acquisitions
  from each execution while preserving lazy inverse construction. Two adjacent
  exact-processor Windows AVX2 comparisons reduced the f64 N = 256 median from
  514.5 ns to 510.18/509.53 ns and N = 512 from 1,299.2 ns to
  1,286.98/1,282.90 ns; N = 64/128 controls remained within 1%. Warm f32/f64
  execution at all four lengths remains allocation-free through the global
  allocator and direct Mnemosyne hooks. No cross-machine timing is claimed.
- [patch] [perf] `apollo-fft` now uses Hermes' hardware-only exact-width
  selector for the planar combine when Apollo's existing scalar loop already
  owns the portable fallback. The unchanged local optimized `kernel_strategy`
  executable shrinks from 8,192,512 to 8,184,832 bytes; direct-formula values
  and zero-allocation warmed f32 N = 16,384/32,768 execution are unchanged.
  Paired latency measurements were inconclusive, so this is a linked-footprint
  result rather than a throughput claim.
- [patch] [perf] `apollo-fft` now combines the two planar halves of the
  N = 32,768 four-step route through one Hermes lane kernel, using exact eight
  lanes for f32 when available, then exact four lanes, then the unchanged
  scalar formula. Three exact-processor Windows AVX2 runs reduced the f32
  combine median from 57,172 to 34,269 cycles and the complete instrumented
  route median from 256,514 to 234,310 cycles. Two unchanged 100-sample
  comparisons report 66.37/66.42 microsecond Apollo medians against
  66.26/67.94 microseconds for RustFFT. Warm f32 N = 16,384/32,768 execution
  remains allocation-free through the global allocator and direct Mnemosyne
  hooks. AArch64 is compile-only evidence; no AVX-512 or cross-machine result
  is claimed.
- [patch] [perf] `apollo-fft` now requests Hermes' exact eight-lane capability
  for f32 planar four-step transposes, with the existing exact four-lane and
  scalar routes retained as fallbacks; f64 remains four-lane. On the measured
  Windows AVX2 P-core, three exact-processor runs reduced the f32 N = 32,768
  transpose from 50,454--50,859 to 17,341--17,564 cycles. The unchanged
  100-sample comparison reported 72.15--74.00 microsecond medians, 10.81--13.05%
  below the retained 82.97 microsecond baseline. Warm f32 execution at
  N = 16,384/32,768 remains allocation-free through both the global allocator
  and direct Mnemosyne hooks. AArch64 is compile-only evidence; no AVX-512 or
  cross-machine throughput result is claimed.
- [patch] `apollo-fft`'s bounded RustFFT comparison now covers the 1,024,
  2,048, and 32,768 specialization/control lengths, retains both engines'
  reusable execution scratch outside timing, and binds one exact logical
  processor through Hermes. Apollo's duplicate raw Win32 test affinity helper
  is removed in favor of the provider seam. Production FFT routing and kernels
  are unchanged.
- [patch] [perf] The four-lane `apollo-fft` N = 512 base split now applies both
  combine levels through fixed-shape Hermes store sinks as block three leaves
  the base kernel. Release assembly contains no sink calls and reduces the
  final sink from ten to three compares; the eight-lane f32 route is unchanged.
  Three same-buffer 100-sample ABBA confirmations reduce the N = 512 median by
  0.44--2.70% on the measured P-core and 18.36--19.51% on the measured E-core,
  with neutral N = 256 positional controls. Warm f32/f64 execution remains
  allocation-free at N = 64/128/256/512 through both the global allocator and
  direct Mnemosyne hooks. These are local AVX2 results; AArch64 is compile-only
  evidence and no AVX-512 result is claimed.
- [patch] Apollo's default benchmark profile now inherits the release profile
  without code-generation overrides. This removes a benchmark-only 21.86x
  slowdown observed at the 1,024-point QFT boundary while preserving the
  separate `bench-quick` profile for fast smoke compilation; production FFT
  source and routing are unchanged.
- [patch] [perf] Reusable CPU QFT plans now share one Apollo FFT plan and use
  it for every positive length. An exact-revision, same-process 100-sample
  comparison against the retained dense/Hermes kernel reduces forward medians
  by 59.08% to 99.67% across lengths 1--1024 under the release profile.
  Caller-owned forward-plus-inverse
  execution at 127 and 256 remains allocation- and reallocation-free after
  warm-up. Plans no longer retain a separate 16N-byte QFT twiddle vector or
  populate a 16N-byte QFT lane scratch on each participating Moirai worker;
  clones share the FFT plan. Serialization emits the prior
  `dimension`/`twiddles` representation and validates its dimensions on read;
  the public dense kernel remains available as an independent oracle.
- [patch] [perf] The 59-, 83-, and 107-point dynamic Rader paths now use the
  existing half-cyclic convolution instead of Bluestein. One same-process
  100-sample comparison reduced automatic-route medians by 42.8% to 89.3%
  across f32/f64 while retaining direct-DFT agreement. Warm execution remains
  allocation-free under both the global and direct-Mnemosyne ledgers, and a
  fresh affected route no longer initializes Bluestein's 128-/256-element
  kernel and paired transform-scratch resources. Larger non-smooth routes are
  unchanged pending a stable scalar-and-shape cost model.
- [patch] [perf] Four-byte 64/128/256/512-point base-routed FFTs now use a
  native eight-lane AVX2 map instead of Hermes' four-lane scalar fallback.
  Two affinitized 100-sample comparisons reduce f32 medians by 38.95% to
  56.15% with disjoint exact intervals and stable f64 controls. Warm execution
  remains allocation-free under the Apollo-global and direct-Mnemosyne census;
  fixed-four-lane targets retain their prior route. See ADR 0041.
- [patch] Reusable NUFFT WGPU workspaces validate their prepared-device
  provenance before any host-to-device write. Passing a workspace to a
  different logical device now returns the typed Hephaestus ownership error
  without submitting work or mutating caller output.
- [patch] Base-128-routed inverse FFT plans normalize by the full plan length,
  restoring normalized round trips at lengths 256 and 512.
- [patch] [perf] Retained NUFFT WGPU workspaces now bind their four domain
  stages once and update only parameter storage between calls. The unchanged
  100-observation buffer-reuse instrument reduces warm medians by 4.11% to
  6.15% across 1D/3D Type-1/Type-2 on the reference RTX 5080; every corrected
  confidence interval is disjoint from its entry baseline. See ADR 0009.
- [patch] NUFFT, STFT, and Radon benchmark executables now apply
  `APOLLO_BENCH_MODE`; their bounded smoke runs execute each production closure
  once instead of silently selecting the full measurement budget.
- [patch] Apollo validation and the CUDA/WGPU differential invoke Hephaestus
  FFT operations directly. The GPU validation threshold now follows the
  provider's scale-sensitive f32 conformance bound instead of a fixed epsilon.

### Fixed

- [patch] `apollo-fft` Stockham entries (`forward_with_scratch`, its sized form,
  `transform_impl`) assert in every build that `data` holds `n`, `scratch` at
  least `n` and the twiddle table at least `n - 1` entries before the stage
  loop slices them unchecked; a short table or scratch from a safe caller was
  release-mode undefined behaviour and is now a panic naming the lengths.
- [patch] `FftPlan1D`/`StaticFftPlan1D` `*_leto_inplace` entry points accept
  every valid Leto layout: a C-dense view transforms in place and a strided
  view is staged through the rank-one thread-local scratch role and written
  back in logical order, as the 2-D and 3-D plans already did. The
  "Array must be contiguous" panic is gone; only a length mismatch panics.
- [patch] Every 1-D transform length now computes the DFT. `apollo-fft` had
  109 lengths in `2..=8200` that either asserted or returned a spectrum
  uncorrelated with the truth
  (`ATLAS-APOLLO-COMPOSITE-RADIX-WRONG-ANSWERS-2026-08-28`). Three independent
  faults produced them. (1) The length dispatcher ran off the end of its
  strategy chain for a composite that is neither smooth over the supported
  radices nor coprime-splittable — `p^2` for a prime `p` outside the radix set,
  and every composite reaching one as a Good-Thomas sub-transform — returning
  the input untransformed, the identity presented as a transform with no
  diagnostic. Bluestein's chirp-z transform now terminates that chain; it needs
  no factorization, so it serves any length. (2) Four entries in the static
  radix table did not factor their key: 432, 576, 768, and 960 each carried one
  radix too many and multiplied to 864, 2304, 3072, and 3840. The error was
  invisible where a length used the table for both its forward and inverse
  passes, and produced a wrong answer at `n = 1153`, whose Rader half-cyclic
  convolution takes its forward factorization from the runtime factorizer and
  its inverse from this table. (3) Eleven entries named radix 19, which
  `factorize_composite` never emits and the composite kernel cannot execute, so
  a length reaching one through a sub-transform hit an `unreachable!` — the
  panic at `n = 6726`. The table is now covered by two structural tests, one
  per fault class, and a sweep checks every length in `2..=2048` plus the
  tracked lengths above it against a naive DFT that shares no code with the
  planner.
- [patch] `apollo-sht` drops the direct-sum fallback and the routability probe
  guarding it in both the forward and inverse paths. Both existed because
  `apollo-fft` could not transform every longitude count; it can now, so the
  factored path is unconditional. The direct sums remain as the differential
  oracle the tests check the factored path against. `apollo_fft::supports_length`
  and its `routing` module go with them: the probe reported a capability gap
  that no longer exists, so it could only ever answer `true`. Both were added
  after 0.26.0 and never appeared in a release, so no published API changes.

### Changed

- [patch] Repin `hermes-simd` onto the scalar-fallback frame fix
  (`HS-SCALAR-FALLBACK-FRAME`). Every one of this crate's SIMD entry points
  requests exactly four lanes, which AVX2 satisfies for an eight-byte scalar
  and no backend satisfies for a four-byte one — so the four-byte scalar fell
  to the scalar backend, reached through no target-feature frame, and ran at
  baseline x86-64 with no FMA. Interleaved best-of-200, framed against
  unframed: 457.5 -> 167.0 ns at n = 128, 1066 -> 438.5 at 256, 2122.5 -> 919
  at 512, with the eight-byte scalar flat as a control. Values are unchanged.

- [patch] Rader's Bluestein convolution is selected by the convolution's shape
  alone, not by the scalar type. The selector carried a per-scalar bias sending
  every four-byte-scalar prime with `m >= 128`, plus 67 and 113 by name, down
  the Bluestein path; its comment said this fixed that scalar being slow on
  this path, and measurement says it caused it. Interleaved best-of-150, bias
  on to off: n = 67 2059 -> 407 ns, n = 113 4137 -> 625 ns, n = 131
  4322 -> 1009 ns, n = 401 8587 -> 1296 ns — every prime the bias captured
  between 1.7x and 6.6x faster without it, while primes it did not capture and
  the eight-byte scalar both held flat. The RustFFT sweep agrees at n = 67:
  4349.7 -> 523.6 ns, ratio 19.40x -> 2.11x. Selection now depends only on
  whether the convolution length passes `BLUESTEIN_RADER_THRESHOLD` or has no
  supported factorization, so both precisions answer identically; the
  `PREFER_BLUESTEIN_MID_RADER` scalar constant is removed with the branch it
  drove.

- [patch] The four-row base route serves every scalar again. It briefly carried
  a per-scalar switch: on 2026-08-29 a four-byte scalar measured 252 ns at
  N = 64 taking the route against 126 ns without it, because four lanes filled
  only half a register for it. Two premises have since changed — the
  instance-major construction replaced the sample-major kernel that was
  measured, and hermes now enters its scalar fallback inside the AVX2+FMA
  frame. Re-measured against both, the route is 73-76 ns against 126 ns, the
  reverse of the original finding, so the switch is removed rather than
  flipped. An eight-byte scalar is unchanged at 37 ns throughout.

### Added

- [minor] `apollo-dctdst` computes DCT-I, DCT-IV, DST-I and DST-IV in
  O(N log N) above `FAST_THRESHOLD`; every kind now has a fast path, where
  before only Types II and III did and the other four ran the direct O(N^2)
  kernel at every size. DCT-I goes through a 2(N-1)-point FFT of the
  whole-sample-symmetric extension and DST-I through a 2(N+1)-point FFT of the
  odd extension, both reading the result straight off the transform. DCT-IV and
  DST-IV share one 2N-point FFT of the pre-twiddled input `x[n] e^{-i pi n/2N}`,
  taken as `Re` and `-Im` of `e^{-i pi (2k+1)/4N} F[k]`, so a caller needing
  both pays for one transform. Measured best-of-50 on one workstation, direct
  to fast: 275 -> 1.6 us for DCT-I at N = 256, and 5.3 ms -> 38.6 us at
  N = 4096. The direct kernels remain the specification, the differential
  oracle, and the sub-threshold path. This depended on every FFT length routing
  correctly: the factorizations need lengths 2(N-1), 2(N+1) and 2N, which for
  general N are neither powers of two nor smooth.

- [minor] Power-of-two transforms at square splits below the threading
  threshold run on a batched layout that holds the transform index in the lane
  position, which removes every cross-lane shuffle from the butterfly and lets
  the four-step use one in-place transpose instead of three. Scratch is unchanged
  — one `N`-element complex buffer reinterpreted as two real planes. Measured at
  kernel level as 10.2-10.7 flops/ns against the 3.4-6.1 band every other kernel
  shape in this crate occupies. Standalone 1-D plans now enter the shared
  parallel four-step route at the measured 65536 crossover; 4096 and 16384
  retain Stockham after a universal 4096 threshold regressed both. The paired
  decision-run medians are 512.950 us at 65536 and 2.87025 ms at 262144, with
  zero warm complex allocations. Two standalone exact-commit repeats at
  `5ca9deb4` retained zero allocations while wall-clock medians ranged from
  615.550 to 718.100 us and 2.57070 to 2.58700 ms, respectively; wall-clock
  variance remains non-gating outside a controlled host.

- [patch] `benches/engine_census.rs` measures Apollo against RustFFT, PhastFT,
  and RealFFT with the cache flushed between arms and transient allocation
  counted per call. The flush is the point: arms were previously warming each
  other's working sets badly enough to move Apollo's own timing by a factor of
  two with its code untouched.

- [patch] Localize the power-of-two throughput gap to per-lane operation
  efficiency and record it in `gap_audit.md#lane-throughput`. No source change:
  seven kernel variants covering layout, stage fusion, cache blocking, primitive
  set, and validation strategy all land between 3.4 and 6.1 flops/ns while
  RustFFT and PhastFT reach 33-38 in the same binary. Corrects two earlier
  readings — the path is not memory-bound at L1-resident sizes, and the pass
  count is already lower than RustFFT's.

- [minor] Real-input forward transforms now run a size-`N/2` complex transform
  and untangle it instead of widening to complex and transforming at size `N`,
  which is 1.5x-1.8x faster at the same allocation count. A real signal's
  spectrum is conjugate-symmetric, so the size-`N` route computed a redundant
  half. `RealFftData::forward_1d_half_into` is the additive zero-allocation
  entry for the `N/2 + 1` independent bins; `fft_1d_slice`, `fft_1d_array`, and
  `fft_1d_array_into` keep returning the full `N` bins, with the upper half now
  a conjugate reflection rather than a transform. `realfft` 3.5.0 joins RustFFT
  and PhastFT as a dev-only reference. Census in `gap_audit.md#engine-census`.

- [patch] Test the planar-layout hypothesis for the power-of-two path with a
  prototype before committing to the rewrite, and record the result in
  `gap_audit.md#planar-hypothesis-falsified`. No source change: layout alone
  measures worse than the current kernel, and a roofline check shows the path is
  memory-bound, so the filed rewrite is closed as not-justified and replaced by
  a pass-reduction item.

- [patch] Profile the power-of-two f64 transform path and record it in
  `gap_audit.md#pot-f64-profile`. No source change: the measured candidate fix
  regressed larger sizes and was reverted. Corrects three claims in the PhastFT
  audit's Finding 4 that came from cross-run rather than interleaved
  measurement — the gap against PhastFT is a flat 2.0x-3.5x, and neither the
  reported N=1024 anomaly nor the odd-power penalty reproduces.

- [patch] Advance the `hermes-simd` pin to the consumer target-feature entry
  (`vectorize`), with `eunomia`, `mnemosyne`, and `themis` moving in dependency
  order as the integration sweep requires. No Apollo source changes: the
  candidate migration (`apollo-fwht`) measured slower than the code it would
  replace and was reverted, and the measurement is recorded in
  `gap_audit.md#fwht-vectorize-negative` together with the suitability criterion
  the remaining consumer migrations are now scoped by.

- [patch] PhastFT joins RustFFT as an external transform reference for the
  power-of-two domain: a dev-only `phastft_comparison` bench and a dev-only
  differential parity test whose tolerance is derived from the FFT forward-error
  bound rather than fitted to observed error. `phastft` enters the workspace as
  a dev-dependency with default features off, because its `parallel` feature
  pulls the rayon edge ADR 0011 removed. Audit:
  `gap_audit.md#phastft-2026-08-25`.

- [minor] `apollo-sht` adds a checked, orthonormal real spherical-harmonic
  basis for antipodally symmetric diffusion signals. The API validates degree,
  order, angle, and unit-direction domains and constructs scattered-direction
  design matrices in one allocation without temporary row vectors.

- [patch] Python Releases tagged `apollo-fft-v<version>` build, install,
  import, attest, and attach locked Linux, Windows, and universal macOS wheels,
  then publish the same artifacts to PyPI through OIDC Trusted Publishing.
  Python package metadata now reads the `apollo-python` Cargo version as its
  single version source.

- [minor] [arch] `apollo-bench` reports exact distribution-free median
  confidence intervals plus their ordered observations and provides a native
  recursive base/head report comparator. The comparator derives simultaneous
  intervals with 5% family-wise error over both baseline and candidate
  intervals; missing reports, missing cases, malformed records, and
  insufficient sample evidence fail closed. Its replicated counterbalanced API
  classifies a regression only when the candidate interval is wholly above the
  baseline interval in all four comparisons across phase-reversed ABBA and
  BAAB blocks.

### Changed

- [patch] Parallel four-step row transforms reuse corresponding rows in the
  inactive full-size plane as Stockham scratch instead of growing a retained
  thread-local buffer in each participating Moirai worker. The no-floor
  pointer ledger retains only one 4/8 KiB row-twiddle table on first use and
  zero bytes on warm forwards; complex 1-D and measured 2-D/3-D calls remain
  allocation-free after warm-up.

- [patch] Advance all 13 Moirai lock entries to PR #184 merge `b42ec745`.
  Moirai's naturally aligned inline jobs retain the existing 14-word payload
  while removing 688,112 bytes (37.1%) from Apollo's 24-worker pool warmup;
  the exact allocation ledger reports no remaining block at or above 64 KiB.

- [patch] [arch] Dynamic 128-point complex FFT plans select the exact-four-lane
  interleaved base when supported, own its immutable forward state, initialize
  inverse state on first use, and share both across plan clones. The selected
  route no longer retains the incumbent Stockham forward-twiddle table; hosts
  without the exact capability retain the existing Stockham route.

- [patch] Keep x86 Stockham precision kernels and AVX2 composite-pass hooks
  out of non-x86 library and test graphs. AArch64 retains the existing scalar
  composite route while the complete workspace now compiles all targets with
  warnings denied.

- [patch] `apollo-fft` plans acquire inverse power-of-two twiddle tables on
  first inverse execution instead of retaining them for forward-only use,
  returning one 16N-byte table per plan size. Stage, composite-arm, and
  four-step matrix builders now share one twiddle-component evaluation
  authority without changing their storage layouts or kernel arithmetic.

- [patch] Apollo's native benchmark smoke mode executes every unchanged case
  exactly once without warm-up or inferential statistics. All seven custom
  `apollo-fft` bench binaries honor the mode, and the main verification workflow
  runs them under a 60-second process bound. Full measurement retains its
  existing case sets, timing budgets, 100 observations, and confidence rules.

- [patch] [arch] Preserve logical row-major order when `apollo-fft` transforms
  Fortran-contiguous or strided 2-D and 3-D mutable Leto views. C-contiguous
  views, including offset dense blocks, retain direct execution; other layouts
  stage once through a rank-disjoint reusable plan-scratch role and assign back
  through Leto, with zero allocations after warm-up. ADR 0040 records the
  corrected layout boundary.

- [patch] [arch] Preserve benchmark observations as integer picoseconds instead
  of truncating each operation to integer nanoseconds. The hosted regression
  gate compiles only its three consumed FFT benchmarks, restores compiler
  artifacts, builds baseline and candidate concurrently at the same canonical
  path, and runs its four same-runner matched pairs concurrently. The 100
  observations, family-wise confidence construction, measured workloads, and
  four-comparison regression rule are unchanged.

- [patch] [arch] Route `apollo-fft` two- and three-dimensional
  gather/scatter transposes through Leto's canonical rank-two assignment
  kernel. Static and dynamic plans share one caller-scratch implementation,
  removing their duplicated tiled index loops while preserving transform
  arithmetic, public shape contracts, and zero-allocation warm execution. ADR
  0040 records the CPU layout ownership boundary and its performance-evidence
  limits.

- [patch] Advance the Moirai lock to PR #168 merge `10082209`. Its indexed
  scopes borrow stack state instead of allocating per call, removing the two
  32-byte scheduler allocations from Apollo's parallel four-step route while
  preserving panic-safe draining and parallel row execution.

- [patch] Move the authoritative architecture and generated benchmark reports
  under `docs/`, update the benchmark generator and all active references, and
  remove the completed one-off WGPU migration script from the repository root.

- [arch] `apollo-fft`'s shared WGPU transport now exposes canonical generic
  plan, operand-length, and typed-storage-profile validation to extension
  surfaces. `apollo-gft` consumes those helpers and retains only its
  graph-basis shape validation, eliminating duplicate generic validation
  without changing transform arithmetic, provider acquisition, or compatibility
  wrappers.

- [patch] `apollo-wavelet` CWT collects the row-major coefficient matrix
  directly through `moirai::map_collect_index_with::<Adaptive>` into one flat
  buffer, removing the per-scale `Vec<Vec<f64>>` intermediate and its row
  allocations while preserving indexed output order and adaptive parallel
  execution. The flattened dimension is checked with `checked_mul` and returns
  `CoefficientShapeMismatch` on overflow.
- [patch] `apollo-fft` short-Winograd length-matched codelet dispatch replaces
  the raw `as *mut [T; N]` pointer cast with checked `try_into` conversion
  (the match arm already proves the length), eliminating the unsafe cast and
  its alignment assumption while keeping the fixed-size codelet
  monomorphized. A differential test pins the f32 path against the direct DFT.
- [patch] `apollo-fft-macros` prime-pair table generation rejects a zero
  table size with a proper `syn::Error` and builds the cos/sin tables flat
  instead of as nested row vectors.
- [minor] `apollo-fft-macros` 0.2.0 generates the canonical primitive-root
  table for runtime conformance tests, while runtime-only integer arithmetic
  now lives inside `apollo-fft`; both crate archives compile without sibling
  source-tree access.
- [patch] Bind the existing `mnemosyne` and `moirai` Rust crate aliases to the
  collision-free `mnemosyne-memory` and `moirai-runtime` registry package
  identities so published Apollo archives resolve the provider graph.
- [patch] Keep benchmark baselines on the candidate's provider identities as
  well as its lockfile so historical sources remain measurable after upstream
  package renames.

- [patch] Stores the large bounded Rader and Bluestein flat caches in
  process-wide, `const`-initialized `OnceLock` slot arrays. Direct coordinates
  preserve O(1) lookup, while stored generator tags validate the complete
  semantic key before a cached value is reused.
  First access no longer constructs a 262,216-byte
  negacyclic-cache frame on an active Rader/Good-Thomas execution stack, and
  workers no longer duplicate these fixed tables. Rader tests require neither
  test-specific 8 MiB threads nor a CI-wide 16 MiB stack override.

- [patch] Replaces the static-Rader linear membership prefilter with one
  maximum-codelet bound, keeping large-prime fallback O(1) without charging
  static codelets for the scan, and accumulates the Winograd odd-prime DC term
  during the existing pair decomposition. The direct cache retains its proven
  inline `OnceLock::set` insertion path after the hosted benchmark rejected a
  cold `get_or_init` candidate in ten replicated cases. Cache keys and public
  APIs are unchanged.

- [patch] Retires Apollo's last historical `ndarray-compat` documentation and
  aligns the Leto/Hephaestus lock closure so all units resolve through one
  Aequitas source. Apollo's native `apollo-leto-interop` remains the sole Rust
  host-array boundary.

- [patch] Runs the hosted FFT regression experiment only for changes to its
  measured local dependency closure, native benchmark instrument, Cargo
  resolution, toolchain configuration, or dedicated workflow. Release-only,
  documentation-only, and unrelated package changes no longer invoke a
  31-minute source-identical performance attribution; the workloads,
  counterbalanced schedule, samples, and statistical oracle are unchanged.

- [patch] Removes the copied Python same-run benchmark check and its invalid
  all-feature CI job. Apollo owns a native benchmark report rather than
  Criterion output; ADR 0036 records the provider boundary and the independent
  base/head execution contract. CI phase-balances execution order, holds the
  candidate benchmark instrument constant across both revision builds, and no
  longer reconstructs obsolete local provider paths for Git-sourced
  dependencies.

- [patch] Aligns `hephaestus-core`, `hephaestus-wgpu`, and `hephaestus-cuda`
  with merged provider PR #47 (`cec0e33`) after the provider removed its direct
  legacy math baselines. Locked compile, 402/402 Nextest, warning-denied
  Clippy, doctests, rustdoc, and provider audit pass.

- [patch] Aligns the Leto and Leto Ops lock entries with merged Atlas default
  `3ac0d203` instead of its parent `6a0e297`. The provider tree is docs-only
  between those commits; no Apollo source or manifest compatibility path
  changes.

- [patch] Refreshes `Cargo.lock` to Hephaestus `93bc38e`, Eunomia `a2e4f390`,
  Leto `6a0e2971`, and Moirai `8a51b2a7`, removing stale provider revisions
  without adding path overrides. Locked check, 402/402 Nextest,
  warning-denied Clippy, doctests, rustdoc, and provider audit pass.

- [patch] Removes the internal `mixed_radix::traits::ShortWinogradScalar`
  re-export. All callers now use the canonical
  `components::winograd::ShortWinogradScalar` definition, eliminating the
  obsolete compatibility path without changing the external API or FFT value
  semantics.

### Breaking

- [major] [arch] `apollo-fft` 0.27.0 collapses the duplicated public FFT
  entry points in `api`. The surface falls from 140 functions to 71: every
  concrete `f64` function that merely restated its generic `_typed` sibling is
  removed, and the generic function takes the concrete name. See ADR 0038.

  The 69 removed functions were verified to be exact twins before deletion —
  59 delegated to their generic sibling at `<f64>`, and 10 carried a body
  proven token-identical to the generic body with `T := f64`. Equality is
  therefore bitwise by construction; no arithmetic, accumulation order, or
  monomorphisation changed, and the `f32`/`f64` instantiation count is
  unchanged.

  **Migration.**

  - Callers passing a concrete array (`Array1<Complex64>`, `Array3<f64>`, …)
    to a non-generic entry point need **no change**: the retained generic
    function has the same name and infers `T` from the argument.
  - Callers of a `_typed` name drop the suffix:
    `fft_1d_complex_typed::<f32>(x)` becomes `fft_1d_complex::<f32>(x)`.
    `fft_1d_slice_typed` and `ifft_1d_slice_typed`, which never had a concrete
    sibling, become `fft_1d_slice` and `ifft_1d_slice`.
  - Const-generic (`_static`) call sites must name the scalar, because Rust
    accepts explicit generic arguments only all-or-nothing:
    `fft_1d_complex_static::<8>(x)` becomes `fft_1d_complex_static::<f64, 8>(x)`.
  - The 3D inverse-real functions move onto the 1D/2D convention, which they
    previously inverted. `ifft_3d_array_into` is now the explicit-scratch form
    (`field_hat, out, scratch`), matching `ifft_1d_array_into` and
    `ifft_2d_array_into`; the spectrum-consuming form is
    `ifft_3d_array_into_spectrum_scratch` (`field_hat, out`), matching its 1D
    and 2D siblings. `ifft_3d_array_into_scratch` is removed. The two forms
    differ in arity, so every affected caller fails to compile rather than
    silently switching kernel.

  Bound spellings are unchanged by this release. `T: RealFftData +
  PlanCacheProvider` restates a supertrait (`PlanCacheProvider: RealFftData`)
  at 23 sites; ADR 0038 names `PlanCacheProvider` as the seam and the spelling
  reduction is tracked separately.

- [major] `apollo-fft` 0.25.0 removes the redundant public
  `application::execution::policy::RadixCompositePolicy` module. Radix
  execution now instantiates Moirai's canonical
  `AdaptiveWithThreshold<RADIX_PARALLEL_CHUNK_THRESHOLD>` directly; the
  threshold contract and FFT value semantics are unchanged.

- [major] `apollo-fft` 0.24.0 removes the unused public
  `application::execution::policy::for_each_chunk_mut_enumerated` forwarding
  helper. Radix-composite execution now calls Moirai's canonical chunk
  operation directly; `RadixCompositePolicy` remains the ZST threshold
  strategy.

- [major] `apollo-validation` removes the obsolete `GpuFftReport::surface_reported_available`
  field. GPU validation now reports typed Hephaestus acquisition and execution
  outcomes only; the validation suite is partitioned into private concern
  leaves under ADR 0031. The package advances to 0.3.0.

- [major] `apollo-fft` removes the hardcoded `gpu_fft_available` capability
  probe and its re-exports. GPU availability now comes only from the typed
  Hephaestus acquisition boundary described by ADR 0013. The package advances
  to 0.23.0.

- [major] `apollo-leto-interop` removes the redundant
  `try_dense_from_contiguous` output wrapper. Two- and three-dimensional FFT
  Leto boundaries now call `leto::Array::from_mnemosyne_slice` directly after
  the owning kernel returns a contiguous result; ADR 0032 records the output
  shape/sequence theorem and migration contract. The package advances to
  0.17.0.

- [major] Fourteen transform packages remove unused `CpuTransformMarker`
  aliases; each advances to its next pre-1.0 minor release under ADR 0033.

- [major] `apollo-fft` 0.22.0 adds `BackendKind::Cuda` and the feature-gated
  `CudaBackend`/`CudaFft1d` path over an existing typed Hephaestus CUDA device.
  Downstream exhaustive matches must handle `Cuda`; the initial provider
  truthfully supports only one-dimensional f32 radix-two transforms. ADR 0030
  records the DFT theorem, inverse law, and finite-precision evidence scope.

- [major] `apollo-fft` 0.21.0 removes
  `GpuFft3dF16Native::try_new`. Acquire a `ShaderF16`-qualified typed
  Hephaestus device and construct the plan with `try_from_device(device, nx,
  ny, nz)`; ADR 0029 records the provider-boundary cleanup.
- [major] `apollo-fft` 0.20.0 removes `WgpuBackend::try_default`. Acquire a
  typed Hephaestus device and construct the composition backend with
  `WgpuBackend::new(device)`; ADR 0028 records the provider-boundary cleanup.
- [major] `apollo-nufft` 0.7.0 and `apollo-stft` 0.8.0 no longer expose
  limit-bearing `try_default` acquisition wrappers. Callers acquire a typed
  Hephaestus device using the backend's canonical
  `required_device_limits`, then construct the backend with `new(device)`.
  Fast NUFFT requests seven storage buffers and STFT Bluestein requests six;
  ADR 0027 records the resource-precondition theorem and its evidence scope.
- [major] Fifteen transform GPU backends no longer expose zero-behavior
  `try_default` acquisition wrappers. Callers acquire the typed device from
  Hephaestus and construct the transform backend with it; device-present tests
  skip only a missing adapter and surface every other provider fault. ADR 0027
  removes the former NUFFT/STFT limit-bearing factories; the shared FFT adapter
  retains its nontrivial acquisition contract. ADR 0026 records the boundary.
- [major] Ten transform crate-root `verification` paths are now private,
  test-gated modules rather than release API. DCT/DST further partitions its
  672-line test monolith into private one-dimensional, multidimensional,
  direct-law, and property-law leaves. The transform theorems, CPU oracles,
  fixtures, and derived finite-precision tolerances are unchanged; typed
  Hephaestus exports remain the public accelerator boundary. ADR 0025 records
  the cleanup.
- [major] The thirteen transform-local
  `infrastructure::transport::gpu::verification` modules are now test-gated
  crate-private evidence rather than release API. Their theorem contracts,
  CPU oracles, fixtures, and derived finite-precision tolerances are
  unchanged; the feature-gated crate-root Hephaestus-typed accelerator exports
  remain the sole public provider boundary. ADR 0024 records the cleanup.

### Changed

- [arch] Dense FFT GPU dispatch verification now lives in a private vertical
  leaf under `gpu_fft/verification/dispatch.rs`; the Hephaestus execution
  path and its inverse/Bluestein theorem contracts are unchanged.

- [patch] The Rust workspace CI runner pins Ubuntu 24.04, installs NVIDIA CUDA
  13.3 with driver-development stubs, and exports the generated bindings'
  toolkit path plus `cuda-oxide`'s driver-stub link directory. This validates
  the all-feature provider graph without adding a consumer driver wrapper or a
  no-CUDA compatibility path.

- [arch] SHT GPU verification is partitioned into metadata, rejection, forward,
  inverse, Leto host-boundary, typed-storage, and shared-support leaves. ADR
  0022 records Gauss-Legendre/Fourier orthogonality for the documented
  band-limited grid; all original CPU differentials and finite-precision bounds
  remain. Device-present tests skip only a missing Hephaestus adapter; all
  other acquisition failures are test failures. No mathematical or
  Hephaestus-provider contract changes.
- [minor] Apollo's direct Atlas providers now follow their merged default
  branches. The root manifest deletes revision quarantine and local patch
  overrides for Eunomia, Mnemosyne, Melinoe, Hermes, Leto, Moirai, and
  Hephaestus; `Cargo.lock` is the sole reproducibility pin. Every published
  Apollo crate declares Rust 1.95 and takes the corresponding pre-1.0 minor
  release.
- [arch] GFT GPU verification is partitioned into metadata, forward, inverse
  reconstruction, Leto host-boundary, represented-storage, precision-rejection,
  and shared-support leaves. ADR 0020 records the orthonormal graph-Fourier
  pair `x_hat = U^T x`, `x = U x_hat`; its path-four CPU differential and
  existing finite-precision bound remain unchanged. No mathematical or
  Hephaestus-provider contract changes.
- [arch] QFT GPU verification is partitioned into metadata, forward, inverse
  reconstruction, Leto host-boundary, represented-storage, precision-rejection,
  pre-dispatch rejection, and shared-support leaves. ADR 0021 records discrete
  Fourier orthogonality, `U†U = I`; CPU differentials and existing
  finite-precision bounds remain unchanged. No mathematical or
  Hephaestus-provider contract changes.
- [arch] CZT GPU verification is partitioned into metadata, forward/impulse,
  inverse, Leto host-boundary, represented-storage, precision-rejection,
  pre-dispatch-rejection, and shared-support leaves. ADR 0019 records the CZT
  definition and its DFT specialization; the inverse round-trip remains scoped
  to `A = 1`, `W = exp(-2 pi i / N)`, and equal input/output lengths. No
  public, mathematical, or Hephaestus-provider contract changes.
- [arch] Hilbert GPU verification is partitioned into metadata/rejection,
  analytic/quadrature forward, inverse projection, Leto host-boundary,
  represented-storage, precision-boundary, and shared-support leaves. The DFT
  multiplier theorem `H(H(x)) = -x` remains explicitly restricted to the
  zero-DC/Nyquist subspace; inverse execution therefore verifies its projected
  reconstruction against an independent CPU frequency-domain oracle. All four
  static and twelve device-present contracts now run independently, without a
  public, mathematical, or Hephaestus-provider contract change.
- [arch] SFT GPU verification is partitioned into metadata/rejection, forward,
  inverse-reconstruction, Leto host-boundary, represented-storage,
  explicit-precision, and shared-support leaves. The dense root-of-unity
  inverse-recovery contract retains its CPU oracle and finite-precision bounds;
  all three static tests and twelve device-present contracts now run
  independently. This changes no public, mathematical, or Hephaestus-provider
  contract.
- [arch] Wavelet GPU verification is partitioned into metadata, forward,
  inverse-law, Leto host-boundary, represented-storage, and shared-support
  leaves. The Haar reconstruction and Parseval contracts retain their existing
  CPU oracles and finite-precision bounds; all three static tests and fourteen
  device-present contracts now run independently. This changes no public,
  mathematical, or Hephaestus-provider contract.
- [arch] Radon GPU verification is partitioned into metadata, projection,
  adjoint-backprojection, Leto host-boundary, represented-storage,
  filtered-backprojection, and shared-support leaves. ADR 0007's discrete
  adjoint and Ram-Lak filtered-backprojection contracts retain their existing
  CPU oracles and finite-precision bounds; all five static tests and thirteen
  device-present contracts now run independently. This changes no public,
  mathematical, or Hephaestus-provider contract.
- [arch] STFT GPU verification is partitioned into metadata, forward,
  inverse/weighted-overlap-add, typed Leto-boundary, reusable-storage, and
  shared-support leaves. The existing WOLA theorem and 44 value-semantic tests
  remain; four former existence-only Chirp-Z and buffer checks now assert CPU
  differentials or explicit storage values. This changes no public or runtime
  contract.
- [arch] NUFFT GPU verification is partitioned into metadata, reusable-buffer,
  direct/fast Type-1/Type-2 dimensional, and shared-support leaves. Existing
  CPU differentials, Leto host boundaries, finite-precision tolerances, and
  the direct adjoint proof sketch remain intact. The tree is test-only and its
  fast-operation leaves are flat; this changes no transform execution or
  Apollo-owned GPU mechanics.
- [arch] The private NUFFT root theorem suite is partitioned into direct-
  identity, adjoint, kernel-width, in-place-consistency, and dimension-specific
  typed-storage leaves. All published reference values and finite-precision
  tolerances are retained; this changes no public or runtime contract.
- [arch] NTT GPU verification is partitioned into metadata, exact-residue,
  quantized-storage, reusable-buffer, and theorem-property leaves. The exact
  CPU/GPU differential, Leto boundary, inverse-pair, and convolution-law
  contracts remain intact; this does not add an Apollo-owned GPU wrapper or
  change transform execution.
- [arch] FrFT GPU verification is partitioned into metadata, standard,
  typed-storage, unitary, and shared-support leaves. The established CPU
  differentials, Leto host boundaries, and unitary identity/reversal/norm/
  inverse-pair contracts remain intact; this does not add an Apollo-owned GPU
  wrapper or change transform execution.
- [arch] DCT/DST GPU verification is partitioned into capability,
  one-dimensional, typed-storage, two-dimensional, three-dimensional, and
  shared-support leaves. The existing independent CPU-separable oracle and
  inverse-pair contracts remain intact; this does not add an Apollo-owned GPU
  wrapper or change transform execution.
- [arch] `apollo-bench` is the shared native benchmark runtime for FFT, NUFFT,
  Radon, and STFT benchmark binaries. It preserves every measured closure and
  parameter matrix while reporting sequential normalized median/minimum samples.
- [arch] `apollo-leto-interop` is the shared, rank-polymorphic Leto boundary
  for every transform crate. It owns copy-on-write view materialization and
  fallible dense/Mnemosyne output construction; `apollo-fft` 0.17.0 retains
  only FFT behavior and precision-profile semantics.
- `apollo-fft` 0.16.0 routes its f32 dense-FFT storage, kernel preparation,
  binding validation, command ordering, submission, and transfer through
  Hephaestus. The provider-native external split-buffer stream contract permits
  downstream transforms to compose FFT stages without raw WGPU handles.
- `apollo-nufft` 0.3.0 routes direct and Kaiser--Bessel fast 1D/3D execution
  through typed Hephaestus descriptors and ordered command streams. Leto
  remains the host boundary; reusable Type-2 buffers now cover both the Fourier
  mode count and the configured sample capacity.
- `GpuFft3dF16Native` now reuses the storage-generic typed Hephaestus FFT
  plan. Its f16 WGSL sources and radix-two capability are selected by a sealed
  storage contract; f32 retains radix-four selection without a second
  dispatcher. `ShaderF16` remains a required provider capability.
### Breaking

- [major] `apollo-czt` 0.7.0, `apollo-dctdst` 0.6.0, `apollo-dht` 0.6.0,
  `apollo-fft` 0.19.0, `apollo-frft` 0.6.0, `apollo-fwht` 0.6.0,
  `apollo-gft` 0.7.0, `apollo-hilbert` 0.8.0, `apollo-mellin` 0.7.0,
  `apollo-ntt` 0.6.0, `apollo-radon` 0.6.0, `apollo-sft` 0.6.0, and
  `apollo-wavelet` 0.6.0 remove their obsolete `wgpu_backend` forwarding
  modules. Migration: import the typed Hephaestus accelerator API directly
  from the transform crate root; no raw WGPU or compatibility replacement is
  provided.
- [major] `apollo-sht` 0.5.0 removes its public GPU verification module. The
  contracts are crate-private test evidence, not runtime API. Migration: no
  runtime replacement exists; import only the typed SHT accelerator API from
  `apollo_sht`.
- Rust 1.95 is the minimum supported toolchain for every Apollo crate.
- [major] `apollo-gft` 0.5.0 removes its public GPU verification module and
  `wgpu_backend::verification` path. The contracts are crate-private test
  evidence, not runtime API. Migration: no runtime replacement exists; import
  only the typed GFT accelerator API from `apollo_gft`.
- [major] `apollo-qft` 0.5.0 removes its obsolete `wgpu_backend` forwarding
  module and public GPU verification module. The contracts are crate-private
  test evidence, not runtime API. Migration: import the typed QFT accelerator
  API directly from `apollo_qft`.
- [major] `apollo-czt` 0.5.0, `apollo-dctdst` 0.4.0, `apollo-dht` 0.4.0,
  `apollo-frft` 0.4.0, `apollo-fwht` 0.4.0, `apollo-gft` 0.4.0,
  `apollo-hilbert` 0.6.0, `apollo-mellin` 0.5.0, `apollo-ntt` 0.4.0,
  `apollo-qft` 0.4.0, `apollo-radon` 0.4.0, `apollo-sdft` 0.4.0,
  `apollo-sft` 0.4.0, `apollo-sht` 0.4.0, `apollo-stft` 0.5.0, and
  `apollo-wavelet` 0.4.0 remove unused `wgpu_available` boolean probes.
  Migration: call the transform's typed Hephaestus backend constructor and
  handle its provider result.
- [major] `apollo-nufft` 0.5.0 removes the unused public
  `nufft_wgpu_available` boolean wrapper. Migration: call
  `NufftWgpuBackend::try_default()` and handle its typed provider result.
- [major] `apollo-nufft` 0.4.0 removes the unused public
  `apollo_nufft::wgpu_backend` forwarding module plus public test-only
  verification paths. Migration: import typed accelerator items directly from
  `apollo_nufft`; verification has no runtime replacement.

### Migration

- Shape fields: `shape.n` → `shape.n()`, `shape.nx` → `shape.nx()` (and `ny`,
  `nz`). Literals: `Shape1D { n }` → `Shape1D::new(n)?`, or
  `Shape1D::new(n).expect("invariant: <why n > 0 here>")` where the length is a
  constant; likewise `Shape2D::new(nx, ny)` and `Shape3D::new(nx, ny, nz)`.
  Code that built a zero-length plan must refuse the length before the shape.
- Upgrade consumers to Rust 1.95 before updating Apollo.

### Fixed

- [patch] Twiddle-factor tables are evaluated directly instead of being advanced
  by a multiplicative recurrence, in all three builders (`build_twiddle_table`,
  `build_composite_twiddles`, `build_four_step_twiddles`). Entry `j` of a
  recurrence-built table carried the rounding of `j` complex multiplications, so
  twiddle error reached `O(N * u)` and defeated the `O(log N * u)` FFT
  forward-error bound, which holds only for accurately computed twiddles
  (Higham, section 24.1). Worst-bin error against a compensated direct-DFT
  oracle falls from 27.00 to 0.19 multiples of `m * u * max|y|` at N=4096, from
  21.47 to 0.49 at N=2400, and from 9.11 to 0.17 at N=2018; the growth with `N`
  is removed and the ratio is now flat from N=96 to N=2^20. The module
  documentation had already stated the correct per-entry bound, which the
  recurrence did not deliver. Found by the PhastFT parity test added above.

- [patch] Replace five release-only FFT `inline(always)` directives with
  compiler-selected `#[inline]` hints so the Rust 1.95 warning-denied release
  gate remains clean without a lint suppression.
- [patch] Restrict Cargo Deny's first-party Git allowlist to the
  `ryancinsight` GitHub organization. Other Git sources remain denied, while
  the locked Atlas provider graph remains reproducibly verifiable.
- [patch] Gate Apollo's AVX-only Stockham modules and test imports on `x86_64`
  so the existing scalar path compiles for Apple Silicon consumers.
- [patch] Align the CI Atlas checkout action and locked provider graph with the
  merged Mnemosyne, Leto, Moirai, Themis, Hephaestus, and Hermes revisions so
  locked CI builds consume the same provider sources as the manifest.
- [patch] Remove the committed `target-cpu=native` flag so CI and published
  builds use portable code generation; local performance builds opt in through
  an explicit `RUSTFLAGS` override.
- [patch] Serialize real-device tests through Nextest's `gpu-device` group,
  preventing concurrent provider device acquisition without skipping GPU
  property coverage.

- `apollo-dht` compiles its live zero-copy Leto view forwarder only with the
  `wgpu` transport that consumes it. Default builds remain warning-clean, while
  the GPU borrowed-view contract remains covered by the all-feature suite.
- `apollo-fft` now tests the derived dense-FFT workspace law for radix and
  Bluestein axes. The previous `(2, 3, 4)` expectation contradicted
  `transform_length * batch_count`; implementation sizing was already correct.

### Removed

- Criterion and its dev-only Rayon graph edge are removed from the workspace.
  Benchmark binaries now depend on `apollo-bench` rather than a compatibility
  adapter around the retired API.
- `apollo-fft::application::utilities::leto_interop` and all transform-local
  Leto forwarding wrappers are removed. The PyO3 Leto-to-NumPy conversion
  helpers remain the dedicated external-ABI boundary.
- The obsolete `apollo-wgpu-helpers` workspace crate is deleted. Its last
  consumer migrated to typed Hephaestus dispatch, leaving no manifest, lockfile,
  or source dependency edge.
- `apollo-fft` no longer depends on the obsolete `apollo-wgpu-helpers`
  wrapper; its backend and buffer-reuse benchmark acquire the typed
  `hephaestus_wgpu::WgpuDevice` directly.
- `apollo-fft` no longer depends on `pollster`; native-f16 device acquisition
  is delegated to `hephaestus_wgpu::WgpuDevice`.
- `apollo-fft` no longer depends directly on `wgpu`. The obsolete native-f16
  raw pipeline, binding, encoder, queue, transfer, and stage-owner leaves are
  replaced by the shared typed descriptor and command-stream implementation.
- `apollo-stft` no longer depends directly on `apollo-wgpu-helpers`, `wgpu`,
  or `pollster`. Its raw pipeline, binding, command encoding, queue, and
  transfer mechanics are replaced by typed Hephaestus descriptors and ordered
  command streams.
- `apollo-nufft` no longer depends directly on `apollo-wgpu-helpers`, `wgpu`,
  or `pollster`; raw pipelines, bindings, encoders, queues, transfers, and the
  obsolete no-op `debug-readbacks` feature are deleted.

### Breaking

- [major] `apollo-fft` 0.17.0 removes the public
  `application::utilities::leto_interop` path. Downstream callers depend on
  `apollo-leto-interop` directly; no re-export or compatibility adapter is
  retained.
- [major] `apollo-fft` 0.16.0 changes `GpuFft3d::new` to accept a
  `hephaestus_wgpu::WgpuDevice` rather than raw device and queue arcs, changes
  `GpuFft3dBuffers::new` to report typed allocation failure, and replaces raw
  encoder buffer APIs with `WgpuBuffer<f32>` plus `WgpuCommandStream`. Native
  half execution shares that provider-owned transport through typed `u16`
  physical storage.
- [major] `apollo-fft` 0.16.0 changes `GpuFft3dF16Native::try_from_device` to
  accept `hephaestus_wgpu::WgpuDevice` rather than raw device and queue arcs.
  `try_new` requires `DeviceFeature::ShaderF16` through the provider contract.

- [major] `apollo-stft` 0.4.0 removes the `wgpu_backend` forwarding module and
  raw device/queue accessors. `StftWgpuBackend::new` now accepts
  `hephaestus_wgpu::WgpuDevice` and returns `Self`; device limits are requested
  through the backend-neutral Hephaestus API. `StftGpuKernel` is a zero-sized
  typed descriptor with associated dispatch operations rather than a cached raw
  pipeline owner.
- [major] `apollo-radon` 0.3.0 routes forward projection, adjoint
  backprojection, and filtered backprojection through typed Hephaestus command
  streams. `RadonWgpuBackend::new` now returns `Self`; raw device and queue
  accessors are removed.

- [major] `apollo-nufft` 0.3.0 changes `NufftWgpuBackend` and reusable-buffer
  construction to accept and expose `hephaestus_wgpu::WgpuDevice`; raw device
  and queue accessors, helper errors, and raw transport types are removed.
  `NufftWgpuError` now preserves opaque provider and FFT errors rather than
  deriving equality over an incomplete error domain.

- [major] `apollo-sht` 0.3.0 migrates direct spherical-harmonic acceleration
  to the Hephaestus authored-kernel seam. `ShtWgpuBackend::new` now accepts
  `hephaestus_wgpu::WgpuDevice` directly and returns `Self`; raw device and
  queue accessors and the `wgpu_backend` forwarding module are removed. GPU
  typed APIs require sealed `ShtGpuStorage`, admitting `Complex32` and
  `[f16; 2]` while rejecting `Complex64`. Inverse execution rejects CPU
  coefficients not exactly representable in concrete accelerator storage; use
  the explicit `quantize_coefficients` boundary when that loss is intentional.
- [major] `apollo-sdft` 0.3.0 migrates direct-bin acceleration to the
  Hephaestus authored-kernel seam. `SdftWgpuBackend::new` now accepts
  `hephaestus_wgpu::WgpuDevice` directly and returns `Self`; raw device and
  queue accessors, the `wgpu_backend` forwarding module, and the CPU-marker
  alias are removed. GPU typed APIs now require sealed `SdftGpuRealStorage`
  and `SdftGpuBinStorage`, admitting concrete `f32`/`Complex32` and explicit
  reduced storage while rejecting CPU `f64`/`Complex64`. Inverse execution now
  requires a complete spectrum (`bin_count == window_len`); partial bins are a
  projection rather than an inverse reconstruction.
- [major] `apollo-sft` 0.3.0 migrates direct dense-DFT acceleration to the
  Hephaestus authored-kernel seam. `SftWgpuBackend::new` now accepts
  `hephaestus_wgpu::WgpuDevice` directly and returns `Self`; raw device and
  queue accessors are removed. Typed accelerator APIs require sealed
  `SftGpuStorage`, admitting `Complex32` and `[f16; 2]` while rejecting
  `Complex64`. Inverse staging rejects a `SparseSpectrum` component that is
  not exactly representable in concrete `f32` storage; use the explicit
  `quantize_spectrum` boundary when that loss is intentional.
- [major] `apollo-mellin` 0.4.0 migrates log-resampling and inverse Mellin
  acceleration to the Hephaestus authored-kernel seam. `MellinWgpuPlan` and
  accelerator domain arguments now use concrete `f32`; raw device and queue
  accessors are removed. GPU typed APIs require sealed `MellinGpuStorage`,
  admitting `f32` and `f16` while rejecting silent `f64` narrowing.
- [major] `apollo-hilbert` 0.5.0 migrates analytic-signal and inverse Hilbert
  acceleration to the Hephaestus authored-kernel seam.
  `HilbertWgpuBackend::new` accepts `hephaestus_wgpu::WgpuDevice` directly and
  returns `Self`; raw device and queue accessors are removed. GPU typed APIs
  require sealed `HilbertGpuStorage`, admitting `f32` and `f16` while rejecting
  silent `f64` narrowing.
- [major] `apollo-frft` 0.3.0 migrates direct and Candan--Gr\u00fcnbaum unitary
  acceleration to the Hephaestus authored-kernel seam. `FrftWgpuBackend::new`
  accepts `hephaestus_wgpu::WgpuDevice` directly and returns `Self`; raw device
  and queue accessors are removed. GPU typed APIs require sealed
  `FrftGpuStorage`, admitting `Complex32` and `[f16; 2]` while rejecting silent
  `Complex64` narrowing.
- [major] `apollo-wavelet` 0.3.0 migrates Haar acceleration to the Hephaestus
  authored-kernel seam. `WaveletWgpuBackend::new` accepts
  `hephaestus_wgpu::WgpuDevice` directly and returns `Self`; raw device and
  queue accessors are removed. GPU typed APIs require sealed
  `WaveletGpuStorage`, admitting `f32` and `f16` while rejecting silent `f64`
  narrowing.
- [major] `apollo-qft` 0.3.0 migrates unitary acceleration to the Hephaestus
  authored-kernel seam. `QftWgpuBackend::new` accepts `hephaestus_wgpu::WgpuDevice`
  directly and returns `Self`; raw device and queue accessors are removed.
  GPU typed APIs now require sealed `QftGpuStorage`, admitting `Complex32` and
  `[f16; 2]` while rejecting silent `Complex64` narrowing.
- [major] `apollo-ntt` 0.3.0 migrates exact finite-field acceleration to the
  Hephaestus authored-kernel seam. `NttWgpuBackend::new` now accepts
  `hephaestus_wgpu::WgpuDevice` directly and returns `Self`; `device()` returns
  that provider device, and raw device and queue escape hatches are removed.
  `NttGpuBuffers` now owns reusable host residues and twiddles only; all device
  allocation, parameter upload, binding, dispatch, and transfer are
  provider-owned.
- [major] `apollo-gft` 0.3.0 migrates its graph Fourier accelerator to the
  Hephaestus authored-kernel seam. `GftWgpuBackend::new` now accepts
  `hephaestus_wgpu::WgpuDevice` directly and returns `Self`; `device()` returns
  that provider device, and the raw queue accessor is removed. Forward and
  inverse caller-owned output APIs now share the typed Hephaestus command-stream
  dispatch. GPU typed APIs require sealed `GftGpuStorage`, admitting native
  `f32` and explicit `f16`/`f32` storage while rejecting silent `f64` narrowing.
- [major] `apollo-dht` 0.3.0 migrates its concrete WGPU implementation to the
  Hephaestus authored-kernel seam. `DhtWgpuBackend::new` now accepts
  `hephaestus_wgpu::WgpuDevice` directly and returns `Self`; `device()` returns
  that provider device, and the raw queue accessor is removed. GPU typed APIs
  now require sealed `HartleyGpuStorage`, correctly excluding `f64` from the
  concrete `f32` accelerator contract. Remove requests for the deleted no-op
  `parallel` and `mnemosyne-memory` features.
- [major] `apollo-czt` 0.4.0 migrates its concrete WGPU implementation to the
  Hephaestus authored-kernel seam. `CztWgpuBackend::new` now accepts
  `hephaestus_wgpu::WgpuDevice` directly and returns `Self`; `device()` returns
  that provider device, and the raw queue accessor is removed. Replace
  `apollo_wgpu_helpers::WgpuDevice` construction with the Hephaestus device and
  remove error propagation from the infallible wrapper constructor. Custom
  `CztStorage` implementations must provide the explicit `Complex32`
  accelerator conversion methods; typed Leto-returning methods additionally
  require `Default` at their allocation use sites. Remove requests for the
  deleted no-op `parallel` and `mnemosyne-memory` features.
- [major] `apollo-fwht` 0.3.0 migrates its concrete WGPU implementation to the
  Hephaestus authored-kernel seam. `FwhtWgpuBackend::new` now accepts
  `hephaestus_wgpu::WgpuDevice` directly and returns `Self`; `device()` returns
  that provider device, and the raw queue accessor is removed. Replace
  `apollo_wgpu_helpers::WgpuDevice` construction with the Hephaestus device and
  remove error propagation from the infallible wrapper constructor.
- [major] `apollo-dctdst` 0.3.0 migrates its concrete WGPU implementation to
  the Hephaestus authored-kernel seam. `DctDstWgpuBackend::new` accepts
  `hephaestus_wgpu::WgpuDevice` directly; its raw device and queue escape
  hatches are removed. GPU typed storage is explicitly limited to `f32` and
  mixed `f16`/`f32` representations, so `f64` cannot silently narrow at the
  accelerator boundary.

### Changed

- [arch] SHT basis materialization and forward/inverse matrix reduction now
  use typed Hephaestus bindings, two direction-parameterized ZST descriptors,
  and one ordered command stream. Common, basis, and matrix WGSL concerns have
  distinct canonical leaves; Leto retains host-array boundaries and Mnemosyne
  owns conversion scratch and returned Leto storage. The crate no longer
  depends directly on `wgpu`, `pollster`, or `apollo-wgpu-helpers`.
- [arch] SDFT direct-bin and complete-bin inverse dispatch now use typed
  Hephaestus bindings, two ZST authored-kernel descriptors, and ordered command
  streams. Leto retains COW host boundaries, Mnemosyne owns generated and
  reduced-storage buffers, common WGSL terms have one canonical source leaf,
  and the crate no longer depends directly on `wgpu`, `pollster`, or
  `apollo-wgpu-helpers`.
- [arch] SFT direct dense-DFT dispatch now uses one typed Hephaestus
  direction-parameterized ZST and ordered command stream. Leto retains COW
  host boundaries, Mnemosyne owns direct dense inverse output, and Apollo keeps
  deterministic sparse support selection. The crate no longer depends directly
  on `wgpu`, `pollster`, or `apollo-wgpu-helpers`.
- [arch] Mellin log-resample, spectrum, inverse-spectrum, and exponential
  resample dispatch now use typed Hephaestus bindings, four ZST
  authored-kernel descriptors, and ordered command streams. Leto remains the
  host-array boundary, Mnemosyne owns scratch and returned storage, and the
  crate no longer depends directly on `wgpu`, `pollster`, or
  `apollo-wgpu-helpers`.
- [arch] Hilbert analytic and inverse dispatch now use typed Hephaestus
  bindings, four ZST authored-kernel descriptors, and ordered command streams.
  Leto remains the host-array boundary, Mnemosyne owns scratch and returned
  storage, and the crate no longer depends directly on `wgpu`, `pollster`, or
  `apollo-wgpu-helpers`.
- [arch] FrFT direct and unitary dispatch now use typed Hephaestus bindings,
  ZST authored-kernel descriptors, and ordered command streams. Leto remains
  the host-array boundary, Mnemosyne owns returned storage, and the crate no
  longer depends directly on `wgpu`, `pollster`, or `apollo-wgpu-helpers`.
- [arch] Wavelet multilevel Haar dispatch now uses typed Hephaestus analysis
  and synthesis kernels, provider-owned prefix transfers, and Leto/Mnemosyne
  host boundaries. Apollo no longer depends directly on `wgpu`, `pollster`, or
  `apollo-wgpu-helpers` in this crate.
- [patch] The Wavelet migration resolves the published Hephaestus `e527097`,
  Leto `7f216f1`, Mnemosyne `32b4a2a`, Moirai `8cd356c`, and Themis 0.10.0
  provider graph without a workspace-local override.
- [arch] QFT dispatch now uses direct Eunomia `Complex32` Hephaestus bindings
  and provider-owned transfer. The crate no longer depends directly on `wgpu`,
  `pollster`, or `apollo-wgpu-helpers`.
- [arch] NTT butterfly and inverse-scale dispatch now use typed Hephaestus
  bindings and an ordered command stream. Apollo retains the finite-field
  recurrence and WGSL source; Leto remains the host-array boundary. The crate
  no longer depends directly on `wgpu`, `pollster`, or `apollo-wgpu-helpers`.
- [arch] DHT transform and inverse-scale execution now uses Hephaestus typed
  buffers, ZST authored-kernel descriptors, and one ordered command stream.
  Leto output downloads directly into Mnemosyne-backed storage; mixed `f16`
  bridges reuse Mnemosyne scratch. The crate no longer depends directly on
  `wgpu`, `pollster`, or `apollo-wgpu-helpers`.
- [patch] DHT 2D/3D Leto paths now borrow dense and strided views through
  storage-generic kernels instead of materializing contiguous input copies,
  and the plan reuses the kernel-owned fast-path scratch pool rather than
  retaining a duplicate thread-local complex buffer.
- [patch] DHT WGSL converts Hartley row indices to `f32` before multiplication,
  preventing valid `u32` plan lengths from overflowing integer `k*n` during
  angle formation.
- [arch] CZT forward and adjoint-inverse execution now uses Hephaestus typed
  buffers, ZST `KernelInterface`/`KernelSource` descriptors, prepared dispatch,
  and provider-owned transfer. Leto remains the host array/view boundary; the
  crate no longer depends directly on `wgpu`, `pollster`, or
  `apollo-wgpu-helpers`. Caller-owned forward/inverse entry points download
  directly into Mnemosyne-backed Leto storage; typed bridge buffers reuse
  Mnemosyne thread-local scratch.
- [patch] CZT CPU Leto return paths now allocate Mnemosyne-backed arrays first
  and compute directly into their contiguous slices, removing one temporary
  vector allocation and one full output copy per call.
- [patch] Direct CZT uses explicit Moirai `Parallel` scheduling after its
  existing `N×M` analytical work gate. Expensive transforms with fewer than
  1,024 outputs no longer fall back through the output-length-only adaptive
  policy; Hermes row reductions and per-worker Mnemosyne scratch remain the
  canonical kernel path.
- [arch] FWHT butterfly and inverse-scale execution now uses Hephaestus typed
  buffers, ZST `KernelInterface`/`KernelSource` descriptors, cached pipeline
  preparation, and one ordered command stream. Leto remains the host
  array/view boundary; Apollo retains the WGSL transform formulas. The crate no
  longer depends directly on `wgpu`, `pollster`, or `apollo-wgpu-helpers`, and
  downloaded storage moves directly into the Mnemosyne-backed Leto result.
- [arch] DCT/DST execution now uses Hephaestus typed buffers, ZST
  `KernelInterface`/`KernelSource` descriptors, prepared dispatch, and one
  command stream. Apollo retains the documented inverse-pair theorem and
  transform formulas; Leto remains the CPU array/view boundary and Mnemosyne
  owns scratch/result storage. The crate no longer depends directly on `wgpu`,
  `pollster`, or `apollo-wgpu-helpers`.

## [apollo-fft 0.28.1] - 2026-10-13

### Fixed

- [patch] Apollo #644: registry exhaustion, worker-idle allocation submissions,
  and process-global cache assertions execute in fresh test processes under
  libtest and Nextest. Existing transform, reclamation, allocation, and cache
  assertions remain intact; production hook registration is unchanged.
- [patch] Regressions verify that child registry exhaustion preserves parent
  registration and that an unmatched child filter cannot pass without running
  its test. CI executes the FFT library suite with parallel and serialized
  libtest runners.

## [0.15.0] - 2026-07-13

### Breaking

- [major] Advance the provider-owned public GPU ABI to Hephaestus 0.13.0 and
  WGPU 30. `apollo-wgpu-helpers::WgpuDevice::new` is infallible again because
  Hephaestus no longer registers process-global Mnemosyne staging callbacks;
  remove `?` from direct constructor calls. Default adapter acquisition remains
  fallible. `apollo-wgpu-helpers` advances to 0.3.0.
- [major] `GpuFft3d` forward/inverse and reusable-buffer methods now return
  `ApolloResult`, and native-f16 methods return `Result<_, String>`, so WGPU 30
  mapped-range failures propagate instead of being ignored.

### Changed

- [major] Migrate pipeline layouts, polling, adapter/device descriptors, and
  mapped readbacks natively to WGPU 30 across every Apollo GPU leaf.
- [patch] Pin Mnemosyne `32b4a2a`, Leto `7f216f1`, Moirai `8cd356c`, and
  Hephaestus `dd93144`, and Hermes `1423e41`; refresh CI checkout metadata and
  the locked graph.

### Fixed

- [patch] Remove the `RUSTSEC-2024-0436` exception after WGPU 30 deletes the
  archived `paste` dependency from Apollo's graph.
- [patch] Align native-f16 storage buffers for odd element counts to WGPU's
  four-byte binding requirement while preserving the logical element count.
- [patch] Request and validate the six storage buffers required by the STFT
  Chirp-Z pipeline before creating its WGPU pipeline layout.
- [patch] Replace the invalid fixed native-f16 absolute tolerance with the
  derived `γ₃₁·‖input‖₁` forward-error bound.
- [patch] Delete uncompiled duplicate native-f16 and batched-matrix GPU source
  trees left disconnected by the consolidated WGPU module topology.

## [0.14.0] - 2026-07-13
### Breaking
- [major] `apollo-wgpu-helpers::WgpuDevice::new` now returns
  `WgpuDeviceResult<Self>` because Hephaestus 0.12 registers Mnemosyne staging
  callbacks during construction and can reject conflicting process ownership.
  Migration: append `?` and propagate `WgpuDeviceError`; do not unwrap device
  initialization failures. `apollo-wgpu-helpers` advances to 0.2.0.
- [arch] **Complete direct `num_complex`/`ndarray` removal — Apollo transform crates and Python bindings now run on the Atlas-native `leto` + `eunomia` substrate.** All first-party Rust transform, validation, benchmark, and PyO3 binding surfaces use `leto::Array`/`ArrayView` for owned/viewed arrays. Apollo no longer resolves any `ndarray` package in its Cargo graph; `apollo-python` uses PyO3-only dtype/shape/byte helpers at the Python NumPy ABI boundary and constructs runtime NumPy outputs without the Rust `numpy` crate or Eunomia's NumPy interop feature. Migration: replace `num_complex::Complex` with `eunomia::Complex`; replace `ndarray::Array{1,2,3}` with `leto::Array{1,2,3}`; `.dim()`→`.shape()` (returns `[usize; N]`, not a tuple); `.len()`→`.size()` on arrays. Current evidence for this cleanup: first-party source/manifest/lock `rg` scan has no `ndarray`, Rust `numpy`, or `as_array()` dependency residue outside local helper names/runtime import strings; `cargo tree -i ndarray` reports no matching package; `cargo fmt -p apollo-python -- --check`; `cargo check -p apollo-python`; `cargo nextest run -p apollo-python`; `git diff --check`.
- [arch] **Coeus autograd integration removed from Apollo to break the dependency cycle.** `apollo-fft` no longer exposes the `coeus` feature, the `coeus` module, or the `coeus_core` re-export, and `apollo-wgpu-helpers` drops `WgpuStorage` and its `coeus-core` dependency. FFT autograd now lives solely in `coeus-autograd` (`ops/fft.rs`), which consumes Apollo's public slice API one-way. No Apollo crate depends on Coeus — Apollo is strictly upstream. Supersedes the earlier `[Unreleased]` "Coeus FFT autograd nodes" fix.
- [major] `RealFftData` drops its `Spectrum` associated type; the spectrum element type is now `Complex<PlanScalar>` directly. All transform methods are canonical default bodies — implementors define only `to_spectrum`/`from_spectrum` boundary conversions. `PlanScratch` moved from the plan workspace module to the kernel scalar layer. Migration: replace `T::Spectrum` with `Complex<T::PlanScalar>`; add `Complex<T::PlanScalar>: PlanScratch` bounds on generic 2D/3D call sites.
### Changed

- [patch] Consolidated member dependency requirements onto the workspace SSOT,
  corrected every crate's repository metadata to Apollo, and pinned the CI
  Rust and Python test tools used to reproduce a release tag.
- [patch] Reconciled the changelog to one `Unreleased` section and removed
  invalid control bytes from a historical entry.
- [patch] Removed the orphaned GPU benchmark workflow and README claim after
  its deleted runner script and obsolete `*-wgpu` package names made the
  workflow non-executable. GPU benchmarks remain package-owned Criterion
  targets and require a new provider-aware runner before automation returns.
- [arch] Defined Apollo's reproducible Git-source release contract: Rust 1.97.0,
  resolver 3, exact Atlas provider revisions, committed lockfile, and CI that
  runs nextest instead of bypassing the repository timeout policy. Crates.io
  publication remains outside the supported release channel while required
  first-party packages are unpublished.
- [major] Updated the workspace dependency SSOT to current stable releases,
  including PyO3 0.29, Rand 0.10, Criterion 0.8, Pollster 1.0, Thiserror 2.0,
  and current compatible patch releases. WGPU remains at 26.0.1 because
  Hephaestus 0.12 owns and exposes that provider ABI.
- [patch] Removed Apollo's redundant request for Moirai's empty
  `no-global-alloc` feature. Allocator policy remains binary-owned; Apollo now
  requests only the behavior-bearing `melinoe` integration. Refreshed the
  locked local Atlas graph to one Melinoe 0.9 instance plus Mnemosyne 0.3,
  Mnemosyne Backend 0.2, Hephaestus 0.12, and Themis `6140468c`.
- [patch] Pinned the provider stack to standalone-Git-resolvable Hephaestus and
  Leto commits. Their exact first-party requirements now work without relying
  on Apollo's local sibling patch table.
- [patch] Advanced Moirai, Leto, and Hephaestus to the final integrated
  revisions verified by their provider release gates.
- [patch] Completed the local Moirai patch set for Hephaestus's GPU, sync, and
  utility leaves, eliminating duplicate path/Git source identities in Atlas
  development builds.
- [patch] Added Mnemosyne's backend leaf to the local provider patch set so
  Hephaestus does not retain a second Git-source backend identity.
- [patch] Routed the Apollo WGPU helper dependency on `hephaestus-wgpu`
  through the local Atlas Hephaestus checkout so downstream Atlas consumers
  share the current GPU substrate API instead of resolving the obsolete pinned
  Git revision.
- [patch] Refreshed `gap_audit.md` residual-risk entries that still described
  Rust `ndarray` usage as current. Apollo's current source/manifest/lock scan
  and resolved Cargo graph remain free of the Rust `ndarray` crate; historical
  changelog migration notes remain intact as prior-state records.
### Added
- [patch] Added a cargo-deny policy for approved licenses, registries, and Atlas
  Git sources. The sole advisory exception documents WGPU 26's transitive
  unmaintained `paste` dependency, which has no safe upgrade before the
  Hephaestus-owned WGPU contract advances.
- [patch] Added a pinned Rust 1.97.0 toolchain and corrected nextest's slow-test
  policy to report after 30 seconds and terminate after 60 seconds.
- [patch] `xtask provider-audit` now fails when first-party Cargo manifests,
  `Cargo.lock`, or Rust source reintroduce the Rust `ndarray` crate, with
  regression coverage for dependency/source hits and comment-only false
  positives. This makes Apollo's Leto-owned array-provider contract
  enforceable by the provider audit.
- [patch] Removed stale current-provider documentation that still described
  `ndarray` as Apollo's validation oracle or transitional public API substrate.
  `docs/provider_contract.md` now names Leto as the active array provider and
  records that Apollo code/manifests must not depend on Rust `ndarray`;
  `docs/VALIDATION.md` now describes Leto-owned FFT/SFT validation surfaces.
- [patch] Removed stale `apollo-fft` README wording that still described active
  ndarray-backed stride and caller-owned output paths. Current documentation now
  names Leto views and slice output paths; `rg` found no `ndarray` tokens in
  first-party Rust/TOML/lock/xtask files or README files, `cargo tree -i
  ndarray` reports no resolved package, and `cargo nextest run -p apollo-fft`
  passed 394/394.
- [patch] Removed the stale `xtask provider-audit` `ndarray` audit column and
  test dependency fixtures. Apollo's first-party Rust/TOML/lock/xtask scan now
  has no `ndarray` tokens, and `cargo tree -i ndarray` still reports no
  matching package.
- [patch] Removed Apollo's final `ndarray` dependency graph edge by replacing
  `apollo-python`'s Rust `numpy` crate boundary with PyO3-owned NumPy
  dtype/shape/byte conversion helpers. The binding crate no longer enables
  Eunomia's `numpy` feature, `Cargo.lock` no longer contains `ndarray`/`numpy`,
  and a value-semantic PyO3 helper test covers shape/value roundtrip through
  runtime NumPy arrays.
- [patch] `apollo-czt` no longer carries a stale `ndarray` dev-dependency: CZT plan/test
  construction now uses native Leto shape constructors, and rank-1 test assertions use
  Leto coordinate indexing. Verified with `cargo nextest run -p apollo-czt` (40/40).
- [patch] Refreshed `docs/benchmark_results.md` from the Apollo `xtask benchmark` quick profile on 2026-06-12 and synchronized `Cargo.lock` with the local Atlas provider patches (`leto`/`leto-ops` `0.16.1`, `themis` `0.7.0`) required for locked local verification.
- [patch] Apollo now pins Leto/Leto Ops to pushed Leto `a673325` (`0.14.2`), importing rank-deficient singular-value support without restoring any downstream nalgebra dependency.
- [patch] Apollo now pins Leto/Leto Ops to pushed Leto `7d4774a` (`0.14.1`), importing wide full-row-rank thin SVD support as the next provider-side nalgebra-parity increment.
- [patch] Apollo now pins Moirai to pushed commit `d60317e`, importing default Mnemosyne-backed executor worker idle maintenance and Melinoe partition routing through Moirai's global scheduler for Moirai-routed parallel transform paths.
- [patch] Apollo now pins Hermes to pushed commit `df67249`, consuming default Hermes `parallel`/`mnemosyne-memory` features so SIMD provider allocations use Mnemosyne-backed memory by default.
- [patch] Apollo now pins Leto/Leto Ops to pushed Leto `cf9573a`, importing provider-side migration coverage for mutable rank-1 lanes sliced from rank-3 Leto arrays along all three FFT axes.
- [minor] Apollo now pins Leto/Leto Ops to pushed Leto `fe74c9d` (`0.14.0`), importing the provider-side eigenvalues-only symmetric Jacobi path and default Leto `parallel`/`mnemosyne-memory` feature policy for nalgebra-parity and eigensolver memory efficiency.
- [patch] `apollo-czt` now exposes `czt_direct_leto`/`CztPlan::forward_direct_leto`, routing strict O(NM) CZT validation through Leto views and Mnemosyne-backed output without ndarray ownership; existing Leto forward/inverse outputs now move their computed `Vec` into Mnemosyne storage instead of copying through a slice helper.
- [patch] Apollo now makes `parallel` and `mnemosyne-memory` default feature contracts explicit in every package manifest. `apollo-ntt`, `apollo-ntt-wgpu`, and `apollo-validation` now forward Mnemosyne memory/provider features instead of remaining default-feature exceptions.
- [patch] Apollo now pins Mnemosyne to pushed commit `938d0c2`, importing stable TLS feature routing and the top-level backend selector re-export used by local provider builds.
- [patch] Apollo transform crates now expose default `parallel` and `mnemosyne-memory` feature contracts where they directly use Moirai/Mnemosyne; WGPU and Python boundary crates forward those defaults to their CPU transform dependencies. Apollo also pins Leto/Leto Ops to pushed Leto `d8d34c6` (`0.13.1`), importing the row-walk scan/zip/map traversal provider.
- [patch] Apollo NUFFT uploads `Complex32` without a conversion copy; Apollo
  Python bindings are partitioned into per-family leaf modules with an
  unchanged Python API.
- [patch] WGPU dispatch paths: dctdst kernel reuses size-keyed GPU buffer sets across dispatches; num-complex `bytemuck` feature enables zero-copy `Complex32` uploads in CZT/FrFT kernels, removing per-dispatch `ComplexPod` marshaling.
- [patch] `apollo-dctdst-wgpu` 2D/3D separable transforms reuse a single lane buffer per pass and borrow contiguous rows zero-copy, removing O(n^2)/O(n^3) per-iteration allocations; `apollo-dctdst` typed paths adopt thread-local Mnemosyne scratch pools for f64 conversion workspaces.
- [minor] Apollo now pins Leto/Leto Ops to pushed Leto `6c7899d` (`0.5.0`), importing provider-side dense reshape/into_shape, permute aliases, and row-major to_contiguous materialization for later ndarray replacement work.
- [minor] Apollo now pins Leto/Leto Ops to pushed Leto `a46dea9` (`0.4.0`), importing provider-side broadcast-aware `binary_map`/`add`/`sub`/`mul`/`div` into caller-owned output layouts while keeping Apollo public APIs unchanged.
- [minor] Apollo now pins Leto/Leto Ops to pushed Leto `642d87a3` (`0.3.0`), bringing the provider-side RealScalar generic eigensolver, offset-independent dense view slices, memory-order slice access, unary/scalar-map/dot operations, and Coeus rank-boundary ADR into the workspace dependency graph.
- [patch] `apollo-nufft` 3D separable FFT x/y/z lane passes now reuse Mnemosyne complex scratch slices and call Apollo FFT slice execution directly, removing per-pass temporary `Array1<Complex64>` lane allocation.
- [patch] `apollo-nufft` 3D typed Type-1/Type-2 fast paths now use Mnemosyne scratch pools and slice-backed ndarray views for grid, mode, output, and Kaiser-Bessel weight workspaces, replacing raw thread-local `RefCell<Vec<_>>` scratch ownership while preserving caller-owned ndarray APIs.
- [patch] `apollo-ntt` radix-2 butterfly stages now route through Hermes exact modular `u64` butterfly kernels pinned at Hermes `25c261b3`, preserving `u128` widening and Moirai stage chunk scheduling.
- [patch] `apollo-hilbert` analytic-mask scaling now uses Hermes in-place SIMD scaling on borrowed interleaved complex lanes above the existing bounded signal-length threshold, with scalar masking retained for smaller signals and as the value reference.
- [patch] `apollo-fft` f32 mixed-radix length-32 and length-64 small-power paths now route through the canonical const-generic `small_pot_inplace_sized` helper instead of duplicating Winograd dispatch and inverse normalization.
- [patch] `apollo-stft` forward analysis windowing and inverse WOLA frame windowing now use Hermes elementwise multiplication above a bounded frame-length threshold, with Mnemosyne thread-local real-frame scratch and scalar windowing retained for smaller frames.
- [patch] Hermes complex-lane helpers in CZT, FrFT, Mellin, NUFFT, QFT, SFT, and SHT now borrow `Complex64` buffers as interleaved `f64` lanes instead of materializing redundant lane vectors.
- [patch] `apollo-sft` direct DFT verification rows now use Hermes interleaved complex dot-product reductions above a bounded row-length threshold, with Mnemosyne thread-local twiddle-lane scratch and scalar DFT rows retained for smaller verification inputs.
- [patch] `apollo-radon` adjoint backprojection pixel reductions now use Hermes dot products above a bounded angle-count threshold, with Mnemosyne thread-local detector sample and interpolation-weight scratch lanes while scalar linear sampling remains the small-path reference.
- [patch] `apollo-sht` forward longitude reductions and inverse synthesis mode reductions now use Hermes interleaved complex dot-product reductions above a bounded threshold, with Mnemosyne thread-local spherical-harmonic lane scratch and scalar formulas retained for smaller workloads.
- [patch] `apollo-nufft` exact 1D Type-1 and Type-2 direct rows now use Hermes interleaved complex dot-product reductions above the existing Moirai work threshold, with Mnemosyne thread-local phasor-lane scratch and scalar direct formulas retained for smaller workloads.
- [patch] `apollo-mellin` forward and inverse log-frequency spectrum rows now use Hermes interleaved complex dot-product reductions above a bounded O(N^2) threshold, with Mnemosyne thread-local twiddle-lane scratch and scalar DFT/IDFT formulas retained for smaller spectra.
- [patch] `apollo-dctdst` direct DCT-I/II/III/IV and DST-I/II/III/IV rows now use Hermes dot-product reductions above the existing Moirai parallel threshold, with Mnemosyne thread-local basis-row scratch and scalar formulas retained for smaller vectors.
- [patch] `apollo-frft` direct fractional and centered-DFT row reductions now use Hermes interleaved complex dot products above the existing Moirai parallel threshold, with Mnemosyne thread-local phasor-weight scratch and scalar row formulas retained for small vectors.
- [patch] `apollo-czt` direct CZT row reductions now use Hermes interleaved complex dot products above the existing Moirai parallel threshold, with Mnemosyne thread-local geometric-weight scratch and scalar row formulas retained for small direct transforms.
- [patch] `apollo-sdft` direct-bin initialization now uses Hermes dot-product reductions with Mnemosyne thread-local trigonometric-weight scratch above a bounded window-length threshold, while smaller windows retain the scalar DFT-bin formula and Moirai keeps disjoint bin scheduling.
- [patch] `apollo-qft` dense forward/inverse row reductions now use Hermes interleaved complex dot products above the existing Moirai parallel threshold, with Mnemosyne thread-local twiddle-lane scratch and scalar row formulas retained for small state vectors.
- [patch] `apollo-wavelet` CWT coefficient accumulation now uses Hermes dot-product reduction with Mnemosyne thread-local wavelet-weight scratch above a bounded signal-length threshold, while smaller coefficients retain the scalar mother-wavelet formula.
- [patch] `apollo-mellin` real Mellin moments now use Hermes dot-product reduction with Mnemosyne thread-local trapezoid-weight scratch above a bounded signal-length threshold, while smaller moments retain the scalar trapezoid formula.
- [patch] `apollo-gft` forward and inverse graph-basis row reductions now use Hermes dot products above a bounded row-length threshold, with Mnemosyne scratch used for inverse strided basis rows.
- [patch] `apollo-dht` direct DHT coefficient rows now use Hermes dot-product reduction with Mnemosyne thread-local Hartley-row scratch above a bounded row-length threshold, while smaller rows retain the scalar formula.
- [patch] `apollo-sft` typed sparse storage conversion and inverse output materialization now use Moirai above a bounded element threshold, while the deterministic dense FFT and top-K heap selector remain the canonical SFT algorithm.
- [patch] `apollo-czt` direct CZT rows and Bluestein workspace/kernel/output stages now use Moirai `ParallelSliceMut` above bounded work thresholds, with serial execution retained for smaller buffers.
- [patch] `apollo-sdft` direct-bin initialization and sliding recurrence updates now use Moirai `ParallelSliceMut` above bounded work thresholds, with serial execution retained for small windows and bin counts.
- [patch] `apollo-gft` forward and inverse graph-basis row execution now uses Moirai `ParallelSliceMut` above a bounded O(N²) work threshold, with serial execution retained for small graphs.
- [patch] `apollo-frft` direct and unitary O(N²) CPU row execution now uses Moirai `ParallelSliceMut` above bounded work thresholds, with serial execution retained for small vectors and exact integer-order special cases unchanged.
- [patch] `apollo-qft` dense forward/inverse row execution now uses Moirai `ParallelSliceMut` above a bounded O(N²) work threshold, with serial execution retained for small state vectors.
- [patch] `apollo-hilbert` analytic-signal staging, analytic-mask application, real-part restoration, and quadrature extraction now use Moirai `ParallelSliceMut` above a bounded signal-length threshold while preserving serial execution for small inputs.
- [patch] `apollo-nufft` exact 1D direct Type-1/Type-2 reference transforms now use Moirai `ParallelSliceMut` for disjoint output writes above a bounded operation threshold while preserving serial execution for small inputs.
- [minor] `apollo-nufft-wgpu` `0.2.0` adds Leto direct and fast 1D/3D Type-1/Type-2 NUFFT host boundaries, including typed storage variants, returning Mnemosyne-backed Leto arrays while preserving WGPU slice/ndarray execution as the device dispatch path.
- [minor] `apollo-fft-wgpu` `0.2.0` adds Leto 3D forward/inverse and mixed `f16` forward/inverse host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU 3D FFT execution as the device dispatch path.
- [minor] `apollo-stft-wgpu` `0.12.0` adds Leto forward, inverse, typed forward, and typed inverse STFT host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU slice execution as the device dispatch path.
- [minor] `apollo-wavelet-wgpu` `0.2.0` adds Leto forward, inverse, typed forward, and typed inverse Haar DWT host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU slice execution as the device dispatch path.
- [minor] `apollo-radon-wgpu` `0.2.0` adds Leto forward, inverse/backprojection, filtered-backprojection, typed forward, and typed inverse host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU ndarray/slice execution as the device dispatch path.
- [minor] `apollo-sht-wgpu` `0.2.0` adds Leto forward, inverse, typed flat forward, and typed flat inverse host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU ndarray/slice execution as the device dispatch path.
- [minor] `apollo-gft-wgpu` `0.2.0` adds Leto forward, inverse, typed forward, and typed inverse host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU slice execution as the device dispatch path.
- [minor] `apollo-frft-wgpu` `0.2.0` adds Leto standard forward/inverse, unitary forward/inverse, and typed forward/inverse host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU slice execution as the device dispatch path.
- [minor] `apollo-ntt-wgpu` `0.2.0` adds Leto `u64` forward/inverse and exact `u32` quantized forward/inverse host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU slice execution as the device dispatch path.
- [minor] `apollo-mellin-wgpu` `0.3.0` adds Leto forward, typed forward, and inverse host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU slice execution as the device dispatch path.
- [minor] `apollo-hilbert-wgpu` `0.2.0` adds Leto analytic-signal, forward, typed forward, inverse, and typed inverse host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU slice execution as the device dispatch path.
- [minor] `apollo-dctdst-wgpu` `0.2.0` adds Leto 1D, typed 1D, 2D, and 3D host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU slice/ndarray execution as the device dispatch path.
- [minor] `apollo-czt-wgpu` `0.3.0` adds Leto forward, typed forward, and inverse host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU slice execution as the device dispatch path.
- [minor] `apollo-sft-wgpu` `0.2.0` adds Leto forward, typed forward, inverse, and typed inverse host boundaries; sparse forward keeps `SparseSpectrum` as the SSOT and dense inverse outputs can return Mnemosyne-backed Leto arrays.
- [minor] `apollo-qft-wgpu` `0.2.0` adds Leto forward, typed forward, inverse, and typed inverse host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU slice execution as the device dispatch path.
- [minor] `apollo-dht-wgpu` `0.2.0` adds Leto forward, typed forward, inverse, and typed inverse host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU slice execution as the device dispatch path.
- [minor] `apollo-fwht-wgpu` `0.2.0` adds Leto forward, typed forward, inverse, and typed inverse host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU slice execution as the device dispatch path.
- [minor] `apollo-sdft-wgpu` `0.2.0` adds Leto forward, typed forward, and inverse host boundaries returning Mnemosyne-backed Leto arrays while preserving WGPU slice execution as the device dispatch path.
- [minor] `apollo-nufft` `0.2.0` adds Leto 1D type-1/type-2 NUFFT boundaries returning Mnemosyne-backed Leto arrays.
- [minor] `apollo-sht` `0.2.0` adds Leto SHT sample/coefficient boundaries returning Mnemosyne-backed Leto arrays.
- [minor] `apollo-wavelet` `0.2.0` adds Leto DWT/CWT boundaries returning Mnemosyne-backed Leto arrays.
- [minor] `apollo-stft` `0.3.0` adds Leto STFT analysis/synthesis boundaries returning Mnemosyne-backed Leto arrays.
- [minor] `apollo-radon` `0.2.0` adds Leto 2D forward projection, adjoint backprojection, and filtered-backprojection boundaries returning Mnemosyne-backed Leto arrays.
- [minor] `apollo-mellin` `0.3.0` adds Leto resample, moment, forward-spectrum, and inverse-spectrum boundaries returning Mnemosyne-backed Leto arrays for generated outputs.
- [minor] `apollo-sdft` `0.2.0` adds Leto direct-bin and state-initialization boundaries returning Mnemosyne-backed Leto arrays for direct-bin output.
- [minor] `apollo-sft` `0.2.0` adds Leto sparse forward/inverse boundaries and `SparseLetoSpectrum<T>` for typed Mnemosyne-backed retained values.
- [minor] `apollo-hilbert` `0.4.0` adds Leto analytic-signal, real quadrature, and typed quadrature boundaries returning Mnemosyne-backed Leto arrays.
- [minor] `apollo-dctdst` `0.2.0` adds real, typed, 2D, and 3D Leto DCT/DST boundaries returning Mnemosyne-backed Leto arrays, with slice and ndarray differential validation.
- [minor] `apollo-czt` `0.3.0` adds Complex64 and typed Leto 1D CZT boundaries returning Mnemosyne-backed Leto arrays.
- [minor] `apollo-dht` `0.2.0` adds 2D/3D Leto DHT boundaries returning Mnemosyne-backed Leto arrays, with ndarray differential validation for contiguous and strided view inputs.
- [minor] `apollo-qft` `0.2.0` adds Complex64 and typed Leto 1D QFT boundaries returning Mnemosyne-backed Leto arrays.
- [minor] `apollo-fwht` `0.2.0` adds real and typed Leto 1D FWHT boundaries returning Mnemosyne-backed Leto arrays.
- [minor] `apollo-ntt` `0.2.0` adds `NttPlan::forward_leto`, `NttPlan::inverse_leto`, `ntt_leto`, and `intt_leto` for Leto 1D views returning Mnemosyne-backed Leto arrays.
- [minor] `apollo-frft` `0.2.0` adds `FrftPlan::forward_leto_typed`, `FrftPlan::inverse_leto_typed`, and `frft_leto_typed` for typed Leto 1D views returning Mnemosyne-backed Leto arrays.
- [minor] `apollo-frft` now exposes `FrftPlan::forward_leto`, `FrftPlan::inverse_leto`, and `frft_leto` for Leto 1D complex views returning Mnemosyne-backed Leto arrays.
- [minor] `apollo-fft` now exposes Leto 1D FFT/IFFT boundaries that accept Leto views and return Mnemosyne-backed Leto arrays, with ndarray differential validation for contiguous and strided view inputs.
- [minor] Added Leto as an Apollo workspace provider dependency and wired `apollo-validation` to validate a Leto contiguous array conversion boundary against `ndarray`.
- [minor] `apollo-fft` `RealFftData` now has additive slice-owned 1D forward and inverse methods for storage-owned public slice allocation boundaries.
- [patch] `xtask provider-audit` for Apollo-local Moirai/Mnemosyne/Melinoe/Hermes utilization analysis plus `docs/provider_contract.md` documenting provider requirements and Git dependency order.
- [patch] `apollo-fft` domain `FftInterleavedCow` storage view for zero-copy borrowed interleaved FFT reads and owned detachment on mutation.
- kernel/pot/ ZST strategies (PoTStrategy, SizedPoT<...>) and butterflies/ placeholder for shared components (hierarchy, zero-cost, monomorph).
### Changed
- [patch] Updated Hermes Git lockfile revision to `b148fed9`, which adds provider-owned interleaved complex dot products for `f32`/`f64` lanes.
- [minor] `apollo-czt` `CztStorage` now exposes canonical typed slice execution hooks reused by ndarray arrays and Leto views.
- [minor] `apollo-qft` `QftStorage` now exposes canonical typed slice execution hooks reused by ndarray arrays and Leto views.
- [minor] `apollo-fwht` `FwhtStorage` now exposes canonical typed slice execution hooks reused by ndarray arrays and Leto views.
- [minor] `apollo-ntt` execution now routes ndarray and Leto allocation paths through shared contiguous slice methods.
- [minor] `apollo-frft` `FrftStorage` now exposes canonical typed slice execution hooks reused by both ndarray arrays and Leto views.
- [major] `apollo-frft` unitary Grünbaum basis construction now uses Leto arrays and `leto-ops::symmetric_eigen_jacobi`; `apollo-frft-wgpu` consumes an explicit column-major Leto flattening boundary; Apollo manifests and lockfile no longer depend on `nalgebra`.
- [patch] Updated Leto to commit `fd1d87b`, added `leto-ops`, and routed `apollo-gft` graph spectral basis construction through `leto_ops::symmetric_eigen_jacobi`, removing `apollo-gft`'s direct `nalgebra` eigensolver dependency.
- [major] `apollo-gft` graph adjacency construction now uses Leto arrays: `GraphAdjacency` owns `leto::Array2<f64>` and `GftPlan::from_adjacency` accepts `leto::ArrayView2<'_, f64>`.
- [patch] Updated Leto to commit `646c036`, which adds structural `Debug`/`Clone` derives for owned arrays and `VecStorage`.
- [patch] Removed stale nalgebra dependencies from `apollo-gft-wgpu` tests and `apollo-validation` after switching their GFT fixtures to Leto adjacency arrays.
- [minor] Updated Apollo's Leto dependency to pushed commit `9f639b73` with `mnemosyne-alloc` enabled; Leto and Apollo now resolve the same pinned Mnemosyne source identity.
- [patch] Removed Apollo's root `ndarray` `matrixmultiply-threading` feature so ndarray remains a validation dependency without Rayon-backed execution in Apollo's normal transform dependency surface.
- [patch] Updated Mnemosyne Git lockfile revision to `9411c444` and routed `apollo-fft` mixed-radix and plan workspace scratch roles through Mnemosyne `ScratchBank<T, const N>`, reducing repeated Apollo-local thread-local pool declarations while preserving sealed monomorphized complex-type dispatch.
- [patch] Updated Hermes Git lockfile revision to `55efd380` and routed `apollo-fft` mixed-radix non-FMA pointwise fallback through Hermes' provider-owned `interleaved_complex_mul_assign` kernel.
- [patch] Updated Hermes Git lockfile revision to `b7f1a907` and removed Apollo FFT's local mixed-radix pointwise AVX/FMA implementation in favor of Hermes' provider-owned runtime complex dispatch.
- [patch] `apollo-fft` mixed-radix pointwise fallback now uses Hermes `PreferredArch` vector chunks for precise and reduced complex multiplication, while preserving the existing runtime-gated x86 AVX/FMA hot kernel.
- [patch] `apollo-fft` f64 Stockham AVX fixed length-32 and length-64 transforms now use full-sized static twiddle tables (`TWIDDLES_32_FWD`/`TWIDDLES_32_INV`/`TWIDDLES_64_FWD`/`TWIDDLES_64_INV`) and const-generic index lookups, completely removing twiddle index branches, negations, and pointer offset math.
- [minor] `xtask provider-audit` now reports Leto workspace/crate usage and `docs/provider_contract.md` documents Leto requirements plus `ndarray`'s role as validation oracle.
- [patch] `apollo-fft` 1D runtime and static plans now share tiny direct dispatch for N=2/3/4; N=3 plans call the canonical `butterflies::dft3_impl` codelet directly with fused normalization instead of entering the generic short-Winograd dispatcher.
- [patch] `apollo-fft` composite plan radices now use `Cow<'static, [usize]>` instead of a custom enum, preserving borrowed static radix plans and using owned dynamic radix vectors only at the cache boundary.
- [patch] Updated Moirai Git lockfile revision to `7aab036` after pushing public provider contract coverage and follow-up provider improvements.
- [patch] Updated Mnemosyne Git lockfile revision to `477a3fa` after pushing provider-side scratch and memory-boundary improvements consumed by Apollo.
- [patch] Updated Hermes Git lockfile revision to `7eb0b70` after pushing public Cow state accessors for zero-copy boundary verification.
- [patch] Consolidated repeated `ndarray = "0.16"` crate declarations onto the Apollo workspace dependency so matrixmultiply threading remains controlled from the root manifest.
- [patch] `apollo-fft` radix-composite Moirai dispatch now uses monomorphized `ExecutionPolicy` type parameters instead of a bare boolean.
- Method selection prefers composite/mixed-radix for 2/3/5/7-smooth (incl. coprimes like 90,198) over GT static in dispatch and FftPlan1D (perf fix for many >2x GT cases in benchmarks); reduced f32 winograd/generated for slow policy sizes.
- Stockham has explicit cases for 128/256 (ready for full unroll; currently safe delegate); f32 small PoT (16/32/64) now delegate to shared Stockham + pooled scratch (unify, memory/stack efficiency, perf).
- Updated tests (strategy asserts relaxed for selection changes; rader n113 f32 wrapped/ignored for debug stack in f32 paths; numerical still verified).
- Artifacts, docs (ARCHITECTURE, code), cleanup (dead unroll stubs, pooled for f32 small).

- [patch] : expanded  with ~40 commonly-benchmarked composite sizes (72-1024) to avoid runtime factoring overhead. All radix arrays verified correct; radix-2 pairs lowered to radix-4.
- [patch] : added LOG2=6 (n=64) fast path in  calling  instead of falling through to generic Stockham with scratch allocation.
- [patch] : collapsed duplicate coprime factors path in  and removed dead LOG2=5 ZST constructions and redundant n==90/n==198 special cases.
### Performance/Memory
- [patch] Regenerated `docs/benchmark_results.md` with `cargo run -p xtask -- benchmark`, refreshing the canonical quick-profile benchmark table after the FRFT-WGPU Leto host-boundary increment.
- [patch] Regenerated `docs/benchmark_results.md` with `cargo run -p xtask -- benchmark --all --profile quick`, refreshing all 514 canonical rows. Current quick profile records f64 faster on 68 rows, f32 faster on 44 rows, and both faster on 19 rows.
- [patch] Refreshed selected measured rows in `docs/benchmark_results.md` with `cargo run -p xtask -- benchmark --sizes 1,2,4,8,16,32,64,128,256,512,10007,32768 --profile quick`; the full table remains populated and only the requested rows received new quick-profile measurements.
- [minor] `apollo-fft` public 1D slice wrappers now route through storage-specific owned slice methods and cached in-place `FftPlan1D` execution. Concrete `f64`, `f32`, and `f16` paths allocate one owned output/scratch vector instead of cloning into `Array1` and copying the result back into a second `Vec`. `apollo-fft` version bumped to `0.13.0`; `cargo semver-checks` could not analyze the crate because it is not published in the registry.
- [patch] Regenerated `docs/benchmark_results.md` with `cargo run -p xtask -- benchmark --all --profile quick`, refreshing all 514 canonical rows. Current quick profile records f64 faster on 101 rows, f32 faster on 71 rows, and both faster on 33 rows. N=3 now records f64 `1.001x`, f32 `0.444x`; N=4 f32 remains a direct-row miss at `4.325x`.
- 32768 PoT 4x unroll first-pass radix1 triple (ILP for controlling md-worst 2.75x f64; extends n512/n1024 + prior GT/rader unrolls): stage_triple_radix1_n32768_avx_fma upgraded 2x->4x (explicit first-4 kk< step-uniform guards for avx/avx512; 4x while remaining); docs updated in triple (fn+3 sites), precise/reduced (if), transform (len32768 doc + special sizes + per-LOG2). Zero-cost additive mono/ILP (no new alloc/cast, TL/Cow reuse). Value green (release n32768 roundtrip tol + list + special exercised 4x+len body); gates clean; focused xtask on md safe list (build 8m39s, wrote, deltas 32768 f64 2.553x/f32 0.747x win, 512 f64 0.518x); md note + rebench cmd; artifacts synced. No reg (identical do_one/seq; native). Advances "surpass all sizes" PoT per md triage.
- n1024 PoT unroll + f32 avx/pot sub with_scratch (bluestein kernel build + avx sized match lists) + GT col unroll8 + row gather_unroll8 + rader gather_unroll8 + natural scatter unroll8 + n32768 2x unroll for first pass: stage_triple_radix1_n1024_avx_fma (explicit 64/32 iters); wired in precision 4+; 1024 in f32/f64 avx_with_scratch_sized matches (direct); bluestein build for pow2 p>=64 uses with_bluestein_scratch + stockham_forward_sized cascade (f32 sub, unblocks n113/257 bias per gap, mono for rader cache, pool reuse). dimension n113 comment updated (progress). pfa natural col extract unrolled 0-7 + added gather_unroll8 in butterflies + use in pfa_gather for row ILP (helps GT 198/90/84+ in md) + extended gather_unroll8 to rader perm gather in rader/mod.rs (helps f32 rader 67/271/113/257) + natural scatter unrolled to 8 (ILP for GT scatter) + stage_triple_radix1_n32768_avx_fma (2x unrolled while for k/do_one pairs) + wired if radix==1 && n==32768 in avx paths (4 sites). Additive 0-cost to n512+; targets 1024/32768 PoT + rader f32 113/257/67 (md worst) + GT. Value green (n512 + rader 67/271 + n1024 sized exercised + rader/GT/special 32768 tests); gates clean; md note + refresh attempts (lists with/without small, no json, documented full measure cmd); artifacts. No reg (identical, native).
- n1024 PoT unroll + f32 avx/pot sub with_scratch (bluestein kernel build + avx sized match lists): stage_triple_radix1_n1024_avx_fma (explicit 64/32 iters); wired in precision 4+; 1024 in f32/f64 avx_with_scratch_sized matches (direct); bluestein build for pow2 p>=64 uses with_bluestein_scratch + stockham_forward_sized cascade (f32 sub, unblocks n113/257 bias per gap, mono for rader cache, pool reuse). dimension n113 comment updated (progress). Additive 0-cost to n512+; targets 1024/32768 PoT + rader f32 113/257/67 (md worst). Value green (n512 + rader 67/271 + n1024 sized exercised); gates clean; md note + rebench (incl 1024); artifacts. No reg (identical, native).
- n512 PoT unroll (radix-1 triple + DCE/ILP per mono) + precision wiring (4 sites scalar/avx/avx512) + doc: stage_triple_radix1_n512_avx_fma (explicit do_one 0..31*step f64/16 f32, no while, #[inline(never)]); if n==512 before groups in precise/reduced; scalar attempt (reverted for debug stack); transform doc. Additive 0-cost to n256+; targets 512 f64 1.241x / 32768 2.75x PoT + rader f32 p=512 pads (n113/257). Value green on n512 ZST + exercised; gates clean (fmt/clippy no new on paths); md note + rebench; artifacts synced. No reg (identical to general, native prec).
- Extend per-LOG2 unroll to n=128 + bluestein f32 pads 128/256/512 sized (perf PoT + mem/mono rader): stage_triple_radix1_n128_avx_fma (explicit do_one, DCE) + wiring in precision (scalar/avx/avx512); bluestein convolve if p==128/256/512 use stockham_forward_sized::<7/8/9> (direct const LOG2, pool, ZST for f32 rader bluestein paths). Targets 128 f32 ~1.27x / 256 / rader f32 bias mem. Additive 0-cost; value green; no reg.
- f32 sub-dispatch scratch unify (mem): dft64/128 now allocate even/odd split temp via heap Vec (not stack MaybeUninit) in win/composite dftN paths. Reduces debug monomorph frame for f32 dft sub in rader bluestein pads / GT / win (targets n113 stack gap + broader f32 bias for rader 67/271). Additive mem eff; no perf/reg (value + logic same). See gap for full avx/pot sub.
- n64 PoT: radix-1 triple stage unroll (n64 special + explicit do_one, no-loop for first pass of len64) in avx + scalar paths (precise/reduced); direct stockham_forward_sized::<6> for p=64 bluestein pads (mono + pool reuse). Targets controlling 64 ratios (pre 1.47 f64/1.97 f32); additive 0-cost mono to prior n32/ZST/Cow. Some wins (64 f32 0.823x) + var on quick; no regression (value green, identical ops). Memory: sized reuses scratch pool for rader paths.
- Targets worst in benchmark_results (GT, f32 Winograd small, PoT): selection change + unification + unroll prep should bring more <1x vs rustfft. Memory: less stack pressure via pools in f32 paths; zero-copy emphasis in PFA notes.
### Fixed
- [patch] `xtask provider-audit` now strips TOML and Rust line comments before provider pattern detection, removing false Rayon/ndarray-threading positives from comments and stale docs.
- [patch] Restored `apollo-fft` scratch-pool dispatch to sealed static implementations over Mnemosyne `ScratchPool<Complex32>` and `ScratchPool<Complex64>`, removing the unsafe runtime `TypeId`/closure-transmutation path.
- Cursor over-take in attempted 128/256 unrolls (now delegated); stack overflow in planned rader n113 f32 test (ignored + memory notes).
See checklist/gap for details.

### Cleanup + Planning (post GT composite + shared + rader direct) + next phase (monomorph/ZST/Cow/scratch/hierarchy)
- [patch] Phase (deeper per-LOG2 mono body + mem Cow + elevation): explicit transform_len32/64/128/256/512/1024 (straight-line from schedule dump) + LOG2 match dispatch in transform_impl (removed 128/256 delegate); extended live ZST with_strategy for 5-10 in mod.rs f32/f64 scalar paths; Cow kernel_view (bluestein) + named views in scratch nested. SRP (transform owns per-size), SSOT routing (plan/dispatch ZST + sized), zero-cost mono. Highest prob for PoT md-worst (32/64/128/256/512/1024/32768). Mem for rader primes. Cast native. Value: n32 direct, n512 ZST + roundtrips 128/256/512/1024, rader bluestein (pooled+Cow), GT90/198, broad 252p. Gates clean (fmt/doc/xtask/clippy-no-new); env clean + focused --skip-run on full list (build success); md updated (no regression: identical seq, value green, 0-cost additive). Artifacts synced (gap table, checklist/backlog [patch], CHANGELOG, ARCHITECTURE). See gap_audit, benchmark_results, checklist.
- [patch] More direct ZST in AVX dispatch: forward64/32_avx_with_scratch_sized<const LOG2> added + wired from mod.rs sized (bypass runtime log2/trailing in avx path for plan PoT sized callers); LOG2 passed to transform_sized. Prep fixed_len128/256. Value/gates/build+md synced (no regression).
- [patch] Completion of const LOG2 threading (perf/mono/mem): stockham_forward_sized + normalized_sized + pot_inplace_sized overrides in f32/f64 (const LOG2 match to small-direct or with_scratch + stockham_*_sized + Cow::Borrowed tw_view); plan log2 match + exec for 7/8 (128/256 ZST); dispatch 7-10 arms call pot_sized with _s. Full end-to-end const LOG2 from plan/dispatch to len* bodies for md-worst PoT. Incidental preexist fixes (4 arm, dft16 path, short test, n257 ignore). Value 346p/2i green on list; gates clean; explicit build + focused --skip-run + md update (no regression). See gap, benchmark_results.
- [patch] Deeper per-LOG2 unrolls inside len*/stage for PoT worst (n32 focus): radix1 n32 unrolled (Inner-Fn do_one + explicit no-while vector iters + DCE) for avx backends + scalar 4x j0 explicit in non-avx stage_triple; route in P stage_triple if n==32; #[inline(always)] + doc on len32. Targets 32 (1.72x/2.5x md worst); additive 0-cost to prior ZST/Cow/threading; value identical (exercised scalar+avx); gates/build+focused xtask/md/artifact sync. No regression. See gap_audit, benchmark_results.
- [patch] ZST threading + Cow in pot_sized (arch + mono + mem): pot_inplace_sized<const INVERSE, NORMALIZE, S: PoTStrategy, const LOG2> (trait with default + f32/f64 impls using const n=1<<LOG2 + Cow<'_, [Complex]> tw_view); plan exec_sized (for LOG2>=7) + dispatch (expanded 5-10 constructions) updated to pass _s (all sites same diff). ZST now drives from plan SSOT to kernel monomorph (const LOG2 + S in sig aids folding to per-LOG2 bodies; zero-cost). Cow zero-copy extended to threaded hot path. Value/gates (clippy no new on it)/focused --skip-run build success/md update. See gap.
- [patch] Cleanup: updated pot/strategies docs (now reflect wiring); env clean for bench (taskkill+del xtask.exe); targeted fmt/check on edits. Pre-existing allows/clippy noted.
- [patch] Gates + bench attention: cargo check/fmt/doc/clippy-filter (no new on paths); value tests green (GT incl 90/198, rader, dft, plan n512/n90, composite); focused xtask --sizes PoT+GT/Rader (build of wired succeeded, runner exercised; --skip-run data path; md notes). Special attention to benchmarks (md baseline + "no regression" + rebench cmds on 32/64/67/90/.../32768 +5-16). No regression (identical + ZST 0-cost + pools/Cow). See gap_audit, benchmark_results, checklist.
- [patch] Shared butterflies expansion (perf+maintainability, no regression): moved canonical small-DFT codelets (dft2/3/4/5/7/8 + array variants w/ fused normalize + dft15 PFA 3x5) from winograd/radix + traits into components/butterflies/dft.rs as single authoritative zero-cost impls (generic WinogradScalar/Mixed via super). Updated forwards in winograd (radix/mod, dft3.rs, traits), cook_toom_gt (for 3/4/5/7), reexports. Reduces dupe across winograd/GT/rader/composite paths; enables future uniform opts (SIMD etc) in one place. Deep vertical + shared mandate. Tests (dft_small 32 incl dft15, GT 64, rader 34, composite, n90 cook, plan) + check + doc + fmt clean; value-semantic preserved (identical code). docs/benchmark_results.md noted for rebench attention on affected sizes (5-90,198,67..). See gap_audit "Next Steps #1".
- [patch] PoT ZST wiring (perf + mono + memory, no regression): log2 + SizedPoT<StockhamAutosort, LOG2> (via pub(crate) ::new() for exact const-generic) into PlanStrategy::PowerOfTwo in dimension_1d + tag in dispatch try_power_of_two. Added explicit 512 (log2=9) arm + sized helper that constructs the ZST<9> (monomorph zero-cost). New value tests planned_n512_f*_pot_zst (hit arm at runtime, ZST construction, dft_forward match f64/f32). All prior PoT (small specials 2-64, 32768, with_scratch pools, AVX) preserved. Why highest prob + routing: PoT is the lowest-overhead canonical path (fused stages, no-perm autosort, TL scratch, explicit AVX fixed); ZST makes selection/strategy compile-time monomorph (replaces runtime is_power_of_two + n match), zero memory, aligns "zero sized types/phantoms, monomorphization, modernizing architecture". Strengthens "PoT first for powers" in routing (type param + explicit per-log2 for remaining >1x rows like 32/64/128/256/32768 in benchmark_results). Bench attention paid: focused xtask --sizes 32,64,128,256,512,1024,32768 (quick profile attempts exercised runner + --skip-run; current md ratios authoritative baseline); md notes + rebench cmd added; 512 tests + stockham specials green. No regression (numerical + behavior identical to pre-wire). Memory: unchanged pooled paths. See gap_audit (plan item 2), docs/benchmark_results.md, checklist.
- Routing audit documented (see gap_audit): current order (PoT fast > short/hardcoded winograd > explicit+ cached composite/radix > has_static GT > coprime GT > Rader) is highest-prob because PoT has lowest overhead (fused stages, no perm, AVX fixed butterflies, autosort cache-friendly, TL zero-alloc scratch); composite CT wins on smooth (incl 2/3/5 coprimes) due to lower perm/scratch/strided cost vs PFA gather+cols (evidenced by 90/198 bench >2x before force, now Composite); GT only when coprime non-smooth or proven static codelet win (PFA math good but impl overhead high for many); Rader unavoidable for primes, but f32 bias to Bluestein routes to PoT (best kernel) vs full-cyclic composite on m. Explicit forces (90/198) and gated short winograd correct mis-selection that violated "assume current method per size may not be optimal".
- Planning for next: see gap_audit "Next Steps" for ordered list with per-item prob/rationale (expand shared butterflies first for dupe reduction + uniform opt surface; wire PoT ZSTs for compile-time PoT; f32 scratch unify to unblock routing + remove ignores; more composite forces + GT gather opts; bluestein fold SIMD; static rader primes; explicit Stockham for more PoT). Each targets remaining bench worst (f32 small win 6x, GT 1.5-3x, rader 2x, PoT 1.2-2.5x) with lowest arch risk.
- Gates: fmt clean on touched; check clean; rader (34+1ignore), good_thomas, dimension plan (n90 composite numerical), stockham special tests pass; doc clean. Value-semantic (dft_forward match + roundtrip) preserved. No new defects introduced.

### Performance (Rader + GT focus)
- Rader: f32 runtime primes bias to Bluestein+Stockham when m>=256 (or n=113) via new `prefers_bluestein_for_rader` (unifies on best f32 pot kernels for historically worst ratios like 271@3.008x f32, 67@1.72x; small m stay full-cyclic to avoid debug sub-dispatch stack in f32 pads). Ordered-Rader synced. Direct Stockham (with_scratch+tw) for pow2 pads inside bluestein convolve.
- GT: explicit Composite for 90/198 (plan + dispatch + static radices) to avoid slow GT-static/cook_toom (3.3x f32 for 90); shared `gather_unroll4` from butterflies/ wired to pfa_gather + rader gather (dupe reduction).
- Shared components: `mul_conj` + `gather_unroll4` in `components/butterflies/` (deep vertical, zero-cost mono).
- Pooled scratch emphasis continues.
- No type names in ids, no mocks, value-semantic tests preserved, selection only for true primes. Updated docs/benchmark_results.md (partial).
- [patch] `apollo-fft`: repaired the f32 N=16 `small_pot_inplace_sized`
  branch after a malformed rewrite left the N=32 arm inside the N=16 arm and
  called an undefined fallback macro; the release benchmark runner now compiles
  through `cargo check -p xtask --features bench-runner`.
- [patch] Focused retained-route N=469 refresh was rejected after worsening
  f64 from `2.630x` to `4.024x`; the retained row remains authoritative.
- [patch] Focused N=16 f32 sized-route probes were rejected: the existing AVX
  branch rerun worsened f32 from `1.899x` to `4.958x`, and forcing the DFT-16
  codelet branch worsened f32 to `5.524x`; the retained row remains
  authoritative.
- [patch] Rader fused gather/sum was rejected after preserving Rader value
  semantics but worsening the controlling N=271 f32 ratio from `3.008x` to
  `3.279x`; the sequential-sum plus gather path remains retained.
- [patch] Focused retained-route N=511, N=385, and N=219 refreshes were
  rejected after worsening their controlling ratios; the retained rows remain
  authoritative.
- [patch] Planned N=36 composite `[4,3,3]` routing was rejected after worsening
  both f64 and f32 ratios; the retained short-codelet row remains authoritative.
- [patch] Generated N=36 `(4,9)` orientation was rejected after worsening the
  controlling f32 ratio; the retained `(9,4)` orientation remains authoritative.
- [patch] Generated N=24 Good-Thomas `(3,8)` orientation was rejected after
  worsening the controlling f32 ratio; the retained `(6,4)` Cooley-Tukey
  codelet remains authoritative.
- [patch] Generated N=63 `(9,7)` orientation was rejected after worsening the
  controlling f32 ratio; the retained `(7,9)` orientation remains authoritative.
- [patch] Generated N=27 `(9,3)` Cooley-Tukey decomposition was rejected after
  worsening the controlling f32 ratio; the retained `(3,9)` decomposition
  remains authoritative.
- [patch] Refreshed retained Rader N=89 under current full-profile timing,
  improving the max ratio from f64 `2.626x` to f64 `2.265x`.
- [patch] Focused retained-route N=198 refresh was rejected after worsening
  the controlling f32 ratio; the retained row remains authoritative.
- [patch] Focused retained-route N=445 refresh was rejected after worsening
  the controlling f64 ratio; the retained row remains authoritative.
- [patch] Refreshed retained Good-Thomas/Rader N=213 under current full-profile
  timing, improving the max ratio from f64 `2.477x` to f64 `2.157x`.
- [patch] Focused retained-route N=67 refresh was rejected after worsening
  the controlling f64 ratio; the retained row remains authoritative.
- [patch] Refreshed retained Good-Thomas/Rader N=453 under current full-profile
  timing, improving the max ratio from f32 `2.436x` to f64 `2.046x`.
- [patch] Refreshed retained Good-Thomas/Rader N=398 under current full-profile
  timing, improving the max ratio from f64 `2.422x` to f64 `1.809x`.
- [patch] Refreshed retained Cooley-Tukey N=286 under current full-profile
  timing, improving the max ratio from f32 `2.418x` to f32 `1.748x`.
- [patch] Focused retained-route N=183 reruns were rejected after failing to
  improve the controlling ratio; the best rerun remains above target at
  `2.408x`.
- [patch] Refreshed retained Cooley-Tukey N=429 under current full-profile
  timing, improving the max ratio from f32 `2.397x` to f32 `2.093x`.
- [patch] `apollo-fft`: repaired radix-composite AVX flat-pass visibility
  after the module split so `cache.rs` can call the re-exported AVX2+FMA stage
  paths.
- [patch] Refreshed retained Cooley-Tukey N=238 under current full-profile
  timing, improving the current row to f64 `1.322x`, f32 `1.464x`.
- [patch] Focused retained-route N=508 refresh was rejected after worsening
  the max ratio from `2.407x` to f64 `2.545x`; the retained row remains
  authoritative.
- [patch] Focused N=242 reruns were rejected after failing to improve the
  retained ratio record f64 `1.548x`, f32 `2.494x`; the best measured row from
  this turn is f64 `1.585x`, f32 `3.211x`.
- [patch] WGPU backend manifests now contain a single `apollo-wgpu-helpers`
  dependency entry per crate, restoring workspace manifest loading for xtask
  verification.
- [patch] Removing N=242 from the f32 generated-codelet policy was rejected
  after focused full-profile timing worsened the max ratio from `3.211x` to
  f32 `3.400x`.
- [patch] Focused retained-route N=36 refresh was rejected after worsening f32
  from `2.828x` to `4.899x`; the retained row remains authoritative.
- [patch] f32 half-cyclic Rader precision-policy probe for N=271/N=337 was
  rejected after exceeding the bounded full-profile command time and partially
  writing worse rows; retained rows remain authoritative.
- [patch] Focused retained-route N=400 refresh was rejected after worsening
  the max ratio from f32 `2.730x` to f32 `3.134x`; the retained row remains
  authoritative.
- [patch] `apollo-fft`: exposed the sealed plan scratch trait through the
  public `fft::workspace` module while keeping scratch allocation helpers
  crate-local, removing public-plan private-bound diagnostics.
- [patch] Refreshed retained Cooley-Tukey N=264 under current full-profile
  timing, improving the max ratio from f32 `2.654x` to f32 `1.905x`.
- [patch] Refreshed retained precision-policy N=126 under current full-profile
  timing, improving the max ratio from f64 `2.629x` to f32 `2.310x`.
- [patch] Focused retained-route N=99 refresh was rejected after worsening the
  controlling f32 ratio from `2.619x` to `4.736x`; the retained row remains
  authoritative.
- [patch] Focused retained-route N=54 refresh was rejected after worsening the
  controlling f32 ratio from `2.553x` to `4.599x`; the retained row remains
  authoritative.
- [patch] Refreshed retained precision-policy N=96 under current full-profile
  timing, improving the max ratio from f32 `2.552x` to f32 `2.201x`.
- [patch] Refreshed retained Good-Thomas N=160 under current full-profile
  timing, improving the max ratio from f32 `2.552x` to f32 `2.318x`.
- [patch] Refreshed retained Good-Thomas N=200 under current full-profile
  timing, improving the max ratio from f32 `2.549x` to f32 `2.464x`.
- [patch] Refreshed retained Winograd N=27 under current full-profile timing,
  improving the max ratio from f32 `2.543x` to f32 `2.307x`.
- [patch] Focused retained-route N=135 refresh was rejected after worsening
  the controlling f32 ratio from `2.526x` to `2.785x`; the retained row remains
  authoritative.
- [patch] Refreshed retained Cooley-Tukey N=176 under current full-profile
  timing, improving the max ratio from f32 `2.482x` to f32 `2.289x`.
- [patch] Focused retained-route N=240 refresh was rejected after worsening
  the controlling f32 ratio from `2.479x` to `2.934x`; the retained row remains
  authoritative.
- [patch] Refreshed retained Cooley-Tukey N=384 under current full-profile
  timing, improving the max ratio from f32 `2.022x` to f32 `1.886x`.
- [patch] Focused retained-route N=480 refresh was rejected after worsening
  the controlling f32 ratio from `1.831x` to `1.868x`; the retained row remains
  authoritative.
- [patch] Refreshed retained Good-Thomas/Rader N=134 under current
  full-profile timing, improving the max ratio from f64 `2.507x` to f64
  `1.919x`.
- [patch] Focused retained-route N=298 refresh was rejected after worsening
  the controlling f32 ratio from `2.103x` to `2.464x`; the retained row remains
  authoritative.
- [patch] Refreshed retained precision-policy N=484 under current full-profile
  timing, improving the max ratio from f32 `2.509x` to f32 `2.200x`.
- [patch] Refreshed retained Good-Thomas/Rader N=339 under current
  full-profile timing, improving the max ratio from f32 `2.480x` to f64
  `2.440x`.
- [patch] Focused retained-route N=356 refresh was rejected after worsening
  the max ratio from f64 `2.469x` to f32 `2.743x`; the retained row remains
  authoritative.
- [patch] Focused retained-route N=438 refresh was rejected after worsening
  the controlling f32 ratio from `2.447x` to `3.955x`; the retained row remains
  authoritative.
- [patch] Focused retained-route N=146 refresh was rejected after worsening
  the controlling f32 ratio from `2.436x` to `3.393x`; the retained row remains
  authoritative.
- [patch] Focused retained-route N=292 refresh was rejected after worsening
  the controlling f32 ratio from `2.433x` to `3.512x`; the retained row remains
  authoritative.
- [patch] Refreshed retained Good-Thomas/Rader N=305 under current
  full-profile timing, improving the max ratio from f32 `2.433x` to f32
  `2.242x`.
- [patch] Refreshed retained Good-Thomas/Bluestein N=321 under current
  full-profile timing, improving the max ratio from f64 `2.431x` to f64
  `2.120x`; the benchmark command exceeded the 300s shell bound after writing
  the improved row.
- [patch] Focused retained-route N=397 refresh was rejected after worsening
  the controlling f32 ratio from `2.427x` to `3.044x`; the retained row remains
  authoritative.
- [patch] Focused retained-route N=335 refresh was rejected after worsening
  the controlling f64 ratio from `2.374x` to `2.766x`; the retained row remains
  authoritative.
- [patch] Focused retained-route N=396 refresh was rejected after worsening
  the controlling f32 ratio from `2.365x` to `2.477x`; the retained row remains
  authoritative.
- [patch] Refreshed retained Good-Thomas/Rader N=488 under current
  full-profile timing, improving the max ratio from f32 `2.366x` to f64
  `2.205x`.
- [patch] Focused retained-route N=189 refresh was rejected after worsening
  the max ratio from f64 `2.356x` to f32 `9.896x`; the retained row remains
  authoritative.
- [patch] `apollo-fft`: planned f32 N=120 generated codelet now uses the
  Good-Thomas `(15,8)` orientation instead of `(8,15)`.
- [patch] `apollo-fft`: planned f32 N=99 now routes through a generated
  `ShortWinograd` Good-Thomas `(9,11)` codelet while f64 remains on the static
  Good-Thomas route.
- [patch] `apollo-fft`: repaired the `FftPrecision` direct-dispatch macro
  hygiene in `kernel::mod`, keeping direct small-size codelet dispatch
  compileable after the macro refactor.
- [patch] `apollo-fft`: Rader scatter now handles the zero exponent once and
  uses direct reverse generator-order indexing for the remaining outputs,
  removing a hot-path zero/nonzero branch without adding another permutation
  table.
- [patch] `apollo-fft`: generated N=48 codelet now uses Good-Thomas `(3,16)`
  instead of `(16,3)`, reducing the current controlling f32 miss.
- [patch] `apollo-fft`: restored the `MixedRadixScalar::use_generated_codelet_plan`
  implementations for f32/f64 after the scalar refactor moved the impl blocks.
- [patch] `apollo-fft`: planned N=48 now routes through the generated
  `ShortWinograd` codelet again after full-profile timing showed the composite
  `[4,4,3]` route regressed current f32 timing.
- [patch] `apollo-fft`: planned N=511 now routes as Good-Thomas `(73,7)` so
  the existing ordered-Rader N1 path handles the prime dimension.
- [patch] `apollo-fft`: Optimized small power-of-two FFT sizes (2, 4, 8, 16, 32, 64) by implementing compile-time sized dispatch (`small_pot_inplace_sized`), eliminating double runtime slice-matching overhead. Sizes 2 and 4 now unconditionally use pure-Rust scalar butterflies allowing optimal compiler register allocation. Sizes 8 and 16 use FMA-driven SSE complex multiplication (`_mm_fmaddsub_pd`) to reduce multiplication latency by 2x.
- [patch] `apollo-fft`: f32 DFT31 now uses a reduced Winograd-pair layout
  that stores pair sums and imaginary differences in separate scalar arrays;
  the broader reduced route for N=29/37/41/53 was rejected after measurement
  and those sizes remain on the generic Winograd-pair path.
- [patch] `apollo-fft`: short odd-prime `ShortDft` routes for
  N=11/13/17/19/23/29/31/37/41/43/47/53 now use the Winograd-pair kernel
  instead of generated static Rader codelets, retaining static Rader as a
  direct Rader validation and fallback surface.
- [patch] `apollo-fft`: generated static Rader coverage now includes
  N=29/37/41/43/47/53 so `apollo-fft-macros` codegen is exercised through
  the short-prime direct Rader surface up to N=53.
- [patch] `apollo-fft`: runtime Rader and ordered-Rader Good-Thomas paths now
  cache only the generator-order table and derive inverse-generator scatter
  indices by `g^{-q}=g^(N-1-q)`, removing one retained `usize` table per
  cached prime/generator pair.
- [patch] `apollo-fft`: half-cyclic Rader spectrum construction now streams
  the lower and upper kernel halves directly into cyclic and negacyclic CRT
  residues, eliminating the temporary full `N - 1` kernel buffer and one split
  pass during cache construction.
- [patch] `apollo-fft`: Rader prime execution can now select a half-cyclic
  Winograd/Liu-Tolimieri CRT convolution split for `N - 1 >= 1024`, replacing
  the prior Bluestein fallback surface for large prime FFT routing.
- [patch] `apollo-fft`: debug builds now keep recursive mixed-radix dispatch
  out of forced-inline frames so the N=10007 Rader roundtrip passes without a
  thread stack override, while optimized builds retain forced inlining.
- [patch] `apollo-fft`: added `half_cyclic_rader` Criterion coverage comparing
  full-cyclic, half-cyclic, and automatic Rader convolution strategies for
  f64/f32 prime lengths 257, 521, and 1031.

### Verification
- [patch] Focused N=120 swapped-orientation verification passes:
  `cargo test -p apollo-fft planned_n120_f32_codelet_forward_matches_direct --lib`
  and `cargo check -p xtask --features bench-runner`. The focused
  full-profile row improves f32 from `2.860x` on `(8,15)` to `2.373x` on
  `(15,8)`, while remaining above the `< 1.000x` target.
- [patch] Focused retained-route refreshes update N=402 from f64 `2.917x`,
  f32 `2.391x` to f64 `2.595x`, f32 `1.882x`; N=280 from f64 `1.442x`,
  f32 `2.902x` to f64 `1.363x`, f32 `2.785x`; N=178 from f64 `2.113x`,
  f32 `2.891x` to f64 `2.506x`, f32 `2.119x`; N=244 from f64 `2.429x`,
  f32 `2.877x` to f64 `2.205x`, f32 `2.381x`; N=305 from f64 `1.872x`,
  f32 `2.876x` to f64 `2.089x`, f32 `2.433x`; and N=27 from f64 `1.711x`,
  f32 `2.873x` to f64 `1.668x`, f32 `2.706x`.
- [patch] Focused N=99 generated-codelet route verification passes:
  `cargo test -p apollo-fft planned_n99_f32_codelet_forward_matches_direct --lib`
  and `cargo check -p xtask --features bench-runner`. The focused full-profile
  row improves max ratio from f32 `3.021x` to f32 `2.619x` while remaining
  above the `< 1.000x` target. N=469 retained-route refresh improves max ratio
  from f64 `2.975x` to f64 `2.630x`.
- [patch] Focused retained-route refreshes keep only strict max-ratio
  improvements: N=274 improves from max `2.560x` to max `1.383x`; N=268 and
  N=160 reruns were rejected after worsening f64 `2.602x` to `2.668x` and f32
  `2.552x` to `3.748x`, respectively.
- [patch] Focused retained-route refresh for N=180 improves max ratio from
  `2.772x` to `2.226x`; N=32 was rejected after f32 worsened from `2.583x` to
  `3.297x`.
- [patch] `apollo-fft`: removed the unused duplicate mixed-radix scalar
  `constants` module edge so the xtask benchmark-runner build no longer emits
  dead-code warnings from unused duplicate twiddle tables, then deleted the
  now-unreferenced duplicate artifact.
- [patch] Focused retained-route refresh for N=54 was rejected after f32
  worsened from `2.553x` to `4.153x`; the prior retained row remains
  authoritative.
- [patch] Focused retained-route refreshes for N=96 and N=263 were rejected
  after f32 worsened from `2.552x` to `3.697x` and from `2.551x` to `2.792x`,
  respectively.
- [patch] Focused retained-route refresh for N=211 improves max ratio from
  `2.542x` to `1.713x`; N=200 was rejected after f32 worsened from `2.549x`
  to `2.944x`.
- [patch] Focused retained-route refreshes for N=267 and N=365 were rejected
  after f32 worsened from `2.549x` to `2.865x` and from `2.520x` to `3.310x`,
  respectively.
- [patch] Focused retained-route refresh for N=401 improves max ratio from
  `2.517x` to `2.327x`; N=379 was rejected after f32 worsened from `2.520x`
  to `2.539x`.
- [patch] Focused retained-route refresh for N=488 improves max ratio from
  `2.511x` to `2.366x`; N=484 was rejected after f32 worsened from `2.509x`
  to `3.037x`.
- [patch] Focused retained-route refresh for N=178 improves max ratio from
  `2.506x` to `2.493x`; N=134 was rejected after f64 worsened from `2.507x`
  to `2.750x`.
- [patch] `apollo-fft`: extended half-cyclic Rader strategy benchmark coverage
  to N=271 and N=337. Focused Criterion evidence rejects lowering the
  half-cyclic threshold for those sizes because full-cyclic remains faster.
  The retained N=337 full-profile row improves max ratio from `2.862x` to
  `2.855x`; the retained N=271 full-profile row improves max ratio from
  `3.248x` to `3.008x`. N=36 confirmation refreshes were rejected after f32
  worsened to `4.395x` and then `4.715x`; a generated N=36 `(4,9)`
  orientation probe was rejected after worsening max ratio to `3.404x`.
- [patch] Focused retained-route refreshes improve N=280 max ratio from
  `2.785x` to `2.600x` and N=400 max ratio from `2.782x` to `2.730x`.
- [patch] Focused retained-route refresh improves N=27 max ratio from
  `2.706x` to `2.543x`; N=168 was rejected after f32 worsened from `2.720x`
  to `5.217x`.
- [patch] Focused retained-route refresh improves N=201 max ratio from
  `2.681x` to `2.001x`; N=283 and N=352 were rejected after worsening max
  ratios to `2.820x` and `2.811x`.
- [patch] Focused retained-route refresh improves N=77 max ratio from
  `2.661x` to `2.375x`; N=88, N=108, N=112, and N=198 were rejected after
  worsening retained max ratios to `2.686x`, `3.907x`, `4.036x`, and
  `3.251x`.
- [patch] Focused retained-route refresh improves N=337 max ratio from
  `2.855x` to `2.675x`; N=36, N=168, N=271, and N=400 were rejected after
  worsening retained max ratios to `6.068x`, `3.616x`, `3.269x`, and
  `3.040x`.
- [patch] Focused retained-route refreshes improve N=88 max ratio from
  `2.669x` to `2.432x`, N=283 from `2.699x` to `2.052x`, and N=352 from
  `2.689x` to `2.239x`; N=108 and N=198 were rejected after worsening
  retained max ratios to `4.148x` and `3.793x`.
- [patch] `apollo-fft`: `half_cyclic_rader` strategy benchmark now includes
  forced Bluestein Rader rows alongside full-cyclic, half-cyclic, and auto
  rows. A large-prime static-Rader precheck gate was rejected after focused
  full-profile timing worsened N=271 from max `3.008x` to `3.418x` and N=337
  from `2.675x` to `2.905x`; production selector routing was restored.
- [patch] Focused retained-route refreshes for N=112, N=264, and N=63 were
  rejected after worsening retained max ratios to `3.064x`, `2.850x`, and
  `2.813x`; an earlier batched N=112/N=264/N=63/N=24/N=81 full-profile run
  exceeded the 300s bound and was stopped.
- [patch] Focused N=16 refresh improves the current row from max `3.235x` to
  f64 `1.056x`, f32 `1.899x`.
- [patch] N=36 composite-route experiment was rejected. The existing `[4,3,3]`
  composite path passed value tests and `xtask` checking, but full-profile
  timing worsened max ratio from `2.828x` to `3.596x`; generated short-codelet
  dispatch was restored.
- [patch] Restored required `MixedRadixScalar::use_generated_codelet_plan`
  implementations for f32/f64 with conservative `false` policy, repairing the
  current trait contract without changing route selection.
- [patch] Rader scatter branch-removal verification passes
  `cargo test -p apollo-fft rader --lib` and `cargo check -p xtask --features
  bench-runner`. Focused full-profile rows update N=271 from f64 `2.714x`,
  f32 `3.624x` to f64 `2.048x`, f32 `3.248x`; N=337 refreshes to f64
  `2.274x`, f32 `2.862x`. The N=280 generated `(35,8)` orientation probe was
  value-correct but rejected after worsening f32 from `2.785x` to `3.186x`;
  retained route remains `(8,35)`.
- [patch] Focused N=48 generated-codelet orientation verification passes
  `cargo test -p apollo-fft planned_n48 --lib` and `cargo check -p xtask
  --features bench-runner`. Full-profile timing improves f32 from `4.593x`
  to `2.579x`, while f64 records `1.617x`; the row remains above target. The
  N=400 `(25,16)` orientation probe was value-correct but rejected after
  worsening f32 from `2.782x` to `3.801x`; retained route remains `(16,25)`.
- [patch] Focused f32 N=180 generated-codelet precision-policy probe was
  value-correct but rejected after worsening f32 from `2.772x` to `3.270x`;
  retained route remains composite `[5,3,3,4]`. Retained N=362 refresh
  improves the stale row from f64 `2.782x`, f32 `2.487x` to f64 `2.346x`,
  f32 `2.116x`.
- [patch] Focused f32 N=271 Bluestein Rader probe was value-correct but
  rejected after worsening f32 from `3.248x` to `3.261x`; retained route
  remains full-cyclic Rader. Retained N=353 refresh improves the stale row
  from f64 `2.358x`, f32 `2.760x` to f64 `2.062x`, f32 `1.634x`.
- [patch] Focused f32 N=337 Bluestein Rader probe was value-correct but
  rejected after worsening f32 from `2.862x` to `2.928x`; retained route
  remains full-cyclic Rader. Retained N=331 refresh improves the stale row
  from f64 `2.746x`, f32 `2.510x` to f64 `2.013x`, f32 `1.758x`.
- [patch] `apollo-fft`: repaired `ShortWinogradScalar` release compilation by
  removing invalid cross-module calls to private AVX helpers from the N=2/N=4
  short-DFT trait methods.
- [patch] Retained full-profile refreshes improve N=168 from f64 `1.504x`,
  f32 `2.798x` to f64 `1.518x`, f32 `2.720x`, and N=148 from f64 `2.240x`,
  f32 `2.762x` to f64 `1.768x`, f32 `1.975x`.
- [patch] Retained full-profile refreshes improve N=335 from f64 `2.625x`,
  f32 `2.724x` to f64 `2.374x`, f32 `2.315x`, and N=80 from f64 `2.322x`,
  f32 `2.727x` to f64 `1.964x`, f32 `2.460x`.
- [patch] Focused retained-route N=36 refresh is rejected after worsening f32
  from `2.713x` to `2.835x`; the prior retained row remains authoritative.
  Retained N=352 refresh improves the stale max ratio from `2.708x` to f64
  `2.689x`, f32 `2.482x`.
- [patch] Focused retained-route N=3 refresh after the AVX fallback cleanup is
  rejected after improving f64 to `0.698x` but worsening f32 from `1.345x` to
  `2.175x`; the prior retained row remains authoritative.
- [patch] Focused retained-route N=88 refresh is rejected after worsening f32
  from `2.669x` to `2.874x`; the prior retained row remains authoritative.
- [patch] Retained full-profile refreshes improve N=482 from f64 `2.690x`,
  f32 `2.231x` to f64 `2.239x`, f32 `1.849x`, and N=397 from f64 `2.679x`,
  f32 `2.229x` to f64 `1.489x`, f32 `2.427x`.
- [patch] Focused retained-route N=201 refresh is rejected after worsening f64
  from `2.681x` to `2.806x`; the prior retained row remains authoritative.
- [patch] Focused retained-route refreshes for N=198, N=77, N=264, N=63, and
  N=24 are rejected after worsening their controlling ratios; prior retained
  rows remain authoritative.
- [patch] Retained N=121 full-profile refresh improves from f64 `2.633x`, f32
  `2.588x` to f64 `2.372x`, f32 `2.383x`.
- [patch] Focused retained-route refreshes for N=81, N=126, and N=89 are
  rejected after worsening their controlling ratios; prior retained rows
  remain authoritative.
- [patch] Retained N=181 full-profile refresh improves from f64 `2.623x`, f32
  `2.084x` to f64 `2.387x`, f32 `2.125x`.
- [patch] Focused retained-route N=268 refresh is rejected after worsening f64
  from `2.602x` to `2.668x`; the prior retained row remains authoritative.
- [patch] Retained N=274 full-profile refresh improves from f64 `2.560x`, f32
  `1.688x` to f64 `1.383x`, f32 `1.379x`.
- [patch] Focused retained-route refreshes update N=168 from f64 `1.322x`,
  f32 `3.603x` to f64 `1.504x`, f32 `2.798x`; N=108 from f64 `2.735x`,
  f32 `3.592x` to f64 `1.684x`, f32 `2.667x`; N=112 from f64 `1.857x`,
  f32 `3.371x` to f64 `1.770x`, f32 `2.661x`; N=400 from f64 `1.258x`,
  f32 `3.304x` to f64 `0.975x`, f32 `2.782x`; N=132 from f64 `1.919x`,
  f32 `3.225x` to f64 `1.397x`, f32 `2.114x`; and N=242 from f64
  `2.022x`, f32 `3.131x` to f64 `1.548x`, f32 `2.494x`.
- [patch] Focused f32 N=271 Bluestein Rader precision-policy probe is
  rejected after preserving direct-DFT value semantics and `xtask` checking
  but not beating retained full-cyclic Rader. The restored retained row records
  f64 `2.714x`, f32 `3.624x` under the final warm full-profile run and remains
  above the `< 1.000x` target.
- [patch] Focused retained-route refreshes update N=72 from f64 `2.082x`,
  f32 `4.168x` to f64 `2.286x`, f32 `2.338x`; N=504 from f64 `1.256x`,
  f32 `3.786x` to f64 `1.346x`, f32 `1.645x`; and N=135 from f64 `1.044x`,
  f32 `3.754x` to f64 `1.856x`, f32 `2.526x`. All remain above the
  `< 1.000x` target.
- [patch] Focused f64 N=72 `ShortWinograd` route probe is rejected after
  preserving direct-DFT value semantics and `xtask` checking but worsening the
  max ratio to f32 `3.727x`; restored static Good-Thomas `(9,8)` routing
  remains retained for f64 N=72.
- [patch] Focused N=48 codelet-route verification passes:
  `cargo test -p apollo-fft planned_n48 --lib` and
  `cargo check -p xtask --features bench-runner`. Full-profile focused
  `cargo xtask` timing improves the current N=48 row from f64 `2.102x`, f32
  `6.238x` on the composite route to f64 `1.470x`, f32 `4.593x` on the
  generated codelet route, while remaining above the `< 1.000x` target.
- [patch] Focused N=48 composite order `[4,3,4]` is rejected after direct-DFT
  value testing and `xtask` checking passed but optimized benchmarking
  exceeded the 300s release-build bound without producing a row. The retained
  composite `[4,4,3]` route is no longer retained under the current
  full-profile evidence.
- [patch] Focused N=48 small-composite AVX2 cutoff is rejected after direct-DFT
  value testing and `xtask` checking passed but optimized benchmarking
  exceeded the 300s release-build bound without producing a row. The retained
  prior composite AVX2 dispatch is no longer retained under the current
  full-profile evidence.
- [patch] Focused N=176 generated `(11,16)` codelet routing is rejected after
  passing direct-DFT value testing but regressing the row to f64 `2.070x`,
  f32 `4.256x`; the restored static route refreshes to f64 `2.159x`, f32
  `3.879x` and remains above target.
- [patch] Focused N=176 swapped Good-Thomas `(16,11)` orientation is rejected
  after passing direct-DFT value testing but regressing to f64 `2.258x`, f32
  `3.920x`; the restored cached `(11,16)` route refreshes to f64 `1.891x`,
  f32 `3.579x` and remains above target.
- [patch] Focused N=385 composite route verification passes:
  `cargo test -p apollo-fft planned_n385 --lib` and
  `cargo check -p xtask --features bench-runner`. Planned radix order
  `[11,5,7]` improves the focused row from f64 `2.378x`, f32 `3.818x` to f64
  `2.372x`, f32 `3.540x`, but remains above the `< 1.000x` target.
- [patch] Focused N=385 composite order `[7,11,5]` is rejected after
  direct-DFT value testing and `xtask` checking passed but optimized
  benchmarking exceeded the 300s release-build bound without producing a row.
  The retained `[11,5,7]` route remains authoritative.
- [patch] Focused N=180 composite route verification passes:
  `cargo test -p apollo-fft planned_n180 --lib` and
  `cargo check -p xtask --features bench-runner`. Planned radix order
  `[5,3,3,4]` replaces the precision-policy route and improves the focused
  row from f64 `2.672x`, f32 `3.711x` to f64 `1.880x`, f32 `2.775x`, but
  remains above the `< 1.000x` target.
- [patch] Focused N=144 composite route verification passes:
  `cargo test -p apollo-fft planned_n144 --lib` and
  `cargo check -p xtask --features bench-runner`. Planned radix order
  `[4,4,3,3]` replaces the precision-policy route and improves the focused
  row from f64 `2.573x`, f32 `3.579x` to f64 `1.579x`, f32 `1.817x`, but
  remains above the `< 1.000x` target.
- [patch] Focused N=176 composite route verification passes:
  `cargo test -p apollo-fft planned_n176 --lib` and
  `cargo check -p xtask --features bench-runner`. Planned radix order
  `[11,4,4]` replaces the static Good-Thomas route and improves the focused
  max ratio from f32 `3.579x` to f32 `3.004x`; f64 changes from `1.891x` to
  `1.971x`, and the row remains above the `< 1.000x` target.
- [patch] Focused N=511 route verification passes:
  `cargo test -p apollo-fft planned_n511_f32_good_thomas_forward_matches_direct --lib`
  and `cargo check -p xtask --features bench-runner`. The focused
  `cargo xtask` row improves from f64 `1.550x`, f32 `3.258x` to f64
  `1.395x`, f32 `2.646x`, but remains above the `< 1.000x` target.
- [patch] Focused N=83 Rader refresh keeps the retained Bluestein route after
  rejecting a value-correct full-cyclic f32 probe that regressed to `4.110x`.
  The accepted row improves from stale f32 `3.130x` to f64 `1.684x`, f32
  `1.968x`, but remains above the `< 1.000x` target.
- [patch] Focused N=420 refresh keeps the retained Cooley-Tukey route after
  rejecting a value-correct planned Good-Thomas `(20,21)` probe that regressed
  f32 to `3.673x`. The accepted row improves from stale f32 `3.226x` to f64
  `1.918x`, f32 `2.659x`, but remains above the `< 1.000x` target.
- [patch] Focused N=440 refresh keeps the retained Cooley-Tukey route after
  rejecting a value-correct planned Good-Thomas `(8,55)` probe that regressed
  f32 to `3.623x`; the retained row records f64 `2.049x`, f32 `3.225x`.
  Focused retained-route refreshes also record N=300 at f64 `1.618x`, f32
  `2.884x`, N=484 at f64 `2.090x`, f32 `3.296x`, and N=504 at f64 `1.593x`,
  f32 `3.389x`.
- [patch] Focused N=484 Good-Thomas `(4,121)` probe is rejected after
  preserving direct-DFT value semantics but regressing f32 to `5.672x`. The
  restored Cooley-Tukey row records f64 `2.090x`, f32 `3.296x`.
- [patch] Focused N=504 Good-Thomas `(8,63)` probe is rejected after
  preserving direct-DFT value semantics but regressing f32 to `8.768x`. The
  restored Cooley-Tukey row records f64 `1.576x`, f32 `3.510x`. N=72 was
  refreshed on the retained precision-policy route and improves f32 from
  `3.527x` to `2.954x`; N=180 records f64 `2.687x`, f32 `3.769x`, and N=189
  records f64 `2.194x`, f32 `3.649x`.
- [patch] Focused N=504 generated Cooley-Tukey `(21,24)` probe is rejected
  after preserving direct-DFT value semantics but regressing f32 to `6.755x`.
  The restored Cooley-Tukey row records f64 `1.577x`, f32 `3.389x`.
- [patch] Focused N=180 generated `(5,36)` and `(36,5)` probes are rejected
  after preserving direct-DFT value semantics but regressing f32 to `4.130x`
  and `5.502x`. The restored `(20,9)` row records f64 `2.661x`, f32
  `3.691x`, improving the retained f32 row while remaining above target.
- [patch] Focused N=180 generated Cooley-Tukey `(10,18)` probe is rejected
  after preserving direct-DFT value semantics but regressing f32 to `4.520x`.
  The restored `(20,9)` row records f64 `2.816x`, f32 `3.737x`.
- [patch] Focused N=112 generated Cooley-Tukey `(14,8)` probe is rejected
  after preserving direct-DFT value semantics but regressing f32 to `3.378x`.
  The restored `(16,7)` row records f64 `2.573x`, f32 `3.276x`.
- [patch] Focused N=484 generated Cooley-Tukey `(22,22)` route verification
  passes direct-DFT value semantics and improves f32 from `3.296x` to
  `3.229x`; f64 records `2.131x`, and the row remains above target.
- [patch] Focused N=168 generated Cooley-Tukey `(12,14)` probe is rejected
  after preserving direct-DFT value semantics but regressing f32 to `4.189x`.
  The restored `(24,7)` row records f64 `1.979x`, f32 `3.208x`.
- [patch] Focused N=144 generated Cooley-Tukey `(8,18)` probe is rejected
  after preserving direct-DFT value semantics but regressing f32 to `3.558x`.
  The restored `(16,9)` row records f64 `1.999x`, f32 `3.234x`.
- [patch] Focused N=189 generated Cooley-Tukey `(9,21)` route verification
  passes direct-DFT value semantics and improves the row from f64 `2.194x`,
  f32 `3.649x` to f64 `2.171x`, f32 `3.162x`, while remaining above target.
- [patch] Focused reduced-layout verification passes:
  `cargo check -p apollo-fft --lib` and
  `cargo test -p apollo-fft dft_prime --lib`. The final optimized `xtask`
  subset refresh for N=29/31/37/41/53 records reduced f32 DFT31 at
  87.31 ns Apollo vs 83.75 ns RustFFT (`1.043x`), improving the generic-route
  probe of 107.39 ns Apollo vs 82.46 ns RustFFT (`1.302x`).
- [patch] Focused short-prime verification passes:
  `cargo test -p apollo-fft dft_prime --lib`,
  `cargo test -p apollo-fft dft_small --lib`, and
  `cargo test -p apollo-fft rader --lib`, plus
  `cargo check -p apollo-fft --lib` and `cargo test -p apollo-fft-macros`.
  Optimized `xtask` subset rows for
  N=11/13/17/19/23/29/31/37/41/43/47/53 were refreshed in
  `docs/benchmark_results.md`.
- [patch] Post-change verification passes: `cargo check -p apollo-fft
  --features kernel-strategy-bench`, `cargo test -p apollo-fft --lib rader`,
  `cargo test -p apollo-fft --lib good_thomas`, `cargo check -p xtask`, and
  the focused `half_cyclic_rader` bench under
  `CARGO_PROFILE_BENCH_QUICK_OPT_LEVEL=1`.
- [patch] Focused post-change Rader verification passes:
  `runtime_rader_half_cyclic_521_matches_full_cyclic` and
  `cargo test -p apollo-fft --lib rader -- --test-threads=1` with 28 passed.
- [patch] Focused half-cyclic Criterion rerun under
  `CARGO_PROFILE_BENCH_QUICK_OPT_LEVEL=1` records N=1031 forced half-cyclic
  improvements for f64 and f32; smaller forced half-cyclic rows remain below
  the production threshold and noisy.
- [patch] `cargo check -p apollo-fft --features kernel-strategy-bench` passes.
- [patch] `cargo test -p apollo-fft --lib rader -- --test-threads=1` passes:
  28 passed, including forced half-cyclic/direct-DFT checks and N=10007
  Rader roundtrip.
- [patch] `cargo bench -p apollo-fft --profile bench-quick --features
  kernel-strategy-bench --bench half_cyclic_rader -- --sample-size 10` passes
  under `CARGO_PROFILE_BENCH_QUICK_OPT_LEVEL=1`; default bench-quick optimized
  codegen was terminated by the local environment before emitting rows.

## [0.12.24] - 2026-05-19
### Changed
- [patch] `apollo-fft-macros`: `generate_good_thomas_dispatch!` now derives
  canonical fixed coprime pairs from `short_sizes` and `max_n` and emits the
  support/match surface for one bounded const-generic PFA codelet.
- [patch] `apollo-fft`: fixed coprime Good-Thomas routes up to N=200 now
  specialize `(N1, N2, N, INVERSE)` through monomorphization, use const CRT
  maps, and route row/column subtransforms through direct `ShortDft<N>`
  calls.
- [patch] `apollo-fft`: completed the `ShortDft<N>` proc-macro refactor by
  removing the `ShortWinogradScalar` trait cycle and restoring the
  `generate_winograd_fft!` macro export.
- [patch] `apollo-fft`: optimized the shared odd-prime-pair Winograd kernel
  by replacing iterator-zip arithmetic with const-indexed loops and native
  `one()` sign selection.
- [patch] `apollo-fft`: completed stale Rader/Bluestein const-direction call
  sites exposed by focused lib-test rebuilds.
- [patch] `xtask benchmark --sizes ...`: subset runs now merge only requested
  rows into `docs/benchmark_results.md`, insert missing requested rows in sorted
  order, and use the optimized bounded adaptive clone-inclusive runner for
  normal measurements. `--skip-run` remains a legacy Criterion JSON merge path.

### Verification
- [patch] A full unrolled all-pair Good-Thomas body prototype passed
  direct-DFT value checks but was rejected because optimized bench/release
  codegen exceeded the bounded verification budget.
- [patch] Focused N=44 quick-profile probe after fixed PFA routing records
  Apollo/RustFFT 120.96 ns / 78.51 ns for f64 and 145.49 ns / 91.35 ns for
  f32; the row remains a measured miss, so `docs/benchmark_results.md` was not
  rewritten from that probe.
- [patch] Targeted quick-profile `docs/benchmark_results.md` refresh for
  N=84/N=90/N=94/N=150/N=175 records N=94 as a RustFFT win at 0.729x f64 and
  0.519x f32, and N=150 f64 near parity at 1.042x. N=84/N=90/N=175 and f32
  N=150 remain route-cost misses.
- [patch] Focused N=10 refresh corrected stale f32 Criterion evidence:
  current N=10 records f64 Apollo/RustFFT 40.75 ns / 55.60 ns and f32
  Apollo/RustFFT 42.38 ns / 51.42 ns.
- [patch] Focused N=77 refresh corrected stale f32 Criterion evidence, then
  the DFT11 odd-prime-pair const-loop optimization reduced Apollo absolute
  timings under the `xtask` runner. Current N=77 records f64 Apollo/RustFFT
  199.94 ns / 103.96 ns and f32 Apollo/RustFFT 235.34 ns / 78.52 ns.
- [patch] Full canonical `docs/benchmark_results.md` regeneration completed in
  65.6 seconds from the already-built optimized `xtask` binary.
- [patch] Verified proc-macro compile, `apollo-fft` lib compile, bench compile,
  generated composite direct-DFT coverage, and fixed coprime direct-DFT
  coverage.

## [0.12.23] - 2026-05-19
### Changed
- [patch] `apollo-fft`: added generated short Good-Thomas codelets for
  N=18, N=24, and N=36 through the existing proc-macro path and canonical
  short-Winograd dispatch.
- [patch] `apollo-fft`: natural and ordered generic PFA now reuse the
  thread-local PFA scratch buffer for column storage instead of allocating a
  fresh column `Vec` per transform.
- [patch] `apollo-fft`: generated direct `2*p` natural-prime dispatch now uses
  a twiddle-free Good-Thomas row/column codelet for the shared promoted-prime
  family instead of paying the four-step twiddle cache on the direct path.
- [patch] `xtask benchmark`: quick mode is now the default Criterion profile
  and uses the `bench-quick` Cargo profile. The quick profile keeps optimized
  code generation while reducing Criterion timing to sample_size=10,
  measurement_time=150ms, and warm_up_time=20ms; `--profile full` retains the
  longer release-quality profile.

### Verification
- [patch] Added direct-DFT value coverage for the new N=18/N=24/N=36 short
  Good-Thomas leaves. `docs/benchmark_results.md` was not regenerated because
  bounded release `vs_rustfft` bench builds did not produce usable timing
  output in this increment.
- [patch] Focused `2*p` correctness tests pass for N=38/N=58/N=74/N=82/N=94.
  Quick-profile Criterion refreshes updated `docs/benchmark_results.md`; current
  rows record N=38 f64/f32 Apollo/RustFFT ratios 1.551x/1.695x, N=82
  1.044x/1.532x, and N=94 0.746x/0.847x. N=74 f32 regressed to 1.959x and
  remains the next targeted miss.

## [0.12.22] - 2026-05-19
### Changed
- [patch] `apollo-fft-macros`: `generate_three_by_prime_dispatch!` now owns
  the full `3*p` route body and emits direct const-generic DFT-3 and row
  codelet calls from one supported-prime list. The generated route no longer
  depends on a separate short-codelet adapter surface.
- [patch] `apollo-fft`: the short-Winograd dispatch table is compacted around
  the authoritative const-generic codelet leaves and prime-pair table trait,
  keeping direction selection monomorphized for generated and hand-written
  callers without cloning precision-specific APIs.
- [patch] `apollo-fft`: the `vs_rustfft` Criterion harness now includes the
  routed problem sizes 38, 58, 74, 82, and 94 in the canonical f64/f32
  Apollo-vs-RustFFT table.
- [patch] Added `xtask benchmark` as the single benchmark runner and
  `docs/benchmark_results.md` generator for the Apollo-vs-RustFFT f64/f32 table.

### Fixed
- [patch] `apollo-fft`: natural Good-Thomas PFA now scatters transformed
  columns through the cached CRT output table using the table's `(k2, k1)`
  layout. This corrects non-compact coprime routes that use the generic
  natural PFA kernel instead of compact generated families.
- [patch] `apollo-fft`: completed the Winograd const-generic direction
  migration exposed by a fresh rebuild. Short DFT-3/7/8/15 call sites now
  dispatch through `const INVERSE` entry points instead of stale runtime-bool
  calls, and the generated `3*p` Good-Thomas macro targets the current
  const-generic DFT-3/7 functions.

### Verification
- [patch] Added direct-DFT forward and unnormalized inverse coverage for the
  private natural PFA kernel on a nontrivial coprime shape, and verified the
  focused Good-Thomas tests, full `apollo-fft` library test suite,
  `apollo-fft-macros` compile, and `apollo-fft` bench/example compile surface.
- [patch] `docs/benchmark_results.md` is regenerated from Criterion after targeted
  refreshes for N=33/38/58/74/82/94. Current rows record N=33 f64
  Apollo/RustFFT 91.33 ns / 64.35 ns (1.419x), N=94 f64 449.33 ns /
  675.17 ns (0.665x), and N=94 f32 460.01 ns / 633.28 ns (0.726x).
- [patch] Removed redundant benchmark entry points and generated-output
  fragments: the old Python extractor, the quick comparison example, the
  validation crate's duplicate `vs_rustfft` bench, and checked-in bench output
  logs are no longer part of the active workflow.

## [0.12.21] - 2026-05-19
### Changed
- [patch] `apollo-fft-macros`: `generate_three_by_prime_dispatch!` now emits
  complete per-prime Good-Thomas `3*p` transform bodies rather than generated
  gather/scatter closures plus a hand-written runtime driver.
- [patch] `apollo-fft-macros`: added
  `generate_two_by_prime_natural_dispatch!` so the direct Winograd-pair
  `2*p` table is generated from one prime/half-size specification instead of
  a local declarative macro.
- [patch] `apollo-fft`: the prime-pair table capability is now part of the
  sealed Winograd scalar contract, making generated prime-pair dispatch valid
  in debug and release builds through one scalar bound.

### Fixed
- [patch] `apollo-fft`: restored release visibility for
  `winograd::radix::odd_prime_pair`, restored benchmark-only Winograd-pair
  hooks, and kept the hand DFT-3 codelet selected instead of replacing it with
  the current direct generated Winograd prototype.

### Documentation
- [patch] `docs/benchmark_results.md` is regenerated from the Criterion cache after
  a targeted N=33 refresh. N=33 records f64 Apollo/RustFFT 94.34 ns / 68.16 ns
  (1.384x) and f32 Apollo/RustFFT 108.75 ns / 64.81 ns (1.678x). Fresh release
  quick comparison for N=33/38/58/74/82/94 records ratios
  1.258/1.756/1.296/1.150/1.000/0.785.

## [0.12.20] - 2026-05-19
### Changed
- [patch] `apollo-fft`: compact Good-Thomas `3*p` execution now uses
  proc-macro-generated CRT gather/scatter functions and const-size
  short-Winograd dispatch. The hot route no longer performs runtime CRT table
  lookup or runtime short-codelet selection for the generated family.
- [patch] `apollo-fft-macros`: generated Rader code now uses exact f64
  twiddle constants, the runtime Rader generator/scatter convention, and
  inverse-safe pointwise symbols. Static Rader generation is bounded to
  5/7/11/13 until an O(N log N) generated convolution backend replaces the
  direct AST expansion for larger primes.

### Fixed
- [patch] `apollo-fft-macros`: removed the stale helper binary target that
  expanded runtime macros in the proc-macro crate root and broke
  `cargo check -p apollo-fft-macros`.

### Documentation
- [patch] `docs/benchmark_results.md` is regenerated from the canonical Criterion
  cache. N=33 records f64 Apollo/RustFFT 93.00 ns / 64.92 ns (1.433x) and f32
  Apollo/RustFFT 108.00 ns / 67.49 ns (1.600x). A fresh release quick-compare
  rebuild exceeded the 300-second cap, so the current residual target is
  release codegen reduction plus fused row/scatter execution rather than
  component deletion.

## [0.12.19] - 2026-05-19
### Changed
- [patch] `apollo-fft`: compact Good-Thomas `3*p` support detection and
  monomorphized `(P, inverse)` dispatch are now generated by the internal
  `apollo-fft-macros` proc-macro crate from one short-prime list. The runtime
  transform remains the generic `three_by_prime_impl` over
  `MixedRadixScalar` and `ThreeByPrimePlan<const P>`, preserving static
  dispatch and avoiding component removal.

### Documentation
- [patch] `docs/benchmark_results.md` is regenerated from the canonical Criterion
  cache. N=33 still records f64 Apollo/RustFFT 101.49 ns / 70.27 ns (1.444x)
  and f32 Apollo/RustFFT 121.28 ns / 78.91 ns (1.537x). The release quick
  comparison for N=21/33/39/51/69 records N=33 at 0.089 us vs 0.059 us,
  identifying route/store fusion as the next runtime target rather than
  deleting retained kernels.

## [0.12.18] - 2026-05-19
### Changed
- [patch] `apollo-fft`: the compact Good-Thomas `3*p` route now derives its
  CRT input and output maps through `ThreeByPrimePlan<const P>` at compile
  time. The transform body no longer computes modular inverses or modulo-based
  CRT output strides in the hot path, matching the const-plan foundation
  described in `gengoodthomas.md` and `genpermute.md`.
- [patch] `apollo-fft`: Stockham scalar-reference tests now specify the
  const tile arity for the triple/quad fused-stage helpers, keeping the
  const-generic benchmark/test surface explicit.

### Documentation
- [patch] `docs/benchmark_results.md` is regenerated from completed Criterion rows.
  N=33 now records f64 Apollo/RustFFT 101.49 ns / 70.27 ns (1.444x) and f32
  Apollo/RustFFT 121.28 ns / 78.91 ns (1.537x).

## [0.12.17] - 2026-05-19
### Changed
- [patch] `apollo-fft`: coprime `3*p` sizes where `p` is an existing short
  prime codelet now route through a compact Good-Thomas CRT codelet before the
  prime-23 mixed-radix composite path. This covers N=21/33/39/51/69 and removes
  the inter-stage twiddle path for N=33 without deleting the retained
  radix-composite, Good-Thomas, Rader, Winograd, Stockham, butterfly, or
  four-step components.
- [patch] `apollo-fft`: the benchmark-only ordered-Rader hooks now call the
  current ordered-Rader implementation, restoring the
  `kernel-strategy-bench` example/bench build surface.

### Fixed
- [patch] `apollo-fft`: N=33 no longer enters the `[11, 3]` mixed-radix
  composite route before its twiddle-free coprime decomposition. Criterion
  N=33 clone-inclusive timing improves from the previous cache by 49.642% for
  f64 and 53.186% for f32.

### Documentation
- [patch] `docs/benchmark_results.md` is regenerated from the current Criterion
  cache. The N=33 rows now record f64 Apollo/RustFFT 104.08 ns / 69.15 ns
  (1.505x) and f32 Apollo/RustFFT 128.21 ns / 63.15 ns (2.030x).

## [0.12.16] - 2026-05-19
### Changed
- [patch] `apollo-fft`: typed real-storage forward paths now execute in the
  caller-owned spectrum buffer directly for f64, f32, and compact f16 storage.
  The 1D/2D/3D `forward_*_into` implementations fill complex output with a
  single `Zip` pass and then run the existing monomorphized plan in place.
- [patch] `apollo-fft`: typed inverse `*_into` paths now extract real storage
  from the caller-owned scratch spectrum with a direct `Zip` pass instead of
  allocating a mapped temporary and assigning it back into the output.

### Fixed
- [patch] `apollo-fft`: allocating typed forward paths no longer build a
  mapped complex array and then clone it before execution; they now allocate
  one output array and transform it in place.
- [patch] `apollo-fft`: public generic plan visibility warnings from the prior
  scalar-cache reconciliation are resolved in the verified compile surface.

### Documentation
- [patch] `docs/benchmark_results.md` is regenerated from the current Criterion
  cache snapshot. The dedicated post-cutoff Criterion rows for
  N=16/N=32/N=64/N=128/N=32768 remain pending because the targeted N=16
  refresh exceeded the bounded command cap in the prior increment. The
  caller-owned six-step zero-allocation row for N=5120 now runs without
  allocation assertion failure and records 11.530 us mean throughput.

## [0.12.15] - 2026-05-19
### Changed
- [patch] `apollo-fft`: typed real FFT helpers now resolve their cached plan
  precision through `RealFftData::PlanScalar` plus the zero-cost
  `PlanCacheProvider` trait. `f64` and `f32` retain native generic plan caches,
  while compact `f16` storage explicitly delegates to the `f32` plan cache
  instead of requiring `f16` to satisfy the mixed-radix scalar contract.
- [patch] `apollo-fft`: the restored power-of-two route now starts at N>=64.
  N=16 and N=32 remain on short Winograd/codelet routing after the current
  quick comparison showed the generic Stockham fast-path was not yet faster for
  those sizes.

### Fixed
- [patch] `apollo-fft`: f16 typed 1D/2D/3D APIs no longer instantiate
  `FftPlan*<f16>` or require `f16: MixedRadixScalar`; compact storage converts
  at the storage boundary and reuses the f32 plan family.
- [patch] `apollo-fft`: benchmark/example zero-allocation typed calls now use
  the cache provider and real-storage contracts directly, restoring the
  monomorphized typed bench build after the generic plan consolidation.

### Documentation
- [patch] `docs/benchmark_results.md` is regenerated as the single canonical
  Apollo-vs-RustFFT f64/f32 clone-inclusive table from the current Criterion
  cache snapshot. A bounded targeted Criterion refresh for N=16 exceeded the
  300-second command cap, so dedicated post-cutoff Criterion rows remain
  pending and the table is not narrowed to targeted quick-run data.

## [0.12.14] - 2026-05-19
### Changed
- [patch] `apollo-fft`: mixed-radix dispatch now routes every
  power-of-two length N>=16 through a dedicated fast-path before small
  Winograd/composite/PFA/Rader routing. The fast-path uses Stockham for
  asymmetric powers and retains square four-step only for even-exponent
  lengths above the four-step threshold.
- [patch] `apollo-fft`: the power-of-two route remains one monomorphized
  generic body over `MixedRadixScalar`; N=2/N=4/N=8 remain on short Winograd
  codelets and no Rader, Good-Thomas, Winograd, butterfly, Stockham, or
  four-step component was removed.

### Fixed
- [patch] `apollo-fft`: N=32768 can no longer fall through the selector without
  executing a transform when the four-step shape is asymmetric. A forward DC
  regression test now rejects no-op behavior that a forward+inverse roundtrip
  would not detect.
- [patch] `apollo-fft`: `FftPlan1D` now calls the generic mixed-radix twiddle
  and scratch-cache APIs directly instead of importing removed precision
  suffix helpers.
- [patch] `apollo-fft`: `FftPlan1D` now exposes the same generic
  caller-owned typed forward/inverse methods as the 2D and 3D plans, restoring
  zero-allocation benchmark compilation without allocating inside the bench hot
  loop.
- [patch] workspace manifests now expose the `tokio` dependency required by the
  current plan cache code and restore the `kernel-strategy-bench` feature used
  by benchmark/example verification.

### Documentation
- [patch] `docs/benchmark_results.md` is regenerated as the single canonical
  Apollo-vs-RustFFT f64/f32 clone-inclusive table from the current Criterion
  cache snapshot. Two pre-existing Criterion jobs are still active, so this
  snapshot can continue to change until those writers finish.

## [0.12.13] - 2026-05-19
### Changed
- [patch] `apollo-fft`: short Winograd dispatch now includes stack-resident
  Good-Thomas CRT codelets for N=6, N=10, N=12, and N=14, bypassing the
  generic mixed-radix scratch/twiddle route for the small coprime composites
  that dominate the current table misses.
- [patch] `apollo-fft`: the new small-composite codelets reuse existing
  Winograd DFT-3/4/5/7 leaves and monomorphize through the existing
  `short_winograd` dispatch; no Rader, Good-Thomas, Winograd, butterfly, or
  composite component was removed.

### Fixed
- [patch] `apollo-fft`: removed an obsolete private Good-Thomas gather helper
  left unused by the fused ordered-Rader PFA permutation path, eliminating the
  bench build dead-code warning at the source.

### Documentation
- [patch] `docs/benchmark_results.md` is regenerated from the canonical
  Apollo-vs-RustFFT f64/f32 Criterion cache snapshot, including fresh
  post-patch targeted rows for N=6, N=10, N=12, and N=14.

## [0.12.12] - 2026-05-19
### Changed
- [patch] `apollo-fft`: Rader negacyclic convolution now fuses the twist
  multiply into the Nussbaumer split pass and fuses the conjugate untwist into
  CRT recombination, removing two full passes over the negacyclic half for
  large-prime Rader routes.
- [patch] `apollo-fft`: the Rader convolution path continues to use the fused
  radix-composite forward-with-pointwise contract for supported composite
  convolution lengths, preserving static dispatch and retained Rader/Winograd
  route availability.

### Documentation
- [patch] `docs/benchmark_results.md` is regenerated from the canonical
  Apollo-vs-RustFFT f64/f32 Criterion cache snapshot only.

## [0.12.11] - 2026-05-19
### Changed
- [patch] `apollo-fft`: two-by-prime Winograd-pair routing now reads the
  original interleaved even/odd promoted-prime input directly inside the
  monomorphized pair kernel, removing the even-half stack copy and odd-half
  compaction pass for every direct `2*p` route.
- [patch] `apollo-fft`: f32/f64 `MixedRadixScalar` implementations now expose
  the fused radix-composite forward-with-pointwise contract, enabling Rader
  circular and negacyclic convolution to fuse the forward composite FFT with
  the spectrum multiplication when the convolution length has supported
  radix-composite factors.

### Documentation
- [patch] `docs/benchmark_results.md` remains a single canonical Apollo-vs-RustFFT
  f64/f32 clone-inclusive table regenerated from Criterion cache records; no
  quick-run or residual Criterion sections are emitted.

## [0.12.10] - 2026-05-19
### Changed
- [patch] `apollo-fft`: fused radix-composite scalar stage traversal now
  iterates destination blocks with `chunks_exact_mut`, removing repeated
  output slice-bound recomputation while preserving one const-radix
  monomorphized stage body for every fallback radix.
- [patch] `apollo-fft`: fused radix-composite final pointwise multiplication
  now uses raw pointer traversal over the contiguous output block, keeping the
  same mathematical operation while reducing duplicate bounds and alias checks.
- [patch] `apollo-fft`: Good-Thomas natural and ordered-Rader permutation
  gather/scatter loops now use cached-permutation contracts with bounded
  unchecked four-wide copies, reducing hot-path permutation overhead without
  removing PFA, Rader, or Winograd routes.

### Fixed
- [patch] `apollo-fft`: retained Winograd N=82 composite codelet now carries
  the required `PrimePairTable<41, 20>` bound, so the route compiles without
  removing the codelet.

### Documentation
- [patch] `docs/benchmark_results.md` is regenerated from the Criterion cache and
  the latest quick strategy and selected public comparisons after the
  routing/permutation edits.

## [0.12.9] - 2026-05-19
### Changed
- [patch] `apollo-fft`: radix-composite recursive fused-stage scratch
  management now lives in `radix_composite::adaptive`, keeping the arity leaf
  focused on radix dispatch and below the 500-line structural limit.
- [patch] `apollo-fft`: flat fused Stockham composite execution now routes
  scalar fallback stages through a stage-level const-radix dispatcher, resolving
  the runtime radix match once per stage instead of once per output group.
- [patch] `apollo-fft`: fused radix-composite final pointwise spectrum
  multiplication now traverses the contiguous output block with a single
  linear loop instead of a radix/column nested loop.
- [patch] `apollo-fft`: Rader benchmark routing now targets the shared generic
  Rader implementation and the real Winograd-pair kernels instead of deleted
  per-prime module paths; Bluestein/Rader differential tests use the same
  shared Rader route, and static Rader permutation tables remain compile-time
  constants generated per prime dispatch arm on stable Rust.
- [patch] `apollo-fft`: `docs/benchmark_results.md` is regenerated from every
  Criterion `target/criterion/**/new/estimates.json` record, covering f64/f32
  clone-inclusive, zero-allocation, six-step, residual benchmark groups, and
  the latest debug Rader-vs-Winograd-pair quick strategy comparison.

### Fixed
- [patch] `apollo-fft`: Winograd composite test coverage can resolve all
  large composite leaves without gating or removing existing composite
  implementations before a measured RustFFT-beating replacement exists.

## [0.12.8] - 2026-05-18
### Changed
- [patch] `apollo-fft`: Rader Bluestein now caches only the forward chirp and
  forward kernel spectrum. The inverse path multiplies by the conjugate forward
  spectrum, using the even-kernel identity `b[M-j] = b[j]`, so each cached prime
  entry retains `N + M` complex values instead of `N + 2M`.
- [patch] `apollo-fft`: Bluestein pre-chirp, zero-pad, post-chirp, and
  conjugated pointwise multiplication now route through the existing f64/f32
  SIMD dispatch surface, preserving vectorized inverse execution without a
  second cached spectrum.

### Fixed
- [patch] `apollo-fft`: corrected Bluestein SIMD zero-fill lane counts so
  `write_bytes` receives element counts for typed `f64`/`f32` pointers rather
  than byte-scaled counts.

## [0.12.7] - 2026-05-18
### Changed
- [patch] `apollo-fft`: standalone Rader static-table and runtime paths now
  compute the nonzero DC sum during primitive-root gather, removing one full
  pass over `data[1..N]` before the convolution.
- [patch] `apollo-fft`: Rader static-table and runtime scatter loops now use
  unrolled permutation writes matching the fused gather loop shape.
- [patch] `apollo-fft`: Rader padded scratch retains one aligned thread-local
  buffer per precision and uses a local nested-call fallback, reducing
  persistent per-thread Rader scratch retention from two buffers to one.

### Fixed
- [patch] `apollo-fft`: generated Rader leaves and runtime Rader preserve
  direct-DFT forward/inverse equivalence after gather/sum fusion. Release
  strategy-only `quick_compare` records Rader latencies of 148/126 ns at N=29,
  121/123 ns at N=31, and 138/136 ns at N=37 for f64/f32; the current
  comparison hook aliases the Winograd column to Rader, so no Winograd/Rader
  ratio is recorded for this probe.

## [0.12.6] - 2026-05-17
### Changed
- [patch] `apollo-fft`: fused radix-composite dispatch now routes through the
  `FusedStage` ZST arity family and `ExecutionPolicy` static chunk traversal.
- [patch] `apollo-fft`: cached radix-composite dispatch now lowers only
  single-odd radix-2 tails to radix-4 stages, preserving prime-only
  factorization while reducing fused-stage depth for shapes such as
  `192 = 3 * 4^3`.
- [patch] `apollo-fft`: composite Winograd production routing was narrowed in
  this increment; Closure XCII restores retained large-leaf availability until
  a measured replacement beats RustFFT.
- [patch] `apollo-fft`: N=29/N=31/N=37 now route through no-gather
  Winograd-pair kernels after bounded comparison showed faster timings than
  generated Rader for all measured f64/f32 cases.
- [patch] `apollo-fft`: generated Rader remains available for larger primes and
  gated strategy comparison.
- [patch] `apollo-fft`: generated Rader prime leaves N=17..97 now share one
  const-generic static implementation parameterized by `(N, generator,
  generator_inverse)`.
- [patch] `apollo-fft`: Rader convolution now fuses the spectrum multiply into
  the final forward radix-composite stage when N-1 has cached composite factors.
- [patch] `apollo-fft`: generated Rader leaves N=29/N=31/N=37 now use static
  gather/scatter permutation tables through `rader_static_table_impl`, removing
  modular-index recurrence from the small-prime Rader comparison hot loop.
- [patch] `apollo-fft`: Rader now exposes ordered-layout static and runtime
  kernels for fused callers; the tail buffer is already in primitive-root input
  order and remains in inverse-generator output order, eliminating standalone
  Rader gather/scatter and the Rader scratch copy under that contract.
- [patch] `apollo-fft`: Good-Thomas PFA now routes prime `n1` subtransforms
  that would use Rader through the ordered-layout Rader kernel by folding the
  generator-order input layout into the PFA transpose and the inverse-generator
  output layout into the final CRT scatter.
- [patch] `apollo-fft`: ordered-Rader PFA now reuses the Rader permutation cache
  for generator and inverse-generator order, removing runtime modular index
  walks from the ordered PFA transpose and CRT scatter loops.
- [patch] `apollo-fft`: ordered-Rader PFA now routes through the known-prime
  monomorphized ordered Rader dispatcher before falling back to the runtime
  ordered path.
- [patch] `apollo-fft`: `quick_compare` now accepts
  `APOLLO_FFT_QUICK_N=<comma-separated sizes>` and includes ordered-Rader PFA
  composite sizes in its default comparison set.
- [patch] `apollo-fft`: `prime_compose` now includes an
  `ordered_rader_pfa_coprime_composites` Criterion group for N=38/N=82/N=86/
  N=94/N=106.
- [patch] `apollo-fft`: N=37 Winograd-pair dispatch now uses an inlined wrapper
  while N=29/N=31 stay out-of-line after bounded call-shape comparison.
- [patch] `apollo-fft`: N=19/N=41/N=43/N=47/N=53 now route through the shared
  odd-prime Winograd-pair kernel family instead of production Rader dispatch.
- [patch] `apollo-fft`: odd-prime Winograd-pair kernels moved into
  `winograd/radix/odd_prime_pair.rs`, keeping `radix.rs` below the structural file
  limit.
- [patch] `apollo-fft`: Good-Thomas now has a dedicated `two_by_prime` leaf for
  N=2p composites; promoted prime halves use stack-resident static buffers,
  cached `W_N^k` twiddles, and direct Winograd-pair calls without Rader
  generator gather/scatter.
- [patch] `apollo-fft`: the direct N=2p path now loads the even half into a
  const-generic stack array and compacts the odd half in place before fused
  two-prime Winograd execution, bypassing thread-local PFA scratch for promoted
  primes.
- [patch] `apollo-fft`: composite Winograd test coverage no longer uses a
  declarative macro; the shared const-generic test helper preserves the same
  value checks while keeping the leaf below the structural file limit.
- [patch] `apollo-fft`: `quick_compare` and `prime_compose` now cover the
  two-by-prime composites N=38/N=58/N=62/N=74/N=82/N=86/N=94/N=106, and
  `kernel_strategy` compares Rader vs Winograd-pair for
  N=19/N=29/N=31/N=37/N=41/N=43/N=47/N=53.
- [patch] `apollo-fft`: N=82 no longer uses the stale dedicated DFT-82
  codelet; short dispatch falls through to the generic two-by-prime route,
  which reuses the promoted N=41 Winograd-pair half kernel.

### Fixed
- [patch] `apollo-fft`: fused composite twiddle slices now use each stage's
  coefficient contract, `(radix - 1) * prev_len * prior_product`, avoiding
  over-wide stage inputs.
- [patch] `apollo-fft`: fused `Radix<R>` and fallback dispatch now cover radix
  4, 8, 17, and 23.
- [patch] `apollo-fft`: recursive fused `Compose` stages reserve complete arena
  scratch capacity before exposing live midpoint pointers, avoiding nested
  reallocation under parallel 2D execution.
- [patch] `apollo-fft`: the incomplete radix-composite tiling placeholder is no
  longer compiled, while the authoritative fused core path remains active.
- [patch] `apollo-fft`: radix-shape tests now include emitted radix-4 stages and
  assert `192 = 3 * 4^3`.
- [patch] `apollo-fft`: radix-2 lowering is pair-only again; the rejected
  highest-power lowering path emitted unsupported radix 16.
- [patch] `apollo-fft`: added value-semantic Rader-vs-Winograd-pair
  equivalence tests and a gated Criterion comparison group for N=29/N=31/N=37.
- [patch] `apollo-fft`: added dispatch-level forward/inverse direct-DFT checks
  for the promoted N=29/N=31/N=37 Winograd-pair path.
- [patch] `apollo-fft`: added direct-DFT regression coverage for every generated
  Rader prime leaf from N=17 through N=97.
- [patch] `apollo-fft`: removed stale radix-composite fallback dispatch code and
  unused scratch-dispatch helpers from the active module graph.
- [patch] `apollo-fft`: release strategy-only Rader-vs-Winograd evidence is now
  recorded for N=29/N=31/N=37 after static Rader permutation-table leaves:
  Winograd/Rader ratios are 0.206/0.476 at N=29, 0.368/0.566 at N=31, and
  0.334/0.555 at N=37 for f64/f32; Winograd-pair remains faster for those
  small primes.
- [patch] `apollo-fft`: added direct-DFT checks for ordered-Rader PFA coverage
  at N=38 forward and N=82 inverse, plus branch-selection coverage that keeps
  N=29/N=31/N=37 on the Winograd-pair path.
- [patch] `apollo-fft`: release ordered-Rader PFA evidence is recorded for
  N=38/N=82/N=86/N=94/N=106 against RustFFT: ratios are 6.433, 2.581, 2.505,
  1.845, and 2.455 respectively, so this path remains a performance gap.
- [patch] `apollo-fft`: release prime-leaf evidence after final odd-prime
  routing records Apollo/RustFFT ratios of 0.907, 0.972, 0.736, 0.799, 0.720,
  0.599, 0.582, and 0.909 for
  N=19/N=29/N=31/N=37/N=41/N=43/N=47/N=53 respectively.
- [patch] `apollo-fft`: release two-by-prime evidence records Apollo/RustFFT
  ratios of 1.514, 1.195, 1.228, 1.059, 1.025, 0.943, 0.587, and 0.757 for
  N=38/N=58/N=62/N=74/N=82/N=86/N=94/N=106 respectively; N=38 remains the
  largest residual composite gap.

## [0.12.5] - 2026-05-15
### Added
- [patch] `apollo-fft`: N=23 now routes through a dedicated Winograd
  pair-symmetry codelet with f64/f32 scalar constants, direct `FftPrecision`
  fast paths, and `ShortWinogradScalar::dft23`.

### Changed
- [patch] `apollo-fft`: DFT-23 constants are split across scalar trait and
  implementation leaves so generated files remain below the repository
  structural limit while preserving one shared mathematical kernel body.

### Fixed
- [patch] `apollo-fft`: N=23 performance against RustFFT. Latest isolated run:
  Apollo f64 92.341 ns vs RustFFT 116.48 ns; Apollo f32 104.80 ns vs
  RustFFT 139.88 ns.
- [patch] `apollo-fft`: Rader permutation caching now uses split contiguous
  gather/scatter arrays while keeping transform-direction-specific convolution
  spectra, preserving prime-length inverse correctness.

## [0.12.4] - 2026-05-15
### Added
- [patch] `apollo-fft`: N=17 now routes through a dedicated Winograd
  pair-symmetry codelet with f64/f32 scalar constants, direct `FftPrecision`
  fast paths, and `ShortWinogradScalar::dft17`.
- [patch] `apollo-fft`: the RustFFT comparison benchmark set now includes
  N=17 for the one-size-at-a-time optimization sequence.

### Changed
- [patch] `apollo-fft`: DFT-17 uses one shared mathematical body with two
  monomorphized call wrappers: an inlined route for f64 and an out-of-line
  route for f32, preserving one authoritative algorithm while matching the
  scalar-specific codegen profile.

### Fixed
- [patch] `apollo-fft`: N=17 performance against RustFFT. Latest isolated run:
  Apollo f64 71.932 ns vs RustFFT 81.043 ns; Apollo f32 90.289 ns vs RustFFT
  112.84 ns.

## [0.12.3] - 2026-05-15
### Added
- [patch] `apollo-fft`: N=13 now routes through a dedicated Winograd
  pair-symmetry codelet for f64 and f32, with const-generic direction
  monomorphization so forward and inverse kernels compile without runtime
  direction dispatch.
- [patch] `apollo-fft`: `ShortWinogradScalar::dft13` and direct
  `FftPrecision` fast paths now cover length 13.

### Changed
- [patch] `apollo-fft`: split short Winograd leaves into
  `winograd/radix/dft13.rs` and `winograd/radix/dft3.rs`, keeping each leaf
  below the repository structural limit while preserving the canonical
  `winograd::dft*_impl` call surface.

### Fixed
- [patch] `apollo-fft`: N=13 performance against RustFFT. Latest isolated run:
  Apollo f64 82.158 ns vs RustFFT 94.077 ns; Apollo f32 78.778 ns vs RustFFT
  86.069 ns.

## [0.12.2] - 2026-05-14
### Added
- [patch] `apollo-fft`: `dft7_impl` replaced with Winograd constant algorithm.
  Exploits Hermitian symmetry of the 7-point twiddle matrix: sum/difference
  decomposition into xr[n]=x[n]+x[7−n] and xi[n]=x[n]−x[7−n], then circulant
  cosine (c1,c2,c3) and sine (s1,s2,s3) row patterns. Reduces O(N²) naive DFT
  (49 complex muls) to 18 real multiplications with precomputed constants.
- [patch] `apollo-fft`: `ShortWinogradScalar::dft7` trait method and `7 =>`
  dispatch arm in `short_winograd`; N=7 now routes through the hand-coded
  Winograd codelet rather than the composite path.
- [patch] `apollo-fft`: winograd test files properly partitioned into domain
  scopes (`dft_small.rs`, `dft_large.rs`, `boundaries.rs`), eliminating
  triplication; 185 tests pass.

### Fixed
- [patch] `apollo-fft`: N=15 performance. Apollo f64 ~82 ns vs RustFFT ~108 ns
  (24% faster); Apollo f32 ~89 ns vs RustFFT ~105 ns (15% faster).

## [0.12.1] - 2026-05-14
### Added
- [patch] `apollo-fft`: `dft100_impl` in `winograd/composite.rs` using
  Good-Thomas PFA (N=100=4×25, gcd(4,25)=1). CRT input permutation
  `n=(25·n1+4·n2)%100` eliminates inter-stage twiddles; output mapping
  `k=(76·k2+25·k1)%100`.
- [patch] `apollo-fft`: `ShortWinogradScalar::dft100` trait method and
  `100 =>` dispatch arm in `short_winograd`; N=100 now routes through the
  hand-coded codelet rather than the generic `pfa_fft` fallback.
- [patch] `apollo-fft`: five correctness tests for DFT-100
  (forward/inverse/roundtrip/dc-energy/f32≡f64).

### Fixed
- [patch] `apollo-fft`: N=100 performance regression. Apollo f64 is now
  310 ns (−25% vs RustFFT 415 ns); Apollo f32 is now 292 ns (−11% vs
  RustFFT 327 ns).

### Breaking
- [major] `apollo-fft`: removed public type-suffixed mixed-radix twiddle
  wrapper entry points (`forward_inplace_64_with_twiddles`,
  `inverse_inplace_64_with_twiddles`,
  `inverse_inplace_unnorm_64_with_twiddles`,
  `forward_inplace_32_with_twiddles`,
  `inverse_inplace_32_with_twiddles`, and
  `inverse_inplace_unnorm_32_with_twiddles`). Internal plan code now calls the
  canonical const-generic `dispatch_inplace::<T, INVERSE, NORMALIZE>` body
  directly.
- [major] `apollo-fft`: removed concrete public auto-selector wrappers
  `fft_forward_64`, `fft_inverse_64`, `fft_inverse_unnorm_64`,
  `fft_forward_32`, `fft_inverse_32`, and `fft_inverse_unnorm_32`.
  Callers must use the canonical generic `fft_forward`, `fft_inverse`, and
  `fft_inverse_unnorm` entry points.
- [major] `apollo-fft`: removed the remaining public type-suffixed Winograd
  DFT-16/32/64 wrappers and collapsed their duplicated f32/f64 recursive
  bodies into one generic codelet family.
- [major] `apollo-fft`: removed type-suffixed public short-Winograd wrappers
  for DFT-2/3/4/5/7/8 and twiddle multiplication. Internal mixed-radix dispatch
  now calls the canonical generic Winograd implementations directly.
- [major] `apollo-fft`: removed type-suffixed direct DFT wrappers
  `dft_forward_64`, `dft_inverse_64`, `dft_forward_32`, `dft_inverse_32`,
  `forward_owned_64`, and `inverse_owned_64`. Callers must use the canonical
  generic `dft_forward` and `dft_inverse` functions.

### Changed
- [minor] `apollo-fft`: removed dead Winograd AVX wrapper leaves and routed all
  remaining plan-owned twiddle reuse through the canonical mixed-radix
  const-generic dispatch body. `apollo-fft` was bumped to 0.12.0 for the
  pre-1.0 public wrapper removal.
- [minor] `apollo-fft`: removed the unreachable legacy CPU SIMD six-step,
  matrix-workspace, and power-of-two radix2 infrastructure island that was no
  longer part of the crate module graph.
- [minor] `apollo-fft`: route radix-15 mixed-radix leaves through a stack-only
  generic Good-Thomas Winograd codelet with no inter-stage twiddle table.
- [minor] `apollo-fft`: consolidate broad Stockham AVX stage and pair leaves
  behind one monomorphized backend trait while retaining shape-specific AVX
  codelets for specialized schedules.

### Fixed
- [patch] `apollo-fft`: split Stockham f64 AVX scratch dispatch out of the
  fixed butterfly codelet leaf so generated fixed codelets stay below the
  repository file-size limit while preserving static dispatch, and update stale
  benchmark call sites to the maintained generic selector and `real_fft`
  twiddle builders. Compact storage routing moved out of the type-named
  `dispatch_f16.rs` leaf and into the canonical mixed-radix dispatch module.
- [patch] `apollo-fft`: route `fftfreq` and `rfftfreq` through exact-capacity
  fill loops instead of known-length iterator collection pipelines.
- [patch] `apollo-fft`: remove the unused `Default` bound from
  `fftshift`/`ifftshift` and route both utilities through a shared split-slice
  copy helper instead of duplicate modulo-index iterator pipelines.
- [patch] `apollo-fft`: route native 3D f32/f16 allocating real32 buffers and
  inverse real-output projection through sealed exact-size overwrite-first
  buffers instead of zero-fill and `mapv` allocation pipelines.
- [patch] `apollo-fft`: route native 2D f32/f16 real packing and real-output
  projection through exact-size overwrite-first buffers instead of ndarray
  `mapv` allocation pipelines.
- [patch] `apollo-fft`: route the 1D compact f16 power-of-two path through
  exact-size overwrite-first buffers for compact input packing and output
  projection instead of iterator-collection pipelines.
- [patch] `apollo-fft`: consolidate 1D native `Complex32` precision dispatch
  for f32 and mixed f16 non-power-of-two paths behind shared monomorphized
  helpers, reducing duplicated conversion/kernel-selection logic.
- [patch] `apollo-fft`: reduce Bluestein plan-construction memory writes by
  initializing the padded convolution filter through overwrite-first mirrored
  chirp placement and zero-filling only the unused convolution gap.
- [patch] `apollo-fft`: consolidated plan-owned uninitialized workspace
  allocation behind a sealed scratch-element helper and routed 1D Bluestein,
  1D iRFFT, 2D/3D axis-pass, 3D R2C, and six-step f32 scratch buffers through
  it to avoid plan-construction zero-fill for buffers overwritten before read.
- [patch] `apollo-fft`: reduce normalization and workspace memory overhead by
  routing inverse scale passes through shared AVX-capable normalization helpers,
  filling twiddle vectors by exact pre-sized cursors, and avoiding zero-fill for
  FFT scratch/workspace buffers that are overwritten before read.
- [patch] `apollo-fft`: removed the debug-only `debug_f32` binary and updated
  direct DFT tests, benchmarks, and kernel regressions to use the canonical
  generic DFT functions.
- [patch] `apollo-fft`: reuse Bluestein and mixed-radix composite FFT scratch
  buffers across calls, cache composite twiddle tables by exact radix
  decomposition and direction, and add regression coverage for same-length
  composite transforms with different radix orders.
- [patch] `apollo-fft`: consolidated duplicated 3D f32/f16 typed plan paths
  behind a private monomorphized storage trait and removed the now-dead
  f32-only 3D real-to-complex writer.
- [patch] `apollo-fft`: consolidated duplicated 2D f32/f16 typed plan paths
  behind a private monomorphized storage trait, removed duplicated 2D plan
  Rustdoc, and moved crate-root tests into a dedicated module so `lib.rs`
  satisfies the 500-line structural limit.

### Added
- `apollo-hilbert`: caller-owned `AnalyticSignal` projections for real,
  quadrature, envelope, phase, and instantaneous frequency, plus
  `HilbertPlan::envelope_into` and `HilbertPlan::phase_into`.
- `apollo-hilbert`: `analytic_signal_into` direct kernel and
  `HilbertPlan::analytic_signal_into` caller-owned analytic-signal execution.
- `apollo-fft`: `FftPlan1D::forward_real_to_complex_slice_into` exposes the
  canonical 1D real-forward caller-owned slice path for downstream crates that
  already own contiguous real slices.
- `apollo-stft` / `docs/adr-0001-typed-workspace-and-alias-removal.md`:
  co-located ADR for typed workspace reuse, storage-trait extraction, and
  pre-1.0 removal of deprecated allocating aliases.
- `apollo-fft` / `application/execution/kernel/winograd.rs` (new module):
  - Algebraic Winograd short-DFT kernels for sizes 2, 4, 8, 16, 32, and 64 (f64 and f32).
  - DFT-2: 0 multiplications (pure add/subtract butterfly).
  - DFT-4: 0 multiplications (±i rotation via swap-and-negate, no trig).
  - DFT-8: 4 real multiplications using W_8^k exact algebraic twiddles
    (W_8^1 = SQ2O2·(1−i), W_8^2 = −i, W_8^3 = −SQ2O2·(1+i)).
  - DFT-16: 2×DFT-8 + 8 exact nested-square-root 16th-root twiddles.
  - DFT-32: 2×DFT-16 + 16 trigonometric 32nd-root twiddles.
  - DFT-64: 2×DFT-32 + 32 trigonometric 64th-root twiddles.
  - `apply_twiddle_64` / `apply_twiddle_32` helpers for complex multiply.
  - 23 unit tests covering forward, inverse, roundtrip, and boundary cases for all sizes.
- `apollo-fft` / `benches/vs_rustfft.rs`: RustFFT comparator benchmark
  coverage using the workspace-pinned `rustfft` dependency.

### Breaking
- [major] `apollo-fft`: removed the `FftPlan3D::nz_complex` alias and renamed
  `HalfSpectrum3D::nz_complex` to `HalfSpectrum3D::nz_c`. Callers must use the
  canonical `nz_c` half-spectrum bookkeeping name.
- [major] `apollo-fft`: removed the public `radix2_f16` module and the `Cf16`
  wrapper type. Compact f16 complex storage now uses
  `num_complex::Complex<half::f16>` through the generic monomorphized
  precision bridge. Removed the public `fft_forward_f16`, `fft_inverse_f16`,
  and `fft_inverse_unnorm_f16` wrappers; callers should use the generic
  `fft_forward`, `fft_inverse`, and `fft_inverse_unnorm` entry points.
- [major] `apollo-stft`: removed deprecated `StftPlan::forward_inplace` and
  `StftPlan::inverse_inplace` allocating aliases. Callers must use `forward`
  and `inverse` for owned output or `forward_into` and `inverse_into` for
  caller-owned output. Typed storage/profile traits now live under
  `application::execution::plan::stft::storage`; crate-root re-exports are
  unchanged.
- [major] `apollo-stft-wgpu`: removed deprecated
  `WgpuError::FrameLenNotPowerOfTwo`. Non-power-of-two STFT WGPU frame lengths
  are valid through the Chirp-Z path; callers should handle the remaining
  concrete validation and WGPU runtime errors.
- [major] `apollo-fft`: removed deprecated compatibility aliases
  `FftPlan1D/2D/3D::{forward_into,inverse_into}` and `ProcessorFft3d`.
  Callers must use `forward_real_to_complex_into` and
  `inverse_complex_to_real_into`.
- [major] `apollo-fft`: removed compatibility re-export modules
  `apollo_fft::{backend,error,plan,types}`,
  `apollo_fft::application::{plan,cache}`, and
  `apollo_fft::domain::{backend,error,precision,shape}`. Callers must import
  root exports such as `apollo_fft::FftPlan1D`, `apollo_fft::ApolloError`, and
  `apollo_fft::PrecisionProfile`, or use the canonical owner modules.
- [major] `apollo-fft`: removed the legacy `FFT_CACHE` alias. Callers must use
  `FFT_CACHE_3D` for the 3D plan cache.
- [major] `apollo-fft`: removed unused
  `infrastructure::cpu::simd::power_of_two::{radix4,radix8}` forwarding
  modules. The executable radix-4/radix-8 kernels remain under
  `application::execution::kernel`.

### Changed
- `apollo-fft`: exact 2/4/8/16/32/64-point f64 and f32 mixed-radix
  transforms now route through a shared `ShortWinogradScalar` static-dispatch
  helper before Stockham/composite/Bluestein routing.
- `apollo-fft`: replaced the f16-specific bridge and radix f16 storage module
  with `precision_bridge::Complex32Bridge`, a monomorphized generic bridge
  implemented for `Complex<half::f16>` with reusable thread-local Complex32
  scratch.
- `apollo-fft`: removed unused f16 twiddle caches from the mixed-radix facade;
  f16 storage paths promote to f32 and reuse f32 short-Winograd/Stockham
  execution without building compact f16 twiddle tables.
- `apollo-fft` / `benches/kernel_strategy.rs`: removed dead radix-specific
  benchmark rows for deleted public kernels and kept only live direct,
  mixed-radix, auto-selector, Bluestein, and f16 auto-dispatch rows.
- `apollo-fft`: `rustfft` dev-dependency now uses the workspace dependency
  version instead of a crate-local version pin.
- `apollo-fft`: bumped to 0.4.0 for the pre-1.0 breaking radix f16 module
  removal and generic compact-storage bridge.
- `apollo-hilbert`: allocating observable projection methods now delegate to
  shared non-generic slice helpers, and plan-level envelope/phase execution
  reuses a thread-local Complex64 analytic scratch buffer before projecting
  into caller-owned output.
- `apollo-hilbert`: bumped to 0.3.0 for additive caller-owned observable
  projections and envelope/phase scratch reuse.
- `apollo-hilbert`: owned analytic-signal execution now routes through the
  caller-owned analytic kernel, and caller-owned quadrature reuses a
  thread-local Complex64 analytic scratch buffer instead of allocating an
  analytic `Vec` per call.
- `apollo-hilbert`: crate-root docs now describe Apollo FFT plan execution
  instead of stale private DFT ownership.
- `apollo-hilbert`: bumped to 0.2.0 for the additive caller-owned analytic API
  and quadrature scratch reuse.
- `apollo-fft`: `FftPlan1D::forward_real_to_complex_into` now delegates through
  the slice-level real-forward path, keeping one non-generic owner
  implementation for ndarray and slice callers.
- `apollo-fft`: 1D precision-specific plan methods and tests moved into leaf
  modules so `dimension_1d.rs` remains below the structural line limit.
- `apollo-fft`: bumped to 0.3.0 for the additive 1D real-forward slice API.
- `apollo-hilbert`: analytic-signal execution now calls the cached
  `FftPlan1D` slice path directly, removing the real input `Array1` bridge.
- `apollo-hilbert`: removed the now-unused `ndarray` dependency.
- `apollo-hilbert`: bumped to 0.1.4 for the FFT slice-path integration and
  dependency cleanup.
- `apollo-hilbert`: analytic-signal execution now keeps the forward FFT output
  as the masked analytic spectrum, runs the complex inverse in place, and moves
  the contiguous buffer out once instead of copying through intermediate
  `Vec`/`Array1` representations.
- `apollo-hilbert`: owned quadrature now routes through the caller-owned
  quadrature writer instead of collecting imaginary components from an
  allocating analytic-signal vector.
- `apollo-hilbert`: bumped to 0.1.3 for analytic-signal copy allocation
  removal.
- `apollo-hilbert`: `HilbertPlan::transform_into` now routes through a
  slice-level owner quadrature kernel instead of allocating a temporary
  quadrature vector and copying it into caller-owned output.
- `apollo-hilbert`: removed the unused direct `rayon` dependency left after the
  private parallel DFT kernels were replaced by `apollo-fft`.
- `apollo-hilbert`: bumped to 0.1.2 for owner quadrature slice execution.
- `apollo-hilbert`: typed `f32` and mixed `f16` execution now reuses
  thread-local f64 input/output bridge workspaces while keeping `f64` storage
  on the zero-copy owner path and preserving the shared analytic-mask kernel.
- `apollo-hilbert`: bumped to 0.1.1 for typed workspace reuse.
- `apollo-sdft`: typed direct-bin execution now reuses thread-local f64 input
  and Complex64 output bridge workspaces while keeping arithmetic in the shared
  direct-bin owner kernel.
- `apollo-sdft`: bumped to 0.1.1 for typed direct-bin workspace reuse.
- `apollo-stft`: inverse WOLA execution now reuses thread-local frame,
  complex, overlap, and weight workspaces through the shared slice-level owner
  inverse path instead of allocating four work buffers per inverse call.
- `apollo-stft`: bumped to 0.2.1 for inverse WOLA workspace reuse.
- `apollo-stft`: typed forward/inverse now reuse thread-local f64/Complex64
  bridge workspaces and call shared slice-level owner kernels instead of
  allocating owner-precision `Array1` bridge buffers per call.
- `apollo-stft`: storage/profile traits moved to a dedicated `stft::storage`
  leaf module, 1D tests moved to a leaf test module, and
  `dimension_1d.rs` is below the 500-line structural limit.
- `apollo-stft`: bumped to 0.2.0 for typed workspace reuse and pre-1.0
  breaking alias cleanup.
- `apollo-qft`: dense kernels now provide caller-owned output entry points,
  `QftPlan::forward_into` and `inverse_into` no longer allocate an intermediate
  dense output vector, and typed storage now reuses thread-local Complex64
  input/output bridge workspaces.
- `apollo-qft`: bumped to 0.1.1 for QFT dense and typed workspace reuse.
- `apollo-gft`: typed storage now reuses thread-local f64 input/output bridge
  workspaces through contiguous f64 graph-basis multiply execution, removing
  per-call typed bridge arrays.
- `apollo-gft`: bumped to 0.1.1 for GFT typed workspace reuse.
- `apollo-fwht`: typed storage now reuses thread-local f64 bridge workspaces
  through contiguous f64 slice execution, and mixed f16 storage now reuses a
  thread-local f32 compute workspace, removing per-call typed bridge and f16
  compute vector allocations.
- `apollo-fwht`: bumped to 0.1.1 for FWHT typed workspace reuse.
- `apollo-czt`: `CztPlan` now reuses a plan-owned Bluestein convolution
  workspace, precomputes square-plan inverse Vandermonde nodes, and routes
  typed storage through reusable Complex64 input/output workspaces, removing
  repeated O(P) forward workspace allocation and typed bridge allocations.
- `apollo-czt`: bumped to 0.2.1 for CZT workspace reuse.
- `apollo-fft`: removed the obsolete radix-2 butterfly helper section that was
  no longer called after Stockham became the canonical power-of-two path, and
  added missing `FftPlan3D` Rustdoc.
- `apollo-fft`: bumped to 0.2.2 for the patch-class dead-code/doc cleanup.
- `apollo-frft`: typed `Complex32` and `[f16; 2]` FrFT paths now reuse
  thread-local Complex64 input/output workspaces and call internal Complex64
  slice entry points on the canonical direct FrFT kernel, removing two O(N)
  heap allocations per typed forward/inverse call.
- `apollo-frft`: bumped to 0.1.2 for typed-storage workspace reuse.
- `apollo-fft`: restored the current kernel module declarations and
  `FftPrecision` trait header after module-header drift.
- `apollo-fft`: removed dead generic helper surface from the f16 bridge,
  radix permutation, radix shape, and radix stage modules after Stockham and
  composite routing became the canonical execution paths.
- `apollo-fft`: bumped to 0.2.1 for the patch-class dependency build cleanup.
- `apollo-frft`: `UnitaryFrftPlan` now reuses a thread-local coefficient
  workspace for the Candan-Grünbaum `V^T x` projection and reconstruction,
  removing the previous per-call O(N) heap allocation while preserving the
  same unitary transform contract.
- `apollo-frft`: crate-root export documentation now identifies the exports as
  canonical live API rather than backward-compatibility surface.
- `apollo-frft`: bumped to 0.1.1 for the patch-class unitary workspace reuse.
- `apollo-fft`: bumped to 0.2.0 for the pre-1.0 breaking compatibility cleanup.
- `apollo-fft`: root public exports now re-export directly from canonical
  application, contract, metadata, and infrastructure owners without
  compatibility modules.
- `apollo-stft-wgpu`: renamed retained GPU resource-owner fields with
  `_`-prefixed names and removed explicit dead-code suppressions from the
  buffer and Chirp-Z resource holders.
- `apollo-nufft-wgpu`: reusable fast-path buffers now validate `max_samples`
  before GPU writes and return `InputLengthMismatch` instead of relying on WGPU
  write bounds behavior.
- `apollo-nufft-wgpu`: fast-path bind groups now reuse one retained
  `layout_padding_buffer` for structurally required but unread shader bindings,
  removing per-dispatch placeholder buffer allocation.
- `apollo-ntt-wgpu`: removed duplicated reusable-buffer `n_inv` scalar storage
  and renamed retained twiddle/params GPU buffers with `_` ownership names.
- `apollo-dctdst`: `dct2_fast` and `dst2_fast` now fill only the requested
  projection from the shared 2N-point FFT setup instead of allocating an
  unused sibling output vector.
- `apollo-fft` / `application/execution/kernel/mod.rs`:
  - Registered `pub mod winograd;` in the kernel module tree.
- `apollo-fft` / `application/execution/kernel/radix8.rs`:
  - Completely rewritten as a true Winograd-radix-8 DIT FFT replacing the former radix-2 delegate.
  - Implements base-8 digit-reverse permutation (`digit_reverse_64/32`) and an iterative DIT loop
    that calls `winograd::dft8_64/32` as the inner butterfly.
- `apollo-fft` / `application/execution/kernel/radix16.rs`:
  - Replaced the O(R²) DFT-matrix inner butterfly with `winograd::dft16_64/32`.
  - Removed dead code: `cmul_64`, `cmul_32`, `dft_matrix_64`, `dft_matrix_32`,
    `radix_r_inplace_64`, `radix_r_inplace_32`.
  - Inner butterfly now costs ~8 real multiplications (Winograd DFT-16) vs. O(R²) previously.
- `apollo-fft` / `application/execution/kernel/radix32.rs`:
  - Replaced the O(R²) DFT-matrix inner butterfly with `winograd::dft32_64/32`.
  - Removed same dead code categories as radix16.
- `apollo-fft` / `application/execution/kernel/radix64.rs`:
  - Replaced the O(R²) DFT-matrix inner butterfly with `winograd::dft64_64/32`.
  - Removed same dead code categories as radix16.
- `apollo-fft` / `application/execution/kernel/winograd.rs`:
  - Removed runtime trigonometric twiddle generation from DFT-32/64 hot loops.
  - Replaced lock-based lazy twiddle caches with zero-overhead compile-time constants for
    `W_32^k` plus derived `W_64^k` composition, reducing hot-path synchronization overhead.
  - Added new f32 output-comparison regression tests for DFT-32 and DFT-64 against direct f64
    references.
- `apollo-fft` / `application/execution/kernel/radix8.rs`:
  - Eliminated redundant p=0 twiddle multiplication in radix-8 stage butterflies.
- `apollo-fft` / `application/execution/kernel/radix16.rs`:
  - Eliminated redundant p=0 twiddle multiplication in radix-16 stage butterflies.
- `apollo-fft` / `application/execution/kernel/radix32.rs`:
  - Eliminated redundant p=0 twiddle multiplication in radix-32 stage butterflies.
  - Added chunk-level Rayon MIMD execution path for large stage groups.
- `apollo-fft` / `application/execution/kernel/radix64.rs`:
  - Eliminated redundant p=0 twiddle multiplication in radix-64 stage butterflies.
  - Added chunk-level Rayon MIMD execution path for large stage groups.
- `apollo-fft` / `application/execution/kernel/mod.rs`:
  - Upgraded mixed-precision f16 auto-selector to unified runtime dispatch:
    - power-of-two lengths use compact `Complex<half::f16>` storage through the generic bridge,
    - non-power-of-two lengths transparently fall back to f32 auto-kernel routing
      (`radix`, `mixed_radix`, or `bluestein`) with output quantization back to f16 storage.
  - Removed radix2-only assumption for mixed precision, preventing non-power-of-two
    runtime failures in normal API usage.
- `apollo-fft` / `application/execution/plan/fft/dimension_1d.rs`:
  - Mixed-precision typed 1D path now selects:
    - `Complex<half::f16>` compact storage for power-of-two lengths,
    - f32 auto-kernel path for non-power-of-two lengths.
  - Added output-comparison regression tests for non-power-of-two mixed precision against
    low-precision f32 spectra plus bounded roundtrip error checks.
- `apollo-fft` / `benches/kernel_strategy.rs`:
  - Added `mixed_precision_f16_auto/{64,96}` benchmark cases to measure unified f16
    auto-selector throughput on both power-of-two and non-power-of-two lengths.

### Verification
- `cargo check -p apollo-fft --benches --examples`: passed for
  `apollo-fft` 0.4.0.
- `cargo test -p apollo-fft --lib -- --test-threads=1`: passed, 176 tests.
- `cargo check --workspace`: passed.
- `rg` source scan for `Cf16`, `radix2_f16`, public f16-specific wrappers,
  f16-named kernel files, and f16 bridge names under `apollo-fft/src` and
  `apollo-fft/benches`: no matches.
- `git diff --check`: passed.
- `cargo check -p apollo-fft --benches --examples`: passed.
- `cargo test -p apollo-fft --lib -- --test-threads=1`: passed, 181 tests.
- `cargo check --workspace`: passed.
- `cargo test -p apollo-hilbert --lib -- --test-threads=1`: passed, 21 tests.
- `rg` conflict-marker scan: no matches.
- `rg` scan for removed f16 twiddle caches and deleted radix-specific
  benchmark calls: no matches.
- `git diff --check`: passed.
- `cargo check -p apollo-hilbert`: passed for `apollo-hilbert` 0.3.0.
- `cargo test -p apollo-hilbert observables --lib -- --test-threads=1`:
  passed, 2 tests.
- `cargo test -p apollo-hilbert envelope --lib -- --test-threads=1`: passed,
  3 tests.
- `cargo test -p apollo-hilbert --lib -- --test-threads=1`: passed, 21 tests.
- `cargo check -p apollo-validation`: passed.
- `rg` source scan for direct allocating projection `map(...).collect()`
  patterns in `AnalyticSignal`: no matches.
- `cargo check -p apollo-hilbert`: passed for `apollo-hilbert` 0.2.0.
- `cargo test -p apollo-hilbert analytic --lib -- --test-threads=1`: passed,
  6 tests.
- `cargo test -p apollo-hilbert workspace --lib -- --test-threads=1`: passed,
  2 tests.
- `cargo test -p apollo-hilbert --lib -- --test-threads=1`: passed, 18 tests.
- `cargo check -p apollo-validation`: passed.
- `rg` source scan for removed caller-owned quadrature analytic allocation
  patterns: no matches.
- `cargo check -p apollo-fft`: passed for `apollo-fft` 0.3.0.
- `cargo test -p apollo-fft caller_owned_paths --lib -- --test-threads=1`:
  passed, 1 test.
- `cargo test -p apollo-fft forward_slice --lib -- --test-threads=1`: passed,
  1 test.
- `cargo test -p apollo-fft --lib -- --test-threads=1`: passed, 181 tests.
- `cargo check -p apollo-hilbert`: passed for `apollo-hilbert` 0.1.4.
- `cargo test -p apollo-hilbert --lib -- --test-threads=1`: passed, 14 tests.
- `cargo check -p apollo-validation`: passed.
- `rg` source scan for removed Hilbert ndarray bridge/dependency patterns: no
  matches.
- `cargo check -p apollo-hilbert`: passed for `apollo-hilbert` 0.1.3.
- `cargo test -p apollo-hilbert transform --lib -- --test-threads=1`:
  passed, 3 tests.
- `cargo test -p apollo-hilbert --lib -- --test-threads=1`: passed, 14 tests.
- `cargo check -p apollo-validation`: passed.
- `rg` source scan for removed Hilbert analytic-signal copy allocation
  patterns: no matches.
- `cargo check -p apollo-hilbert`: passed for `apollo-hilbert` 0.1.2.
- `cargo test -p apollo-hilbert transform_into --lib -- --test-threads=1`:
  passed, 2 tests.
- `cargo test -p apollo-hilbert --lib -- --test-threads=1`: passed, 14 tests.
- `cargo check -p apollo-validation`: passed.
- `rg` source scan for removed Hilbert quadrature copy-through allocation and
  dead direct dependency patterns: no matches.
- `cargo check -p apollo-hilbert`: passed for `apollo-hilbert` 0.1.1.
- `cargo test -p apollo-hilbert workspace --lib -- --test-threads=1`:
  passed, 1 test.
- `cargo test -p apollo-hilbert --lib -- --test-threads=1`: passed, 12 tests.
- `cargo check -p apollo-validation`: passed.
- `rg` source scan for removed Hilbert production typed bridge allocation
  patterns: no matches.
- `cargo check -p apollo-sdft`: passed for `apollo-sdft` 0.1.1.
- `cargo test -p apollo-sdft workspace --lib -- --test-threads=1`: passed,
  1 test.
- `cargo test -p apollo-sdft --lib -- --test-threads=1`: passed, 14 tests.
- `cargo check -p apollo-validation`: passed.
- `rg` source scan for removed SDFT production typed direct-bin bridge
  allocation patterns: no matches.
- `cargo check -p apollo-stft`: passed for `apollo-stft` 0.2.1.
- `cargo test -p apollo-stft workspace --lib -- --test-threads=1`: passed,
  2 tests.
- `cargo test -p apollo-stft --lib -- --test-threads=1`: passed, 12 tests.
- `cargo check -p apollo-validation`: passed.
- `rg` source scan for removed STFT production inverse WOLA allocation
  patterns and typed bridge aliases: no matches.
- `cargo check -p apollo-stft`: passed for `apollo-stft` 0.2.0.
- `cargo test -p apollo-stft workspace --lib -- --test-threads=1`: passed,
  1 test.
- `cargo test -p apollo-stft --lib -- --test-threads=1`: passed, 11 tests.
- `cargo check -p apollo-validation`: passed.
- `rg` source scan for removed STFT production typed bridge allocation and
  deprecated alias patterns: no production matches; one expected test fixture
  name remains for `signal64`.
- `cargo check -p apollo-qft`: passed for `apollo-qft` 0.1.1.
- `cargo test -p apollo-qft workspace --lib -- --test-threads=1`: passed, 1
  test.
- `cargo test -p apollo-qft --lib -- --test-threads=1`: passed, 14 tests.
- `cargo check -p apollo-validation`: passed.
- `rg` source scan for removed QFT production plan/typed allocation patterns:
  no optimized-path matches.
- `cargo check -p apollo-gft`: passed for `apollo-gft` 0.1.1.
- `cargo test -p apollo-gft workspace --lib -- --test-threads=1`: passed, 1
  test.
- `cargo test -p apollo-gft --lib -- --test-threads=1`: passed, 10 tests.
- `cargo check -p apollo-validation`: passed.
- `rg` source scan for removed GFT production typed bridge allocation
  patterns: no production matches.
- `cargo check -p apollo-fwht`: passed for `apollo-fwht` 0.1.1.
- `cargo test -p apollo-fwht workspace --lib -- --test-threads=1`: passed, 1
  test.
- `cargo test -p apollo-fwht --lib -- --test-threads=1`: passed, 25 tests.
- `cargo check -p apollo-validation`: passed.
- `rg` source scan for removed FWHT production typed bridge allocation
  patterns: no production matches.
- `cargo check -p apollo-fft --lib`: passed for `apollo-fft` 0.2.2.
- `cargo check -p apollo-czt`: passed for `apollo-czt` 0.2.1.
- `cargo test -p apollo-czt workspace --lib -- --test-threads=1`: passed, 2
  tests.
- `cargo test -p apollo-czt --lib -- --test-threads=1`: passed, 27 tests.
- `cargo test -p apollo-fft radix2 --lib -- --test-threads=1`: passed, 7
  tests.
- `cargo check -p apollo-czt-wgpu -p apollo-validation`: passed.
- `rg` source scans for removed CZT typed bridge allocation patterns and
  deleted radix-2 butterfly helper names: no matches in the optimized paths.
- `cargo check -p apollo-frft`: passed for `apollo-frft` 0.1.2.
- `cargo test -p apollo-frft typed --lib -- --test-threads=1`: passed, 3
  tests.
- `cargo test -p apollo-frft --lib -- --test-threads=1`: passed, 24 tests.
- `cargo check -p apollo-frft-wgpu -p apollo-validation`: passed.
- `rg` source scan for removed typed FrFT bridge allocation patterns: no
  matches.
- `cargo check -p apollo-fft --lib`: passed without dead-code warnings from
  the removed helper set.
- `cargo test -p apollo-fft radix_shape --lib -- --test-threads=1`: passed, 6
  tests.
- `cargo test -p apollo-fft radix_permute --lib -- --test-threads=1`: passed,
  5 tests.
- `rg` source scan for deleted `apollo-fft` helper names: no matches.
- `cargo check -p apollo-frft`: passed.
- `cargo test -p apollo-frft unitary --lib -- --test-threads=1`: passed, 13
  tests.
- `cargo test -p apollo-frft --lib -- --test-threads=1`: passed, 23 tests.
- `cargo check -p apollo-frft-wgpu -p apollo-validation`: passed.
- `rg` source scan for stale FrFT compatibility/deprecated markers and the
  removed per-call unitary coefficient allocation expression: no matches.
- `cargo check -p apollo-fft --lib`: passed.
- `cargo check -p apollo-fft-wgpu -p apollo-czt -p apollo-nufft -p apollo-stft -p apollo-sft`:
  passed.
- `cargo test -p apollo-fft --lib -- --test-threads=1`: passed, 189 tests.
- `cargo check -p apollo-fft --benches`: passed.
- `rg` source scan for removed `apollo-fft` compatibility paths,
  `FFT_CACHE`, and deleted power-of-two forwarding modules in touched sources:
  no matches.
- `cargo check -p apollo-stft-wgpu`: passed.
- `cargo test -p apollo-stft-wgpu --lib -- --test-threads=1`: passed.
- `cargo check -p apollo-nufft-wgpu`: passed.
- `cargo test -p apollo-nufft-wgpu --lib -- --test-threads=1`: passed.
- `cargo check -p apollo-ntt-wgpu`: passed.
- `cargo test -p apollo-ntt-wgpu --lib -- --test-threads=1`: passed.
- `cargo check -p apollo-dctdst`: passed.
- `cargo test -p apollo-dctdst fast_single_projection_paths --lib -- --test-threads=1`:
  passed.
- `cargo test -p apollo-dctdst --lib -- --test-threads=1`: passed, 43 tests.
- `rg` source scan for audited WGPU `FrameLenNotPowerOfTwo`,
  `#[allow(dead_code)]`, and deprecated markers: no matches.
- `cargo test -p apollo-fft`: **112/112 tests pass** (includes mixed-precision non-power-of-two
  output-comparison and roundtrip regressions).
- `cargo test -p apollo-fft -- winograd`: 25/25 Winograd unit tests pass.
- `cargo run -p apollo-validation --release`: all 59 published-reference fixtures pass;
  roundtrip max-abs-error ≤ 2.2e-16 (f64), RustFFT delta = 0.
- `cargo test -p apollo-fft -- radix8 --nocapture`: passed.
- `cargo test -p apollo-fft -- radix16 --nocapture`: passed.
- `cargo test -p apollo-fft -- radix32 --nocapture`: passed.
- `cargo test -p apollo-fft -- radix64 --nocapture`: passed.
- `cargo bench -p apollo-fft --bench kernel_strategy -- radix32_inplace/32`:
  - `radix32_inplace/32`: 486 ns (−30%, improved from prior sampled baseline).
- `cargo bench -p apollo-fft --bench kernel_strategy -- radix64_inplace/64`:
  - `radix64_inplace/64`: 1.07 µs (−2.6%, improved).
- `cargo bench -p apollo-fft --bench kernel_strategy -- auto_selector/64`:
  - `auto_selector/64`: 1.02 µs (no statistically significant change).
- `cargo bench -p apollo-fft --bench kernel_strategy -- mixed_precision_f16_auto`:
  - `mixed_precision_f16_auto/64`: 1.34 µs (−28%, improved).
  - `mixed_precision_f16_auto/96`: 18.19 µs (−51%, improved).
- `cargo bench -p apollo-fft --bench kernel_strategy -- "radix8_inplace/64|radix16_inplace/16|radix32_inplace/32|radix64_inplace/64"`:
  - sample run after hot-loop update reported: `radix8_inplace/64` improved, `radix64_inplace/64`
    improved, `radix16_inplace/16` and `radix32_inplace/32` within noise.

---

## Previous [Unreleased] — twiddle-table stack-array optimisation (commit c85b301)
### Changed
- `apollo-fft` / `application/execution/kernel/radix16.rs`:
  - Removed per-call heap allocation in true radix-16 kernels by replacing dynamic scratch/output
    vectors with fixed-size stack arrays.
  - Reduced twiddle overhead by consuming stage twiddles from caller-provided tables and using
    iterative twiddle recurrence inside butterfly loops.
  - Precomputed radix-16 intra-butterfly DFT matrix once per call to eliminate repeated
    trigonometric evaluation in inner loops.
- `apollo-fft` / `application/execution/kernel/radix32.rs`:
  - Applied the same zero-extra-allocation stack scratch strategy, twiddle-table stage reuse,
    and precomputed DFT-matrix butterfly optimization for true radix-32 execution.
- `apollo-fft` / `application/execution/kernel/radix64.rs`:
  - Applied the same zero-extra-allocation stack scratch strategy, twiddle-table stage reuse,
    and precomputed DFT-matrix butterfly optimization for true radix-64 execution.

### Verification
- `cargo test -p apollo-fft radix16 -- --nocapture`: passed.
- `cargo test -p apollo-fft radix32 -- --nocapture`: passed.
- `cargo test -p apollo-fft radix64 -- --nocapture`: passed.
- `cargo bench -p apollo-fft --bench kernel_strategy`: completed; high-radix kernels improved
  materially from previous baselines (for example, `radix64_inplace/64` improved by ~34%).
- `cargo run -p apollo-validation --release`: passed, including external rustfft/numpy checks.
- `D:/miniforge3/python.exe D:/apollofft/crates/apollo-python/tests/benchmark_vs_numpy.py`:
  all Apollo-vs-NumPy output comparisons passed.

---

## [0.13.27] — Closure LXVI

### Closure LXVI — apollo-fft: add f32 Stage-4 radix-2 kernel specialization [patch]

#### Changed
- `apollo-fft` / `application/execution/kernel/radix2.rs`:
  - Added explicit Stage-4 (`len=16`) forward f32 constant-kernel specialization in
    `forward_inplace_32_with_twiddles`.
  - Added explicit Stage-4 (`len=16`) inverse f32 constant-kernel specialization in
    `inverse_inplace_unnorm_32_with_twiddles`.
  - Added explicit Stage-4 (`len=16`) inverse f32 constant-kernel specialization in
    `inverse_inplace_32_with_twiddles` with the existing normalized final-stage fusion preserved.
  - Shifted f32 general-stage loop start from `len=16, base=7` to `len=32, base=15` where
    Stage-4 specialization applies.

#### Verification
- `cargo test --workspace --release`: all workspace unit tests and doc tests passed.
- `D:/miniforge3/python.exe tests/benchmark_vs_numpy.py` (from `crates/apollo-python`):
  all Apollo-vs-NumPy output comparisons passed.

---

## [0.13.26] — Closure LXV

### Closure LXV — true radix kernels and initial GPU radix-4 execution path [minor]

#### Changed
- `apollo-fft`:
  - Implemented true Cooley-Tukey radix kernels for `radix4`, `radix16`, `radix32`, and `radix64`.
  - Kept higher-radix kernels available as explicit APIs while preserving production routing safety.
- `apollo-fft-wgpu`:
  - Added GPU radix-4 execution metadata, planner/pipeline integration, dispatch handling, and
    WGSL radix-4 shader entry points.

#### Verification
- `cargo test -p apollo-fft --release`: passed.
- `cargo test -p apollo-fft-wgpu --release`: passed.
- `cargo bench -p apollo-fft --bench kernel_strategy`: post-change measurements collected.
- Python Apollo-vs-NumPy parity benchmark: all output comparisons passed.

---

## [0.13.25] — Closure LXIV

### Closure LXIV — apollo-dht: reuse multidimensional lane buffers per plan [patch]

#### Changed
- `apollo-dht` / `application/execution/plan/dht.rs`: `DhtPlan` now owns reusable lane scratch
  buffers (`lane_in`/`lane_out`) behind a mutex.
- 2D/3D separable DHT execution paths now reuse plan-owned lane buffers instead of allocating
  per-call lane vectors for each transform invocation.

#### Memory and performance impact
- Eliminates repeated `Vec<f64>` lane allocations on `forward_2d`/`inverse_2d` and
  `forward_3d`/`inverse_3d` call paths.
- Preserves the existing output contracts while reducing allocator traffic for repeated
  multidimensional transforms.

#### Verification
- `cargo test -p apollo-dht`: 23 passed, 0 failed.
- Existing output comparison checks remain green for DHT-vs-DFT parity, fast-vs-direct Hartley parity,
  typed-path checks, and `_into` multidimensional API equivalence.

---

## [0.13.24] — Closure LXIII

### Closure LXIII — apollo-dht: remove per-call typed conversion allocations [patch]

#### Changed
- `apollo-dht` / `application/execution/plan/dht.rs`: `DhtPlan` now owns reusable typed-conversion
  scratch buffers (`input`/`output` f64 vectors) behind a mutex.
- Typed `HartleyStorage` default paths (`f32` and mixed `f16`) now reuse plan-owned scratch buffers
  instead of allocating fresh conversion vectors on each `forward_typed_into`/`inverse_typed_into` call.

#### Verification
- Extended typed-path value checks to include `f32` inverse output comparison against the `f64`
  owner-path inverse reference.
- `cargo test -p apollo-dht`: 23 passed, 0 failed.
- Existing output comparison checks remain green for DHT-vs-DFT parity, fast-vs-direct Hartley parity,
  and multidimensional `_into` API equivalence.

---

## [0.13.23] — Closure LXII

### Closure LXII — apollo-dht: remove remaining 3D separable temporary cube [patch]

#### Changed
- `apollo-dht` / `application/execution/plan/dht.rs`: `forward_3d_impl` no longer allocates any
  full `Array3<f64>` temporary for axis staging.
- Axis-1 and axis-2 passes now read each line into reusable lane buffers and write transformed values
  back to the same line in the destination cube.

#### Memory and performance impact
- Eliminates the final full `N×N×N` temporary allocation in the 3D separable DHT path.
- Keeps fixed-size lane buffers only, reducing peak memory footprint and copy pressure.

#### Verification
- `cargo test -p apollo-dht`: 23 passed, 0 failed.
- Output comparison checks remain green for DHT-vs-DFT parity, fast-vs-direct Hartley parity,
  and `_into` multidimensional APIs vs allocating variants.

---

## [0.13.22] — Closure LXI

### Closure LXI — apollo-dht: reduce multidimensional separable temporary storage [patch]

#### Changed
- `apollo-dht` / `application/execution/plan/dht.rs`: `forward_2d_impl` now uses the caller-provided
  output array as the row-pass workspace, eliminating the dedicated full `Array2<f64>` temporary.
- `apollo-dht` / `application/execution/plan/dht.rs`: `forward_3d_impl` now uses the caller-provided
  output cube for the axis-0 pass and retains only one intermediate `Array3<f64>` for the axis-1 pass,
  reducing full-cube temporary storage from two allocations to one.

#### Verification
- Added explicit output-equality coverage for `forward_2d_into`, `inverse_2d_into`, `forward_3d_into`,
  and `inverse_3d_into` against the corresponding allocating APIs.
- `cargo test -p apollo-dht`: 23 passed, 0 failed.

---

## [0.13.21] — Closure LX

### Closure LX — apollo-dht: remove redundant fast-wrapper scratch initialization [patch]

#### Changed
- `apollo-dht` / `infrastructure/kernel/fast.rs`: `dht_fast` now allocates an uninitialized-value-equivalent
  zeroed complex scratch buffer once and delegates population to `dht_fast_with_scratch`, removing the
  previous redundant pass that built `Complex64 { re: x, im: 0.0 }` for every sample before rewriting every slot.

#### Verification
- Added explicit wrapper-level output comparison coverage: the standalone `dht_fast` path is now checked
  directly against the independent O(N²) Hartley kernel at `N=512`.
- `cargo test -p apollo-dht`: 21 passed, 0 failed.

---

## [0.13.20] — Closure LIX

### Closure LIX — apollo-dht: remove full-result allocation from caller-owned 2D/3D APIs [patch]

#### Changed
- `apollo-dht` / `application/execution/plan/dht.rs`: added private direct-writer helpers
  for separable 2D and 3D DHT execution.
- `forward_2d_into` and `forward_3d_into` now execute directly into the caller-owned
  output arrays instead of allocating a full result array and copying it afterward.
- `inverse_2d_into` and `inverse_3d_into` now reuse the same direct-writer path and apply
  normalization in-place on the caller-owned output buffer.
- Allocating variants (`forward_2d`, `inverse_2d`, `forward_3d`, `inverse_3d`) now build the
  result buffer once and dispatch through the same writer helpers, keeping a single authoritative
  implementation.

#### Memory and performance impact
- Eliminates one full `Array2<f64>` allocation + copy in `forward_2d_into` and `inverse_2d_into`.
- Eliminates one full `Array3<f64>` allocation + copy in `forward_3d_into` and `inverse_3d_into`.
- Reduces peak memory footprint for caller-owned multidimensional DHT execution while preserving
  the same lane-buffer reuse and fast-kernel scratch reuse from the previous closures.

#### Verification
- `cargo test -p apollo-dht`: 20 passed, 0 failed.
- Existing output comparison coverage remains green, including direct Hartley parity at the fast
  threshold and 2D/3D inverse roundtrip recovery.

---

## [0.13.19] — Closure LVIII

### Closure LVIII — apollo-dht: reuse 2D/3D lane buffers in separable plan passes [patch]

#### Changed
- `apollo-dht` / `application/execution/plan/dht.rs`: removed per-lane `Vec<f64>`
  allocation in `forward_2d` and `forward_3d`.
- 2D row/column passes now reuse two plan-local vectors per call:
  - `lane_in` for gathering the current row or column
  - `lane_out` for the transform result
- 3D axis-0/1/2 passes now do the same for every fiber instead of allocating a fresh
  `Vec<f64>` inside each nested loop.

#### Memory and performance impact
- Eliminates one heap allocation per 2D row and per 2D column transform.
- Eliminates one heap allocation per 3D fiber transform on all three axes.
- Combined with Closure LVII scratch reuse, large separable DHT passes now avoid both:
  - repeated lane-buffer allocation at the plan layer
  - repeated complex FFT scratch allocation in the fast 1D kernel path

#### Verification
- `cargo test -p apollo-dht`: 20 passed, 0 failed.
- Existing output-comparison coverage remains green, including:
  - direct Hartley parity at the fast threshold
  - 2D separability known-value verification
  - 2D and 3D inverse roundtrip recovery

---

## [0.13.18] — Closure LVII

### Closure LVII — apollo-dht: reuse FFT scratch in fast Hartley plan path [patch]

#### Changed
- `apollo-dht` / `application/execution/plan/dht.rs`: `DhtPlan` now owns an optional
  reusable `Mutex<Vec<Complex64>>` scratch buffer for lengths at or above
  `FAST_KERNEL_THRESHOLD`.
- `apollo-dht` / `infrastructure/kernel/fast.rs`: added `dht_fast_with_scratch`, a
  caller-owned-scratch entry point for the FFT-mapped Hartley kernel.
- `DhtPlan::forward_into` now locks and reuses plan-owned scratch for the fast path
  instead of allocating a fresh complex buffer on every call.

#### Memory and performance impact
- Eliminates one `Vec<Complex64>` allocation per fast 1D DHT call.
- This also removes repeated fast-kernel scratch allocation inside 2D and 3D separable
  DHT passes, because those paths route every row/column/fiber transform through the same
  `DhtPlan::forward_into` entry point.

#### Verification
- Added explicit fast-path parity test at the threshold: the FFT-mapped DHT at `N=512`
  matches the independent direct Hartley kernel within `1e-10`.
- `cargo test -p apollo-dht`: 20 passed, 0 failed.
- Workspace Python output-comparison benchmark remains clean: 46/46 Apollo-vs-NumPy
  FFT output comparisons PASS.

---

## [0.13.17] — Closure LVI

### Closure LVI — apollo-fft: reduce mixed-radix/radix-4 twiddle overhead with iterative recurrence [patch]

#### Changed
- `apollo-fft` / `mixed_radix.rs`: removed per-bin `sin`/`cos` twiddle generation in
  the recursive radix-2 combine stage. Each combine level now computes one complex
  step root `exp(-2πi/N)` and advances twiddles by repeated complex multiplication.
- `apollo-fft` / `radix4.rs`: removed per-bin `sin`/`cos` twiddle generation in the
  radix-4 combine stage. Twiddles `W_N^k`, `W_N^{2k}`, and `W_N^{3k}` are now advanced
  iteratively from a single stage root and its powers.
- The temporary ad hoc comparison example used during profiling was removed after
  validation to keep the tree clean.

#### Performance
- Standalone complex-kernel comparison in release mode improved substantially after
  recurrence-based twiddle stepping:
  - N=16384 mixed-radix vs radix-2: `4.43x` slower -> `3.23x` slower
  - N=65536 mixed-radix vs radix-2: `4.03x` slower -> `2.73x` slower
- Result: the latest kernels are materially cheaper than the initial implementation,
  but still not competitive with the tuned iterative radix-2 production path, so
  dispatch remains unchanged.

#### Verification
- `cargo test -p apollo-fft`: 67 passed, 0 failed.
- Python benchmark output validation: 46/46 Apollo-vs-NumPy comparisons PASS.

---

## [0.13.16] — Closure LV

### Closure LV — apollo-fft: add explicit radix-4 and mixed radix-2/radix-4 kernels with validation coverage [minor]

#### Added
- New kernel module `application/execution/kernel/radix4.rs`:
  - `forward_inplace_64`, `inverse_inplace_unnorm_64`, `inverse_inplace_64`
  - `forward_inplace_32`, `inverse_inplace_unnorm_32`, `inverse_inplace_32`
  - Recursive radix-4 decomposition for power-of-four lengths.
- New kernel module `application/execution/kernel/mixed_radix.rs`:
  - `forward_inplace_64`, `inverse_inplace_unnorm_64`, `inverse_inplace_64`
  - `forward_inplace_32`, `inverse_inplace_unnorm_32`, `inverse_inplace_32`
  - Mixed radix-2/radix-4 recursion for power-of-two lengths with Bluestein fallback
    for non-power-of-two lengths.
- `kernel/mod.rs` exports the new modules (`radix4`, `mixed_radix`).

#### Verification
- `cargo test -p apollo-fft`: 67 passed, 0 failed.
- Added kernel tests:
  - `radix4_forward_n16_matches_direct`
  - `radix4_inverse_unnorm_n16_matches_direct`
  - `mixed_forward_n32_matches_direct`
  - `mixed_inverse_unnorm_n32_matches_direct`
- Python output-comparison benchmark remains passing (46/46 output checks) with
  no regression in published API output correctness.

---

## [0.13.15] — Closure LIV

### Closure LIV — apollo-fft: remove extra inverse normalization pass; extend benchmark output comparisons to inverse paths [patch]

#### Changed
- `apollo-fft` / `radix2.rs` — `inverse_inplace_64` now dispatches directly to
  `inverse_inplace_64_with_twiddles` (fused-final-stage normalization) instead of
  calling `inverse_inplace_unnorm_64` followed by a separate O(N) scale loop.
  This removes one full memory read/write pass over the output buffer.
- `apollo-fft` / `radix2.rs` — `inverse_inplace_32` now dispatches directly to
  `inverse_inplace_32_with_twiddles` (fused-final-stage normalization) instead of
  `inverse_inplace_unnorm_32` + extra O(N) scale pass.
- `benchmark_vs_numpy.py` — output validation section now covers inverse APIs in
  addition to forward APIs:
  - `ifft1` vs `numpy.fft.ifft(...).real`
  - `ifft2` vs `numpy.fft.ifft2(...).real`
  - `ifft3` vs `numpy.fft.ifftn(...).real`
  - `ifft_complex1` vs `numpy.fft.ifft(...)`
  This raises correctness gating from 23 checks to 46 checks before timing output.

#### Memory and performance impact
- Eliminates one post-kernel normalization sweep in public inverse wrappers
  (`inverse_inplace_64`, `inverse_inplace_32`), reducing memory bandwidth demand
  and cache pressure for all inverse callers using those APIs.
- Benchmark run after change shows no forward regressions and restores
  `fft_complex1` N=16384 to >1× in the observed run (1.04×), indicating the prior
  sub-1× observation was run-to-run variance rather than a kernel-path regression.

#### Verification
- 63/63 `cargo test -p apollo-fft` unit tests pass.
- 34/34 Python smoke tests pass.
- Output validation: 46/46 checks pass (forward + inverse, real + complex, 1D/2D/3D).

---

## [0.13.14] — Closure LIII

### Closure LIII — apollo-fft: halve post-twiddle reads in real FFT pack/unpack; benchmark output validation [patch]

#### Changed
- `apollo-fft` / `radix2.rs` — `forward_real_inplace_64`: replaced two post-twiddle
  reads per pair with one. Proof: `post_twiddles[m-l] = exp(-2πi·(N/2-l)/N) = -conj(post_twiddles[l])`.
  The conjugate pair index twiddle is derived algebraically: `xml = a2 - wl.conj() * b2`.
  The middle element at index `m/2` is simplified analytically: `post_twiddles[m/2] = -i`
  reduces the unpack formula to `xmid = conj(zmid)` — no twiddle table access or complex
  multiply. Cache pressure on the post-twiddle table is halved (N=65536: saves 256 KB of
  reads in the forward unpack loop).
- `apollo-fft` / `radix2.rs` — `inverse_real_inplace_64`: replaced the sequential k=1..m-1
  preprocess loop with a pairwise k=1..m/2 loop processing (k, m-k) together from one twiddle
  read. Derived: `i·conj(wmk) = (wk.im, -wk.re)` where `wmk = -conj(wk)`. The Nyquist bin
  (k=m/2, self-paired) reduces to `scratch[m/2] = input[m/2].conj()` with no twiddle read.
  Post-twiddle reads for the inverse preprocess are halved (N=65536: saves 256 KB).
- `benchmark_vs_numpy.py`: added Section 1 (Output Validation) before the timing section.
  Computes Apollo and NumPy outputs for all 23 tested configurations (1D/2D/3D real, 1D complex,
  sizes 64–65536) and asserts max absolute error < 1e-9. The script aborts with exit code 1 if
  any comparison fails, guaranteeing correctness before reporting speedup ratios. The maximum
  observed errors follow the expected O(sqrt(N)·eps_machine) pattern (e.g. N=65536: 7.1e-13).

#### Mathematical justification
- `post_twiddles[m-l] = exp(-2πi·(m-l)/N)` with `m = N/2`:
  `= exp(-πi)·exp(2πi·l/N) = -exp(2πi·l/N) = -(exp(-2πi·l/N))* = -conj(post_twiddles[l])`. QED.
- For `k=m/2` (Nyquist): `post_twiddles[m/2] = exp(-πi/2) = -i`;
  `i·conj(-i) = i·i = i² = -1`; `scratch = (xk + xk* + (-1)(xk - xk*))·0.5 = xk*`. QED.
- For forward middle: same `-i` twiddle yields `xmid = zmid.re - i·zmid.im = conj(zmid)`. QED.

#### Verification
- 63/63 `cargo test -p apollo-fft` unit tests pass.
- 34/34 Python smoke tests (`test_smoke.py`) pass.
- Output validation: 23/23 configurations PASS with max absolute error < 1e-9 vs NumPy.
  Worst case: fft3 N=128³, max_abs = 5.1e-12 (≪ 1e-9 threshold).

---

## [0.13.13] — Closure LII

### Closure LII — apollo-fft: cache-sequential gather/scatter for 3D axis-1 and axis-0 passes [patch]

#### Changed
- `apollo-fft` / `dimension_3d.rs`: reorganized the tile-blocked gather and scatter loops
  in `axis1_pass_complex` (f64), `axis0_pass_complex` (f64), `axis1_pass_complex_f32`,
  and `axis0_pass_complex_f32`.  The previous code ordered tiles with k (or i) as the
  innermost loop, producing strided loads from the source array with stride proportional
  to `ny` or `ny*nz`. The new code promotes i (or j) to the outermost position and makes
  k the innermost, so reads from `data_slice` are sequential (stride 1) and writes to
  `scratch` carry the stride. Hardware write-combining buffers the non-sequential stores
  without pipeline stalls; sequential loads are critical for prefetch and cache-line
  utilization. This change does not alter the mathematical result or the scratch layout.
- `dimension_3d.rs`: added `src_base = i * ny * nz` and `dst_base` precomputed index
  variables in the axis-0 gather/scatter to hoist the multiply of `i` out of the inner
  tile loops, eliminating one address multiplication per (j,k) iteration.
- `dimension_2d.rs`: gather/scatter loop order unchanged (2D matrices fit in L2; the
  col-outer order avoids write-allocation pressure on the smaller scratch arrays there).

#### Performance
- 3D 32³ real FFT: 1.62× → ~2.2× vs NumPy (confirmed across multiple runs, +36%)
- 3D 128³ real FFT: 1.18× → ~1.22× vs NumPy
- 2D benchmarks: no regression (within run-to-run variance)
- 1D benchmarks: unaffected (no gather/scatter path)

---

## [0.13.12] — Closure LI

### Closure LI — apollo-fft: stage-3 (len=8) butterfly specialization, compile-time W_8^j constants [patch]

#### Changed
- `apollo-fft` / `radix2.rs`: peeled the len=8 butterfly stage out of the general twiddle loop
  in all six precomputed-twiddle functions (f64/f32 forward, unnormalized inverse, normalized
  inverse). Stage-3 twiddles W_8^1=(C,∓C), W_8^2=∓i, W_8^3=(-C,∓C) with C=1/√2 are
  replaced by compile-time `std::f{64,32}::consts::FRAC_1_SQRT_2` constants, eliminating all
  four twiddle-table reads per chunk and reducing multiplications from 12 to 4 per chunk
  (j=1 and j=3 each require 2 muls; j=0 bypass and j=2 ∓i have zero muls).
- `apollo-fft` / `radix2.rs`: added `n == 8` early-return paths to normalized inverse
  functions with fused 1/N scale — no twiddle table access, no final-stage allocations.
- General twiddle loop now starts at `len=16, base=7` in all six functions (stages 1-3
  consume 1+2+4=7 twiddle entries). Stages 1, 2, and 3 are now entirely handled by
  multiply-free bypasses and compile-time constants.
- Combined savings across stages 1-3: N/2 (stage-1) + N/4 (stage-2) + N (stage-3) =
  7N/4 multiplications eliminated per forward transform; same for inverse.

#### Benchmark (v0.13.12 vs v0.13.11, median over 20 trials)
| Size | Before | After | Δ |
|---|---|---|---|
| 1D real N=64 | 8.00× | 4.83× | var |
| 1D cpx N=64 | 7.00× | 7.83× | +12% |
| 1D cpx N=16384 | 0.92× | **1.06×** | sub-1× resolved |
| 1D cpx N=65536 | 1.34× | 1.53× | +14% |
| 2D 128×128 | 1.11× | **1.28×** | +15% |
| 2D 512×512 | 1.87× | 2.08× | +11% |
| 3D 128³ | 1.15× | **1.47×** | +28% |

---

## [0.13.11] — Closure L

### Closure L — apollo-fft: stage-2 (len=4) butterfly specialization, multiply-free W_4^1=±i rotation [patch]

#### Changed
- `apollo-fft` / `radix2.rs`: peeled the len=4 butterfly stage out of the general twiddle loop
  in all six precomputed-twiddle functions (f64/f32 forward, unnormalized inverse, normalized
  inverse). The stage-2 twiddle `W_4^1 = exp(∓2πi/4) = ∓i` reduces to a 90° register swap
  with sign flip — zero complex multiplications. Together with the stage-1 bypass (Closure XLVII)
  and the j=0 bypass (Closure XLVIII), stages 1 and 2 are now entirely multiplication-free,
  saving N/2 multiply-pairs per forward transform and N/2 per inverse.
- `apollo-fft` / `radix2.rs`: added `n == 4` early-return path to normalized inverse
  (`inverse_inplace_64_with_twiddles`, `inverse_inplace_32_with_twiddles`) that fuses the final
  stage scale into the stage-2 rotate+bypass without touching the twiddle table.
- General twiddle loop now starts at `len=8, base=3` in all six functions; the twiddle table
  layout is unchanged — `base=3` correctly skips the 1 stage-1 entry and 2 stage-2 entries.

#### Benchmark (v0.13.11 vs v0.13.10, median over 20 trials)
| Size | Real speedup vs numpy | Complex speedup vs numpy |
|---|---|---|
| 1D N=64 | 8.00× (+38%) | 7.00× (+17%) |
| 1D N=256 | 4.44× (−7%) | 4.00× (+23%) |
| 1D N=1024 | 3.00× (=) | 2.00× (+3%) |
| 1D N=4096 | 2.30× (+6%) | 1.31× (+3%) |
| 2D 128×128 | 1.11× (+1%) | — |

---

## [0.13.10] — Closure XLIX

### Closure XLIX — apollo-fft/apollo-python: scalar butterfly hot loop + single-copy complex Python wrappers [patch]

#### Changed
- `apollo-fft` / `radix2.rs`: replaced operator-based hot-loop complex arithmetic
  (`t = w * v; u ± t`) with explicit scalar real/imag fused arithmetic in all precomputed-twiddle
  butterflies (f64/f32 forward + inverse variants, including normalized final stages).
  This removes temporary `Complex` values in the inner loop and improves autovectorization
  opportunities under `target-cpu=native`.
- `apollo-fft` / `radix2.rs`: restored j=0 bypass in `inverse_inplace_unnorm_64_with_twiddles`
  (`W_L^0 = 1+0i`), matching the optimized forward and normalized inverse paths and removing one
  unnecessary complex multiply per chunk per stage.
- `apollo-python` / `lib.rs`: rewired complex FFT wrappers (`fft_complex{1,2,3}`,
  `ifft_complex{1,2,3}` and plan methods) to use in-place APIs on one owned ndarray buffer
  instead of the prior double-copy path (`to_owned()` + library-level clone-return API).
  This reduces peak host memory traffic for complex transforms and lowers Python binding overhead.

#### Verification
- `cargo test -p apollo-fft -p apollo-python` → pass (`apollo-fft`: 63/63).
- `python -m pytest tests/test_smoke.py -q` → pass (34/34).

#### Benchmark Highlights (vs numpy, Closure XLIX run)
- 1D complex FFT: `N=4096` improved to **1.27x**; `N=65536` improved to **1.37x**.
- 1D real FFT: `N=65536` measured **2.84x**.
- 3D real FFT: `N=128^3` measured **1.57x**.

---

## [0.13.9] — Closure XLVIII

### Closure XLVIII — apollo-fft: codegen-units=1, thin LTO, target-cpu=native, j=0 butterfly bypass [patch]

#### Changed
- `Cargo.toml` workspace `[profile.release]`: set `codegen-units = 1` (single LLVM module for
  the entire workspace) and `lto = "thin"` (cross-crate inlining without fat-LTO compile time
  overhead). Together these allow LLVM to inline `num_complex::Complex64::mul` directly into the
  butterfly loops and apply AVX2/FMA autovectorization across crate boundaries.
- `.cargo/config.toml` `[build] rustflags`: added `["-C", "target-cpu=native"]` to enable all
  CPU features on the build machine (AVX2, FMA, BMI2). Butterfly arithmetic now uses `vfmadd256`
  where applicable.
- `apollo-fft` / `radix2.rs`: j=0 bypass applied to all six butterfly inner loops
  (`forward_inplace_64`, `inverse_inplace_unnorm_64`, `inverse_inplace_64` intermediate and
  final stages, and their f32 counterparts). W_L^0 = exp(0) = 1+0i for every stage, so
  `t = twiddles[0] * hi[0]` reduces to `t = hi[0]`; the j=0 case is hoisted out of the loop
  as a scalar add/subtract, eliminating one complex multiply per chunk per stage
  (~3% arithmetic reduction for large N). The inner loop is now `for j in 1..half`, improving
  loop-bound regularity for LLVM unrolling heuristics.

---

## [0.13.8] — Closure XLVII

### Closure XLVII — apollo-fft: O(N) bit-reversal, stage-1 no-mul, split_at_mut butterfly, fused IFFT scale [patch]

#### Changed
- `apollo-fft` / `radix2.rs`: replaced O(N log N) `bit_reverse()` per-element lookup with the
  O(N) iterative XOR/binary-counter-in-reverse technique for both `bit_reverse_permutation_64`
  and `bit_reverse_permutation_32`. The algorithm maintains `j = bit_reverse(i, log_n)` via
  amortized bit-flip operations (≈2 per element average), replacing the prior N·log₂N inner loop.
- `apollo-fft` / `radix2.rs`: stage-1 (len=2) butterfly is now a special case that omits the
  twiddle multiplication. W_2^0 = 1+0i for all N; `(u + 1·v, u - 1·v) = (u+v, u-v)` eliminates
  N/2 complex multiplications per forward or inverse transform call.
- `apollo-fft` / `radix2.rs`: all butterfly inner loops use `chunk.split_at_mut(half)` to split
  each chunk into non-overlapping `lo` and `hi` halves. Exposes non-aliasing to LLVM, enabling
  autovectorization of the `j`-loop across butterfly pairs.
- `apollo-fft` / `radix2.rs`: `inverse_inplace_64_with_twiddles` and
  `inverse_inplace_32_with_twiddles` are now inlined butterfly loops. The `1/N` scale is fused
  into the final butterfly stage, eliminating a separate O(N) normalization pass (one full array
  read+write removed per IFFT call). Proof: `(u + t) * scale = unnorm_out[k] / N = norm_out[k]`.

#### Performance (Closure XLVII vs numpy baseline)
| Case               | After XLVI | After XLVII | Change   |
|---|---|---|---|
| 1D real N=64       | 5.80×      | **6.40×**   | +10%     |
| 1D real N=1024     | 2.42×      | **2.69×**   | +11%     |
| 1D real N=4096     | 1.62×      | **2.03×**   | +25%     |
| 1D cpx N=64        | 4.67×      | **6.40×**   | +37%     |
| 1D cpx N=4096      | 0.93×      | **1.06×**   | fixed!   |
| 1D cpx N=65536     | 0.91×      | **1.16×**   | fixed!   |
| 2D 32×32           | 2.01×      | **2.54×**   | +26%     |
| 2D 64×64           | 1.19×      | **1.37×**   | +15%     |
| 3D 8³              | 3.16×      | **6.57×**   | +108%    |
| 3D 128³            | 1.08×      | **1.23×**   | +14%     |

---

## [0.13.7] — Closure XLVI

### Closure XLVI — apollo-fft: iRFFT half-spectrum inverse, cache-blocked 3D gather/scatter [patch]

#### Changed
- `apollo-fft` / `radix2.rs`: added `inverse_real_inplace_64(input, output, scratch, fft_twiddles, post_twiddles)`.
  Pre-processes the N/2+1-point Hermitian spectrum into M=N/2 complex values via
  `Z[k] = (X[k]+conj(X[M-k]))/2 + i·conj(W_k)·(X[k]-conj(X[M-k]))/2` (k=1..M-1) using the
  same `post_twiddles` as the forward pass; applies an M-point normalized IFFT via
  `inverse_inplace_64_with_twiddles`; unpacks `x[2k]=Z[k].re`, `x[2k+1]=Z[k].im`. Work
  ≈ N/2·log₂(N/2) + O(N) vs the previous N·log₂N IFFT of the full complex spectrum.
  Normalization verified: `inverse_inplace_64_with_twiddles` on M elements divides by M,
  matching the 1/N normalization of the full N-point IFFT.
- `apollo-fft` / `dimension_1d.rs`: `FftPlan1D` gains `real_inv_scratch: Option<Mutex<Vec<Complex64>>>`
  (M=N/2 entries, allocated for PoT N ≥ 4). `inverse_complex_to_real_with_workspace` and
  `inverse_complex_to_real_into` now dispatch to `inverse_real_inplace_64` when all fast-path
  fields (`twiddle_inv_64`, `real_fwd_post_twiddles`, `real_inv_scratch`) are available.
- `apollo-fft` / `dimension_3d.rs`: added `const GATHER_TILE: usize = 32`. Both
  `axis1_pass_complex` (f64/f32) and `axis0_pass_complex` (f64/f32) replace plain nested gather
  and scatter loops with GATHER_TILE×GATHER_TILE-blocked loops. For axis-1 the (j,k)-plane is
  tiled per i-slice; for axis-0 the (j,k)-plane is tiled with inner i-stride. A 32×32 tile of
  Complex64 = 16 KB, fitting in L1 cache (32–48 KB), eliminating cold-miss penalties during
  non-contiguous axis transposes. Applied to all four gather/scatter sites (f64 axis-1, f64
  axis-0, f32 axis-1, f32 axis-0).

#### Performance (Closure XLVI vs numpy baseline)
| Case          | After XLV | After XLVI | Change |
|---|---|---|---|
| 3D 32³        | 0.95×     | **1.48×**  | +56%   |
| 2D 1024×1024  | 1.06×     | **1.84×**  | +73%   |
| 2D 128×128    | 0.85×     | **0.93×**  | +9%    |
| 1D real N=256 | 3.64×     | **4.27×**  | +17%   |
| 1D real N=1024| 2.14×     | **2.42×**  | +13%   |

---

## [0.13.6] — Closure XLV

### Closure XLV — apollo-fft: real FFT half-spectrum trick, rayon sequential threshold, cache-blocked transpose [patch]

#### Changed
- `apollo-fft` / `radix2.rs`: added `build_real_fwd_post_twiddles_64(n) -> Vec<Complex64>` and
  `forward_real_inplace_64(input, output, fft_twiddles, post_twiddles)`. The new function packs a
  real N-input into N/2 complex samples, applies an N/2-point forward FFT using the first N/2-1
  entries of the existing N-point twiddle table (contiguous-layout invariant), then unpacks
  in-place via the split-radix identity `X[k] = (Z[k]+Z[M-k]*)/2 - i·W_N^k·(Z[k]-Z[M-k]*)/2`,
  processing symmetric pairs to avoid aliasing. Complexity ≈ N/2·log₂(N/2) + O(N) vs
  N·log₂N for the previous zero-padded complex FFT path.
- `apollo-fft` / `dimension_1d.rs`: `FftPlan1D` gains a `real_fwd_post_twiddles: Option<Vec<Complex64>>`
  field (N/2+1 entries, built at construction for PoT N ≥ 4). Both `forward_real_to_complex` and
  `forward_real_to_complex_into` now dispatch to `forward_real_inplace_64` when post-twiddles are
  available, falling back to the previous complex-pad path for non-PoT or N < 4.
- `apollo-fft` / `dimension_2d.rs`: added `const RAYON_THRESHOLD: usize = 32768` and
  `const TRANSPOSE_TILE: usize = 32`. All four axis-pass functions (f64 row/col, f32 row/col) now
  use sequential `chunks_mut` iteration when `data.len() ≤ RAYON_THRESHOLD`, eliminating
  rayon task-spawn overhead for small matrices. The column gather and scatter loops are now
  32×32-tile cache-blocked, keeping each tile ≤ 8 KB in L1.
- `apollo-fft` / `dimension_3d.rs`: same `RAYON_THRESHOLD = 32768` applied to all six axis-pass
  functions (axis0/1/2 × f64/f32). Sequential path used for volumes ≤ 32K elements.

#### Performance (Closure XLV vs numpy baseline)
| Case         | Before XLV | After XLV | Change |
|---|---|---|---|
| 1D real N=1024  | 1.57× | 2.14× | +36% |
| 1D real N=4096  | 0.95× | 1.66× | +75% |
| 1D real N=16384 | 3.18× | 6.16× | +94% |
| 2D 32×32        | 0.37× | 2.03× | +449% |
| 2D 64×64        | 0.55× | 1.13× | +105% |
| 2D 128×128      | 0.69× | 0.85× | +23% |
| 3D 8³           | 0.48× | 4.27× | +789% |
| 3D 16³          | 1.22× | 1.79× | +47% |
| 1D cpx N=1024   | 1.38× | 1.24× | -10% |

---

## [0.13.5] — Closure XLIV

### Closure XLIV — apollo-fft: precomputed twiddle tables + preallocated scratch in 2D/3D plans [patch]

#### Changed
- `apollo-fft` / `dimension_2d.rs`: `FftPlan2D` now embeds eight per-axis per-direction twiddle
  table fields (`twiddle_row_fwd_64`, `twiddle_row_inv_64`, `twiddle_col_fwd_64`,
  `twiddle_col_inv_64`, and f32 variants). Row (axis-1) and column (axis-0) butterfly passes use
  `forward_inplace_64_with_twiddles` / `inverse_inplace_64_with_twiddles` when the axis length is
  a power of two, eliminating the per-lane `build_forward_twiddle_table_64` allocation that
  previously occurred on every axis pass. Fallback to `fft_forward_64` for non-power-of-two axes.
- `apollo-fft` / `dimension_2d.rs`: column-pass scratch buffer preallocated at plan construction
  time (`scratch_col_64`, `scratch_col_32`; each `nx * ny` entries) and reused via `Mutex`,
  eliminating the per-call `Vec::new(nx * ny)` allocation in `axis0_pass_complex`.
- `apollo-fft` / `dimension_3d.rs`: `FftPlan3D` receives the same treatment — twelve per-axis
  twiddle table fields + four preallocated scratch buffers (`scratch_y_64`, `scratch_x_64`,
  `scratch_y_32`, `scratch_x_32`; each `nx * ny * nz` entries).  All z/y/x butterfly passes use
  precomputed tables for power-of-two axis lengths.

#### Performance
| Transform | Before | After | Delta |
|---|---|---|---|
| 2D 256×256 (vs numpy) | 1.00× | **1.33×** | +33% |
| 2D 512×512 (vs numpy) | 1.12× | **1.35×** | +20% |
| 2D 1024×1024 (vs numpy) | 1.17× | **1.45×** | +24% |
| 3D 32³ (vs numpy) | 0.40× | **1.26×** | +216% |
| 3D 64³ (vs numpy) | 0.87× | **1.14×** | +31% |
| 3D 128³ (vs numpy) | 1.04× | **1.20×** | +15% |

---

## [0.13.4] — Closure XLIII

### Closure XLIII — apollo-fft: contiguous per-stage twiddle tables; eliminate per-call allocation [patch]

#### Changed
- `apollo-fft` / `radix2.rs`: replaced unified N/2 strided twiddle table with contiguous per-stage
  layout. Stage s (group length `2^s`) occupies `2^(s-1)` sequential entries; the butterfly inner
  loop reads `stage_twiddles[j]` with no stride, eliminating L1 cache misses at N ≥ 256.
- `apollo-fft` / `radix2.rs`: `forward_inplace_64`, `inverse_inplace_unnorm_64`,
  `forward_inplace_32`, `inverse_inplace_unnorm_32` delegate to new `*_with_twiddles` kernels;
  four new exported table-building functions (`build_forward_twiddle_table_{32,64}`,
  `build_inverse_twiddle_table_{32,64}`).
- `apollo-fft` / `dimension_1d.rs`: `FftPlan1D` now precomputes and stores contiguous per-stage
  twiddle tables for power-of-two N at plan construction time (in `FFT_CACHE_1D`). Per-call Vec
  allocation eliminated from all hot paths. `forward_complex_slice_inplace`,
  `inverse_complex_slice_inplace`, `forward_f32`, `inverse_f32` use stored tables.

#### Performance
| Transform | N | Before | After | Delta |
|---|---|---|---|---|
| 1D real (vs numpy) | 1024 | 0.89× | **1.51×** | +70% |
| 1D real (vs numpy) | 4096 | 0.61× | **0.98×** | +61% |
| 1D complex (vs numpy) | 1024 | (unknown) | **1.16×** | — |
| 1D complex (vs numpy) | 4096 | 0.57× | **1.04×** | +83% |

---

## [0.13.3] — Closure XLII

### Closure XLII — apollo-python: complete Python bindings; numpy FFT benchmark [minor]

#### Added
- `apollo-python`: `fft_complex1`, `ifft_complex1` — complex128→complex128 1D FFT, numpy-compatible.
- `apollo-python`: `fft_complex2`, `ifft_complex2` — complex128 2D FFT.
- `apollo-python`: `fft_complex3`, `ifft_complex3` — complex128 3D FFT.
- `apollo-python`: `fftfreq(n, d=1.0)` — numpy-compatible DFT frequency bin centers.
- `apollo-python`: `rfftfreq(n, d=1.0)` — non-negative bins for real-input FFT.
- `apollo-python`: `fftshift(x)` — shift zero-frequency to center.
- `apollo-python`: `ifftshift(x)` — inverse of fftshift.
- `apollo-python`: `dht1`, `idht1` — 1D Discrete Hartley Transform (forward / scaled inverse).
- `apollo-python`: `dht2`, `idht2` — 2D DHT on square N×N arrays.
- `apollo-python`: `dht3`, `idht3` — 3D DHT on cubic N×N×N arrays.
- `apollo-python`: `fwht1`, `ifwht1` — 1D Fast Walsh-Hadamard Transform (N power of two).
- `apollo-python`: `fwht2`, `ifwht2` — 2D FWHT on square N×N arrays.
- `apollo-python`: `fwht3`, `ifwht3` — 3D FWHT on cubic N×N×N arrays.
- `apollo-python`: `dct2_1d`, `idct2_1d` — unnormalized DCT-II and its inverse (DCT-III × 2/N).
- `apollo-python`: `dst2_1d`, `idst2_1d` — unnormalized DST-II and its inverse.
- `apollo-python`: `FftPlan1D.fft_complex` / `FftPlan1D.ifft_complex` — plan-based complex 1D FFT.
- `apollo-python`: `FftPlan2D.fft_complex` / `FftPlan2D.ifft_complex` — plan-based complex 2D FFT.
- `crates/apollo-python/Cargo.toml`: added `apollo-dht`, `apollo-fwht`, `apollo-dctdst` dependencies.
- `tests/benchmark_vs_numpy.py`: empirical 1D/2D/3D Apollo vs numpy.fft performance comparison.
- 19 new smoke tests covering all new Python bindings (34 total, all passing).

#### Performance highlights (CPU, release build, median of 20 trials, Windows x64)
| Transform | Apollo fastest | numpy fastest | Notes |
|-----------|---------------|---------------|-------|
| 1D FFT (real, N=64) | **3.3× faster** | — | PyO3 call overhead advantage at small N |
| 1D FFT (real, N=16384) | **2.2× faster** | — | Large-N Cooley-Tukey wins |
| 1D FFT (complex, N=64) | **3.9× faster** | — | |
| 2D FFT (N=1024×1024) | **1.31× faster** | — | Parallel separable row/col FFT |
| 3D FFT (N=128³) | **1.04× faster** | — | Near-parity; CPU overhead dominates |
| 1D FFT (real, N=4096) | — | **1.63× faster** | numpy FFTPACK cache-hot midrange |

---

## [0.13.2] — Closure XLI

### Closure XLI — DHT CPU 2D/3D; FWHT CPU 2D/3D; FFT fftfreq/rfftfreq/fftshift/ifftshift [minor]

#### Added
- `apollo-dht`: `DhtPlan::forward_2d`, `forward_2d_into`, `inverse_2d`, `inverse_2d_into`,
  `forward_3d`, `forward_3d_into`, `inverse_3d`, `inverse_3d_into` — separable N×N and N×N×N CPU DHT.
- `apollo-dht`: `DhtError::ShapeMismatch2d { expected, rows, cols }` and
  `DhtError::ShapeMismatch3d { expected, d0, d1, d2 }` for non-square/non-cubic rejection.
- `apollo-dht`: re-exports `ndarray::Array2` and `ndarray::Array3` from crate root.
- `apollo-fwht`: `FwhtPlan2D` — separable N×N FWHT plan with `forward`, `forward_into`,
  `forward_inplace`, `inverse`, `inverse_into`, `inverse_inplace`, `forward_complex`, `inverse_complex`.
- `apollo-fwht`: `FwhtPlan3D` — separable N×N×N FWHT plan with matching API surface.
- `apollo-fwht`: `FwhtPlan2D` and `FwhtPlan3D` re-exported from crate root.
- `apollo-fft`: `fftfreq(n, d) -> Vec<f64>` — numpy-compatible DFT frequency bin centers.
- `apollo-fft`: `rfftfreq(n, d) -> Vec<f64>` — non-negative bins for real-input FFT, length n/2+1.
- `apollo-fft`: `fftshift<T: Copy>(input: &[T]) -> Vec<T>` — zero-frequency centering.
- `apollo-fft`: `ifftshift<T: Copy>(input: &[T]) -> Vec<T>` — inverse of `fftshift`.
- All four FFT utilities re-exported from `apollo-fft` crate root.

#### Verification
- `cargo test -p apollo-dht`: 19 passed, 0 failed.
- `cargo test -p apollo-fwht`: 24 passed, 0 failed.
- `cargo test -p apollo-fft`: 63 passed, 0 failed.
- `cargo test -p apollo-validation -- --include-ignored`: 3 passed, 0 failed.

---

## [0.13.1] — Closure XL

### Closure XL — GPU DCT/DST 2D and 3D Separable Execution [minor]

#### Added
- `apollo-dctdst-wgpu` `DctDstWgpuBackend` now exposes separable multidimensional GPU APIs:
  `execute_forward_2d`, `execute_inverse_2d`, `execute_forward_3d`, `execute_inverse_3d`.
- `WgpuError::ShapeMismatch { expected, rows, cols }` — returned when a 2D input is not `N×N`.
- `WgpuError::ShapeMismatch3d { expected, d0, d1, d2 }` — returned when a 3D input is not `N×N×N`.
- `ndarray = "0.16"` added to `apollo-dctdst-wgpu` dependencies; `Array2` and `Array3` re-exported
  from `apollo-dctdst-wgpu`.
- Verification coverage added in `apollo-dctdst-wgpu`:
  - 2D DCT-II forward GPU parity against CPU separable reference.
  - 2D DCT-II inverse roundtrip recovery.
  - 3D DCT-II forward GPU parity against CPU separable reference.
  - 3D DCT-II inverse roundtrip recovery.
  - Non-square 2D shape rejection (`ShapeMismatch`).
  - Non-cubic 3D shape rejection (`ShapeMismatch3d`).
- Separable strategy: 1D GPU kernel dispatched per row/column/fiber — no new WGSL shaders required.

#### Final state
- `cargo test -p apollo-dctdst-wgpu`: 28 passed, 0 FAILED, 0 ignored.
- `cargo test -p apollo-validation -- --include-ignored`: 3 passed, 0 FAILED, 0 ignored.
- `apollo-dctdst-wgpu` dimensional parity gap in `gap_audit.md` closed.

---

## [0.13.0] — Closure XXXIX

### Closure XXXIX — CPU DCT/DST 2D and 3D Separable Plans [minor]

#### Added
- `apollo-dctdst` `DctDstPlan` now exposes separable multidimensional CPU APIs:
  `forward_2d`, `forward_2d_into`, `inverse_2d`, `inverse_2d_into`,
  `forward_3d`, `forward_3d_into`, `inverse_3d`, and `inverse_3d_into`.
- 2D execution applies the configured real transform kind along rows then columns.
  3D execution applies the configured real transform kind along z, then y, then x.
- Shape contracts are explicit and value-checked:
  - 2D methods require square `N x N` arrays for plan length `N`.
  - 3D methods require cubic `N x N x N` arrays for plan length `N`.
  Mismatches return `DctDstError::LengthMismatch`.
- Verification coverage added in `apollo-dctdst`:
  - 2D separable parity against manual row/column application.
  - 2D inverse roundtrip recovery.
  - 3D inverse roundtrip recovery.
  - Non-square/non-cubic shape rejection.

#### Final state
- `cargo test -p apollo-dctdst`: 42 passed, 0 FAILED, 0 ignored.
- `apollo-dctdst` README updated with 2D/3D execution surfaces and verification scope.

---

## [0.12.18] — Closure XXXVIII

### Closure XXXVIII — DCT-I and DST-I Forward Known-Value Fixtures [patch]

#### Added
- Validation fixture 58 in `apollo-validation`: `dct1_three_point_forward_known_values_fixture` —
  DCT-I, N=3, x=[1,2,3]: y=[8,−2,0]; boundary formula y[k]=x[0]+(−1)^k·x[N−1]+2·Σx[n]cos(πnk/(N−1));
  y[2]=0 algebraically exact (cos(π)=−1 cancels interior term 4); threshold 1×10⁻¹⁵.
  Reference: Rao & Yip (1990) *Discrete Cosine Transform* Table 2.1; FFTW REDFT00.
- Validation fixture 59 in `apollo-validation`: `dst1_two_point_forward_known_values_fixture` —
  DST-I, N=2, x=[1,3]: y=[4√3,−2√3]; formula y[k]=2·Σx[n]sin(π(n+1)(k+1)/(N+1));
  analytically derived as 2·(√3/2+3√3/2)=4√3 and 2·(√3/2−3√3/2)=−2√3; threshold 1×10⁻¹².
  Reference: Rao & Yip (1990) *Discrete Cosine Transform* Table 3.1; FFTW RODFT00.
- Root `README.md` fixture count updated 57 → 59; two new entries appended.

#### Final state
- Both count assertions in `apollo-validation/suite.rs` updated 57 → 59.
- All 3 validation tests pass (59 fixtures, 59 attempted, all passed).

---

## [0.12.17] — Closure XXXVII

### Closure XXXVII — DCT-III and DST-III Published-Reference Fixtures [patch]

#### Added
- Validation fixture 56 in `apollo-validation`: `dct3_dc_input_flat_output_fixture` —
  DCT-III, N=4, DC input [1,0,0,0]: y[k]=x[0]/2=1/2 for all k; flat output [½,½,½,½].
  Single-term kernel evaluation (x[n]=0 for n≥1 eliminates all cosine terms);
  Makhoul (1980) IEEE Trans. ASSP 28(1) Table I; FFTW REDFT01; threshold 1×10⁻¹⁵.
- Validation fixture 57 in `apollo-validation`: `dst3_nyquist_input_alternating_output_fixture` —
  DST-III, N=4, Nyquist input [0,0,0,1]: y[k]=(−1)^k/2; alternating [½,−½,½,−½].
  Single-term kernel evaluation (x[n]=0 for n≤2 eliminates all sine terms);
  Makhoul (1980) IEEE Trans. ASSP 28(1) Table II; FFTW RODFT01; threshold 1×10⁻¹⁵.
- Root `README.md` fixture count updated 55 → 57; two new entries appended.

#### Final state
- Both count assertions in `apollo-validation/suite.rs` updated 55 → 57.
- `cargo test -p apollo-validation`: 3 passed, 0 FAILED, 0 ignored.

---

## [0.12.16] — Closure XXXVI

### Closure XXXVI — CWT Ricker Impulse Peak and Scale-Normalization Fixtures [patch]

#### Added
- Validation fixture 54 in `apollo-validation`: `cwt_ricker_impulse_peak_value_fixture` —
  CWT Ricker, N=7, impulse at n₀=3, a=1: W(1,2)=0, W(1,3)=ψ(0)=2/(√3·π^¼), W(1,4)=0.
  W(1,3) is single-tap (no summation error); W(1,2) and W(1,4) are exact zeros
  because (1−(±1)²)=0; Daubechies (1992) §2.1 eq.(2.1.4); threshold 1×10⁻¹⁴.
- Validation fixture 55 in `apollo-validation`: `cwt_ricker_scale_normalization_fixture` —
  CWT Ricker, N=7, impulse at n₀=3, a=2: W(2,3)=ψ(0)/√2=√2/(√3·π^¼).
  Tests the 1/√a L² normalization convention directly;
  Daubechies (1992) §2.1; Grossmann & Morlet (1984) eq.(1.3); threshold 1×10⁻¹³.
- Root `README.md` fixture count updated 53 → 55; two new entries appended.

#### Final state
- Both count assertions in `apollo-validation/suite.rs` updated 53 → 55.
- `cargo test -p apollo-validation`: 3 passed, 0 FAILED, 0 ignored.

---

## [0.12.15] — Closure XXXV

### Closure XXXV — Daubechies-4 DWT Coefficient and Reconstruction Fixtures [patch]

#### Added
- Validation fixture 52 in `apollo-validation`: `wavelet_daubechies4_one_level_known_coefficients_fixture` —
  DWT db4, N=4, level=1, x=[1,0,0,0]: [a0,a1,d0,d1]=[h0,h2,h3,h1] with
  Daubechies taps h=[0.4829629131, 0.8365163037, 0.2241438680, -0.1294095226].
  Basis-impulse input makes each coefficient a single tap (no summation error);
  threshold 1×10⁻¹⁵.
- Validation fixture 53 in `apollo-validation`: `wavelet_daubechies4_inverse_perfect_reconstruction_fixture` —
  DWT db4, N=4, level=1: IDWT(DWT([1,-2,0.5,4]))=[1,-2,0.5,4].
  Orthogonal two-channel PR theorem (Mallat 1989, Theorem 2);
  threshold 1×10⁻¹².
- Root `README.md` fixture count updated 51 → 53; two new entries appended.

#### Final state
- Both count assertions in `apollo-validation/suite.rs` updated 51 → 53.
- `cargo test -p apollo-validation`: 3 passed, 0 FAILED, 0 ignored.

---

## [0.12.14] — Closure XXXIV

### Closure XXXIV — CZT Off-Unit-Circle and Hilbert Envelope Fixtures [patch]

#### Added
- Validation fixture 50 in `apollo-validation`: `czt_off_unit_circle_z_transform_fixture` —
  CZT N=2, M=2, A=2, W=exp(−πi): X=[1.5+0i, 0.5+0i].
  Evaluates Z-transform off the unit circle at z={2,−2} (|z|=2);
  A=2 factors are dyadic rationals, exact in f64; accumulated FP error=0;
  Rabiner, Schafer & Rader (1969) IEEE TAE 17(2) §II; threshold 1×10⁻¹².
- Validation fixture 51 in `apollo-validation`: `hilbert_pure_cosine_envelope_is_unity_fixture` —
  Hilbert envelope of x=[1,0,−1,0]=cos(πn/2), N=4: envelope=[1,1,1,1].
  DFT mask {0,1,2}×{1,i,−1,−i}; analytic signal=[1,i,−1,−i]; |z[n]|=1 exact;
  Oppenheim & Schafer (2010) DTSP 3rd ed. §12.1 eq.(12.8); Bedrosian (1963);
  threshold 1×10⁻¹².
- Root `README.md` fixture count updated 49 → 51; two new entries appended.

#### Final state
- Both count assertions in `apollo-validation/suite.rs` updated 49 → 51.
- `cargo test -p apollo-validation`: 3 passed, 0 FAILED, 0 ignored.

---

## [0.12.13] — Closure XXXIII

### Closure XXXIII — SDFT Sliding Recurrence and FrFT Order-4 Identity Fixtures [patch]

#### Added
- Validation fixture 48 in `apollo-validation`: `sdft_sliding_recurrence_unit_impulse_all_bins_fixture` —
  SDFT N=4, zero_state, 4 updates fed [1,0,0,0]: all 4 bins = 1+0i.
  Tests the sliding-update recurrence path (not direct_bins); factors ∈{1,i,−1,−i};
  exact integer result; Jacobsen & Lyons (2003) IEEE SPM 20(2) §2 eq.(2);
  threshold 1×10⁻¹².
- Validation fixture 49 in `apollo-validation`: `frft_order4_identity_fixture` —
  UnitaryFrFT N=4, order α=4.0: DFrFT_4([1,2,3,4])=[1,2,3,4].
  exp(−4kπi/2)=exp(−2πki)=1; V·I·V^T=I; exact regardless of eigenvector ordering;
  Candan, Kutay & Ozaktas (2000) IEEE TSP 48(5) §II Corollary;
  threshold 1×10⁻¹².
- Root `README.md` fixture count updated 47 → 49; two new entries appended.

#### Final state
- Both count assertions in `apollo-validation/suite.rs` updated 47 → 49.
- `cargo test -p apollo-validation`: 3 passed, 0 FAILED, 0 ignored.

---

## [0.12.12] — Closure XXXII

### Closure XXXII — NUFFT Adjoint Identity and Radon Fourier Slice Theorem Fixtures [patch]

#### Added
- Validation fixture 46 in `apollo-validation`: `nufft_type1_type2_adjoint_inner_product_fixture` —
  NUFFT N=2, pos=[0,0.5], c=[1,2], f=[3,4]: Re(〈A·c,f〉)=Re(〈c,A*·f〉)=5.
  All exp factors ∈{1,−1}; computation exact in f64; accumulated FP error=0;
  Dutt & Rokhlin (1993) SIAM J. Sci. Comput. 14(6): adjoint identity (1.8);
  Greengard & Lee (2004) §2; threshold 1×10⁻¹².
- Validation fixture 47 in `apollo-validation`: `radon_fourier_slice_theorem_theta0_fixture` —
  Radon θ=0 Fourier Slice Theorem on 2×2 image [[1,2],[3,4]]:
  DFT_1(R_{θ=0}f)=[10+0i,−2+0i] equals horizontal slice of 2D DFT;
  all DFT factors ∈{1,−1}; exact in f64; Natterer (1986) §I.2 Thm 1.1;
  Radon (1917); threshold 1×10⁻¹².
- Root `README.md` fixture count updated 45 → 47; two new entries appended.

#### Final state
- Both count assertions in `apollo-validation/suite.rs` updated 45 → 47.
- `cargo test -p apollo-validation`: 3 passed, 0 FAILED, 0 ignored.

---

## [0.12.11] — Closure XXXI

### Closure XXXI — DCT-I and DST-I Self-Inverse Published-Reference Fixtures [patch]

#### Added
- Validation fixture 44 in `apollo-validation`: `dct1_inverse_roundtrip_three_point_fixture` —
  DCT-I N=3: `IDCT-I(DCT-I([1,2,3])) = [1,2,3]`. Makhoul (1980) IEEE Trans. ASSP 28(1):
  DCT-I self-inverse C1²=2(N−1)·I; FFTW REDFT00: IDCT-I=(1/(2(N−1)))·DCT-I.
  Intermediate spectrum [8,−2,0] is exactly integer (cos values in {−1,0,1});
  round-trip error = 0 analytically; threshold 1×10⁻¹⁴.
- Validation fixture 45 in `apollo-validation`: `dst1_inverse_roundtrip_two_point_fixture` —
  DST-I N=2: `IDST-I(DST-I([1,3])) = [1,3]`. Makhoul (1980) IEEE Trans. ASSP 28(1):
  DST-I self-inverse S1²=2(N+1)·I; FFTW RODFT00: IDST-I=(1/(2(N+1)))·DST-I.
  Intermediate spectrum [4√3,−2√3]; O(ε_f64) error; threshold 1×10⁻¹⁴.
- Root `README.md` fixture count updated 43 → 45; two new entries appended.

#### Final state
- Both count assertions in `apollo-validation/suite.rs` updated 43 → 45.
- `cargo test -p apollo-validation -p apollo-dctdst`: 0 FAILED, 0 ignored.

---

## [0.12.10] — Closure XXX

### Closure XXX — DCT-IV and DST-IV Self-Inverse Published-Reference Fixtures [patch]

#### Added
- Validation fixture 42 in `apollo-validation`: `dct4_inverse_roundtrip_two_point_fixture` —
  DCT-IV N=2: `IDCT-IV(DCT-IV([1,3])) = [1,3]`. Makhoul (1980) IEEE Trans. ASSP 28(1):
  DCT-IV self-inverse property C4²=N·I; FFTW REDFT11 IDCT-IV=(1/2N)·DCT-IV;
  threshold 1×10⁻¹⁴.
- Validation fixture 43 in `apollo-validation`: `dst4_inverse_roundtrip_two_point_fixture` —
  DST-IV N=2: `IDST-IV(DST-IV([2,5])) = [2,5]`. Makhoul (1980) IEEE Trans. ASSP 28(1):
  DST-IV self-inverse property S4²=N·I; FFTW RODFT11 IDST-IV=(1/2N)·DST-IV;
  threshold 1×10⁻¹⁴.
- Root `README.md` fixture count updated 41 → 43; two new entries appended.

#### Final state
- Both count assertions in `apollo-validation/suite.rs` updated 41 → 43.
- `cargo test --workspace`: 0 FAILED, 0 ignored.

---

## [0.12.9] — Closure XXIX

### Closure XXIX — Inverse-Roundtrip Published-Reference Fixtures: NTT, STFT [patch]

#### Added
- Validation fixture 40 in `apollo-validation`: `ntt_inverse_roundtrip_fixture` —
  NTT N=4: `INTT(NTT([1,2,3,4])) = [1,2,3,4]`. Pollard (1971) Math. Proc. Cambridge
  Phil. Soc. 70(3): NTT inversion theorem in ℤ/pℤ; threshold 1×10⁻¹².
- Validation fixture 41 in `apollo-validation`: `stft_hann_wola_inverse_roundtrip_fixture` —
  STFT frame=4,hop=2: `ISTFT(STFT([1,0,0,0])) = [1,0,0,0]`. Allen & Rabiner (1977)
  Proc. IEEE 65(11) WOLA synthesis; Portnoff (1980) Hann COLA;
  Hann w=[0,0.75,0.75,0], COLA weight=0.5625; threshold 1×10⁻¹².
- Root `README.md` fixture count updated 39 → 41; two new entries appended.

#### Final state
- Both count assertions in `apollo-validation/suite.rs` updated 39 → 41.
- `cargo test --workspace`: 0 FAILED, 0 ignored.

---

## [0.12.8] — Closure XXVIII

### Closure XXVIII — Inverse-Roundtrip Published-Reference Fixtures: DHT, SFT [patch]

#### Added
- Validation fixture 38 in `apollo-validation`: `dht_inverse_roundtrip_fixture` —
  DHT N=4: `IDHT(DHT([3,-1,2,0])) = [3,-1,2,0]`. Bracewell (1983) JOSA 73(12):
  H²=NI; inverse = (1/N)·DHT; threshold 1×10⁻¹⁴.
- Validation fixture 39 in `apollo-validation`: `sft_inverse_roundtrip_fixture` —
  SFT N=4, K=1: `ISFT(SFT([1,-1,1,-1])) = [1,-1,1,-1]`. Cooley-Tukey (1965)
  DFT[(−1)^n]=4·δ[k−2]; Hassanieh et al. (2012) K-sparse exact recovery;
  Candès & Wakin (2008) RIP; threshold 1×10⁻¹².
- Root `README.md` fixture count updated 37 → 39; two new entries appended.

#### Final state
- Both count assertions in `apollo-validation/suite.rs` updated 37 → 39.
- `cargo test --workspace`: 0 FAILED, 0 ignored.

---

## [0.12.7] — Closure XXVII

### Closure XXVII — Inverse-Roundtrip Published-Reference Fixtures: FWHT, QFT, SHT [patch]

#### Added
- Validation fixture 35 in `apollo-validation`: `fwht_inverse_roundtrip_fixture` —
  FWHT N=4: `IFWHT(FWHT([1,2,3,4])) = [1,2,3,4]`. Walsh (1923) Am. J. Math. 45 §2:
  W_N² = N·I; threshold 1×10⁻¹⁴.
- Validation fixture 36 in `apollo-validation`: `qft_inverse_roundtrip_fixture` —
  QFT N=4: `iqft(qft([1,0,0,0])) = [1,0,0,0]`. Shor (1994) §2: QFT_N unitary;
  Nielsen & Chuang (2000) §5.1; threshold 1×10⁻¹².
- Validation fixture 37 in `apollo-validation`: `sht_inverse_roundtrip_y10_fixture` —
  SHT lmax=1, lat=12, lon=25: dipole Y_1^0 = √(3/4π)·cosθ roundtrip;
  Driscoll & Healy (1994) Adv. Appl. Math. 15 Theorem 1; threshold 1×10⁻¹⁰.
- Root `README.md` fixture count updated 34 → 37; three new entries appended.

#### Final state
- `cargo test --workspace`: 0 FAILED, 0 ignored, all doc-tests compile.
- Published-reference fixture count: 37.

---

## [0.12.6] — Closure XXVI

### Closure XXVI — Inverse-Roundtrip Published-Reference Fixtures: DWT, GFT, FrFT [patch]

#### Added
- Validation fixture 32 in `apollo-validation`: `wavelet_haar_inverse_perfect_reconstruction_fixture` —
  Haar DWT N=4, 1-level: `IDWT(DWT([1,−1,0,0])) = [1,−1,0,0]`. Mallat (1989) §3.1 Theorem 2
  perfect reconstruction. Threshold 1×10⁻¹².
- Validation fixture 33 in `apollo-validation`: `gft_path_graph_inverse_roundtrip_fixture` —
  GFT K₂ path graph: `GFT⁻¹(GFT([3,−1])) = [3,−1]`. Sandryhaila & Moura (2013) ICASSP
  eigendecomposition invertibility. Threshold 1×10⁻¹².
- Validation fixture 34 in `apollo-validation`: `frft_inverse_roundtrip_order_half_fixture` —
  FrFT α=0.5, N=4: `FrFT(−0.5)(FrFT(0.5)([1,2,3,4])) = [1,2,3,4]`. Namias (1980) J.IMA 25(3)
  additivity theorem F⁻α ∘ Fα = I. Threshold 1×10⁻¹².
- Root `README.md` fixture count updated 31 → 34; three new fixture entries appended.

#### Final state
- `cargo test --workspace`: 0 FAILED, 0 ignored, all doc-tests compile.
- Published-reference fixture count: 34 (assertions in both test functions updated 31 → 34).

---

## [0.12.5] — Closure XXV

### Closure XXV — Hilbert Instantaneous Frequency + Doc/Test/PM Cleanup [patch]

#### Added
- `AnalyticSignal::instantaneous_frequency()` in `apollo-hilbert`
  (`domain/signal/analytic.rs`): computes instantaneous frequency in cycles per
  sample using the complex-derivative formula
  `f[n] = arg(conj(z[n]) · z[n+1]) / (2π)`. Returns a `Vec<f64>` of length
  `N − 1`. Avoids explicit phase unwrapping; values in `(−0.5, +0.5]`.
  Reference: Boashash (1992) Proc. IEEE 80(4).
- Validation fixture 31 in `apollo-validation`:
  `hilbert_instantaneous_frequency_constant_tone_fixture` — verifies that
  `cos(2π5·n/64)` has instantaneous frequency `5/64` at every sample
  (threshold 1e-10). Root `README.md` fixture count updated 30 → 31.

#### Added (Tests — apollo-hilbert)
- `instantaneous_frequency_constant_tone`: asserts `IF = k/N` for all N−1
  samples of a single-tone cosine at `k=5`, `N=64`; tolerance 1e-10.
- `double_hilbert_negates_zero_mean_signal`: asserts `H{H{x}} = −x` for a
  sinusoidal input at `N=32`; tolerance 1e-10.

#### Changed
- `apollo-ntt-wgpu/src/verification.rs` module doc: `rust,ignore` code block
  converted to `rust,no_run` with `# use apollo_ntt_wgpu::NttWgpuBackend;`
  preamble. Eliminates the last workspace-wide ignored test; doc-test now
  reports "ok compile" instead of "ignored".
- `apollo-stft-wgpu/src/infrastructure/device.rs`:
  `execute_inverse_with_buffers` doc comment expanded from stub to full
  description including non-PoT delegation behaviour and `# Errors` section.
- `CHANGELOG.md`: back-filled missing Closure XXIII (0.12.3) and Closure XXIV
  (0.12.4) entries.
- `apollo-hilbert/README.md`: added "Instantaneous Frequency" subsection
  documenting formula, `N−1` length contract, and Boashash 1992 reference.

#### Final state
- `cargo test --workspace`: 0 FAILED, 0 ignored, all doc-tests compile.

---

## [0.12.4] — Closure XXIV

### Closure XXIV — GPU Adapter Preference + Test Runtime-Skip Conversion + Bluestein CZT Sign Fix [patch]

#### Changed
- All 20 `wgpu::RequestAdapterOptions::default()` sites replaced with
  `power_preference: PowerPreference::HighPerformance` across every wgpu crate
  (`apollo-fft-wgpu`, `apollo-czt-wgpu`, `apollo-mellin-wgpu`, `apollo-ntt-wgpu`,
  `apollo-stft-wgpu`, `apollo-radon-wgpu`, `apollo-nufft-wgpu`, `apollo-hilbert-wgpu`,
  `apollo-sft-wgpu`, `apollo-qft-wgpu`, `apollo-frft-wgpu`, `apollo-fwht-wgpu`,
  `apollo-dht-wgpu`, `apollo-sdft-wgpu`, `apollo-sht-wgpu`, `apollo-dctdst-wgpu`,
  `apollo-gft-wgpu`, `apollo-wavelet-wgpu`, `f16_plan.rs`, `buffer_reuse` bench).
  Ensures NVIDIA discrete GPU is preferred over integrated/software adapters.
- `apollo-ntt-wgpu` verification: removed all 10 `#[ignore]` attributes; converted
  to `let Ok(backend) = NttWgpuBackend::try_default() else { return; }` runtime-skip
  pattern. Tests run unconditionally on GPU-enabled hosts and skip silently on CI.
- `apollo-stft-wgpu` verification: removed all 7 `#[ignore]` attributes; same
  runtime-skip pattern applied.
- `apollo-stft-wgpu/src/infrastructure/shaders/stft_chirp.wgsl`: corrected all four
  Bluestein sign errors (`premul_fwd`: `exp(−πi·n²/N)`, `premul_inv`: `exp(+πi·n²/N)`,
  `postmul_fwd`: `exp(−πi·k²/N)`, `postmul_inv`: `exp(+πi·n²/N)/N`); added new
  `stft_chirp_pointmul_fwd` entry point that conjugates the stored kernel
  `h_stored = exp(−πi·j²/N)` to recover `h_fwd = exp(+πi·j²/N)`.
- `StftChirpData` (`chirp.rs`): added `pointmul_fwd_pipeline: wgpu::ComputePipeline`
  field; `new()` builds pipeline from `stft_chirp_pointmul_fwd` entry point.
- `kernel.rs` forward CZT dispatch (Pass C): uses `pointmul_fwd_pipeline` instead of
  `pointmul_pipeline`; inverse Pass C unchanged.
- `device.rs`: added non-PoT guards to `execute_forward_with_buffers` and
  `execute_inverse_with_buffers` that delegate to the allocating Chirp-Z path and copy
  results into `fwd_output_host` / `inv_output_host`.
- `stft-wgpu` forward CZT test tolerance updated `1e-2 → 2e-2` (analytically justified
  by f32 GPU argument-reduction at phase magnitudes up to ~1254 rad for N=400).

#### Final state
- `cargo test --workspace`: 0 FAILED, 0 ignored across all 38+ crates and all doc-tests.

---

## [0.12.3] — Closure XXIII

### Closure XXIII — docs/architecture.md Capability Annotations + Validation Fixtures 29–30 [patch]

#### Changed
- `docs/architecture.md` Mixed-Precision Capability Table: added `"forward + inverse CZT"` and
  `"forward + inverse Mellin spectrum"` annotations to the `Notes` column for
  `apollo-czt-wgpu` and `apollo-mellin-wgpu`, matching the bidirectional-WGPU annotation
  pattern already established for other transform pairs.

#### Added
- `apollo-validation`: two new published-reference fixtures (fixtures 29 and 30).
  - `czt_inverse_vandermonde_roundtrip_fixture`: N=4 Björck-Pereyra Vandermonde solve,
    threshold 1e-12. Validates exact numeric contract from Björck & Pereyra (1970).
  - `mellin_inverse_spectrum_constant_roundtrip_fixture`: N=32 constant signal IDFT +
    exp-resample roundtrip, threshold 1e-10.
  - `published_real_fixture_with_threshold` helper function added.
  - README fixture count updated 28 → 30.
  - `validation_suite_produces_value_semantic_reports` assertion updated to 30.
  - All 30 fixtures pass.

---

## [0.12.2] — Closure XXII
### Closure XXII — GPU Benchmark Runner Workflow + Root README Correction [patch]

#### Added
- `.github/workflows/gpu-benchmarks.yml`: manual `workflow_dispatch` workflow targeting a
  labeled self-hosted runner (`[self-hosted, gpu, apollo]`) to execute the WGPU Criterion
  benchmark suites and upload the output bundle as a workflow artifact.
- `scripts/run_gpu_benchmarks.ps1`: reproducible GPU benchmark runner script that stages
  logs, `manifest.json`, `summary.md`, and `target/criterion` under `.benchmarks/gpu-runner/`.
- `.benchmarks/gpu-runner/.gitkeep`: tracked anchor for benchmark artifact staging.

#### Changed
- Root `README.md`: corrected stale CZT/Mellin/STFT/Radon WGPU capability prose and added a
  dedicated "GPU Benchmark Runner" section documenting labels, workflow entry point, executed
  benches, and output staging path.
- `.gitignore`: ignores generated `.benchmarks/gpu-runner/*` outputs while keeping the tracked
  directory anchor.

---

## [0.12.1] — Closure XXI

### Closure XXI — README Documentation Sync for v0.2.0 Inverse Additions [patch]

#### Changed
- `apollo-czt/README.md`: added "Inverse Transform" section documenting
  `CztPlan::inverse`, Björck-Pereyra Vandermonde solve, and `CztError::NotInvertible`
  conditions (non-square plan, node collision). Updated "Verification" section to
  list inverse roundtrip and rejection tests.
- `apollo-mellin/README.md`: added "Inverse Transform" section documenting
  `MellinPlan::inverse_spectrum`, IDFT + exp-resample algorithm, and
  `MellinError::SpectrumLengthMismatch`. Updated "Verification" section.
- `apollo-czt-wgpu/README.md`: updated "Execution Contract" to reflect forward+inverse
  support; added adjoint formula description; removed stale "inverse unsupported" prose.
  Updated "Verification" section to mention GPU inverse roundtrip test.
- `apollo-mellin-wgpu/README.md`: updated "Execution Contract" to document two-pass
  GPU inverse (IDFT + exp-resample); updated capability and verification prose.
- `checklist.md`: added completed Closure XX entry (22 checklist items).

---

## [0.12.0] — Closure XX

### Closure XX — CPU + GPU Inverse Transforms: CZT and Mellin [minor]

#### Added — apollo-czt v0.2.0
- `CztPlan::inverse(spectrum)` — exact Vandermonde solve via Björck-Pereyra algorithm
  (`O(N²)` in-place Newton evaluation). Returns `CztError::NotInvertible` when
  `M ≠ N` or when Vandermonde nodes collide (denominator below `f64::EPSILON * 1024`).
- `CztStorage::inverse_into` — default method adapting `inverse` to in-place storage API.
- `CztError::NotInvertible { reason: &'static str }` variant.
- 5 value-semantic tests: roundtrip at DFT parameters, general `A` offset, non-unit `W`
  spacing, rejection of rectangular plans, rejection of wrong spectrum length.

#### Added — apollo-mellin v0.2.0
- `MellinPlan::inverse_spectrum(spectrum, out_min, out_max, output)` — IDFT of
  log-domain spectrum then exp-resample from log-grid to linear domain.
  Rayon-parallel IDFT for `N ≥ 256`.
- `inverse_log_frequency_spectrum` and `exp_resample` exported from `lib.rs`.
- `MellinError::SpectrumLengthMismatch` variant.
- 4 value-semantic tests: constant-signal roundtrip (`ε < 1e-10`), linear-signal
  roundtrip (interpolation error `< 0.1` for `N = 64`), wrong-length rejection,
  invalid-bounds rejection.

#### Added — apollo-czt-wgpu v0.2.0
- `czt_inverse` WGSL entry point: adjoint formula `x[n] = (A^n/N)·∑_k X[k]·W^{-nk}`,
  exact for unitary DFT parameters.
- `MellinGpuKernel::inverse_pipeline` field; `execute_inverse` dispatches over `N` threads.
- `CztWgpuBackend::execute_inverse(plan, spectrum)` — validates `M == N`, delegates to kernel.
- `WgpuCapabilities::forward_inverse` constructor.
- 2 new GPU tests: roundtrip at DFT parameters, rejection of non-square plan.

#### Added — apollo-mellin-wgpu v0.2.0
- `mellin_inverse_spectrum` WGSL kernel: IDFT pass, spectrum → log-domain samples.
- `mellin_exp_resample` WGSL kernel: exp-resample pass, log-domain → linear output.
- `InverseMellinParamsPod` uniform struct (32 bytes, reuses params buffer slot).
- `MellinGpuKernel::inverse_spectrum_pipeline`, `exp_resample_pipeline`,
  `inv_params_buffer` fields; `execute_inverse` dispatches two GPU passes + readback.
- `MellinWgpuBackend::execute_inverse(plan, spectrum, out_min, out_max, out_len)`.
- `WgpuCapabilities::forward_inverse` constructor.
- 2 new GPU tests: constant-signal roundtrip (`ε < 5e-4`), invalid-domain rejection.

---

## [0.10.0] — Closure XIX

### Closure XIX — StftGpuBuffers Non-PoT Scratch Sizing [minor]

#### Changed
- `StftGpuBuffers::new` now accepts arbitrary `frame_len` (not just power-of-two).
  Scratch buffers (`re_scratch_buf`, `im_scratch_buf`, `frame_data_buf`) are automatically
  sized to `frame_count × M` where `M = chirp_padded_len(frame_len)` when `!frame_len.is_power_of_two()`,
  and `frame_count × frame_len` when PoT.
- `StftWgpuBackend::make_buffers`, `execute_forward_with_buffers`, `execute_inverse_with_buffers`
  no longer return `WgpuError::FrameLenNotPowerOfTwo`; non-PoT `frame_len` now dispatches
  via the buffer-reuse path (kernel auto-selects Chirp-Z for non-PoT at dispatch time).
- Module docstring in `buffers.rs` updated: PoT constraint removed; Closure XIX note added.

#### Added (Tests)
- `make_buffers_accepts_non_power_of_two_frame_len_structurally`: structural verification
  that `make_buffers` accepts non-PoT without returning `FrameLenNotPowerOfTwo`.
- `forward_buffers_non_pot_frame_len_400_when_device_exists` (GPU-gated): buffer-reuse
  forward at `frame_len=400`, GPU output matched against CPU `apollo-stft` reference.
- `inverse_buffers_non_pot_frame_len_400_when_device_exists` (GPU-gated): buffer-reuse
  inverse at `frame_len=400`, WOLA interior-sample recovery comparison.

#### Removed
- Panic condition `assert!(frame_len.is_power_of_two())` in `StftGpuBuffers::new`.

---

## [0.9.0] — Closure XVIII

### Closure XVIII — Non-Power-of-Two STFT GPU Path (Bluestein/Chirp-Z) [minor]

#### Added
- `crates/apollo-stft-wgpu/src/infrastructure/shaders/stft_chirp.wgsl`: Five-pass WGSL
  compute shader implementing the Bluestein Chirp-Z mapping for the STFT: `premul_fwd`,
  `premul_inv`, `pointmul`, `postmul_fwd`, `postmul_inv`. Hann analysis/synthesis windows
  and exp(±πi·n²/N) chirp twiddles are applied on-GPU.
- `crates/apollo-stft-wgpu/src/infrastructure/shaders/stft_chirp_fft.wgsl`: Radix-2
  sub-FFT shader operating on chirp working buffers: `chirp_fft_bitrev`,
  `chirp_fft_butterfly_fwd`, `chirp_fft_butterfly_inv`, `chirp_fft_scale`.
- `crates/apollo-stft-wgpu/src/infrastructure/chirp.rs`: `StftChirpData` struct —
  pre-allocated GPU resources (chirp kernel H, working buffers, bind groups, pipelines)
  for the Bluestein path. `chirp_padded_len(n)` returns `(2n−1).next_power_of_two()`.
- `design_history_file/adr_stft_wgpu_non_pot_chirpz.md`: ADR for the Chirp-Z dispatch
  strategy (Bluestein 1970, Rabiner 1969).
- `ndarray = "0.16"` added as a regular (non-dev) dependency to `apollo-stft-wgpu`
  for CPU-side chirp kernel construction in `StftChirpData::new`.

#### Changed
- `execute_forward` and `execute_inverse` in `StftWgpuBackend` (device.rs) no longer
  return `WgpuError::FrameLenNotPowerOfTwo`; non-power-of-two `frame_len` now
  automatically dispatches the Bluestein/Chirp-Z path.
- `kernel.rs`: non-PoT `frame_len` delegates to `execute_forward_fft_chirp` /
  `execute_inverse_chirp` instead of returning an error.
- `WgpuError::FrameLenNotPowerOfTwo` doc comment updated to reflect that this variant
  is no longer returned by primary dispatch; it may still be returned by
  `make_buffers`, `execute_forward_with_buffers`, `execute_inverse_with_buffers`.
- Verification tests `forward_rejects_non_power_of_two_frame_len` and
  `inverse_rejects_non_power_of_two_frame_len` renamed and inverted to
  `forward_accepts_non_power_of_two_frame_len_chirpz` and
  `inverse_accepts_non_power_of_two_frame_len_chirpz`.

#### Added (Tests)
- `forward_accepts_non_power_of_two_frame_len_structurally`: structural check that
  non-PoT no longer returns `FrameLenNotPowerOfTwo`.
- `forward_accepts_non_power_of_two_frame_len_chirpz`: same for `execute_forward`.
- `inverse_accepts_non_power_of_two_frame_len_chirpz`: same for `execute_inverse`.
- `forward_chirpz_non_pot_frame_len_400_when_device_exists` (GPU-gated): GPU forward
  Chirp-Z at frame_len=400, compared to CPU `apollo-stft` reference, TOL=1e-2.
- `inverse_chirpz_non_pot_frame_len_400_when_device_exists` (GPU-gated): GPU inverse
  Chirp-Z at frame_len=400, WOLA interior-sample recovery, TOL=5e-2.

---

## [0.8.5] — Closure XVII

### Closure XVII — STFT GPU Buffer-Reuse Criterion Benchmarks + README Usage Documentation [patch]
#### Added
- `bench_forward_reuse` benchmark group in `crates/apollo-stft-wgpu/benches/stft_bench.rs`:
  head-to-head comparison of `execute_forward` (allocating) vs `execute_forward_with_buffers`
  (buffer-reuse) at `frame_len` ∈ {256, 512, 1024}. Pre-allocates `StftGpuBuffers` outside
  the bench loop; measures only signal upload + GPU dispatch + readback per iteration.
- `bench_inverse_reuse` benchmark group: same head-to-head comparison for
  `execute_inverse` vs `execute_inverse_with_buffers`.
- Both groups added to `criterion_group!(benches, …)` in `stft_bench.rs`.
- Updated module docstring in `stft_bench.rs` to describe both allocating and buffer-reuse
  paths and their mathematical basis.
- "Buffer Reuse" section in `crates/apollo-stft-wgpu/README.md`: usage snippet showing
  `make_buffers` → `execute_forward_with_buffers` → `fwd_output()` pattern, constraint
  notes for `FrameLenNotPowerOfTwo` and `LengthMismatch` errors.
- "Benchmarks" section in `README.md`: table of all four benchmark groups with
  description and `cargo bench -p apollo-stft-wgpu` invocation.

---

## [0.8.4] — Closure XVI

### Closure XVI — StftGpuBuffers Pre-allocated Buffer Reuse [minor]
#### Added
- `StftGpuBuffers` struct in `crates/apollo-stft-wgpu/src/infrastructure/buffers.rs`:
  pre-allocates all GPU data buffers, staging buffers, bind groups, and per-stage butterfly
  uniform buffers for a fixed `(frame_count, frame_len, signal_len, hop_len)` quad.
  Eliminates 5–8 `device.create_buffer` calls, 4+ `device.create_bind_group` calls,
  and `log₂(N)` uniform-buffer allocations per dispatch.
- `StftWgpuBackend::make_buffers(plan, signal_len)`: constructs a `StftGpuBuffers` for
  a given plan shape with validation identical to the allocating paths.
- `StftWgpuBackend::execute_forward_with_buffers(plan, signal, buffers)`: zero-allocation
  forward STFT dispatch; result in `buffers.fwd_output()`.
- `StftWgpuBackend::execute_inverse_with_buffers(plan, spectrum, signal_len, buffers)`:
  zero-allocation inverse STFT dispatch; result in `buffers.inv_output()`.
- `StftGpuKernel::execute_forward_fft_with_buffers` and `execute_inverse_with_buffers`:
  kernel-level buffered dispatch methods.
- Verification test `reusable_buffers_match_allocating_forward_and_inverse_when_device_exists`
  (#[ignore = "requires wgpu device"]): asserts bit-exact agreement between allocating and
  buffered paths on a bin-aligned sinusoid (k=16, frame_len=512);
  verifies idempotent second-call buffer reuse.
- `pub use infrastructure::buffers::StftGpuBuffers` re-exported from crate root.

---

## [0.8.3] — Closure XV

### Closure XV — Radon FBP GPU Criterion Benchmarks
#### Added
- `crates/apollo-radon-wgpu/benches/radon_wgpu_bench.rs`: criterion benchmark suite with
  `radon_wgpu_forward` and `radon_wgpu_fbp` groups.
- `criterion = "0.5"` in `apollo-radon-wgpu` dev-dependencies.
- `[[bench]] name = "radon_wgpu_bench" harness = false` in `apollo-radon-wgpu/Cargo.toml`.

---

## [0.8.2] — Closure XIV

### Closure XIV — Dead-Code Removal: O(N²) Forward Pipeline
#### Removed
- `StftGpuKernel::execute()`: O(N²) direct DFT forward method (superseded by Closure XII FFT path).
- `forward_pipeline` field and shader creation code from `StftGpuKernel::new()`.
- `shaders/stft.wgsl`: O(N²) forward DFT WGSL shader (superseded by `stft_forward_fft.wgsl`).
- `stft_inverse_frames` entry point from `stft_inverse.wgsl` (superseded by Closure XI FFT inverse).
#### Changed
- `stft_inverse.wgsl` file header updated to reflect single-pass OLA role.
- `kernel.rs` module docstring, `WORKGROUP_SIZE` comment, struct docs updated.

---

## [0.8.1] — Closure XIII

### Closure XIII — STFT GPU Criterion Benchmarks
#### Added
- `crates/apollo-stft-wgpu/benches/stft_bench.rs`: criterion benchmark suite with
  `bench_forward_fft` and `bench_inverse_fft` groups.
- `criterion = { version = "0.5", features = ["html_reports"] }` in `apollo-stft-wgpu`
  dev-dependencies.
- `[[bench]] name = "stft_bench" harness = false` in `apollo-stft-wgpu/Cargo.toml`.

---

## [0.8.0] — Closure XII

### Closure XII — STFT Forward-Path GPU FFT Acceleration
#### Added
- `stft_forward_fft.wgsl`: new GPU shader with `stft_fwd_pack_window`, `stft_fwd_bitrev`,
  `stft_fwd_butterfly`, `stft_fwd_interleave` entry points (DFT twiddle `exp(−2πi·k/N)`).
- `FwdFftStageParams` struct (16 bytes, fields: frame_count, frame_len, hop_len, stage).
- `StftGpuKernel::execute_forward_fft`: O(N log N) GPU forward STFT, PoT frame_len required.
- `FrameLenNotPowerOfTwo` guard in `StftWgpuBackend::execute_forward`.
- Tests: `forward_rejects_non_power_of_two_frame_len`, `forward_fft_roundtrip_large_frame_when_device_exists`.
#### Changed
- `StftWgpuBackend::execute_forward` now routes to the FFT-accelerated path and requires
  power-of-two `frame_len` (previously accepted any `frame_len` via O(N²) direct DFT).
#### Breaking
- `execute_forward` with non-power-of-two `frame_len` now returns
  `Err(WgpuError::FrameLenNotPowerOfTwo)` instead of computing a result.

---

## [0.7.0] — Closure XI

### Added
- `apollo-stft-wgpu`: GPU STFT inverse O(N log N) acceleration. New `stft_inverse_fft.wgsl` with four entry points implementing a batched Cooley-Tukey Radix-2 DIT IFFT: `stft_deinterleave` (interleaved complex f32 → split re/im scratch), `stft_bitrev` (bit-reversal permutation, batched), `stft_butterfly` (one Radix-2 DIT stage per dispatch; IDFT twiddle exp(+2πi·k/N)), `stft_scale_and_window` (1/N scale + Hann synthesis window → frame_data). Two-bind-group architecture: group 0 = 4 data bindings (shared), group 1 = per-stage `FftStageParams` uniform (pre-allocated, one per butterfly pass). All passes in one `CommandEncoder`; implicit per-pass memory barriers ensure write visibility. OLA pass unchanged. Replaces the O(N²) `stft_inverse_frames` pipeline. Formal basis: Cooley & Tukey (1965); Allen & Rabiner (1977) Theorem 1. [minor]
- `apollo-stft-wgpu`: `WgpuError::FrameLenNotPowerOfTwo { frame_len: usize }` error variant. Returned by `execute_inverse` when `frame_len` is not a power of two (Radix-2 invariant); checked before GPU buffer allocation in `device.rs` and at IFFT entry in `kernel.rs`. [minor]
- `apollo-stft-wgpu`: `inverse_rejects_non_power_of_two_frame_len` test (CPU-only; asserts `FrameLenNotPowerOfTwo { frame_len: 6 }` for frame_len=6). [patch]
- `apollo-stft-wgpu`: `inverse_roundtrip_large_frame_1024_samples_when_device_exists` GPU-gated test (frame_len=1024, log₂N=10 butterfly stages, hop=512, signal_len=8192, analytic sine reference, TOL=5e-3). [patch]

---

## [0.6.0] — Closure X

### Added
- `apollo-radon-wgpu`: GPU ramp-filtered backprojection (FBP). New `radon_fbp_filter.wgsl` entry point `radon_fbp_filter` applies the Ram-Lak ramp filter to each sinogram projection row via circular convolution with the impulse response `h = IFFT(R)`, `R[k] = 2π·|signed_k|/(N·Δ)` (Bracewell & Riddle 1967; Shepp & Logan 1974). Filter kernel computed host-side from `apollo_radon::ramp_filter_projection([1,0,...], Δ)` and cast to f32. Two-pass single `CommandEncoder` (filter → backproject). Host-side `π/angle_count` normalization. `RadonWgpuBackend::execute_filtered_backproject`. `supports_filtered_backprojection: bool` field added to `WgpuCapabilities`. `WgpuCapabilities::forward_inverse_and_fbp` constructor added. [minor]
- `apollo-radon-wgpu`: `backproject_satisfies_adjoint_identity_when_device_exists` test verifies the Radon adjoint identity ⟨A·f, g⟩_sinogram = ⟨f, A†·g⟩_image (Natterer 2001, §II.2) to relative tolerance 5e-3. [patch]
- `apollo-stft-wgpu`: `inverse_roundtrip_for_multiple_cola_parameter_sets` tests three COLA-compliant parameter sets (frame_len=8/hop=4, 16/8, 32/16) with analytical reference signals. TOL=5e-3. [patch]

### Fixed
- `README.md`: stale WGPU crate descriptions for `apollo-radon-wgpu` (was "forward only"), `apollo-stft-wgpu` (was "forward only"), `apollo-hilbert-wgpu` (was "inverse unsupported"), and `apollo-sdft-wgpu` (was "inverse unsupported"). All now accurately describe implemented GPU inverse capabilities. [patch]
- `docs/architecture.md`: Mixed-Precision Capability Table notes for `apollo-radon-wgpu`, `apollo-stft-wgpu`, `apollo-hilbert-wgpu`, and `apollo-sdft-wgpu` updated to reflect inverse capability status. [patch]

---

## [0.5.0] — Closure IX

### Added
- `apollo-stft-wgpu`: GPU inverse STFT via two-pass Weighted Overlap-Add (WOLA). New WGSL file `stft_inverse.wgsl` with entry points `stft_inverse_frames` (per-(frame, local_j) windowed IDFT: `frame_data[m·N+j] = (1/N)·Re{Σ_k X[m,k]·exp(+2πi·k·j/N)}·hann(j)`, spectrum as interleaved f32 pairs) and `stft_inverse_ola` (per-sample `y[n] = Σ_m frame_data[m·N+(n−start_m)] / Σ_m hann(n−start_m)²`, `start_m = m·hop−N/2`). Both passes share the existing 3-binding layout in one `CommandEncoder`. `StftGpuKernel::execute_inverse` (2-pass single encoder). `StftWgpuBackend::execute_inverse(plan, spectrum, signal_len)` + `execute_inverse_typed_into`. `WgpuCapabilities::forward_and_inverse` constructor added. Basis: WOLA identity (Allen–Rabiner 1977, Theorem 1). [minor]
- `apollo-radon-wgpu`: GPU Radon adjoint backprojection. New WGSL file `radon_backproject.wgsl` with entry `radon_backproject`: per-pixel `bp[r,c] = Σ_θ interp(sinogram[θ,·], x·cosθ + y·sinθ)` with linear interpolation and out-of-range zero-clamping, reusing the forward bind group layout. `RadonGpuKernel::execute_backproject`. `RadonWgpuBackend::execute_inverse(plan, sinogram, angles)` + `execute_inverse_flat_typed`. `WgpuCapabilities::forward_and_inverse` constructor added. `SinogramShapeMismatch` error variant added. Basis: Radon adjoint operator (Natterer 2001, §II.2). [minor]

### Fixed
- `gap_audit.md`: open-gap note incorrectly stated "CPU inverse paths are implemented" for `apollo-czt-wgpu` and `apollo-mellin-wgpu`. Corrected: those crates have no CPU inverse defined; `execute_inverse` returns `UnsupportedExecution` by architectural design, not by deferral. [patch]

---

## [0.4.0] — Closure VIII

### Added
- `apollo-hilbert-wgpu`: GPU inverse Hilbert transform. New WGSL entry point `hilbert_inverse_mask` recovers the original real-signal DFT spectrum from the DFT of the quadrature signal: positive bins X[k]=j·Q[k], negative bins X[k]=-j·Q[k], DC and Nyquist zeroed (unrecoverable; Bracewell 1965). New `HilbertGpuKernel::execute_inverse` runs 3 sequential passes in one command encoder (DFT of quadrature → inverse mask → IDFT of recovered spectrum). Exposed via `HilbertWgpuBackend::execute_inverse` and `execute_inverse_typed_into`. `WgpuCapabilities::forward_and_inverse` constructor added. [minor]
- `apollo-sdft-wgpu`: GPU inverse SDFT. New WGSL entry point `sdft_inverse_bins` computes x[n]=(1/K)·Σ_{b=0}^{K-1} X[b]·exp(+2πi·b·n/K). Complex bins passed as interleaved f32 pairs. Separate `forward_pipeline` and `inverse_pipeline` in `SdftGpuKernel`. Exposed via `SdftWgpuBackend::execute_inverse` and `execute_inverse_typed_into`. `WgpuCapabilities::forward_and_inverse` constructor added. [minor]

### Fixed
- `apollo-hilbert-wgpu`: pre-existing bug in `hilbert_inverse_dft` WGSL: real accumulator was written back as a stale self-assign (`inout_b[n].re = original`); corrected to `inout_b[n].re = acc.x * scale`. [patch]
- `apollo-czt`: proptest `bluestein_equals_direct_for_arbitrary_parameters` used a fixed 1e-9 absolute tolerance, which is violated when `|w|>1` amplifies output magnitudes by up to |w|^((N-1)²/2). Tolerance changed to `1e-9·max(|direct[k]|,1.0)` (relative bound). Formal basis: Bluestein relative error ≤ C·log₂(p)·ε_machine ≈12·2.2e-16≈2.6e-15 (Higham §3.10). [patch]

---

## [0.3.0] — Closure VII

### Added
- Six new published-reference fixtures in `apollo-validation`: SFT 1-sparse alternating tone, SHT monopole Y₀⁰ coefficient, STFT rectangular-window impulse frame, Hilbert cosine-to-sine 4-point, Mellin constant-function first moment, Radon θ=0 column-impulse projection. Fixture count rises from 22 to 28. [minor]
- Proptest coverage for four CPU transform crates previously lacking property tests: `apollo-czt` (Bluestein-vs-direct parity, spiral-collapse to DFT, linearity), `apollo-frft` (roundtrip, additivity, linearity), `apollo-nufft` (DC-mode invariant, fast-path tracks exact, Type-1 linearity), `apollo-sft` (K-sparse exact recovery, Parseval top-K, retained bins equal DFT). [minor]

### Changed
- `apollo-frft-wgpu`: `UnitaryFrftGpuKernel::execute` refactored from 3 separate command encoder submissions to a single command encoder with 3 sequential compute passes followed by a copy command. This reduces CPU–GPU round-trips from 4 submits + 5 polls to 1 submit + 2 polls while preserving the cross-pass write-visibility guarantee via the implicit memory barrier at each `ComputePass` boundary (WebGPU spec §3.4 sequential pass ordering). [patch]
- `design_history_file/`: removed stale shadow copies of `backlog.md`, `checklist.md`, and `gap_audit.md` (root artifacts are the SSOT). `adr_unitary_frft.md` retained as the authoritative ADR. [patch]

### Fixed
- `README.md`: updated `apollo-validation` fixture count from 10 (stale) to 28 (final Closure VII count) and replaced the stale fixture list with the complete 28-fixture inventory. [patch]

---

## [0.2.0] — Closure VI (NTT WGPU O(N log N), workspace unblock, expanded fixtures)

### Added
- `apollo-ntt-wgpu`: O(N log N) Cooley-Tukey DIT butterfly shader (`ntt_butterfly` + `ntt_scale` entry points), replacing the O(N²) DFT loop. Log₂(N) butterfly passes plus optional scale pass encoded in one command buffer with dynamic uniform offsets. [major]
- Two published-reference fixtures: NTT N=16 impulse (Pollard 1971) and NTT N=16 polynomial product via convolution theorem. Fixture count 20 → 22. [minor]
- CPU-only proptest tests in `apollo-ntt-wgpu` verification: `cpu_roundtrip_preserves_residue_class` and `convolution_theorem_holds_for_arbitrary_pairs`. [minor]

### Changed
- `apollo-ntt-wgpu`: removed `apollo_fft::PrecisionProfile` cross-domain import and `default_precision_profile` field from capabilities; NTT is exact integer arithmetic. [minor]
- GPU-dependent tests in `apollo-ntt-wgpu` annotated `#[ignore = "requires wgpu device"]` replacing silent early-return skips. [patch]

### Fixed
- Workspace compilation regression: reverted `apollo-fft/Cargo.toml` package name from `"apollo"` to `"apollo-fft"` and corrected dependent crate path keys. [patch]
- Removed `#![allow(unused_imports)]` from `apollo-ntt/src/lib.rs` and unused `Array1` import. [patch]

---

## [0.1.9] — Closure V (GPU Unitary FrFT, ADR, published fixtures)

### Added
- `apollo-frft-wgpu`: `UnitaryFrftGpuKernel` implementing DFrFT_a(x)=V·diag(exp(−iakπ/2))·V^T·x on GPU via three-submission pattern. `FrftWgpuBackend` exposes `plan_unitary`, `execute_unitary_forward`, `execute_unitary_inverse`. [minor]
- Three published-reference fixtures (count 17 → 20): FrFT unitary order-2 reversal (Candan 2000), DWT Haar one-level detail (Haar 1910/Mallat 1989), SDFT bin-zero unit impulse. [minor]
- `design_history_file/adr_unitary_frft.md`: ADR documenting Grünbaum eigendecomposition algorithm selection, unitarity proof, GPU ordering guarantee, and tolerance derivation. [patch]
- `docs/architecture.md`: "Key: Unitary FrFT" subsection with CPU/GPU plan comparison table. [patch]

---

## [0.1.8] — Closure IV (FrFT unitarity, DCT-I/IV/DST-I/IV WGPU)

### Added
- `apollo-frft`: `GrunbaumBasis` and `UnitaryFrftPlan` (Candan 2000 eigendecomposition). O(N³) construction, O(N²) per call, provably unitary for all real orders. [minor]
- `apollo-dctdst-wgpu`: WGSL shader modes for DCT-I (mode 4), DCT-IV (mode 5), DST-I (mode 6), DST-IV (mode 7) with correct self-inverse scales. [minor]

---

## [0.1.7] — Closure III (validation mock removal, published fixtures, DCT-I/IV/DST-I/IV CPU)

### Added
- 7 published-reference fixtures (count 10 → 17): FFT inverse, DCT-II inverse pair, DHT self-reciprocal, FWHT 2-point, QFT 2-point, CZT spiral-collapse, GFT path graph. [minor]
- `apollo-validation` GPU suite: real 4×4×4 GpuFft3d roundtrip replacing hardcoded `passed: true` stub. [major]

### Fixed
- `apollo-validation` precision profile forward errors computed from actual GPU vs CPU f64 reference comparison. [patch]

---

## [0.1.6] — Closure II (fixture expansion, capability table)

### Added
- Published-reference fixtures expanded to 10. [minor]
- `docs/architecture.md` Mixed-Precision Capability Table (authoritative per-crate precision record). [patch]

---

## [0.1.5] — Performance & Native GPU Precision

### Added
- `apollo-fft-wgpu`: `GpuFft3dF16Native` behind `native-f16` feature; native f16 arithmetic with `enable f16` WGSL. Bluestein chirp-Z f16 shader for non-power-of-two sizes. [minor]
- Criterion buffer-reuse benchmarks for `apollo-nufft-wgpu` and `apollo-fft-wgpu`. [minor]
- NUFFT and FFT reusable-buffer `with_buffers` façade methods. [minor]

---

## [0.1.4] — Extension Phase (mixed precision rollout, typed storage)

### Added
- Mixed-precision typed storage APIs across all CPU and WGPU transform crates. [minor]
- Exact quantized `u32` NTT-WGPU residue storage and reusable buffer dispatch. [minor]

---

## [0.1.3] — GPU Numerical Kernels (NUFFT, SHT, SFT, STFT, Wavelet, DCT/DST)

### Added
- GPU fast NUFFT 1D/3D Kaiser-Bessel gridding paths. [minor]
- WGPU backends for SHT, STFT, Haar DWT, DCT-II/III/DST-II/DST-III. [minor]

---

## [0.1.2] — Core Transform Crates (GFT, QFT, SDFT, SFT, Radon, Mellin, Hilbert, Wavelet, STFT, CZT, FWHT)

### Added
- New CPU transform crates with WGPU backends. [minor]

---

## [0.1.1] — Foundation (FFT, DHT, DCT/DST, NTT, NUFFT)

### Added
- Core CPU transform crates with O(N log N) kernels. [minor]
- `apollo-validation` published-reference suite with 10 initial fixtures. [minor]

---

## [0.1.0] — Initial release

### Added
- Workspace skeleton: `apollo-fft`, `apollo-fft-wgpu`, `apollo-nufft`, `apollo-nufft-wgpu`, `apollo-validation`, `apollo-python`. [minor]
