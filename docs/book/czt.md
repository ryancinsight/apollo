# Chirp Z-Transform

The CZT evaluates the z-transform along a chirp contour — a spiral of
points `A · W^{-k}` — so it zooms spectra to arbitrary frequency bands at
arbitrary resolution instead of the DFT's fixed grid. Apollo owns the
Bluestein-plan implementation in `apollo-czt`, built around `CztPlan`.

```rust
{{#include ../../crates/apollo-czt/examples/book_czt_delta.rs}}
```

## Bluestein execution

`CztPlan::new` takes the input length, output count, start `a`, and step
`w`. When chirp magnitude amplification is bounded, it caches integer-power
chirps and an internal FFT plan over the padded convolution length.
`forward` uses `O(P log P)` Bluestein convolution for those parameters and
safely scaled inputs. Otherwise it evaluates the polynomial using an
`O(NM)` range-scaled direct kernel with constant additional scratch space.
The supplied complex parameters are not snapped to a unit-circle grid.
The index-zero delta holds for any valid contour and starting parameter.
Range extension does not guarantee relative accuracy for ill-conditioned
polynomials or make unrepresentable final results finite.

## Inverse support

`inverse` recovers the input through a Björck–Pereyra Vandermonde solve
in `O(N²)` time. Inversion needs a square problem — a rectangular `M ≠ N`
CZT is not uniquely invertible — and returns `NotInvertible` when two
evaluation points coincide. Free functions (`czt`, `czt_direct`, and the
Leto-view twins) cover one-shot evaluations without plan amortization.
