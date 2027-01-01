# Apollo STFT

`apollo-stft` owns short-time Fourier transform planning and execution for
Apollo.

## Architecture

```text
src/
  domain/          frame, hop, and execution error contracts
  application/     reusable STFT plan and overlap-add execution
  infrastructure/  CPU convenience wrappers
```

`StftPlan` is the single source of truth for frame length, hop length, window
coefficients, frame count, and the backing Apollo FFT plan. The window is
Hann by default (`StftPlan::new`), a named `Window` family (Hann, Hamming,
Blackman, Tukey) through `StftPlan::with_window`, or caller-supplied values
through `StftPlan::with_window_values`; one window serves both analysis and
synthesis.

Both `FrameLength` and `HopLength` require positive counts, including
when decoded from a serialized `StftConfig`. The plan also checks that
the hop does not exceed the frame.

## Mathematical Contract

Forward STFT uses centered frames. Each frame is multiplied by the plan's window
and transformed by the Apollo FFT plan. Inverse STFT applies the inverse frame
FFT, multiplies by the same window, overlap-adds, and divides each sample by
the accumulated squared-window weight.

For every sample with non-zero weight,

```text
sum_m x[t] w[t - mH]^2 / sum_m w[t - mH]^2 = x[t]
```

This gives exact reconstruction in exact arithmetic for covered samples.

Inverse admission requires the smallest weight to exceed
`f64::EPSILON` times the largest. The shared CPU and GPU check tracks
both extrema in one pass over the edge ranges with constant storage.
Window generation rejects a zero frame length and assigns one to the sole
coefficient of a singleton. A buffered GPU inverse computes Hann admission
once using transient Mnemosyne storage. The decision is valid for that
workspace's fixed frame, hop and signal lengths. Forward use remains
available even when inverse overlap would leave a sample uncovered.

## Sub-bin Peak Estimation

Peak estimation reuses thread-local Mnemosyne index storage. It processes
equal strengths in ascending bin order and returns a separately owned
vector in caller order. Empty and single-bin requests need no sorting.

`estimate_peaks` reads the frequency, amplitude and phase of each tone at a
set of peak bins of a frame's rectangular-window DFT, below bin resolution
(ADR 0066, `docs/adr/0066-sub-bin-peak-estimation.md`): the three-bin complex
ratio with its inverse-tangent closure for the offset, amplitude and phase solved
together with the tone's negative-frequency image, and estimate-and-subtract
across the set for tones that leak into each other. A bin whose offset leaves
the half-bin returns no estimate. The closure removes finite-length offset
bias; the tone's image and noise can still move a boundary estimate outside
the accepted interval.

```rust
use apollo_stft::estimate_peaks;
use core::num::NonZeroUsize;

let n = 1024;
let signal: Vec<f64> = (0..n)
    .map(|t| (std::f64::consts::TAU * 100.25 * t as f64 / n as f64).cos())
    .collect();
let spectrum = apollo_fft::fft_1d_slice::<f64>(&signal);
let estimates = estimate_peaks(&spectrum, &[100], NonZeroUsize::MIN)
    .expect("a 1024-bin spectrum and an in-range bin are readable");
let tone = estimates[0].expect("bin 100 holds the tone");
assert!((tone.position() - 100.25).abs() < 1e-4);
```

On the ADR's three-tone scene (48 kHz, 48 000 samples, two 1 V tones around a
1e-6 V tone, 1e-10 V noise), eight seeded scenes with three rounds give mean
absolute frequency errors of 8.01e-10 and 7.59e-10 Hz for the 1 V tones,
and 5.96e-7 Hz for the middle tone. Direct DFT sums reproduce these values
at the displayed precision; deterministic perturbation checks cover every round
(`src/application/execution/kernel/peak/tests/scene.rs`).

## Accelerator Execution

With the `wgpu` feature, Apollo owns the frame layout, Hann window, spectrum
conversion, synthesis window, and weighted overlap-add equations. Hephaestus
owns every dense FFT and Bluestein algorithm, device, typed buffer, pipeline,
binding, command, submission, synchronization, and transfer contract. Leto
remains the CPU array boundary.

`StftGpuBuffers` retains a dense `[frame_count, frame_len]` split-complex frame
plane and two prepared Hephaestus plans with active axis `[1]`. Each row is an
independent frame FFT; the frame axis is never transformed. The same workspace
retains the Apollo-domain pack, interleave, deinterleave, synthesis-window, and
overlap-add dispatches. Leto's Mnemosyne storage owns the two host download
destinations. The inverse borrows the real and imaginary lanes of the input
for upload without an Apollo staging copy. Power-of-two and
non-power-of-two frame lengths use this one path; Apollo contains no private
bit-reversal, butterfly, or Bluestein shader.

Forward execution encodes pack/window → FFT → interleave in one command stream.
Inverse execution encodes deinterleave → inverse FFT → synthesis window →
overlap-add in one command stream. Hephaestus applies inverse normalization by
`1/frame_len`, so Apollo does not scale the inverse a second time. The STFT
domain kernels fit the default provider limits; the obsolete six-storage-buffer
request is removed.

### Windowed overlap-add theorem

Let `X_m[k]` be the complete length-`N` DFT of the analysis frame
`x[mH + n] w[n]`, with the inverse normalized by `1/N`. The inverse frame
therefore equals `x[mH + n] w[n]` in exact arithmetic by DFT orthogonality.
The synthesis pass multiplies by `w[n]`, and the output sample is

```text
y[t] = sum_m x[t] w[t - mH]^2 / sum_m w[t - mH]^2 = x[t]
```

at every sample `t` whose weight `sum_m w[t - mH]^2` is non-zero, ends of the
signal included. The inverse checks the weight of every sample: where one is
at most `ε` of the largest, whether in the interior (the nonzero overlap-add
condition) or at an end covered only by a window's zero part, it returns
`StftError::WindowNotOverlapAdd` instead of dividing. The floor is a
conditioning choice, not the point of failure: a frame's transform error is
relative to that frame's largest magnitude, so a sample covered only by small
window values keeps a relative error bounded by `γ √(largest / weight)`, which
at the floor is about `7e-7` for `N = 8` and `2.4e-6` for `N = 1024`, and only
reaches the sample's own magnitude near `weight / largest ≈ γ²`. Accepting to
the floor therefore holds reconstruction to roughly six significant digits.
A symmetric Hann at `H = N` is the common refusal, since it is zero at both
ends. The GPU inverse synthesizes with Hann and applies the same check to its
own Hann weights; a CPU plan carrying another window is not a configuration it
can see, so pairing a non-Hann CPU forward with the GPU inverse is the caller's
error, not one the GPU refuses. Ordered command streams preserve every
producer-before-consumer dependency, including the provider-owned
non-power-of-two transform and inverse overlap-add. This is an exact-arithmetic
theorem; the finite-precision GPU result is supported by CPU differential and
reconstruction tests, not a machine-checked proof. ADR 0008 records the
ownership and verification boundary.

## Execution Surfaces

- `forward` and `inverse` allocate returned arrays.
- `forward_into` and `inverse_into` use caller-owned output buffers. Inverse
  overlap-add execution reuses per-thread frame, complex, overlap, and weight
  workspaces.
- `forward_typed_into` and `inverse_typed_into` support Apollo precision
  profiles without duplicating frame or FFT kernels. Typed execution reuses
  per-thread f64/Complex64 bridge workspaces instead of allocating bridge
  arrays per call.

Typed execution uses Apollo's shared precision profile contract:

- `HIGH_ACCURACY_F64`: `f64` signal storage and `Complex64` spectrum storage.
- `LOW_PRECISION_F32`: `f32` signal storage and `Complex32` spectrum storage,
  converted through the owner path and quantized once into caller-owned output.
- `MIXED_PRECISION_F16_F32`: `f16` signal storage and `[f16; 2]` spectrum
  storage, converted through the owner path and quantized once into
  caller-owned output.

Profile/storage mismatches return `StftError::PrecisionMismatch`.

## Verification

The crate verifies window closed forms and exact symmetry, reconstruction for
every window family and a caller-supplied window within a derived bound,
caller-owned forward and inverse parity, invalid configuration rejection,
short-input rejection, and property-based reconstruction over deterministic
signals, inverse workspace reuse, and caller-owned forward parity. Typed tests
cover `f64`, `f32`, mixed `f16`, represented-input spectrum parity, `f32`
inverse roundtrip, repeated typed workspace reuse, and precision/profile
mismatch rejection. The accelerator suite additionally checks every bin of
distinct-row selected-axis direct-DFT cases at lengths 8 and 6, inverse
normalization, reusable provider and host storage across two different inputs,
pre-mutation geometry/device rejection, and real-device non-power-of-two
execution.
