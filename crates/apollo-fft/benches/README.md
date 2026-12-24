# Length-sweep benchmark

The standing instrument for "efficient at all sizes": a dense sweep of
transform lengths with per-length runtimes, so a length that routes to a
much slower kernel than its neighbours shows up as a visible cliff
instead of an anecdote.

## Files

- `length_sweep.rs` — the harness (std-only timing, no criterion).
  Sweeps every length 2..=512, every 4th length to 1024, and selected
  lengths to 65536, at f64 (all lengths) and f32 (to 1024). Times plan
  construction once and forward/inverse execution as a median of
  adaptive repetitions.
- `length_sweep.csv` — the recorded runtimes (regenerate, don't edit).
- `length_sweep_routes.csv` — the kernel each swept length's plan
  selects, extracted from the awkward-length sweep test's routing table
  (`cargo test -p apollo-fft --lib awkward -- --nocapture`).
- `plot_length_sweep.py` — stdlib-only analysis + plot. Fits the
  n*log2(n) trend over power-of-two and smooth lengths, lists the
  standout-poor lengths (forward runtime >= 2.5x the trend prediction)
  with their routes, and writes `length_sweep.svg` (log-log overview +
  linear dense band).

## Reproduce

```sh
cargo build --release -p apollo-fft --bench length_sweep
APOLLO_SWEEP_CSV=crates/apollo-fft/benches/length_sweep.csv \
    target/release/deps/length_sweep-*  # the built bench binary
python3 crates/apollo-fft/benches/plot_length_sweep.py \
    crates/apollo-fft/benches/length_sweep.csv \
    --routes crates/apollo-fft/benches/length_sweep_routes.csv \
    --out crates/apollo-fft/benches/length_sweep.svg
```

For a before/after comparison, keep the old CSV, regenerate after the
change, and pass `--after new.csv` to the plot script; both series are
drawn and both standout lists are printed. `length_sweep_before.csv`
is the pre-2026-11-28-fix baseline kept for that comparison, and
`length_sweep_round1.csv` is the after-round-1 state (the round-2
"before"), kept the same way.

## Standouts and the route advisory

A standout is a measurement, not a verdict: lengths in the `Prime` and
`General` advisory classes (`FftPlan1D::route_advisory()`,
`apollo_fft::RouteAdvisory`) are *expected* to sit above the trend —
their convolutions pay two padded transforms plus the precision
pointwise multiply where a shaped length pays one mixed-radix pass.
What this instrument exists to catch is a standout whose cause is a
defect rather than the algorithm: the 2026-11-28 baseline had the
Bluestein-Rader primes at 30–70x trend because their plans rebuilt
both pad twiddle tables on every execution (the twiddle caches hold
only weak references and the convolution fetched transiently); the
fix made the Rader tables own the pad twiddles, and the class median
fell 3.6x. When a new standout appears, check its advisory class
first, then profile before concluding the cost is structural.

Timings are machine-dependent; the committed CSV records the machine it
was taken on only through the analysis context in the pass report that
produced it. Compare ratios and standout lists across runs, not
absolute nanoseconds across machines.

## Round 2 (2026-11-28, later): pad geometry + plan-owned pad transforms

The round-1 fix left the Rader–Bluestein and general Bluestein routes
paying for power-of-two pads: the convolution length `2n-1` was rounded
up to the next power of two, so n=167 transformed at 512 and n=10007
at 32768. Round 2 (f64) pads to the smallest 7-smooth length instead
(167 → 336, 10007 → 20160) and executes the pad transforms through an
owned `FftPlan1D` held by the plan's Rader tables, so the pad uses the
same specialised shaped routes as a user transform of that length.
The general Bluestein chirp tables take 7-smooth pads for both
scalars. f32 Rader–Bluestein keeps power-of-two pads (its pad policy
was measured against the direct Stockham body; see
`BLUESTEIN_PAD_POWER_OF_TWO` in the mixed-radix scalar impls).

Forward runtimes, round-1 CSV → round-2 CSV (this machine):

| n | route | before (ns) | after (ns) | gain |
|---|-------|------------|-----------|------|
| 149 | Rader–Bluestein | 14,402 | 5,831 | 2.47x |
| 167 | Rader–Bluestein | 14,794 | 6,633 | 2.23x |
| 191 | Rader–Bluestein | 14,510 | 6,415 | 2.26x |
| 447 | Good-Thomas (3x149) | 46,156 | 22,253 | 2.07x |
| 501 | Good-Thomas (3x167) | 47,661 | 25,044 | 1.90x |
| 596 | Good-Thomas (4x149) | 60,753 | 28,716 | 2.12x |
| 932 | Good-Thomas (4x233) | 102,701 | 45,286 | 2.27x |
| 10007 | Rader–Bluestein | 797,058 | 509,710 | 1.56x |
| 361 | general Bluestein | 21,343 | 21,733 | 0.98x (flat) |

Standouts vs the fixed 0.74 ns per n*log2(n) trend (f64): lengths at
>=10x trend fell 27 → 1, and the worst length overall fell from 19.2x
to 8.9x trend (plot-refit trend). The >=2.5x count rose (301 → 347)
because the prime/general population compressed onto a uniform
~6–7x plateau instead of spreading 5–19x: that plateau is no longer
pad waste, it is the structural cost of the convolution route — two
padded transforms plus the hermes precision pointwise multiply
(~10 ns/element, now the largest single component) — and is priced as
a decision item in the round-2 pass report, not silently optimised.
Prime lengths 128..1024: median forward 12,493 → 8,382 ns.

Also in round 2: the power-of-two twiddle slots now strongly retain
tables up to 512 KiB per table (bounded; see
`STRONG_POW2_TABLE_MAX_BYTES` in the mixed-radix twiddle cache), so a
transient fetch of a retained size costs ~7 ns instead of a rebuild
(939 µs at n=32768 before).

## ND execution and allocation gate (#800, #802)

Use two clean worktrees on one host. Copy the candidate's `alloc_audit.rs`
and `alloc_audit/` directory into the control worktree when the baseline
predates this probe. In each tree build with the same pinned compiler and
`cargo build --locked --release -p apollo-fft --bench alloc_audit`. Copy
the executable from each tree's `target/release/deps` into a separate
location. Stop concurrent builds before comparing.

```sh
APOLLO_ND=runtime /tmp/candidate
APOLLO_ND=f64-64 /tmp/candidate
python3 scripts/compare_nd.py /tmp/control /tmp/candidate
taskset -c 2 python3 scripts/compare_nd.py /tmp/control /tmp/candidate
```

Choose an allowed CPU for the affinity run. The runner compares f32 and f64
at 64³, 256² and 1024². Each of six counterbalanced pairs launches fresh
processes. The output reports medians across processes. Plan and cold rows
cover one call each. Warm times are medians of eleven calls, with allocation
counts and requested bytes summed across those calls. The global allocator
counts allocation and reallocation requests, including concurrent runtime
activity. Bytes do not measure peak or retained memory. The idle-boundary
test separately checks Mnemosyne and the global allocator after worker park.

The axis budget is 30 times the serial prepared 1D traversal per point,
the upper end of the original review range. A full transform receives one
such budget per dimension. The gate also rejects a slowdown above 20% in
at least five pairs on any axis or full transform, or higher median warm
allocation totals for a full transform. Inspect smaller changes and cold
costs independently. The Leto pair exercises the two axis-0 moves in isolation.
Cache state and scheduling prevent interpreting it as an additive component.

The dynamic plane path applies when both extents are in {256, 512, 1024}.
It lends the inactive volume across a synchronous join. Standalone columns
have that volume too. Standalone rows borrow the coordinator's 2D role. They use
one workspace per partition, limited by the worker count, 32 slots and
the number of workspaces that fit in a plane. Workers retain no borrowed
storage after the synchronous submission. The caller can release its
scratch at quiescence using the existing release API. The 64-point
volume kernel shares one forward plan where supported. Inverse construction
remains lazy. Moirai startup belongs to the process. Applications needing
predictable first-use latency can initialize Moirai at startup. Creating a
plan alone should not launch a process-wide thread pool.
