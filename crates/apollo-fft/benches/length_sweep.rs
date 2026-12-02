//! Standing length-sweep benchmark: kernel size vs runtime across a dense
//! band of transform lengths, so routing cliffs (a length falling to a much
//! slower kernel than its neighbours) are visible rather than anecdotal.
//!
//! Sweep design:
//! - every length 2..=512 (the band where plan selection changes most
//!   often, and which contains the awkward class around 380 = 2^2*5*19),
//! - every 4th length 516..=1024,
//! - a selected set above 1024: powers of two, smooth composites, primes
//!   and awkward mixed lengths up to 65536.
//!
//! For each length the harness times plan construction once and the
//! forward / inverse transforms as the median of an adaptive number of
//! repetitions (enough to reach ~2 ms of measured work, at least 3 reps).
//! Results are written as CSV to the path in `APOLLO_SWEEP_CSV`
//! (default: `length_sweep.csv` in the working directory):
//!
//! ```text
//! scalar,n,plan_ns,fwd_ns,inv_ns
//! ```
//!
//! The companion script `benches/plot_length_sweep.py` turns the CSV into
//! the size-vs-runtime plot and the n*log(n) trend / standout analysis.
//! See `benches/README.md`.

use apollo_fft::{FftPlan1D, Shape1D};
use eunomia::{Complex32, Complex64};
use std::io::Write;
use std::time::Instant;

fn signal64(n: usize) -> Vec<Complex64> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (n as u64).wrapping_mul(0x2545_F491_4F6C_DD1D);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let re = ((state >> 33) as f64) / (u32::MAX as f64) - 0.5;
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let im = ((state >> 33) as f64) / (u32::MAX as f64) - 0.5;
            Complex64::new(re, im)
        })
        .collect()
}

fn signal32(n: usize) -> Vec<Complex32> {
    signal64(n)
        .iter()
        .map(|c| Complex32::new(c.re as f32, c.im as f32))
        .collect()
}

/// Median-of-reps timing for one plan execution direction.
fn time_reps<F: FnMut()>(mut f: F) -> u64 {
    // Warmup.
    f();
    let mut reps = 3usize;
    loop {
        let t0 = Instant::now();
        for _ in 0..reps {
            f();
        }
        let elapsed = t0.elapsed().as_nanos() as u64;
        if elapsed >= 2_000_000 || reps >= 300 {
            // Second measured pass for the median-of-3 estimate.
            let mut samples = [elapsed / reps as u64, 0, 0];
            for s in samples.iter_mut().skip(1) {
                let t0 = Instant::now();
                for _ in 0..reps {
                    f();
                }
                *s = t0.elapsed().as_nanos() as u64 / reps as u64;
            }
            samples.sort_unstable();
            return samples[1];
        }
        reps *= 3;
    }
}

fn sweep_lengths() -> Vec<usize> {
    let mut v: Vec<usize> = (2..=512).collect();
    v.extend((516..=1024).step_by(4));
    v.extend([
        1140, 1960, 2047, 2048, 2520, 4095, 4096, 5040, 8192, 10007, 10000, 16384, 32768, 65536,
    ]);
    v.sort_unstable();
    v.dedup();
    v
}

fn main() {
    let out_path = std::env::var("APOLLO_SWEEP_CSV").unwrap_or_else(|_| "length_sweep.csv".into());
    let mut out = std::fs::File::create(&out_path).expect("create CSV output");
    writeln!(out, "scalar,n,plan_ns,fwd_ns,inv_ns").expect("write CSV header");

    for &n in &sweep_lengths() {
        // f64, all lengths.
        let t0 = Instant::now();
        let plan = FftPlan1D::<f64>::new(Shape1D::new(n).expect("sweep lengths are >= 2"));
        let plan_ns = t0.elapsed().as_nanos() as u64;
        let x = signal64(n);
        let mut buf = x.clone();
        let fwd_ns = time_reps(|| plan.forward_complex_slice_inplace(&mut buf));
        let mut buf2 = buf.clone();
        let inv_ns = time_reps(|| plan.inverse_complex_slice_inplace(&mut buf2));
        writeln!(out, "f64,{n},{plan_ns},{fwd_ns},{inv_ns}").expect("write CSV row");

        // f32, dense band only.
        if n <= 1024 {
            let t0 = Instant::now();
            let plan32 = FftPlan1D::<f32>::new(Shape1D::new(n).expect("sweep lengths are >= 2"));
            let plan_ns = t0.elapsed().as_nanos() as u64;
            let x32 = signal32(n);
            let mut buf32 = x32.clone();
            let fwd_ns = time_reps(|| plan32.forward_complex_slice_inplace(&mut buf32));
            let mut buf32b = buf32.clone();
            let inv_ns = time_reps(|| plan32.inverse_complex_slice_inplace(&mut buf32b));
            writeln!(out, "f32,{n},{plan_ns},{fwd_ns},{inv_ns}").expect("write CSV row");
        }
        if n % 64 == 0 {
            eprintln!("swept n={n}");
        }
    }
    eprintln!("wrote {out_path}");
}
