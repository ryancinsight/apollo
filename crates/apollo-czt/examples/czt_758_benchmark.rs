//! Cold-plan and warm caller-owned-output timing for issue #758.
//! Run in release mode on the same host at base and candidate revisions.

use apollo_czt::CztPlan;
use eunomia::Complex64;
use leto::Array1;
use std::hint::black_box;
use std::time::Instant;

fn median_ms(mut times: [f64; 7]) -> f64 {
    times.sort_by(f64::total_cmp);
    times[3]
}

fn main() {
    let cases = [
        ("dft-like", 4096, 4096, -std::f64::consts::TAU / 4096.0, 1.0),
        ("arc", 4096, 3072, -0.371_234_567_89, 1.0),
        ("large-arc", 16_384, 8192, -0.371_234_567_89, 1.0),
        ("mild-spiral", 512, 512, 0.0, 0.999_99),
        ("unsafe-spiral", 512, 512, 0.0, 0.99),
    ];
    println!("case,n,m,cold_plan_ms,warm_forward_ms,finite_bins");
    for (name, n, m, angle, radius) in cases {
        let a = Complex64::new(1.0, 0.0);
        let w = Complex64::from_polar(radius, angle);
        let x = Array1::from_shape_fn([n], |[j]| {
            Complex64::new(
                ((j % 17) as f64 - 8.0) / 16.0,
                ((j % 13) as f64 - 6.0) / 16.0,
            )
        });
        let mut cold = [0.0; 7];
        for elapsed in &mut cold {
            let start = Instant::now();
            let plan = CztPlan::new(n, m, a, w).expect("benchmark plan");
            *elapsed = start.elapsed().as_secs_f64() * 1000.0;
            black_box(&plan);
        }
        let plan = CztPlan::new(n, m, a, w).expect("benchmark plan");
        let mut output = Array1::<Complex64>::zeros([m]);
        plan.forward_into(&x, &mut output).expect("warmup");
        let mut warm = [0.0; 7];
        for elapsed in &mut warm {
            let start = Instant::now();
            plan.forward_into(black_box(&x), black_box(&mut output))
                .expect("benchmark forward");
            *elapsed = start.elapsed().as_secs_f64() * 1000.0;
            black_box(&output);
        }
        let finite = output
            .iter()
            .filter(|z| z.re.is_finite() && z.im.is_finite())
            .count();
        println!(
            "{name},{n},{m},{:.6},{:.6},{finite}",
            median_ms(cold),
            median_ms(warm)
        );
    }
}
