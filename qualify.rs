//! Paired Radon #791 runner measurements. Timings include public API overhead.
use apollo_radon::{RadonPlan, Sinogram};
use leto::Array2;
use std::{hint::black_box, time::Instant};
fn measure(label: &str, mut run: impl FnMut()) {
    for _ in 0..3 {
        run();
    }
    let mut times = Vec::new();
    for _ in 0..15 {
        let start = Instant::now();
        run();
        times.push(start.elapsed().as_secs_f64() * 1000.);
    }
    times.sort_by(f64::total_cmp);
    println!("{label} ms median={:.4} samples={times:?}", times[7]);
}
fn main() {
    for (a, d) in [(90, 96), (256, 96), (90, 144), (256, 144)] {
        let angles: Vec<_> = (0..a)
            .map(|i| std::f64::consts::PI * i as f64 / a as f64)
            .collect();
        let plan = RadonPlan::new(96, 96, angles, d, 1.).expect("plan");
        let g = Sinogram::new(Array2::from_shape_fn([a, d], |[i, j]| {
            (i as f64 + j as f64 * 0.1).cos()
        }));
        let mut z = Array2::zeros([96, 96]);
        measure(&format!("cpu inverse {a}/{d}"), || {
            plan.backproject_into(black_box(&g), &mut z)
                .expect("inverse");
            black_box(&z);
        });
    }
    #[cfg(feature = "wgpu")]
    device();
}
#[cfg(feature = "wgpu")]
fn device() {
    use apollo_radon::{GeometryPlan, ProjectionExecution, RadonWgpuBackend, RadonWgpuPlan};
    let device = hephaestus_wgpu::WgpuDevice::try_default("apollo-791").expect("device required");
    let info = device.adapter_info().expect("adapter metadata required");
    println!("adapter {info:?}");
    if cfg!(windows) {
        assert_eq!(info.vendor, 0x10de);
    }
    if cfg!(target_os = "macos") {
        assert_eq!(format!("{:?}", info.backend), "Metal");
    }
    let backend = RadonWgpuBackend::new(device);
    for d in [64, 96] {
        let plan = RadonWgpuPlan::new(GeometryPlan::new(64, 64, 90, d, 1.0));
        let angles: Vec<_> = (0..90)
            .map(|i| std::f32::consts::PI * i as f32 / 90.)
            .collect();
        let x = Array2::from_shape_fn([64, 64], |[i, j]| ((7 * i + 3 * j) % 13) as f32 / 8. - 0.5);
        let g = Array2::from_shape_fn([90, d], |[i, j]| ((3 * i + 11 * j) % 17) as f32 / 8. - 1.);
        measure(&format!("gpu forward {d}"), || {
            black_box(
                backend
                    .execute_forward(&plan, &x, &angles)
                    .expect("forward"),
            );
        });
        measure(&format!("gpu inverse {d}"), || {
            black_box(
                backend
                    .execute_inverse(&plan, &g, &angles)
                    .expect("adjoint"),
            );
        });
        measure(&format!("gpu FBP {d}"), || {
            black_box(
                backend
                    .execute_filtered_backproject(&plan, &g, &angles)
                    .expect("fbp"),
            );
        });
    }
}
