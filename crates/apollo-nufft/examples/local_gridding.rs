//! Native end-to-end NUFFT qualification including host transfers and readback.
//! Run unchanged against the baseline by copying this example and its manifest entry.

use apollo_nufft::{
    NufftGpuBuffers1D, NufftGpuBuffers3D, NufftWgpuBackend, UniformDomain1D, UniformGrid3D,
};
use eunomia::{Complex32, Complex64};
use hephaestus_wgpu::{wgpu::DeviceType, WgpuDevice};
use leto::Array3;
use std::time::Instant;

fn measure<T>(label: &str, mut run: impl FnMut(usize) -> T) {
    std::hint::black_box(run(0));
    let mut times = [0.0; 11];
    for (i, time) in times.iter_mut().enumerate() {
        let start = Instant::now();
        std::hint::black_box(run(i + 1));
        *time = start.elapsed().as_secs_f64() * 1e3;
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{label} median_ms={:.4} range={:.4}..{:.4}",
        times[5], times[0], times[10]
    );
}

fn signal(i: usize) -> Complex32 {
    Complex32::new((i as f32 * 0.31).sin(), (i as f32 * 0.73).cos())
}

// Binary fractions with distinct odd strides visit every residue before repeating.
fn coord(i: usize, stride: usize) -> f32 {
    ((i * stride + 53) % 65536) as f32 / 65536.0
}

fn report(
    amplitudes: &[Complex32],
    coefficients: &[Complex32],
    spectrum: &[Complex64],
    interpolated: &[Complex64],
    phase: impl Fn(usize, usize) -> f64,
) {
    let widen = |v: &Complex32| Complex64::new(f64::from(v.re), f64::from(v.im));
    let mut expected_b = vec![Complex64::default(); amplitudes.len()];
    let mut squared = [0.0; 4];
    let mut left = Complex64::default();
    let mut right = Complex64::default();
    for (k, mode) in coefficients.iter().map(widen).enumerate() {
        let mut expected_a = Complex64::default();
        for (j, sample) in amplitudes.iter().map(widen).enumerate() {
            let (sin, cos) = (std::f64::consts::TAU * phase(k, j)).sin_cos();
            let wave = Complex64::new(cos, sin);
            expected_a += wave.conj() * sample;
            expected_b[j] += wave * mode;
        }
        squared[0] += (spectrum[k] - expected_a).norm_sqr();
        squared[1] += expected_a.norm_sqr();
        left += spectrum[k].conj() * mode;
    }
    for (j, sample) in amplitudes.iter().map(widen).enumerate() {
        squared[2] += (interpolated[j] - expected_b[j]).norm_sqr();
        squared[3] += expected_b[j].norm_sqr();
        right += sample.conj() * interpolated[j];
    }
    let norm = |v: &[Complex32]| {
        v.iter()
            .map(widen)
            .map(|x| x.norm_sqr())
            .sum::<f64>()
            .sqrt()
    };
    let residual = (left - right).norm()
        / (norm(amplitudes)
            * norm(coefficients)
            * (squared[1].sqrt() / norm(amplitudes) + squared[3].sqrt() / norm(coefficients)));
    let one = (squared[0] / squared[1]).sqrt();
    let two = (squared[2] / squared[3]).sqrt();
    assert!(one.is_finite() && two.is_finite() && residual.is_finite());
    println!("relative_l2 type1={one:.6e} type2={two:.6e} adjoint={residual:.6e}");
}

fn signed(k: usize, n: usize) -> f64 {
    if k > n / 2 {
        k as f64 - n as f64
    } else {
        k as f64
    }
}

fn line(gpu: &NufftWgpuBackend, clustered: bool) {
    const N: usize = 1024;
    const S: usize = 10_000;
    println!("n={N} samples={S} clustered={clustered}");
    let plan = gpu.plan_1d(
        UniformDomain1D::new(
            N,
            aequitas::systems::si::quantities::Length::from_base(1.0 / N as f64),
        )
        .expect("positive line spacing"),
        2,
        6,
    );
    let mut x: Vec<_> = (0..S)
        .map(|i| coord(i, 40503) / if clustered { 2048.0 } else { 1.0 })
        .collect();
    let amplitudes: Vec<_> = (0..S).map(signal).collect();
    let coefficients: Vec<_> = (0..N).map(|i| signal(i + 17)).collect();
    let mut spectrum = vec![Complex64::default(); N];
    let mut interpolated = vec![Complex64::default(); S];
    let mut workspace =
        NufftGpuBuffers1D::new(gpu.device(), &plan, S).expect("prepare NUFFT workspace");
    measure("type1 warm", |_| {
        gpu.execute_fast_type1_1d_with_buffers(&mut workspace, &x, &amplitudes, &mut spectrum)
            .expect("gridded Type-1")
    });
    measure("type2 warm", |_| {
        gpu.execute_fast_type2_1d_with_buffers(&mut workspace, &coefficients, &x, &mut interpolated)
            .expect("gridded Type-2")
    });
    report(
        &amplitudes,
        &coefficients,
        &spectrum,
        &interpolated,
        |k, j| signed(k, N) * f64::from(x[j]),
    );
    let original = x[0];
    measure("type1 replan", |i| {
        x[0] = coord(i, 4937) / if clustered { 2048.0 } else { 1.0 };
        gpu.execute_fast_type1_1d_with_buffers(&mut workspace, &x, &amplitudes, &mut spectrum)
            .expect("gridded Type-1")
    });
    measure("type2 replan", |i| {
        x[0] = coord(i, 4937) / if clustered { 2048.0 } else { 1.0 };
        gpu.execute_fast_type2_1d_with_buffers(&mut workspace, &coefficients, &x, &mut interpolated)
            .expect("gridded Type-2")
    });
    x[0] = original;
    measure("type1 one-shot", |_| {
        gpu.execute_fast_type1_1d(&plan, &x, &amplitudes)
            .expect("gridded Type-1")
    });
    measure("type2 one-shot", |_| {
        gpu.execute_fast_type2_1d(&plan, &coefficients, &x)
            .expect("gridded Type-2")
    });
    measure("type1 direct", |_| {
        gpu.execute_type1_1d(&plan, &x, &amplitudes)
            .expect("direct Type-1")
    });
    measure("type2 direct", |_| {
        gpu.execute_type2_1d(&plan, &coefficients, &x)
            .expect("direct Type-2")
    });
}

fn volume(gpu: &NufftWgpuBackend) {
    const N: usize = 16;
    const S: usize = 2048;
    println!("n={N}^3 samples={S}");
    let h = 1.0 / N as f64;
    let plan = gpu.plan_3d(
        UniformGrid3D::new(
            apollo_nufft::GridShape { x: N, y: N, z: N },
            apollo_nufft::AxisSpacing {
                x: aequitas::systems::si::quantities::Length::from_base(h),
                y: aequitas::systems::si::quantities::Length::from_base(h),
                z: aequitas::systems::si::quantities::Length::from_base(h),
            },
        )
        .expect("positive grid spacing"),
        2,
        6,
    );
    let mut x: Vec<_> = (0..S)
        .map(|i| (coord(i, 40503), coord(i, 25173), coord(i, 4937)))
        .collect();
    let amplitudes: Vec<_> = (0..S).map(signal).collect();
    let coefficients =
        Array3::from_shape_fn([N, N, N], |[i, j, k]| signal((i * N + j) * N + k + 17));
    let mut spectrum = vec![Complex64::default(); N * N * N];
    let mut interpolated = vec![Complex64::default(); S];
    let mut workspace =
        NufftGpuBuffers3D::new(gpu.device(), &plan, S).expect("prepare NUFFT workspace");
    measure("type1 warm", |_| {
        gpu.execute_fast_type1_3d_with_buffers(&mut workspace, &x, &amplitudes, &mut spectrum)
            .expect("gridded Type-1")
    });
    measure("type2 warm", |_| {
        gpu.execute_fast_type2_3d_with_buffers(&mut workspace, &coefficients, &x, &mut interpolated)
            .expect("gridded Type-2")
    });
    report(
        &amplitudes,
        coefficients.as_slice().expect("contiguous mode storage"),
        &spectrum,
        &interpolated,
        |k, j| {
            signed(k / (N * N), N) * f64::from(x[j].0)
                + signed((k / N) % N, N) * f64::from(x[j].1)
                + signed(k % N, N) * f64::from(x[j].2)
        },
    );
    let original = x[0];
    measure("type1 replan", |i| {
        x[0].0 = coord(i, 4937);
        gpu.execute_fast_type1_3d_with_buffers(&mut workspace, &x, &amplitudes, &mut spectrum)
            .expect("gridded Type-1")
    });
    measure("type2 replan", |i| {
        x[0].0 = coord(i, 4937);
        gpu.execute_fast_type2_3d_with_buffers(&mut workspace, &coefficients, &x, &mut interpolated)
            .expect("gridded Type-2")
    });
    x[0] = original;
    measure("type1 one-shot", |_| {
        gpu.execute_fast_type1_3d(&plan, &x, &amplitudes)
            .expect("gridded Type-1")
    });
    measure("type2 one-shot", |_| {
        gpu.execute_fast_type2_3d(&plan, &coefficients, &x)
            .expect("gridded Type-2")
    });
    measure("type1 direct", |_| {
        gpu.execute_type1_3d(&plan, &x, &amplitudes)
            .expect("direct Type-1")
    });
    measure("type2 direct", |_| {
        gpu.execute_type2_3d(&plan, &coefficients, &x)
            .expect("direct Type-2")
    });
}

// The exhaustive comparison becomes impractical for the issue's largest
// shapes. With one active signed mode, the Type-2 sum is a single wave.
// Evaluate Type-1 at that mode against the conjugate wave for every point.
fn scale(gpu: &NufftWgpuBackend, n: usize, count: usize) {
    let spacing = 1.0 / n as f64;
    let plan = gpu.plan_3d(
        UniformGrid3D::new(
            apollo_nufft::GridShape { x: n, y: n, z: n },
            apollo_nufft::AxisSpacing {
                x: aequitas::systems::si::quantities::Length::from_base(spacing),
                y: aequitas::systems::si::quantities::Length::from_base(spacing),
                z: aequitas::systems::si::quantities::Length::from_base(spacing),
            },
        )
        .expect("unit cube"),
        2,
        6,
    );
    let mut state = 783_u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 16777216.0
    };
    let points: Vec<_> = (0..count).map(|_| (next(), next(), next())).collect();
    let mut coefficients = Array3::from_elem([n, n, n], Complex32::default());
    let index = (n + (n - 2)) * n + 3;
    coefficients.as_slice_mut().expect("contiguous cube")[index] = Complex32::new(0.5, -0.75);
    let wave = |&(x, y, z): &(f32, f32, f32)| {
        let turns = f64::from(x) - 2.0 * f64::from(y) + 3.0 * f64::from(z);
        let (sin, cos) = (std::f64::consts::TAU * turns).sin_cos();
        Complex64::new(cos, sin)
    };
    let values: Vec<_> = points
        .iter()
        .map(|point| {
            let v = wave(point);
            Complex32::new(v.re as f32, v.im as f32)
        })
        .collect();
    let mut spectrum = vec![Complex64::default(); n * n * n];
    let mut samples = vec![Complex64::default(); count];
    let mut workspace =
        NufftGpuBuffers3D::new(gpu.device(), &plan, count).expect("large workspace");
    println!("n={n}^3 samples={count}");
    measure("type1 warm", |_| {
        gpu.execute_fast_type1_3d_with_buffers(&mut workspace, &points, &values, &mut spectrum)
            .expect("spread")
    });
    measure("type2 warm", |_| {
        gpu.execute_fast_type2_3d_with_buffers(&mut workspace, &coefficients, &points, &mut samples)
            .expect("interpolate")
    });
    let mut expected = Complex64::default();
    let mut squared = 0.0;
    let mut right = Complex64::default();
    let mode = Complex64::new(0.5, -0.75);
    for ((point, &value), observed) in points.iter().zip(&values).zip(&samples) {
        let v = Complex64::new(f64::from(value.re), f64::from(value.im));
        let atom = wave(point);
        expected += v * atom.conj();
        right += v.conj() * *observed;
        squared += (*observed - atom * mode).norm_sqr();
    }
    let gain = (spectrum[index] - expected).norm() / expected.norm();
    let relative = (squared / count as f64).sqrt() / mode.norm();
    let residual =
        (spectrum[index].conj() * mode - right).norm() / (2.0 * count as f64 * mode.norm());
    println!("mode_error={gain:.6e} type2_l2={relative:.6e} adjoint={residual:.6e}");
    // Same local dot-product budget as the 3D signed-mode acceptance test.
    let nu = 12_f64.powi(3) * f64::from(f32::EPSILON);
    let bound = (1.0 + 1e-6_f64).powi(3) - 1.0 + nu / (1.0 - nu);
    assert!(gain <= bound && relative <= bound && residual <= bound);
}

fn main() {
    let device = WgpuDevice::try_with_device_preference_and_optional_device_features_and_limits(
        "apollo-local-gridding",
        hephaestus_core::DevicePreference::HighPerformance,
        &[],
        NufftWgpuBackend::required_device_limits(),
    )
    .expect("native WGPU adapter");
    let info = device.adapter_info().expect("adapter identity");
    println!("{info:?}");
    assert!(matches!(
        info.device_type,
        DeviceType::IntegratedGpu | DeviceType::DiscreteGpu
    ));
    let gpu = NufftWgpuBackend::new(device);
    if std::env::args().any(|arg| arg == "--scale") {
        scale(&gpu, 32, 100_000);
        scale(&gpu, 64, 1_000_000);
        return;
    }
    line(&gpu, false);
    line(&gpu, true);
    volume(&gpu);
}
