//! One case per process. Input construction and resets are outside every window.
use super::{reset, FftPlan1D, FftPlan2D, FftPlan3D, Shape1D, Shape2D, Shape3D};
use eunomia::Complex;
use leto_ops::ComplexLayout;
use std::hint::black_box;
use std::time::Instant;

fn measure<R>(f: impl FnOnce() -> R) -> (R, (u128, u64, u64)) {
    reset();
    let start = Instant::now();
    let value = black_box(f());
    let ns = start.elapsed().as_nanos();
    let (calls, bytes) = reset();
    (value, (ns, calls, bytes))
}

fn sample<T>(
    name: &str,
    data: &mut T,
    mut setup: impl FnMut(&mut T),
    mut exec: impl FnMut(&mut T),
) {
    let mut samples = [(0, 0, 0); 11];
    for row in &mut samples {
        setup(data);
        *row = measure(|| exec(black_box(data))).1;
        black_box(&*data);
    }
    samples.sort_unstable();
    let (ns, _, _) = samples[5];
    let calls = samples.iter().map(|s| s.1).sum::<u64>();
    let bytes = samples.iter().map(|s| s.2).sum::<u64>();
    println!("{name},{ns},{calls},{bytes}");
}

macro_rules! probe {
    ($f:ty,$n:expr,$rank:expr,$kind:ident,$array:expr,$plan:expr) => {{
        let n = $n;
        let count = n.pow($rank);
        let zero = Complex::<$f>::new(0., 0.);
        let one = Complex::<$f>::new(1., 0.);
        let mut data = $array;
        let seed = data.clone();
        let (plan, (pn, pc, pb)) = measure(|| $plan);
        let (_, (cn, cc, cb)) = measure(|| plan.forward_complex_inplace(&mut data));
        assert!(data.iter().all(|v| v.re == 1. && v.im == 0.));
        println!("plan,{pn},{pc},{pb}\ncold,{cn},{cc},{cb}");
        let restore = |a: &mut leto::$kind<Complex<$f>>| {
            a.as_slice_mut()
                .expect("valid benchmark geometry")
                .copy_from_slice(seed.as_slice().expect("dense seed"))
        };
        sample("full", &mut data, restore, |a| {
            plan.forward_complex_inplace(a)
        });
        for axis in 0..$rank {
            plan.forward_axis_complex_inplace(&mut data, axis);
            sample(&format!("axis{axis}"), &mut data, restore, |a| {
                plan.forward_axis_complex_inplace(a, axis)
            });
        }
        let mut aux = vec![zero; count];
        sample("leto_pair", &mut data, restore, |a| {
            let x = a.as_slice_mut().expect("dense input");
            <$f>::transpose_complex_matrices(x, &mut aux, 1, n, count / n)
                .expect("valid benchmark geometry");
            <$f>::transpose_complex_matrices(&aux, x, 1, count / n, n)
                .expect("valid benchmark geometry");
        });
        sample("copy", &mut data, restore, |a| {
            aux.copy_from_slice(black_box(a.as_slice().expect("dense seed")))
        });
        black_box(&aux);
        let line = FftPlan1D::<$f>::new(Shape1D::new(n).expect("valid benchmark geometry"));
        let mut input = vec![zero; n];
        input[0] = one;
        line.forward_complex_slice_inplace(&mut input);
        sample("lines", &mut data, restore, |a| {
            for lane in a.as_slice_mut().expect("dense input").chunks_exact_mut(n) {
                line.forward_complex_slice_inplace(lane);
            }
        });
    }};
}

pub(super) fn run(case: &str) {
    if case == "runtime" {
        let ((), (ns, calls, bytes)) = measure(moirai::initialize);
        println!("runtime,{ns},{calls},{bytes}");
        return;
    }
    let (precision, size) = case.split_once('-').expect("APOLLO_ND=f32-64 or similar");
    let n = size.parse::<usize>().expect("numeric axis length");
    macro_rules! shape {
        ($f:ty) => {{
            let impulse = |origin: bool| Complex::<$f>::new(if origin { 1. } else { 0. }, 0.);
            match n {
                64 => probe!(
                    $f,
                    n,
                    3,
                    Array3,
                    leto::Array3::from_shape_fn([n; 3], |i| impulse(i == [0; 3])),
                    FftPlan3D::<$f>::new(Shape3D::new(n, n, n).expect("valid benchmark geometry"))
                ),
                256 | 1024 => probe!(
                    $f,
                    n,
                    2,
                    Array2,
                    leto::Array2::from_shape_fn([n; 2], |i| impulse(i == [0; 2])),
                    FftPlan2D::<$f>::new(Shape2D::new(n, n).expect("valid benchmark geometry"))
                ),
                _ => panic!("unsupported size"),
            }
        }};
    }
    match precision {
        "f32" => shape!(f32),
        "f64" => shape!(f64),
        _ => panic!("unsupported precision"),
    }
}
