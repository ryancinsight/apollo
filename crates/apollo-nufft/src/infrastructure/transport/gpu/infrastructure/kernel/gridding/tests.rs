//! Cost, storage and lifetime checks on the production coordinate plan.

use super::plan::Plan;
use crate::infrastructure::transport::gpu::verification::{local::trace, support::backend};
use crate::verification::allocations::count_allocations;
use crate::{NufftGpuBuffers1D, UniformDomain1D};
use eunomia::{Complex32, Complex64};
use proptest::prelude::*;
use tracing::info_span;

#[test]
fn issue_783_support_and_storage() {
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    let positions: Vec<_> = (0..10_000)
        .map(|i| ((i * 40503 + 53) % 65536) as f32 / 65536.0)
        .collect();
    let mut plan = Plan::new(
        [2048],
        [1.0],
        6,
        9.0 * std::f32::consts::PI,
        crate::infrastructure::kernel::kaiser_bessel::i0(9.0 * std::f64::consts::PI) as f32,
        positions.len(),
        128 << 20,
    )
    .expect("valid coordinate plan");
    drop(arrange);
    let (result, allocations) =
        info_span!("act").in_scope(|| count_allocations(|| plan.rebuild(&positions, |x| [x])));
    let _assert = info_span!("assert").entered();
    result.expect("rebuild coordinate plan");
    assert_eq!(allocations, 0);
    let (offsets, rest) = plan.words.split_at(plan.params.records as usize);
    let (ids, data) = rest.split_at(positions.len());
    assert_eq!(offsets.len(), 343);
    assert_eq!(offsets.first(), Some(&0));
    assert_eq!(offsets.last(), Some(&10_000));
    let mut seen = vec![false; positions.len()];
    let mut candidates = 0;
    let mut taps = 0;
    let mut nonzero = 0;
    for (bin, pair) in offsets.windows(2).enumerate() {
        let list = &ids[pair[0] as usize..pair[1] as usize];
        assert!(list.windows(2).all(|w| w[0] < w[1]));
        let bin_len = 6.min(2048 - 6 * bin);
        candidates += list.len() * (bin_len + 11);
        for (slot, &id) in list.iter().enumerate() {
            let id = id as usize;
            assert!(!std::mem::replace(&mut seen[id], true));
            let start = data[2 * (pair[0] as usize + slot)] as usize;
            assert_eq!(start / 6, bin);
            let t = f64::from(positions[id]) * 2048.0;
            for j in 0..12 {
                let d = ((start + j) % 2048) as f64 - t;
                let distance = (d - 2048.0 * (d / 2048.0).round()).abs();
                assert!(distance <= 6.0);
                taps += 1;
                nonzero += usize::from(distance < 6.0);
            }
        }
    }
    assert!(seen.into_iter().all(|hit| hit));
    assert_eq!(taps, 120_000);
    assert_eq!(
        nonzero,
        120_000
            - positions
                .iter()
                .filter(|&&x| (x * 2048.0).fract() == 0.0)
                .count()
    );
    assert!(candidates <= 170_000);
    assert_eq!(std::mem::size_of_val(plan.words.as_slice()), 121_372);
    assert_eq!(plan.positions.capacity() * size_of::<f32>(), 40_000);
    assert_eq!(taps * size_of::<f32>(), 480_000);
}

#[test]
fn occupancy_boundary_and_coordinate_reuse() {
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    let Some(gpu) = backend() else { return };
    // 65536 cells exceed the portable 65535 workgroups per dimension.
    // A sample at 3/8 has an eight-mode phase cycle with nontrivial signs.
    let n = 32768;
    let plan = gpu.plan_1d(
        UniformDomain1D::new(
            n,
            aequitas::systems::si::quantities::Length::from_base(1.0 / n as f64),
        )
        .expect("positive line spacing"),
        2,
        6,
    );
    let mut workspace =
        NufftGpuBuffers1D::new(gpu.device(), &plan, 65).expect("prepare NUFFT workspace");
    let mut output = vec![Complex64::default(); n];
    let mut modes = vec![Complex32::default(); n];
    modes[1] = Complex32::new(0.5, -0.25);
    let mut samples = [Complex64::default(); 65];
    let mut points = [0.375; 65];
    let values = [Complex32::new(1.0, 0.5); 65];
    drop(arrange);
    for (iteration, count) in [63, 64, 65, 65, 63].into_iter().enumerate() {
        let act = info_span!("act", iteration, count).entered();
        if iteration == 3 {
            points.fill(-0.125);
        }
        let x = &points[..count];
        gpu.execute_fast_type1_1d_with_buffers(&mut workspace, x, &values[..count], &mut output)
            .expect("gridded Type-1");
        let saved = output.clone();
        gpu.execute_fast_type2_1d_with_buffers(&mut workspace, &modes, x, &mut samples[..count])
            .expect("gridded Type-2");
        gpu.execute_fast_type1_1d_with_buffers(&mut workspace, x, &values[..count], &mut output)
            .expect("gridded Type-1");
        drop(act);
        let _assert = info_span!("assert", iteration, count).entered();
        assert_eq!(workspace.local.uploads, iteration + 1);
        assert_eq!(workspace.local.plan.peak, count as u32);
        assert_eq!(saved, output);
        let theta = std::f64::consts::TAU * f64::from(x[0]);
        let sum = Complex64::new(count as f64, 0.5 * count as f64);
        let atom = Complex64::new(theta.cos(), theta.sin());
        // Unit mode and DC, with one alias allowance plus one complex
        // butterfly (8 operations) per radix-2 stage and a serial sum.
        let nu = f64::from(f32::EPSILON) * f64::from(8 * 16 + 2 * count as u32) / 2.0;
        let bound = 1e-6 + nu / (1.0 - nu);
        assert!((output[0] - sum).norm() <= bound * sum.norm());
        assert!((output[1] - atom.conj() * sum).norm() <= bound * sum.norm());
        let expected = atom * Complex64::new(0.5, -0.25);
        assert!(samples[..count]
            .iter()
            .all(|v| (*v - expected).norm() <= bound * expected.norm()));
    }
}

proptest! {
    #[test]
    fn stable_bins_preserve_every_sample(m in 2usize..257, width in 2usize..12,
        points in prop::collection::vec(-1024i16..1024,0..129)) {
        let _trace=trace();
        let mut plan=info_span!("arrange").in_scope(|| {
            let beta=1.5*std::f64::consts::PI*width as f64;
            Plan::new([m],[m as f64],width,beta as f32,
              crate::infrastructure::kernel::kaiser_bessel::i0(beta) as f32,points.len(),128<<20).expect("valid coordinate plan")
        });
        let x: Vec<_>=points.iter().map(|v|f32::from(*v)/4.0).collect();
        info_span!("act").in_scope(||plan.rebuild(&x,|v|[v])).expect("finite coordinates");
        let _assert=info_span!("assert").entered();
        let (offsets,rest)=plan.words.split_at(plan.params.records as usize);
        let (order,records)=rest.split_at(points.len());
        let mut expected:Vec<_>=(0..points.len() as u32).collect();
        let first=|id:u32| (i32::from(points[id as usize]).div_euclid(4)+1-width as i32).rem_euclid(m as i32) as u32;
        expected.sort_by_key(|&id|first(id)/width as u32);
        prop_assert_eq!(order,expected);
        for (b,pair) in offsets.windows(2).enumerate() {
            for (slot,&id) in order[pair[0] as usize..pair[1] as usize].iter().enumerate() {
                prop_assert_eq!(records[2*(pair[0] as usize+slot)],first(id));
                prop_assert_eq!(first(id) as usize/width,b);
            }
        }
    }
}

#[test]
fn binding_limit_includes_coordinates_and_separate_axis_tables() {
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    let beta = 9.0 * std::f64::consts::PI;
    let build = |capacity, limit| {
        Plan::<(f32, f32, f32), 3>::new(
            [128; 3],
            [1.0; 3],
            6,
            beta as f32,
            crate::infrastructure::kernel::kaiser_bessel::i0(beta) as f32,
            capacity,
            limit,
        )
    };
    drop(arrange);
    let act = info_span!("act").entered();
    let metadata = 4 * (22_u64.pow(3) + 1 + 7);
    let small = build(1, metadata);
    let short = build(1, metadata - 1);
    let weights = 4 * 12 * 10_000;
    let exact = build(10_000, weights);
    let narrow = build(10_000, weights - 1);
    let overflow = build(usize::MAX, u64::MAX);
    drop(act);
    let _assert = info_span!("assert").entered();
    assert_eq!(
        small.expect("exact index bytes").words.len() as u64 * 4,
        metadata
    );
    assert_eq!(
        exact.expect("exact weight bytes").words.len(),
        22_usize.pow(3) + 1 + 70_000
    );
    for rejected in [short, narrow, overflow] {
        assert!(matches!(
            rejected,
            Err(crate::NufftWgpuError::InvalidPlan { .. })
        ));
    }
}

#[test]
fn exact_integer_survives_rounded_grid_product() {
    let _trace = trace();
    let arrange = info_span!("arrange").entered();
    // With dx=x/65536 and n=49153 the physical period is exactly
    // representable. x is 131072 grid cells, or cell 32766 modulo 98306.
    // The rounded product (x%period)*98306 loses one bit before division.
    let x = 1.0_f32.next_down();
    let period = f64::from(x) * 49153.0 / 65536.0;
    drop(arrange);
    let [below, hit, above] = info_span!("act").in_scope(|| {
        [x.next_down(), x, x.next_up()].map(|point| super::plan::stencil(point, period, 98306, 2))
    });
    let _assert = info_span!("assert").entered();
    assert_eq!(hit, (32765, 0.0));
    assert_eq!(below.0, 32764);
    assert!(below.1 > 0.5 && below.1 < 1.0);
    assert_eq!(above.0, 32765);
    assert!(above.1 > 0.0 && above.1 < 0.5);
}
