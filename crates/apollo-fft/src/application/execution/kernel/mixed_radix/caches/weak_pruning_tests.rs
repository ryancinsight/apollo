//! Verifies that expired weak entries are evicted from both global and
//! thread-local FFT table maps on miss/insert and during scratch release.

use super::{factors, four_step, pfa, rader, radices, twiddle};
use crate::application::execution::kernel::components::rader::bluestein::cached_bluestein_entry;
use crate::application::execution::kernel::components::resident::{
    test_contains_key_f64 as resident_contains_key_f64, ResidentPlanCache,
};
use crate::application::execution::kernel::mixed_radix::scalar::bluestein_cache::test_contains_key_f64 as bluestein_contains_key_f64;
use eunomia::Complex64;

#[test]
fn expired_weak_entries_are_pruned_across_all_fft_caches() {
    // Rader (order, spectrum, negacyclic, neg_twiddles)
    let order_a = (usize::MAX - 101, usize::MAX - 102);
    let order_b = (usize::MAX - 103, usize::MAX - 104);
    let spec_a = (usize::MAX - 105, 0, usize::MAX - 106);
    let spec_b = (usize::MAX - 107, 0, usize::MAX - 108);
    let neg_a = (usize::MAX - 109, 0, usize::MAX - 110);
    let neg_b = (usize::MAX - 111, 0, usize::MAX - 112);
    let tw_a = usize::MAX - 113;
    let tw_b = usize::MAX - 114;

    let o = rader::cached_rader_order(order_a, |_| vec![1, 2]);
    let s = rader::cached_rader_spectrum::<Complex64>(spec_a, |_| vec![Complex64::new(1.0, 0.0)]);
    let n = rader::cached_rader_negacyclic_spectra::<Complex64>(neg_a, |_| {
        (
            vec![Complex64::new(1.0, 0.0)],
            vec![Complex64::new(0.0, 1.0)],
        )
    });
    let t = rader::cached_rader_neg_twiddles::<Complex64>(tw_a, |_| vec![Complex64::new(0.0, 1.0)]);
    assert_eq!(
        rader::test_contains_keys(order_a, spec_a, neg_a, tw_a),
        (true, true, true, true, true, true, true, true)
    );
    drop((o, s, n, t));

    // One miss for each map prunes expired key `*_a` from both global and TLS maps.
    let o2 = rader::cached_rader_order(order_b, |_| vec![3, 4]);
    let s2 = rader::cached_rader_spectrum::<Complex64>(spec_b, |_| vec![Complex64::new(2.0, 0.0)]);
    let n2 = rader::cached_rader_negacyclic_spectra::<Complex64>(neg_b, |_| {
        (
            vec![Complex64::new(2.0, 0.0)],
            vec![Complex64::new(0.0, 2.0)],
        )
    });
    let t2 =
        rader::cached_rader_neg_twiddles::<Complex64>(tw_b, |_| vec![Complex64::new(0.0, 2.0)]);
    assert_eq!(
        rader::test_contains_keys(order_a, spec_a, neg_a, tw_a),
        (false, false, false, false, false, false, false, false)
    );
    drop((o2, s2, n2, t2));

    // Four-step
    let fs_a = (3, 5);
    let fs_b = (5, 7);
    let fs1 = four_step::cached_four_step_twiddles::<Complex64>(fs_a.0, fs_a.1);
    assert_eq!(four_step::test_contains_key(fs_a), (true, true));
    drop(fs1);
    let fs2 = four_step::cached_four_step_twiddles::<Complex64>(fs_b.0, fs_b.1);
    assert_eq!(four_step::test_contains_key(fs_a), (false, false));
    drop(fs2);

    // Radices (factorization returning Some(Arc<[usize]>))
    let r_a = 539 * 3;
    let r_b = 539 * 5;
    let rad1 = radices::cached_prime23_radices(r_a).expect("7 * 7 * 11 * 3 is supported");
    assert_eq!(radices::test_contains_key(r_a), (true, true));
    drop(rad1);
    let rad2 = radices::cached_prime23_radices(r_b).expect("7 * 7 * 11 * 5 is supported");
    assert_eq!(radices::test_contains_key(r_a), (false, false));
    drop(rad2);

    // PFA
    let pfa_a = (7, 9);
    let pfa_b = (11, 13);
    let p1 = pfa::cached_pfa_perm(pfa_a.0, pfa_a.1);
    assert_eq!(pfa::test_contains_key(pfa_a), (true, true));
    drop(p1);
    let p2 = pfa::cached_pfa_perm(pfa_b.0, pfa_b.1);
    assert_eq!(pfa::test_contains_key(pfa_a), (false, false));
    drop(p2);

    // Bluestein
    let bs_a = (1008, false, 1);
    let bs_b = (1012, false, 1);
    let b1 = cached_bluestein_entry::<f64, false>(1009, 1);
    assert_eq!(bluestein_contains_key_f64(bs_a), (true, true));
    drop(b1);
    let b2 = cached_bluestein_entry::<f64, false>(1013, 1);
    assert_eq!(bluestein_contains_key_f64(bs_a), (false, false));
    assert_eq!(bluestein_contains_key_f64(bs_b), (true, true));
    drop(b2);

    // Twiddle pow2 above the 512 KiB strong cap: never enters TL_FWD_PRECISE.
    let tw = twiddle::cached_twiddle_fwd::<Complex64>(1 << 18);
    assert_eq!(
        twiddle::test_fwd_precise_state(1 << 18),
        (true, false, true)
    );
    drop(tw);
    crate::release_thread_local_scratch();
    assert_eq!(
        twiddle::test_fwd_precise_state(1 << 18),
        (true, false, false)
    );
    let tw2 = twiddle::cached_twiddle_fwd::<Complex64>(1 << 19);
    assert_eq!(
        twiddle::test_fwd_precise_state(1 << 18),
        (false, false, false)
    );
    drop(tw2);

    // Resident plan cache (prune_thread_local clears expired weak entry).
    let res_key = (1024, false);
    let res = <f64 as ResidentPlanCache>::cached_resident_plan::<false>(1024);
    assert_eq!(resident_contains_key_f64(res_key), (true, true));
    drop(res);
    crate::release_thread_local_scratch();
    assert!(!resident_contains_key_f64(res_key).1);

    // Coprime factors below FLAT_CACHE_LIMIT (4096) never enter hash maps.
    let _ = factors::cached_coprime_factors(35);
    let _ = factors::cached_coprime_factors(4095);
    assert_eq!(factors::test_contains_key(35), (false, false));
    assert_eq!(factors::test_contains_key(4095), (false, false));
    let _ = factors::cached_coprime_factors(4097);
    assert_eq!(factors::test_contains_key(4097), (true, true));
}
