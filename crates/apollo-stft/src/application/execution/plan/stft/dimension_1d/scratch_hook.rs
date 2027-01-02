//! The worker idle hook that releases idle STFT scratch, registered once per
//! process with Moirai.
//!
//! Moirai runs registered hooks on each worker before it parks
//! (`moirai::register_idle_hook`), from a fixed registry of
//! `moirai::MAX_IDLE_HOOKS` slots. Apollo-STFT takes one slot the first time
//! an [`super::StftPlan`] is built or any thread-local STFT scratch pool is
//! accessed, and records the outcome: a refused registration is not fatal,
//! since every transform still runs, but idle scratch then waits for explicit
//! [`release_scratch`] / [`release_thread_local_scratch`] calls at quiescent
//! boundaries, which [`thread_local_scratch_hook_registered`] lets a runtime
//! owner detect.

use std::sync::OnceLock;

/// Whether the release holds a registry slot, decided on the first attempt.
static HOOK_REGISTERED: OnceLock<bool> = OnceLock::new();

/// Registers the release with Moirai once per process and reports whether it
/// holds a slot.
pub(crate) fn ensure_registered() -> bool {
    *HOOK_REGISTERED
        .get_or_init(|| moirai::register_idle_hook(release_thread_local_scratch).is_ok())
}

/// Whether the idle-scratch release runs on Moirai's workers.
///
/// Registers the release on the first call. `false` means Moirai refused the
/// registration because its `MAX_IDLE_HOOKS` slots were already taken by other
/// consumers in the process; transforms are unaffected, and idle scratch is
/// then reclaimed only by explicit [`release_scratch`] /
/// [`release_thread_local_scratch`] calls.
#[must_use]
pub fn thread_local_scratch_hook_registered() -> bool {
    ensure_registered()
}

/// Releases idle STFT scratch capacity held by the current thread.
///
/// Call this at a quiescent boundary on each long-lived worker after its STFT
/// workload has completed. The function affects only the current thread's
/// thread-local pools; calling it from a coordinator does not reach worker
/// pools. It does not invalidate a live scratch borrow.
pub fn release_thread_local_scratch() {
    ensure_registered();
    super::windowing::release_thread_local_scratch();
}

/// Alias for [`release_thread_local_scratch`], draining all 9 thread-local
/// STFT scratch pools on the calling thread.
pub fn release_scratch() {
    release_thread_local_scratch();
}

#[cfg(test)]
mod tests {
    use super::super::{
        inverse_real_lane_workspace_capacity, inverse_wola_workspace_capacities,
        typed_workspace_capacities, windowing::thread_local_scratch_capacity, StftPlan,
        HERMES_WINDOW_FRAME_THRESHOLD,
    };
    use apollo_fft::PrecisionProfile;
    use eunomia::{assert_relative_eq, Complex32};
    use leto::Array1;

    #[test]
    fn stft_plan_registers_idle_hook() {
        let _plan = StftPlan::new(
            crate::FrameLength::new(8).expect("frame"),
            crate::HopLength::new(4).expect("hop"),
        )
        .expect("valid plan");
        assert!(crate::thread_local_scratch_hook_registered());
    }

    #[test]
    fn release_scratch_drains_all_nine_pools_and_preserves_roundtrip() {
        let frame_len = HERMES_WINDOW_FRAME_THRESHOLD;
        let hop_len = frame_len / 2;
        let signal_len = frame_len * 2;
        let plan = StftPlan::new(
            crate::FrameLength::new(frame_len).expect("frame"),
            crate::HopLength::new(hop_len).expect("hop"),
        )
        .expect("valid plan");

        let signal32 = Array1::from(
            (0..signal_len)
                .map(|i| (i as f32 * 0.1).sin())
                .collect::<Vec<_>>(),
        );
        let spectrum_len = plan.frame_count(signal_len) * plan.spectrum_len();
        let mut spectrum32 = Array1::<Complex32>::zeros([spectrum_len]);
        plan.forward_typed_into(
            &signal32,
            &mut spectrum32,
            PrecisionProfile::LOW_PRECISION_F32,
        )
        .expect("typed forward");

        let mut recovered32 = Array1::<f32>::zeros([signal_len]);
        plan.inverse_typed_into(
            &spectrum32,
            signal_len,
            &mut recovered32,
            PrecisionProfile::LOW_PRECISION_F32,
        )
        .expect("typed inverse");

        let typed_caps = typed_workspace_capacities();
        let wola_caps = inverse_wola_workspace_capacities();
        let real_lane_cap = inverse_real_lane_workspace_capacity();
        assert!(typed_caps.0 > 0);
        assert!(typed_caps.1 > 0);
        assert!(typed_caps.2 > 0);
        assert!(typed_caps.3 > 0);
        assert!(wola_caps.0 > 0);
        assert!(wola_caps.1 > 0);
        assert!(wola_caps.2 > 0);
        assert!(wola_caps.3 > 0);
        assert!(real_lane_cap > 0);
        assert!(thread_local_scratch_capacity() > 0);

        crate::release_scratch();

        assert_eq!(typed_workspace_capacities(), (0, 0, 0, 0));
        assert_eq!(inverse_wola_workspace_capacities(), (0, 0, 0, 0));
        assert_eq!(inverse_real_lane_workspace_capacity(), 0);
        assert_eq!(thread_local_scratch_capacity(), 0);

        // Subsequent transforms still work accurately after draining.
        let signal64 = Array1::from(
            (0..signal_len)
                .map(|i| (i as f64 * 0.1).sin())
                .collect::<Vec<_>>(),
        );
        let spectrum64 = plan.forward(&signal64).expect("forward after release");
        let recovered64 = plan
            .inverse(&spectrum64, signal_len)
            .expect("inverse after release");
        for (actual, expected) in recovered64.iter().zip(signal64.iter()) {
            assert_relative_eq!(actual, expected, epsilon = 1.0e-8);
        }
    }
}
