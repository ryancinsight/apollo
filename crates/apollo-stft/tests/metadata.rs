//! Positive STFT counts across the public serialization boundary.
mod support;
use apollo_stft::{FrameLength, HopLength, StftConfig, StftError};
use serde_json::{from_str, from_value, json, to_value};

#[test]
fn a_zero_count_cannot_enter_through_metadata() {
    let _guard = support::trace();
    let invalid = tracing::info_span!("arrange").in_scope(|| {
        [
            json!({"frame_len":0,"hop_len":3,"sample_rate":null}),
            json!({"frame_len":9,"hop_len":0,"sample_rate":null}),
        ]
    });
    let (frame, hop, configs) = tracing::info_span!("act").in_scope(|| {
        (
            from_str::<FrameLength>("0"),
            from_str::<HopLength>("0"),
            invalid.map(from_value::<StftConfig>),
        )
    });
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(FrameLength::new(0), Err(StftError::EmptyFrameLength));
    assert_eq!(HopLength::new(0), Err(StftError::EmptyHopSize));
    assert!(frame.is_err(), "zero frame accepted: {frame:?}");
    assert!(hop.is_err(), "zero hop accepted: {hop:?}");
    assert!(configs.iter().all(Result::is_err));
}

#[test]
fn positive_counts_preserve_the_wire_shape_and_full_range() {
    let _guard = support::trace();
    for (n, h) in [(1, 1), (9, 3), (usize::MAX, usize::MAX - 1)] {
        let wire = tracing::info_span!("arrange", n, h).in_scope(|| {
            json!({
                "frame_len":n, "hop_len":h, "sample_rate":null
            })
        });
        let config = tracing::info_span!("act")
            .in_scope(|| from_value::<StftConfig>(wire.clone()).expect("positive geometry"));
        let _assert = tracing::info_span!("assert").entered();
        assert_eq!(config.frame_len(), n);
        assert_eq!(config.hop_len(), h);
        assert_eq!(
            config,
            StftConfig::new(
                FrameLength::new(n).expect("frame"),
                HopLength::new(h).expect("hop")
            )
        );
        assert_eq!(to_value(config).expect("serialize"), wire);
        assert_eq!(to_value(config.frame()).expect("frame count"), json!(n));
        assert_eq!(to_value(config.hop()).expect("hop count"), json!(h));
    }
}

#[test]
fn decoded_counts_reach_plan_geometry_checks() {
    let _guard = support::trace();
    for hop in [3, 9] {
        let config = tracing::info_span!("arrange", hop).in_scope(|| {
            from_value::<StftConfig>(json!({"frame_len":8,"hop_len":hop,"sample_rate":null}))
                .expect("positive counts")
        });
        let plan = tracing::info_span!("act")
            .in_scope(|| apollo_stft::StftPlan::new(config.frame(), config.hop()));
        let _assert = tracing::info_span!("assert").entered();
        if hop == 3 {
            // Centered frames at 0, 3, 6, 9, 12, 15 and 18.
            assert_eq!(plan.expect("valid geometry").frame_count(17), 7);
        } else {
            assert!(matches!(plan, Err(StftError::HopExceedsFrame)));
        }
    }
}
