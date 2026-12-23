//! Operation-owned tables for one four-step transform length.

use crate::application::execution::kernel::components::batched::{planar_applies, PlanarState};
use crate::application::execution::kernel::mixed_radix::MixedRadixScalar;
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::sync::{Arc, OnceLock};
use std::thread::LocalKey;

pub(super) struct RowTables<C> {
    pub(super) first: Arc<[C]>,
    pub(super) second: Arc<[C]>,
}

pub(super) enum Decomposition<F: MixedRadixScalar> {
    Planar(PlanarState<F>),
    Odd {
        child: Box<FourStepState<F>>,
        combine: OnceLock<Arc<[F::Complex]>>,
    },
    Matrix {
        first_len: usize,
        second_len: usize,
        rows: [OnceLock<RowTables<F::Complex>>; 2],
        matrix: OnceLock<Arc<[F::Complex]>>,
    },
}

/// Lazily initialized tables retained by a four-step plan or operation.
pub(crate) struct FourStepState<F: MixedRadixScalar> {
    pub(super) len: usize,
    pub(super) decomposition: Decomposition<F>,
}

impl<F: MixedRadixScalar<Complex = eunomia::Complex<F>>> FourStepState<F> {
    #[must_use]
    pub(crate) fn new(len: usize) -> Self {
        assert!(
            len.is_power_of_two() && len >= 4,
            "invariant: four-step state requires a power of two of at least four"
        );
        let decomposition = if planar_applies(len) {
            Decomposition::Planar(PlanarState::new(len))
        } else if len.trailing_zeros() % 2 == 1 && len >= 512 {
            Decomposition::Odd {
                child: Box::new(Self::new(len / 2)),
                combine: OnceLock::new(),
            }
        } else {
            let log2 = len.trailing_zeros();
            let first_len = 1usize << (log2 / 2);
            let second_len = 1usize << (log2 - log2 / 2);
            Decomposition::Matrix {
                first_len,
                second_len,
                rows: [OnceLock::new(), OnceLock::new()],
                matrix: OnceLock::new(),
            }
        };
        Self { len, decomposition }
    }

    /// Sized ND lanes use the planar decomposition. Other decompositions
    /// keep their existing lazy policy.
    pub(crate) fn prepare_planar_forward(&self) {
        if let Decomposition::Planar(planar) = &self.decomposition {
            planar.prepare_forward();
        }
    }

    pub(super) fn row_tables<const INVERSE: bool>(
        rows: &[OnceLock<RowTables<F::Complex>>; 2],
        first_len: usize,
        second_len: usize,
    ) -> &RowTables<F::Complex> {
        rows[usize::from(INVERSE)].get_or_init(|| RowTables {
            first: if INVERSE {
                F::cached_twiddle_inv(first_len)
            } else {
                F::cached_twiddle_fwd(first_len)
            },
            second: if INVERSE {
                F::cached_twiddle_inv(second_len)
            } else {
                F::cached_twiddle_fwd(second_len)
            },
        })
    }
}

/// Largest length whose state the stateless route retains per thread.
///
/// The plan route retains the state it selects inside the plan. The stateless
/// route has no plan, so without retention every call rebuilt the
/// decomposition — measured at roughly 23 allocations and 9 KiB per f64
/// length-256 call, a cost the ND lane passes paid per lane. The retained
/// lengths are exactly the stateless route's working set (the f64 sized
/// dispatch diverts to four-step from 256 upward, and the lane-owner
/// mechanism takes over above 1024 in ND passes); at 4096 a state retains
/// well under 200 KiB, and the power-of-two ladder admits at most five
/// lengths per precision. Larger lengths are constructed per call, as
/// before: retaining unbounded states is the plan route's business.
const STATE_CACHE_MAX_LEN: usize = 4096;

/// Retained stateless-route states for one precision, keyed by length.
type StateCache<F> = RefCell<FxHashMap<usize, Arc<FourStepState<F>>>>;

thread_local! {
    static FOUR_STEP_STATES_F32: StateCache<f32> = RefCell::new(FxHashMap::default());
    static FOUR_STEP_STATES_F64: StateCache<f64> = RefCell::new(FxHashMap::default());
}

mod cache_sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// The thread-local cache a scalar precision retains stateless-route
/// four-step states in, one per concrete precision.
pub(crate) trait FourStepStateCache: cache_sealed::Sealed + MixedRadixScalar {
    const CACHE: &'static LocalKey<StateCache<Self>>;
}

impl FourStepStateCache for f32 {
    const CACHE: &'static LocalKey<StateCache<Self>> = &FOUR_STEP_STATES_F32;
}

impl FourStepStateCache for f64 {
    const CACHE: &'static LocalKey<StateCache<Self>> = &FOUR_STEP_STATES_F64;
}

/// The four-step state for `len` on this thread, constructing and retaining
/// it on first use at cacheable lengths.
///
/// The returned state is the same object across calls at one length, so its
/// lazily built tables are built once. Execution is unchanged: the state is
/// immutable configuration plus `OnceLock` tables, executed through `&self`
/// exactly as the plan route already shares one state across tasks.
pub(crate) fn cached_state<F>(len: usize) -> Arc<FourStepState<F>>
where
    F: MixedRadixScalar<Complex = eunomia::Complex<F>> + FourStepStateCache,
{
    if len > STATE_CACHE_MAX_LEN {
        return Arc::new(FourStepState::new(len));
    }
    F::CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        Arc::clone(
            cache
                .entry(len)
                .or_insert_with(|| Arc::new(FourStepState::new(len))),
        )
    })
}
