use super::super::super::twiddle_table::{build_twiddle_table, TwiddleOutput};
use super::tables::{global_get_or_insert_weak, prune_expired};
use eunomia::{Complex32, Complex64};
use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::sync::{Arc, Weak};
use std::thread::LocalKey;

static TWIDDLE_FWD_PRECISE_CACHE: std::sync::LazyLock<RwLock<FxHashMap<usize, Weak<[Complex64]>>>> =
    std::sync::LazyLock::new(|| RwLock::new(FxHashMap::default()));
static TWIDDLE_INV_PRECISE_CACHE: std::sync::LazyLock<RwLock<FxHashMap<usize, Weak<[Complex64]>>>> =
    std::sync::LazyLock::new(|| RwLock::new(FxHashMap::default()));
static TWIDDLE_FWD_REDUCED_CACHE: std::sync::LazyLock<RwLock<FxHashMap<usize, Weak<[Complex32]>>>> =
    std::sync::LazyLock::new(|| RwLock::new(FxHashMap::default()));
static TWIDDLE_INV_REDUCED_CACHE: std::sync::LazyLock<RwLock<FxHashMap<usize, Weak<[Complex32]>>>> =
    std::sync::LazyLock::new(|| RwLock::new(FxHashMap::default()));

thread_local! {
    static TL_FWD_PRECISE: RefCell<FxHashMap<usize, Weak<[Complex64]>>> =
        RefCell::new(FxHashMap::with_capacity_and_hasher(8, Default::default()));
    static TL_INV_PRECISE: RefCell<FxHashMap<usize, Weak<[Complex64]>>> =
        RefCell::new(FxHashMap::with_capacity_and_hasher(8, Default::default()));
    static TL_FWD_REDUCED: RefCell<FxHashMap<usize, Weak<[Complex32]>>> =
        RefCell::new(FxHashMap::with_capacity_and_hasher(8, Default::default()));
    static TL_INV_REDUCED: RefCell<FxHashMap<usize, Weak<[Complex32]>>> =
        RefCell::new(FxHashMap::with_capacity_and_hasher(8, Default::default()));

    #[expect(clippy::missing_const_for_thread_local, reason = "Counterbalanced mixed-radix benchmarks favor lazy cache initialization")]
    static TL_FWD_PRECISE_POW2: Pow2Tables<Complex64> = Pow2Tables(RefCell::new([const { None }; 32]));
    #[expect(clippy::missing_const_for_thread_local, reason = "Counterbalanced mixed-radix benchmarks favor lazy cache initialization")]
    static TL_INV_PRECISE_POW2: Pow2Tables<Complex64> = Pow2Tables(RefCell::new([const { None }; 32]));
    #[expect(clippy::missing_const_for_thread_local, reason = "Counterbalanced mixed-radix benchmarks favor lazy cache initialization")]
    static TL_FWD_REDUCED_POW2: Pow2Tables<Complex32> = Pow2Tables(RefCell::new([const { None }; 32]));
    #[expect(clippy::missing_const_for_thread_local, reason = "Counterbalanced mixed-radix benchmarks favor lazy cache initialization")]
    static TL_INV_REDUCED_POW2: Pow2Tables<Complex32> = Pow2Tables(RefCell::new([const { None }; 32]));
}

declare_weak_cache_store! {
    sealed_mod: fwd_sealed,
    sealed_trait: TwiddleFwdStoreSealed,
    store_trait: TwiddleFwdStore,
    extra_bounds: [Clone, 'static],
    key: usize,
    val_precise: Weak<[Complex64]>,
    val_reduced: Weak<[Complex32]>,
    val_self: Weak<[Self]>,
    tl_get: twiddle_tl_fwd_get,
    tl_insert: twiddle_tl_fwd_insert,
    global: twiddle_global_fwd,
    global_ret_self: RwLock<FxHashMap<usize, Weak<[Self]>>>,
    tl_precise: TL_FWD_PRECISE,
    tl_reduced: TL_FWD_REDUCED,
    global_precise: TWIDDLE_FWD_PRECISE_CACHE,
    global_reduced: TWIDDLE_FWD_REDUCED_CACHE,
}

declare_weak_cache_store! {
    sealed_mod: inv_sealed,
    sealed_trait: TwiddleInvStoreSealed,
    store_trait: TwiddleInvStore,
    extra_bounds: [Clone, 'static],
    key: usize,
    val_precise: Weak<[Complex64]>,
    val_reduced: Weak<[Complex32]>,
    val_self: Weak<[Self]>,
    tl_get: twiddle_tl_inv_get,
    tl_insert: twiddle_tl_inv_insert,
    global: twiddle_global_inv,
    global_ret_self: RwLock<FxHashMap<usize, Weak<[Self]>>>,
    tl_precise: TL_INV_PRECISE,
    tl_reduced: TL_INV_REDUCED,
    global_precise: TWIDDLE_INV_PRECISE_CACHE,
    global_reduced: TWIDDLE_INV_REDUCED_CACHE,
}

/// Per-thread handles to power-of-two tables, indexed by `log2 n`.
///
/// # Retention policy (round 2)
///
/// The general maps and the global cache retain only weak references:
/// ownership is the caller's, and a transient fetch that retains nothing
/// rebuilds the table on every call (measured at pad 512: a 15 us rebuild
/// against a ~1.3 us transform; at pad 32768, ~0.94 ms). These slots are
/// the bounded exception. A slot holds its table **strongly** while the
/// table is at most [`STRONG_POW2_TABLE_MAX_BYTES`] bytes, and weakly
/// above that, so the retention is capped by construction:
///
/// - per table: 512 KiB (f64 tables up to n = 32768, f32 to n = 65536);
/// - per direction and scalar: the geometric sum over admissible slots
///   is under ~1 MiB;
/// - per thread, all four slot sets together: under ~4 MiB worst case,
///   and in practice only the sizes the thread actually requested.
///
/// Eviction is slot replacement (one table per `log2 n`) and thread
/// exit, which drops the thread-locals. There is deliberately no strong
/// retention in the global map or the general thread-local maps: their
/// key space is unbounded, so a strong entry there could not carry this
/// bound. Tables above the cap keep the weak contract — they die with
/// their last owner and rebuild identically (see the tests).
pub(crate) struct Pow2Tables<C>(RefCell<[Option<Pow2Slot<C>>; 32]>);

/// One power-of-two slot entry: strong while the table is under the
/// retention cap, weak above it.
enum Pow2Slot<C> {
    Strong(Arc<[C]>),
    Weak(Weak<[C]>),
}

/// Byte cap for strong retention of one power-of-two twiddle table.
/// A table for `n` holds `n - 1` entries, so this admits f64 tables to
/// n = 32768 (524,272 bytes) and f32 tables to n = 65536.
const STRONG_POW2_TABLE_MAX_BYTES: usize = 512 * 1024;

/// The thread-local twiddle slots one transform direction of one element owns.
///
/// Every key names a `thread_local!` declared above.
pub(crate) struct TwiddleSlotKeys<C: 'static> {
    pow2: &'static LocalKey<Pow2Tables<C>>,
}

mod slots_sealed {
    /// Binds a complex element to its thread-local twiddle slots.
    ///
    /// Rust has no generic statics, so the slots each element owns are the
    /// one per-element fact; everything done with them is written once, in
    /// the blanket [`TwiddleStore`](super::TwiddleStore) implementation.
    pub(crate) trait TwiddleSlots: Sized + 'static {
        const FWD: super::TwiddleSlotKeys<Self>;
        const INV: super::TwiddleSlotKeys<Self>;
    }
}

impl slots_sealed::TwiddleSlots for Complex64 {
    const FWD: TwiddleSlotKeys<Self> = TwiddleSlotKeys {
        pow2: &TL_FWD_PRECISE_POW2,
    };
    const INV: TwiddleSlotKeys<Self> = TwiddleSlotKeys {
        pow2: &TL_INV_PRECISE_POW2,
    };
}

impl slots_sealed::TwiddleSlots for Complex32 {
    const FWD: TwiddleSlotKeys<Self> = TwiddleSlotKeys {
        pow2: &TL_FWD_REDUCED_POW2,
    };
    const INV: TwiddleSlotKeys<Self> = TwiddleSlotKeys {
        pow2: &TL_INV_REDUCED_POW2,
    };
}

/// Combined twiddle-cache trait: inherits fwd+inv cache dispatch and adds
/// the table builders and the thread-local slot accessors.
pub(crate) trait TwiddleStore: TwiddleFwdStore + TwiddleInvStore {
    fn build_twiddle_fwd(n: usize) -> Vec<Self>;
    fn build_twiddle_inv(n: usize) -> Vec<Self>;

    fn twiddle_tl_fwd_get_pow2(idx: usize) -> Option<Arc<[Self]>>;
    fn twiddle_tl_fwd_insert_pow2(idx: usize, v: Arc<[Self]>);
    fn twiddle_tl_inv_get_pow2(idx: usize) -> Option<Arc<[Self]>>;
    fn twiddle_tl_inv_insert_pow2(idx: usize, v: Arc<[Self]>);
}

#[inline]
fn slot_get_pow2<C>(keys: &TwiddleSlotKeys<C>, idx: usize) -> Option<Arc<[C]>> {
    keys.pow2.with(|c| {
        c.0.borrow()[idx].as_ref().and_then(|slot| match slot {
            Pow2Slot::Strong(table) => Some(Arc::clone(table)),
            Pow2Slot::Weak(table) => table.upgrade(),
        })
    })
}

fn sweep_pow2<C>(keys: &TwiddleSlotKeys<C>) {
    keys.pow2.with(|c| {
        for slot in c.0.borrow_mut().iter_mut() {
            if matches!(slot, Some(Pow2Slot::Weak(table)) if table.strong_count() == 0) {
                *slot = None;
            }
        }
    });
}

#[inline]
fn slot_insert_pow2<C>(keys: &TwiddleSlotKeys<C>, idx: usize, v: Arc<[C]>) {
    let slot = if v.len() * std::mem::size_of::<C>() <= STRONG_POW2_TABLE_MAX_BYTES {
        Pow2Slot::Strong(v)
    } else {
        Pow2Slot::Weak(Arc::downgrade(&v))
    };
    keys.pow2.with(|c| {
        let mut slots = c.0.borrow_mut();
        for existing in slots.iter_mut() {
            if matches!(existing, Some(Pow2Slot::Weak(table)) if table.strong_count() == 0) {
                *existing = None;
            }
        }
        slots[idx] = Some(slot);
    });
}

impl<C> TwiddleStore for C
where
    C: TwiddleFwdStore + TwiddleInvStore + slots_sealed::TwiddleSlots + TwiddleOutput,
{
    #[inline]
    fn build_twiddle_fwd(n: usize) -> Vec<C> {
        build_twiddle_table(n, -1.0)
    }
    #[inline]
    fn build_twiddle_inv(n: usize) -> Vec<C> {
        build_twiddle_table(n, 1.0)
    }
    #[inline]
    fn twiddle_tl_fwd_get_pow2(idx: usize) -> Option<Arc<[C]>> {
        slot_get_pow2(&C::FWD, idx)
    }
    #[inline]
    fn twiddle_tl_fwd_insert_pow2(idx: usize, v: Arc<[C]>) {
        slot_insert_pow2(&C::FWD, idx, v);
    }
    #[inline]
    fn twiddle_tl_inv_get_pow2(idx: usize) -> Option<Arc<[C]>> {
        slot_get_pow2(&C::INV, idx)
    }
    #[inline]
    fn twiddle_tl_inv_insert_pow2(idx: usize, v: Arc<[C]>) {
        slot_insert_pow2(&C::INV, idx, v);
    }
}

#[inline]
fn pow2_slot_index(n: usize) -> Option<usize> {
    n.is_power_of_two()
        .then(|| n.trailing_zeros() as usize)
        .filter(|&i| i < 32)
}

#[inline]
pub(crate) fn cached_twiddle_fwd<C: TwiddleStore>(n: usize) -> Arc<[C]> {
    let pow2_idx = pow2_slot_index(n);
    if let Some(idx) = pow2_idx {
        if let Some(tw) = C::twiddle_tl_fwd_get_pow2(idx) {
            #[cfg(feature = "cache-profiling")]
            super::profiler::get().twiddle_fwd_precise.tl_hit();
            return tw;
        }
    } else if let Some(tw) = C::twiddle_tl_fwd_get(n).and_then(|table| table.upgrade()) {
        #[cfg(feature = "cache-profiling")]
        super::profiler::get().twiddle_fwd_precise.tl_hit();
        return tw;
    }
    #[cfg(feature = "cache-profiling")]
    super::profiler::get().twiddle_fwd_precise.global_hit();
    let cached = C::twiddle_global_fwd()
        .read()
        .get(&n)
        .and_then(Weak::upgrade);
    let tw = if let Some(tw) = cached {
        tw
    } else {
        #[cfg(feature = "cache-profiling")]
        super::profiler::get().twiddle_fwd_precise.miss();
        let built = Arc::from(C::build_twiddle_fwd(n));
        global_get_or_insert_weak(C::twiddle_global_fwd(), n, built)
    };
    if let Some(idx) = pow2_idx {
        C::twiddle_tl_fwd_insert_pow2(idx, Arc::clone(&tw));
    } else {
        C::twiddle_tl_fwd_insert(n, Arc::downgrade(&tw));
    }
    tw
}

#[inline]
pub(crate) fn cached_twiddle_inv<C: TwiddleStore>(n: usize) -> Arc<[C]> {
    let pow2_idx = pow2_slot_index(n);
    if let Some(idx) = pow2_idx {
        if let Some(tw) = C::twiddle_tl_inv_get_pow2(idx) {
            #[cfg(feature = "cache-profiling")]
            super::profiler::get().twiddle_inv_precise.tl_hit();
            return tw;
        }
    } else if let Some(tw) = C::twiddle_tl_inv_get(n).and_then(|table| table.upgrade()) {
        #[cfg(feature = "cache-profiling")]
        super::profiler::get().twiddle_inv_precise.tl_hit();
        return tw;
    }
    #[cfg(feature = "cache-profiling")]
    super::profiler::get().twiddle_inv_precise.global_hit();
    let cached = C::twiddle_global_inv()
        .read()
        .get(&n)
        .and_then(Weak::upgrade);
    let tw = if let Some(tw) = cached {
        tw
    } else {
        #[cfg(feature = "cache-profiling")]
        super::profiler::get().twiddle_inv_precise.miss();
        let built = Arc::from(C::build_twiddle_inv(n));
        global_get_or_insert_weak(C::twiddle_global_inv(), n, built)
    };
    if let Some(idx) = pow2_idx {
        C::twiddle_tl_inv_insert_pow2(idx, Arc::clone(&tw));
    } else {
        C::twiddle_tl_inv_insert(n, Arc::downgrade(&tw));
    }
    tw
}

pub(super) fn prune_thread_local() {
    TL_FWD_PRECISE.with(|c| prune_expired(&mut c.borrow_mut()));
    TL_INV_PRECISE.with(|c| prune_expired(&mut c.borrow_mut()));
    TL_FWD_REDUCED.with(|c| prune_expired(&mut c.borrow_mut()));
    TL_INV_REDUCED.with(|c| prune_expired(&mut c.borrow_mut()));
    sweep_pow2(&<Complex64 as slots_sealed::TwiddleSlots>::FWD);
    sweep_pow2(&<Complex64 as slots_sealed::TwiddleSlots>::INV);
    sweep_pow2(&<Complex32 as slots_sealed::TwiddleSlots>::FWD);
    sweep_pow2(&<Complex32 as slots_sealed::TwiddleSlots>::INV);
}

#[cfg(test)]
pub(super) fn test_fwd_precise_state(n: usize) -> (bool, bool, bool) {
    let slot_present = n
        .is_power_of_two()
        .then(|| n.trailing_zeros() as usize)
        .filter(|&i| i < 32)
        .is_some_and(|idx| TL_FWD_PRECISE_POW2.with(|c| c.0.borrow()[idx].is_some()));
    (
        TWIDDLE_FWD_PRECISE_CACHE.read().contains_key(&n),
        TL_FWD_PRECISE.with(|c| c.borrow().contains_key(&n)),
        slot_present,
    )
}

#[inline]
pub(crate) fn with_twiddle_fwd<C: TwiddleStore, R>(n: usize, f: impl FnOnce(&[C]) -> R) -> R {
    let tw = cached_twiddle_fwd::<C>(n);
    f(&tw)
}

#[inline]
pub(crate) fn with_twiddle_inv<C: TwiddleStore, R>(n: usize, f: impl FnOnce(&[C]) -> R) -> R {
    let tw = cached_twiddle_inv::<C>(n);
    f(&tw)
}

#[cfg(test)]
mod tests {
    use super::{cached_twiddle_fwd, cached_twiddle_inv, with_twiddle_fwd, with_twiddle_inv};
    use eunomia::Complex64;
    use std::sync::Arc;

    #[test]
    fn borrowed_access_is_tied_to_a_live_owner() {
        // A table above the strong-retention cap lives in a weak slot,
        // exactly like the general maps: it dies with its last owner.
        // (The table builder serves power-of-two lengths only, so the
        // weak contract is exercised at 2^18, over the 512 KiB cap.)
        let forward = cached_twiddle_fwd::<Complex64>(1 << 18);
        let released_forward = Arc::downgrade(&forward);
        let expected_forward = forward[7];
        let observed_forward = with_twiddle_fwd::<Complex64, _>(1 << 18, |table| {
            assert_eq!(table.as_ptr(), forward.as_ptr());
            table[7]
        });
        assert_eq!(observed_forward, expected_forward);
        drop(forward);
        assert!(released_forward.upgrade().is_none());
        assert_eq!(
            with_twiddle_fwd::<Complex64, _>(1 << 18, |table| table[7]),
            expected_forward,
            "a stale weak index must rebuild the same table"
        );

        let inverse = cached_twiddle_inv::<Complex64>(1 << 18);
        let released_inverse = Arc::downgrade(&inverse);
        let expected_inverse = inverse[11];
        assert_eq!(
            with_twiddle_inv::<Complex64, _>(1 << 18, |table| table[11]),
            expected_inverse
        );
        drop(inverse);
        assert!(released_inverse.upgrade().is_none());
    }

    #[test]
    fn pow2_slots_strongly_retain_small_tables_only() {
        // Under the byte cap the slot keeps the table alive after the
        // fetching owner drops: a later fetch returns the same allocation
        // instead of rebuilding.
        let forward = cached_twiddle_fwd::<Complex64>(64);
        let released_forward = Arc::downgrade(&forward);
        let ptr = forward.as_ptr();
        let expected_forward = forward[7];
        drop(forward);
        let retained = released_forward
            .upgrade()
            .expect("a small PoT table is strongly retained by its slot");
        assert_eq!(retained.as_ptr(), ptr);
        assert_eq!(retained[7], expected_forward);
    }
}
