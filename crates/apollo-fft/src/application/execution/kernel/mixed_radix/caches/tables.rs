//! The two table shapes every cache family here is built from.

use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hash};
use std::sync::{Arc, LazyLock, Weak};

/// A process-wide cache table behind a read-write lock, built on first use.
pub(super) type SharedTable<K, V> = LazyLock<RwLock<FxHashMap<K, V>>>;

/// A thread-local cache table.
pub(super) type LocalTable<K, V> = RefCell<FxHashMap<K, V>>;

/// The empty shared table, for a `static` initializer.
pub(super) const fn shared_table<K, V>() -> SharedTable<K, V> {
    LazyLock::new(|| RwLock::new(FxHashMap::default()))
}

/// Reports whether a weak cache entry still references a live owner.
pub(crate) trait WeakEntry {
    fn is_live(&self) -> bool;
}

impl<T: ?Sized> WeakEntry for Weak<T> {
    #[inline]
    fn is_live(&self) -> bool {
        self.strong_count() != 0
    }
}

impl<A: ?Sized, B: ?Sized> WeakEntry for (Weak<A>, Weak<B>) {
    #[inline]
    fn is_live(&self) -> bool {
        self.0.strong_count() != 0 && self.1.strong_count() != 0
    }
}

impl<T: ?Sized> WeakEntry for Option<Weak<T>> {
    #[inline]
    fn is_live(&self) -> bool {
        match self {
            Some(weak) => weak.strong_count() != 0,
            None => true,
        }
    }
}

/// Drops expired weak entries so dead `ArcInner` control blocks and payloads
/// are deallocated instead of pinned in the map.
#[inline]
pub(crate) fn prune_expired<K, V: WeakEntry, S>(map: &mut HashMap<K, V, S>) {
    map.retain(|_, value| value.is_live());
}

/// Prunes expired weak entries from a thread-local map before inserting `value`.
#[inline]
pub(crate) fn local_insert_pruned<K: Eq + Hash, V: WeakEntry, S: BuildHasher>(
    map: &mut HashMap<K, V, S>,
    key: K,
    value: V,
) {
    prune_expired(map);
    map.insert(key, value);
}

/// Inserts `built` weakly into a shared map after double-checking and pruning
/// expired entries under the write lock.
#[inline]
pub(crate) fn global_get_or_insert_weak<K: Copy + Eq + Hash, T: ?Sized>(
    index: &RwLock<FxHashMap<K, Weak<T>>>,
    key: K,
    built: Arc<T>,
) -> Arc<T> {
    let mut index = index.write();
    if let Some(value) = index.get(&key).and_then(Weak::upgrade) {
        value
    } else {
        prune_expired(&mut index);
        index.insert(key, Arc::downgrade(&built));
        built
    }
}
