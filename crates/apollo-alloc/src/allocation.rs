use mnemosyne::Mnemosyne;
use mnemosyne_core::constants::SEGMENT_SIZE;
use std::alloc::{GlobalAlloc, Layout};
use std::ptr::NonNull;

pub(crate) const PAGE_ALIGNMENT: usize = 4096;

/// Owns backing storage independently of the initialized element owner.
pub(crate) struct Allocation {
    pub(crate) base: NonNull<u8>,
    pub(crate) layout: Layout,
}

impl Allocation {
    pub(crate) fn for_elements<T>(len: usize, lane: usize) -> (Self, NonNull<T>) {
        assert!(
            lane < PAGE_ALIGNMENT,
            "invariant: lane {lane} fits in one page"
        );
        let alignment = core::mem::align_of::<T>();
        assert_eq!(
            lane % alignment,
            0,
            "invariant: lane {lane} aligns {alignment}"
        );
        let bytes = len
            .checked_mul(core::mem::size_of::<T>())
            .expect("invariant: lane buffer size fits usize");
        // For an alignment A above the provider limit P, the P-aligned base
        // needs at most A - P extra bytes because P divides A.
        let required = PAGE_ALIGNMENT.max(alignment);
        let provided = required.min(SEGMENT_SIZE);
        let layout = Layout::from_size_align(
            bytes
                .checked_add(PAGE_ALIGNMENT + (required - provided))
                .expect("invariant: lane overallocation fits usize"),
            provided,
        )
        .expect("invariant: lane allocation size fits isize");
        // SAFETY: `layout` has non-zero size and valid alignment. Successful
        // allocation is exclusively owned here until deallocated by Drop.
        let base = unsafe { Mnemosyne.alloc(layout) };
        let allocation = Self {
            base: NonNull::new(base).expect("invariant: lane backing allocation succeeds"),
            layout,
        };
        let padding = if required > provided {
            allocation.base.as_ptr().align_offset(required)
        } else {
            0
        };
        assert!(
            padding <= required - provided,
            "alignment exceeds reserved space"
        );
        // SAFETY: padding + lane + bytes < layout.size(). The rounded start
        // is page- and T-aligned, and lane preserves the element alignment.
        let data = unsafe { allocation.base.add(padding + lane).cast() };
        (allocation, data)
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // SAFETY: this is the live allocator pointer/layout pair, freed once
        // after element destruction (also when an element destructor unwinds).
        unsafe { Mnemosyne.dealloc(self.base.as_ptr(), self.layout) };
    }
}
