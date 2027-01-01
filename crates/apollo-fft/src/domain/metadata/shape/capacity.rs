//! A positive product fits iff every prefix fits. Check zeros first to
//! preserve the first invalid axis even if an earlier prefix overflows.
use super::{ApolloError, ApolloResult};

const fn count<const N: usize>(axes: [usize; N]) -> Option<usize> {
    let mut n = 1usize;
    let mut i = 0;
    while i < N {
        match n.checked_mul(axes[i]) {
            Some(next) => n = next,
            None => return None,
        }
        i += 1;
    }
    Some(n)
}

#[inline]
pub(super) fn validate<const N: usize>(
    axes: [usize; N],
    names: [&'static str; N],
) -> ApolloResult<()> {
    if let Some(index) = axes.iter().position(|&n| n == 0) {
        return Err(ApolloError::validation(names[index], "0", "must be > 0"));
    }
    if count(axes).is_none() {
        return Err(ApolloError::validation(
            "shape",
            format!("{axes:?}"),
            "element count must fit usize",
        ));
    }
    Ok(())
}

/// The scalar-independent descriptor carries no allocation policy. At plan
/// construction the actual complex element layout is known. Reject before
/// building twiddles or scratch, including for a const-generic plan.
#[inline]
pub(crate) const fn require_storage<T, const N: usize>(axes: [usize; N]) {
    // Static empty plans have no storage (StaticFftPlan1D::is_empty).
    // Dynamic descriptors already reject zero axes.
    let mut axis = 0;
    while axis < N {
        if axes[axis] == 0 {
            return;
        }
        axis += 1;
    }
    let Some(n) = count(axes) else {
        panic!("FFT element count overflow")
    };

    assert!(
        core::alloc::Layout::array::<T>(n).is_ok(),
        "FFT complex storage exceeds the layout limit"
    );
}
