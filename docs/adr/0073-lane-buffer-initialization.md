# ADR 0073: Lane buffer initialization and ownership

Status: Accepted

## Contract

`LaneBuffer<T>` exposes exactly `len` initialized, exclusively owned elements.
Its slice address equals the requested lane modulo 4096 and is aligned for `T`.
The backing layout is nonempty, bounds the complete slice, and is reused for
deallocation. Every owned element is dropped before backing storage is freed,
including zero-sized elements and unwinding from an element destructor.

## Decision

Require the existing `bytemuck::Zeroable` safety contract only on `zeros`.
`Default` does not mean all-zero bytes are valid and cannot justify this API.
`from_slice` retains `T: Copy` and copies directly into raw storage before any
typed reference is formed; it therefore accepts nonzero integers and references.
Use `max(4096, align_of::<T>())` for the lane origin, with the lane still required
to be a multiple of `align_of::<T>()`. Over-aligned types can use lane zero.
Keep backing storage in a separate owner so element-drop unwinding frees it.

Rejecting every over-aligned type would unnecessarily narrow the contract.
Requiring `Zeroable` on the buffer or copy constructor would likewise reject
valid copied values. A local zero-validity trait would duplicate bytemuck.

## Backing provider in 0.17.2

The zero-validity bound moved to `eunomia::Zeroable` in 0.17.1. The same
ownership contract applies. Use the workspace Mnemosyne allocator directly
for both calls. Ambient allocation depends on the executable and installing
a global allocator in a library would conflict with consumer policy.
The provider is a zero-sized value. No allocator pointer or dispatch table
is added to the buffer.

Let A be the required lane origin alignment and P the lesser of A and
Mnemosyne Core's segment size. Both are powers of two. For a P-aligned
allocation, rounding to A advances by a multiple of P in [0, A - P].
For payload size B reserve B + 4096 + (A - P), independent of lane L.
Since L < 4096, padding + L + B is strictly below the reserved length.
This covers the 4 MiB alignment regression above the provider's 2 MiB
cap without adding padding to ordinary layouts. Initialize only the
payload. The unused prefix and suffix are never exposed as elements.
Even an empty buffer has an in-bounds address. Keep the base and layout
until element destruction completes, including unwinding. Never free the
offset pointer. Invalid lanes and overflow fail before dispatch. Allocation
failure retains the constructor panic contract. The ownership integration
test checks provider hooks with the default process allocator, including
remote free and a buffer that survives the allocating thread.

## Migration and verification

The unpublished pre-1.0 `apollo-alloc` advances from 0.16.0 to 0.17.0 because
`zeros` gains a bound. Use a verified `Zeroable` implementation or `from_slice`
with initialized values. Enable num-complex's bytemuck support for existing FFT
benchmark scratch types; the timed closures and lane choices stay identical.
Verify compile-fail zero constructors, valid nonzero/reference copies, layout
alignment, lane bounds, overflow, empty/ZST storage, mutation, destruction,
destructor unwinding, Miri, and the repository CI gates.
