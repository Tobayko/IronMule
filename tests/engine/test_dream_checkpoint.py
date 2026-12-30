"""Private journal frames are bounded and tied to the exact predecessor."""

from zlib import compress

import pytest

from lab.portable_gpu import dream_checkpoint as store


def test_tail_grows_across_block_boundary_without_losing_unchanged_pages():
    parent = b"x" * store.CHUNK
    updated = b"y" * store.PAGE + parent[store.PAGE :] + bytes(store.PAGE)
    delta = store.pack(parent, updated)
    assert store.restore(parent, delta) == updated
    assert store.restore(updated, store.pack(updated, updated)) == updated
    with pytest.raises(ValueError):
        store.pack(updated, parent)
    with pytest.raises(ValueError):
        store.restore(updated[: len(parent)], delta)
    for raw in (delta[:-1], delta + b"!", delta[:44] + bytes(32) + delta[76:]):
        with pytest.raises(ValueError):
            store.restore(parent, raw)


def test_refuse_duplicate_page_and_unbounded_or_ambiguous_frames():
    zero = bytes(store.PAGE)
    prev = zero * 2
    new = b"x" * store.PAGE
    delta = store.pack(prev, new + zero)
    change = store.INDEX.pack(0) + new
    for count, payload in (
        (
            2,
            compress(change * 2),
        ),  # Same final digest if duplicate writes were allowed.
        (1, compress(change) + compress(b"")),
        (1, compress(change + bytes(store.CHUNK))),
        (1, compress(store.INDEX.pack(2) + new)),
        (1, b"bad"),
        (3, compress(change)),
    ):
        with pytest.raises(ValueError):
            store.restore(
                prev,
                delta[: store.HEADER.size]
                + store.PART.pack(count, len(payload))
                + payload,
            )
    magic, _, origin, target = store.HEADER.unpack_from(delta)
    with pytest.raises(ValueError):
        store.restore(
            prev,
            store.HEADER.pack(magic, store.MAX + store.PAGE, origin, target)
            + delta[store.HEADER.size :],
        )
