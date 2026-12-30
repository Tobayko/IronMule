"""Full-rank joins, including tails and same-expert permutation errors."""

import struct

import pytest

from ironmule import expert_binding as binding
from ironmule import expert_codec, expert_table, expert_tiles
from ironmule._experience_store import sha

LAYOUT = expert_codec.Format(13, False, True, False, True)


def material(routes):
    hist = expert_tiles.from_ranks(routes)
    order = sorted(range(len(routes)), key=routes.__getitem__)
    reverse = [0] * len(order)
    for i, label in enumerate(order):
        reverse[label] = i
    perm = struct.pack(f"<{2 * len(routes)}I", *reverse, *order)
    table = b"".join(
        expert_table.ROW.pack(e, low, hi, expert_table.word(LAYOUT, e, max(code, 0)))
        for e, low, hi, code in expert_table.reference(hist)
    )
    return routes, perm, table


def bind(rows):
    a, b, c = rows
    return binding.bind(
        a,
        b,
        c,
        LAYOUT,
        expected_ids=sha(a),
        expected_order=sha(b),
        expected_table=sha(c),
    )


def test_cover_each_slot_and_each_original_rank_across_seams():
    for length in (2, 7, 8, 9, 15, 16, 17, 26, 37, 55, 83, 127, 253, 256):
        routes = bytes(
            (index * 19 + 3 * (row % 4) if index else 247) % 256
            for row in range(length)
            for index in range(8)
        )
        groups = bind(material(routes))
        assert sorted(slot for g in groups for slot in g.slots) == list(
            range(length + 256)
        )
        assert sorted(label for g in groups for label in g.labels) == list(
            range(length * 8)
        )
        for expert in set(routes):
            ordered = [k for k in range(len(routes)) if routes[k] == expert]
            hits = [v for v in groups if v.width and v.expert == expert]
            assert [
                j for v in sorted(hits, key=lambda v: v.low) for j in v.labels
            ] == ordered
            assert len(hits) == (len(ordered) + 15) // 16


def test_resealed_unstable_or_incomplete_scatter_is_refused():
    routes, perm, table = material(bytes(range(8)) * 17)
    count = len(routes)
    words = list(struct.unpack(f"<{count * 2}I", perm))
    # Keep both maps bijective and mutually inverse, but reverse two
    # positions of the same expert. Counts and selected IDs are identical.
    words[0], words[8] = words[8], words[0]
    words[count], words[count + 1] = words[count + 1], words[count]
    swapped = struct.pack(f"<{2 * count}I", *words)
    for bad in (swapped, perm[:-1], bytes(len(perm)), b"\xff" * 4 + perm[4:]):
        with pytest.raises(ValueError):
            bind((routes, bad, table))
    for pos in (0, 12, 16 * 17 + 12, len(table) - 4):
        altered = table[:pos] + bytes([table[pos] ^ 1]) + table[pos + 1 :]
        with pytest.raises(ValueError):
            bind((routes, perm, altered))
    with pytest.raises(ValueError):
        binding.bind(
            routes,
            perm,
            table,
            None,
            expected_ids=sha(routes),
            expected_order=sha(perm),
            expected_table=sha(table),
        )
