"""Check geometry, pointer carry and the identity of all copy destinations."""

from dataclasses import replace

import pytest

from ironmule import expert_packets as packet
from lab.portable_gpu import dream_packets554_cuda as code


@pytest.mark.parametrize(
    "layout",
    [
        packet.Layout(tile=64),
        packet.Layout(tile=32),
        packet.Layout(16, 256, 2, 64, 16, 80),
        packet.Layout(16, 512, 16, 128, 32, 144),
    ],
)
def test_scrambled_plane_and_offset_match_direct_address_with_high_bits(layout):
    # Independent reference, including a non-default packet count, K depth
    # and a stripe that flips plane at each step.
    lanes = layout.width // 16 - 1
    n = 2 * layout.tile * lanes // 256
    bases = (2**32 - 16, 23 * 2**32 - 176)
    sequence = packet.discover(layout, True, True)
    proof = packet.verify(layout, sequence)
    assert (
        proof["packets_checked"]
        == layout.experts * layout.rows * layout.depth * 2 * lanes
    )
    assert proof["max_byte"] == layout.end * layout.width - 1
    for i, rec in enumerate(sequence):
        half, j = divmod(i, n)
        for tid in (0, 1, 7, 8, 31, 32, 63, 64, 127, 128, 191, 224, 255):
            row, col = divmod(256 * j + tid, lanes)
            plane = (row // layout.stripe) & 1
            base = (layout.experts - 1) * layout.rows + layout.rows - layout.tile
            logical = (
                base
                + (row // (2 * layout.stripe)) * layout.stripe
                + row % layout.stripe
            )
            k = layout.depth - 2
            wanted = (
                bases[plane]
                + (logical * layout.depth + k + half) * layout.width
                + 16 * (col + 1)
            )
            use, anchor = packet.source(layout, tid, rec.row, k + rec.half)
            assert (
                bases[use] + base * layout.depth * layout.width + anchor + rec.offset
                == wanted
            )
    if layout.stripe == 32:
        assert proof["anchors"] > 1


def test_mutations_cannot_cross_planes_tiles_or_silently_duplicate_a_packet():
    layout = packet.Layout(tile=64)
    sequence = packet.discover(layout, True, True)
    for i, item in enumerate(sequence):
        for bad in (
            replace(item, offset=item.offset + 16),
            replace(item, half=1 - item.half),
            replace(item, row=(item.row + 1) % 4),
        ):
            with pytest.raises(ValueError):
                packet.verify(layout, sequence[:i] + (bad,) + sequence[i + 1 :])
    for value in (True, -16, 3, 65536):
        with pytest.raises(ValueError):
            packet.Packet(0, 0, value)
    for shape in (
        replace(layout, depth=1),
        replace(layout, width=16),
        replace(layout, width=112),
    ):
        with pytest.raises(ValueError):
            packet.discover(shape, True, True)


def test_one_variable_at_a_time_reaches_same_global_destinations():
    x = packet.Layout(tile=64)
    for i in range(4):
        sequence = packet.discover(x, bool(i & 1), bool(i & 2))
        audit = packet.verify(x, sequence)
        assert audit["anchors"] == (8, 2, 4, 1)[i]
        assert [p.offset for p in sequence] == [
            (step * 18432 if i & 1 else 0) + (half * 144 if i & 2 else 0)
            for half in range(2)
            for step in range(4)
        ]
    with pytest.raises(ValueError):
        packet.discover(x, True, 1)


def test_packet_compiler_binds_shared_rows_to_the_destinations():
    areas = {}
    for paired, n in ((False, 4), (True, 2)):
        areas[paired] = code.compose(paired, "3")
        body = areas[paired]
        assert (
            body.count("cp.async.cg.shared.global")
            == body.count("im275_q(r, tid%8)")
            == n
        )
        assert body.count("offset_x+(kb0-odd554),im275_writer_row(tid, 0),") == n
        for step in range(n):
            assert body.count(f"const int r=im275_writer_row(tid, {step});") == 1
            assert body.count(f'"n"({step * 18432}+odd554*144)') == 1
    assert areas[False].startswith(areas[True])
    with pytest.raises(ValueError):
        code.compose(True, "1")
    with pytest.raises(ValueError):
        code.compose(1, "3")
    with pytest.raises(ValueError):
        code.lower(b"fake", {"full": "0" * 64}, {"single": "1", "pair": "0"})


def test_no_search_without_profitable_front_end_residual():
    state = {
        "device": False,
        "service": False,
        "grant": False,
        "ttft": None,
        "issued": 5000,
        "next": "reduce_repeated_single_path_work",
        "single": 14,
        "bottleneck_in_counts": "single_front",
        "minimum": {"single": {"sites": 4}, "both": {"sites": 3}},
    }
    result = packet.plan(state)
    assert result["threshold"] == [4, 3] and result["grant"] is False
    assert len({(i["single"], i["pair"]) for i in result["layouts"]}) == 8
    for mod in (
        {"issued": 0},
        {"next": "pause"},
        {"single": 0},
        {"bottleneck_in_counts": "writer"},
    ):
        assert packet.plan(state | mod) == {"next": "pause", "grant": False}
    with pytest.raises(ValueError):
        packet.plan(state | {"grant": True})
    with pytest.raises(ValueError):
        code.proposal({"all": state}, {}, b"untrusted")
