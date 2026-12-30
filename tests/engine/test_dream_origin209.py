"""A driver edge and a final sync are invisible in a kernel-only export."""

import json

import pytest

from lab.portable_gpu import dream_origin211 as origin

KEY = "0000000000000063" + "f" * 48
TRACK = (0, 1, 7, 11, 7)
WIRE = b"""M 99 10 29 11 7 1 1 3 0 0 1
E 1 99
E 1 99
E 2 99
A 2 211 1 11 7 11 21 0
A 1 307 1 11 7 13 16 0
A 2 165 2 11 7 22 25 0
C 2 211 1 1 0 0
C 1 307 1 1 0 0
C 1 307 1 1 1 0
C 2 211 1 1 1 0
C 2 165 2 1 0 0
C 2 165 2 1 1 0
K 1 19 23 0 1 7 1 1 1 1 1 1 fixture
"""


def check(wire):
    return origin.events(wire, KEY, TRACK)


def test_one_launch_has_two_distinct_host_edges_without_double_charge():
    raw, info = check(WIRE)
    events = json.loads(raw)["traceEvents"]
    assert [ev["cat"] for ev in events] == [
        "kernel",
        "cuda_driver",
        "cuda_runtime",
        "user_annotation",
    ]
    assert [origin.reader.date_ns(ev["dur"]) for ev in events] == [4, 3, 10, 19]
    assert info["api"] == 3 and info["callbacks"] == 6 and info["sync"] == [22, 25]
    origin.observer.frame.cohort.events(raw, KEY, TRACK)


def test_epoch_shift_invisible_in_projection_is_visible_in_receipt():
    offset = 2**60 + 173
    rows = []
    for line in WIRE.splitlines():
        parts = line.split(b" ")
        for i in {b"M": [2, 3], b"A": [6, 7], b"K": [2, 3]}.get(parts[0], []):
            parts[i] = str(int(parts[i]) + offset).encode()
        rows.append(b" ".join(parts))
    shifted = b"\n".join(rows) + b"\n"
    left, right = check(WIRE), check(shifted)
    assert left[0] == right[0] and left[1]["wire"] != right[1]["wire"]
    assert origin.seal(KEY, (WIRE,) * 6) != origin.seal(KEY, (WIRE,) * 5 + (shifted,))


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        (b"E 1 99", b"E 1 98", "foreign external"),
        (b"E 1 99", b"E 2 99", "foreign or duplicate"),
        (b"E 1 99\n", b"", "missing records"),
        (b"3 0 0 1\n", b"3 0 1 1\n", "incomplete drain"),
        (b"3 0 0 1\n", b"2 0 0 1\n", "incomplete drain"),
        (b"1 1 3 0", b"1 2 3 0", "incomplete drain"),
        (b"211 1 11 7", b"211 1 11 6", "foreign or duplicate"),
        (b"13 16 0", b"13 16 1", "foreign or duplicate"),
        (b"13 16 0", b"10 16 0", "ambiguous nested"),
        (b"13 16 0", b"20 21 0", "ambiguous nested"),
        (b"A 2 211", b"A 2 311", "foreign or duplicate"),
        (b"A 2 165", b"A 2 211", "no final sync"),
        (b"22 25 0", b"21 22 0", "no final sync"),
        (b"22 25 0", b"20 25 0", "no final sync"),
        (b"C 2 211 1 1 0", b"C 2 211 1 1 1", "callback order"),
        (b"C 1 307 1 1 0", b"C 1 307 1 8 0", "failed callback"),
        (b"C 1 307 1 1 1 0", b"C 1 307 1 1 1 1", "failed callback"),
        (b"C 1 307", b"C 1 442", "callback order"),
        (b"K 1 19", b"K 2 19", "reordered launch"),
        (b"23 0 1 7", b"23 0 2 7", "foreign kernel"),
        (b"23 0 1 7", b"23 0 1 8", "foreign kernel"),
        (b"fixture", b"fixture\x00", "bad symbol"),
        (b"19 23", b"19 24", "no error"),
        (b"19 23", b"19 30", "foreign kernel"),
        (b"19 23", b"19 00023", "invalid wire"),
        (b"19 23", b"19 18446744073709551616", "wire overflow"),
    ],
)
def test_corruptions(old, new, reason):
    changed = WIRE.replace(old, new, 1)
    assert changed != WIRE
    if reason == "no error":
        # A different valid duration needs the out-of-band receipt.
        assert check(changed)[0] != check(WIRE)[0]
        return
    with pytest.raises(ValueError, match=reason):
        check(changed)


def test_ticket_track_and_pass_order_are_not_interchangeable():
    with pytest.raises(ValueError, match="wrong marker"):
        origin.events(WIRE, "1" * 64, TRACK)
    with pytest.raises(ValueError, match="missing receipt"):
        origin.events(WIRE, KEY, (False, 1, 7, 11, 7))
    with pytest.raises(ValueError, match="six full"):
        origin.seal(KEY, (WIRE,) * 5)
    trial = WIRE.replace(b"19 23", b"19 24")
    assert origin.seal(KEY, (trial,) + (WIRE,) * 5) != origin.seal(
        KEY, (WIRE,) * 5 + (trial,)
    )
