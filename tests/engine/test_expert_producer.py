"""Ensure private ordering, individual carries and specialization identity matter."""

import struct

import pytest

from ironmule import expert_table
from ironmule._experience_store import sha
from lab.portable_gpu import dream_lanes510_verify as reader
from lab.portable_gpu import dream_lanes511_activity as active


def public_fixture(key, ids):
    n, counts, dst, inverse = reader.permutation(ids)
    data = bytearray(active.exact(key, ids))
    data.extend(struct.pack(f"<{n * 16}I", *inverse, *dst))
    for e, low, high, decision in expert_table.reference(counts):
        tag = (
            expert_table.word(reader.LAYOUT, e, max(0, decision))
            if key == "tagged"
            else 0
        )
        data.extend(expert_table.ROW.pack(e, low, high, tag))
    return bytes(data)


@pytest.mark.parametrize(
    ("key", "receipt", "expected"),
    [
        (
            "plain",
            "02e69ba2d1d30b3884553d50426db70be287fb53bffdb885b561528b08d99fc6",
            0,
        ),
        (
            "tagged",
            "38fcf2f9194913376cfed4b8598096462f226a61a6455e36df4fa83e95109605",
            128,
        ),
    ],
)
def test_against_sealed_interpreter_and_compensating_carry_fault(
    key, receipt, expected
):
    # Domain run 159. Digest came from isolated execution. Do not regenerate
    # it from the independent expectation if the schedule changes.
    ids = bytes(248 + (5 * j + i) % 8 for i in range(256) for j in range(8))
    raw = public_fixture(key, ids)
    assert sha(raw) == receipt
    clean = active.audit(key, ids, raw)
    assert clean["grouped"] == expected and not clean["hardware"]
    bad = bytearray(raw)
    for expert, delta in ((248, 1), (249, -1)):
        pos = (expert + 1) * reader.BLOCK.size - 4
        value = struct.unpack_from("<I", raw, pos)[0]
        struct.pack_into("<I", bad, pos, value + delta)
    assert reader.audit(key, ids, bytes(bad))["metrics"] == clean["metrics"]
    with pytest.raises(ValueError, match="individual activity"):
        active.audit(key, ids, bytes(bad))


def test_same_expert_counts_do_not_imply_equal_activity():
    first, second = bytes(range(8)), bytes(range(8, 16))
    left = first * 8 + second * 8
    right = (first + second) * 8

    def verify(data):
        return active.audit("tagged", data, public_fixture("tagged", data))

    a, b = verify(left), verify(right)
    assert a["map"] == b["map"] and a["table"] == b["table"]
    assert a["metrics"]["issued"] == b["metrics"]["issued"]
    assert a["permutation"] != b["permutation"]
    assert a["metrics"]["enabled"] != b["metrics"]["enabled"]
    with pytest.raises(ValueError):
        active.audit("tagged", left, public_fixture("tagged", right))


def test_partial_token_and_unseen_duplicate_are_not_valid_panels():
    ids = bytes(range(8)) * 22
    for invalid in (
        ids[:8],
        ids[:-1],
        ids + b"\x07",
        ids[:-1] + b"\x06",
        bytes(range(8)) * 257,
    ):
        with pytest.raises(ValueError):
            active.exact("plain", invalid)
