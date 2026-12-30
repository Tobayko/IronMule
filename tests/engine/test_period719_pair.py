"""An address permutation must bind the actual entire pair of operands."""

import pytest

from lab.portable_gpu import dream_period719_host as reader
from lab.portable_gpu import dream_period720_audit as audit


def test_both_expert_planes_must_match_the_selected_image():
    variant = reader.reader.full.builder.Variant(5)
    raw = reader.packing.old.synthetic()[: reader.PAIR]
    packed = reader.packing.independent(reader.FORM, raw)
    tag = reader.FORM.fingerprint
    proof = reader.bind(variant, raw, packed, tag)
    assert proof["image"] == reader.reader.RECEIPT
    assert len(set(proof["planes"])) == 2
    assert not any(proof[k] for k in ("device", "service", "grant", "eligible"))
    for offset in (0, reader.PAIR // 2 - 1, reader.PAIR // 2, reader.PAIR - 1):
        changed = bytearray(packed)
        changed[offset] ^= 1
        with pytest.raises(ValueError):
            reader.bind(variant, raw, bytes(changed), tag)
    for wrong in (
        raw,
        packed[:-1],
        packed[reader.packing.PLANE :] + packed[: reader.packing.PLANE],
    ):
        with pytest.raises(ValueError):
            reader.bind(variant, raw, wrong, tag)
    with pytest.raises(ValueError):
        reader.bind(variant, raw, packed, "0" * 64)


def test_reject_overlapping_truncated_and_differently_aligned_weights():
    variant = reader.reader.full.builder.Variant(5)
    size = reader.packing.PLANE * 256
    assert reader.geometry(variant, (0x1000, 0x1000 + size)) == reader.FORM.fingerprint
    for roots in (
        (0x1000, 0x1000 + size - 32),
        (0x1000, 2**64 - size + 32),
        (0x1010, 0x1000 + size + 32),
    ):
        with pytest.raises(ValueError):
            reader.geometry(variant, roots)
    with pytest.raises(ValueError):
        reader.geometry(reader.reader.full.builder.Variant(4))


@pytest.mark.parametrize(
    "width, expected", [(1, 10220), (8, 10220), (9, 6120), (16, 6120)]
)
def test_header_changes_both_bank_carries_only_in_first_block_of_expert_zero(
    width, expected
):
    def group(expert):
        return audit.group.Case(
            26,
            expert,
            0,
            0,
            1 if width > 8 else audit.group.MISSING,
            tuple(range(width)),
            0,
            0,
        )

    active = group(0)
    assert audit.carries(active, 0)[0] == expected
    for case, block in ((active, 1), (group(255), 0)):
        assert audit.carries(case, block) == audit.parent.carries(case, block)
    assert audit.carries(active, 0)[1:] == audit.parent.carries(active, 0)[1:]
