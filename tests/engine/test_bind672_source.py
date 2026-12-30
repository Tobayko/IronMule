"""The registered compiler message cannot become executable input."""

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_bind672_source as resolver


def test_registered_definition_and_template_lines_are_not_interchangeable():
    # Saved compiler coordinates. The reference is the previous template line.
    locations = [
        (1028, 85),
        (1621, 638),
        (2030, 1027),
        (2623, 1620),
        (3032, 2029),
        (3653, 2622),
        (4076, 3031),
        (4637, 3652),
        (5030, 4075),
        (5631, 4636),
        (6044, 5029),
        (6645, 5630),
        (7058, 6043),
        (7687, 6644),
    ]
    positions = [
        (line, ("im_send631_7", "im_fold631_7")[j % 2], prior)
        for j, (line, prior) in enumerate(locations)
    ]
    assert sha(resolver.expected(positions)) == resolver.FAILED
    for i, (line, name, old) in enumerate(positions):
        for bad in (
            (line - 1, name, old),
            (line, name, old + 1),
            (line, "im_other", old),
        ):
            changed = positions[:i] + [bad] + positions[i + 1 :]
            assert sha(resolver.expected(changed)) != resolver.FAILED
    with pytest.raises(ValueError):
        resolver.diagnosis(None, b"unknown", resolver.expected(positions))


def test_identifiers_cannot_redirect_a_repair_to_another_proposal():
    for k in ("652", "657", "672", "665\n", 665, None):
        with pytest.raises(ValueError):
            resolver.VariantSet(k)
    for k, original in (("665", resolver.scale), ("669", resolver.uniform)):
        family = resolver.VariantSet(k)
        assert family.arms() == original.arms()
        assert [family.symbol(a) for a in family.arms()] == [
            original.symbol(a) for a in original.arms()
        ]
        with pytest.raises(ValueError):
            family.probe(original.Variant(0), b"another parent")
        with pytest.raises(ValueError):
            resolver.evidence(None, b"another unit")
