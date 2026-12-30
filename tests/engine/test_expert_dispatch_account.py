"""Cross the 32-bit probe boundary with live and zero-filled Q8 reads."""

import pytest

from ironmule import expert_compact_carry as parent
from ironmule import expert_dispatch_account as account


def test_every_legal_compact_address_with_zero_fill():
    for pitch in (2, 4):
        policy = account.Bound(pitch, pitch)
        for live in range(1, pitch + 1):
            for low in range(2049 - live):
                # The address in a masked vector is the first packet of its slab.
                base = 2**32 - 272 + 144 * low
                count = sum(
                    (base + 144 * 2048 * slab + 16 * (i if i < 9 * live else 0)) >> 32
                    for slab in range(16)
                    for i in range(9 * pitch)
                )
                assert account.activation(policy, low, live) == count
    for low, live in (
        (-1, 2),
        (0, 0),
        (2048, 1),
        (2047, 2),
        (1, 5),
        (True, 1),
        (0, 3.0),
    ):
        with pytest.raises(ValueError):
            account.activation(policy, low, live)


def test_other_paths_preserve_all_five_carries_and_physical_bounds():
    old, updated = account.Bound(4, 2), account.Bound(4, 4)
    for legacy in (False, True):
        for width in range(9 if legacy else 17):
            for low, slot in ((0, 0), (1, 1), (2, 2), (2048 - width, 511)):
                g = account.Group(
                    0 if not low else 255,
                    low,
                    slot,
                    17 if width > 8 else None,
                    tuple(range(width)),
                )
                for block in range(16 if width > 8 else 8):
                    before = parent.predict(256, g, block, legacy)
                    assert before == account.predict(old, 256, g, block, legacy)
                    proposal = account.predict(updated, 256, g, block, legacy)
                    if width in (3, 4) and not legacy:
                        assert proposal.activation == before.activation - 540 - (
                            36 if low >= 2 else 0
                        )
                        assert (
                            proposal.values()[:1] + proposal.values()[2:]
                            == before.values()[:1] + before.values()[2:]
                        )
                    else:
                        assert proposal == before
    with pytest.raises(ValueError):
        account.predict(updated, 16, account.Group(1, 126, 3, None, (0, 1, 2)), 0)
