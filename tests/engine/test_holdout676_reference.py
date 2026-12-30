"""An unseen expert, an unused bank and an old layer are different evidence."""

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_holdout676_reference as witness


def test_missing_new_operators_or_wrong_plane_cannot_be_credited():
    banks = {str(i): [sha(bytes((i, j))) for j in (0, 1)] for i in range(256)}
    counts = [0] + [90] * 8 + [88] * 238 + [120] * 8 + [24]
    counts[1] += witness.ASSIGNMENTS - sum(counts)
    assert len(counts) == 256 and min(counts) >= 0
    past = {str(i): banks[str(i)] for i in range(255)}
    active = {str(i): banks[str(i)] for i in range(1, 256)}
    assert witness.coverage(counts, banks, past, active) == {
        "pairs": 255,
        "additional": 1,
        "assignments": 24,
    }
    altered = {"255": banks["255"][::-1]}
    for seen, supplied in (
        (past, active | altered),
        (past, banks),
        (past, past),
        (past | {"0": banks["1"]}, active),
        (past, {k: v for k, v in active.items() if k != "255"}),
    ):
        with pytest.raises(ValueError):
            witness.coverage(counts, banks, seen, supplied)
    moved = counts.copy()
    moved[0] += 1
    moved[1] -= 1
    with pytest.raises(ValueError):
        witness.coverage(moved, banks, past, active)


def test_repeated_progress_must_match_each_ordered_expert_prefix():
    counts = [i % 9 for i in range(256)]
    trail = [[n, sum(counts[:n]), n] for n in range(16, 257, 16)]
    witness.progress(trail, counts, 257)
    for i in range(16):
        for j in range(3):
            bad = [row[:] for row in trail]
            bad[i][j] = bad[i - 1][j] if j == 2 else bad[i][j] + 1
            with pytest.raises(ValueError):
                witness.progress(bad, counts, 257)
    with pytest.raises(ValueError):
        witness.progress(trail, counts, 255)
    with pytest.raises(ValueError):
        witness.progress(trail[:-1], counts, 257)
