"""Address generation cannot reorder, alias or speculate past a consumed tile."""

from dataclasses import replace
from itertools import product

import pytest

from ironmule import tile_pipeline, tile_recurrence
from lab.portable_gpu import dream_slots459 as slots


def test_period_is_minimal_among_exact_factors_including_last_element():
    for length in range(1, 9):
        for seq in product((0, 1), repeat=length):
            wanted = min(
                i for i in range(1, length + 1) if seq[:i] * (length // i) == seq
            )
            assert tile_recurrence.period(seq) == wanted
    for bad in [(), (True, 1), (2, 3), (0,) * 9, [0, 1]]:
        with pytest.raises(ValueError):
            tile_recurrence.period(bad)


def test_all_generated_offsets_match_independent_readers_across_cta_retirement():
    catalog = set()
    for parent in slots.ANCESTORS:
        local = slots.base.path(parent)
        layout = local.local
        candidates, proof = tile_recurrence.synthesize(local, 2)
        assert len(candidates) == (3 if parent[-1] in "24" else 1)
        if proof:
            assert (
                proof["depth"] == 1 and proof["excluded"] > 0 and proof["matches"] == 2
            )
        for program in candidates:
            name = slots.PREFIX[program.mode] + parent
            catalog.add(slots.symbol(name))
            out = program.verify(local)
            assert len(out["steps"]) in (40, 48)
            assert out["waits"] == 8 and out["lead"] == (
                [1] * 7 + [0] if parent[-1] in "34" else [0] * 8
            )
            assert out["fences"] == (8 if parent.endswith("4") else 16)
            assert not out["launch"] and out["elapsed_ns"] is None
            expected = tuple((k % layout.slots) * layout.span for k in range(8))
            assert program.absolute() == expected
            for event in ("issue", "consume"):
                entries = [(k, z) for op, k, z in out["steps"] if op == event]
                assert entries == [(k, 8 + u) for k, u in enumerate(expected)]
                assert all(
                    4 * (pos + layout.span) <= local.allocation for _, pos in entries
                )
            # Selectively break each retirement and ensure the timeline refuses.
            steps = local.schedule()
            for index, (op, k, _) in enumerate(steps):
                if op in ("wait_all", "issue", "consume", "commit") or (
                    op == "barrier" and k < 7 and steps[index - 1][0] == "wait_all"
                ):
                    with pytest.raises(ValueError):
                        tile_pipeline.check(
                            steps[:index] + steps[index + 1 :], 8, layout.slots
                        )
    assert len(catalog) == len(slots.ARMS) == 16


def test_zero_offset_wrap_and_foreign_cursor_are_never_valid_for_two_buffers():
    p = slots.base.path("j8x4")
    (fixed, rot, sub), _ = tile_recurrence.synthesize(p, 2)
    for candidate in (
        replace(fixed, origins=(0, 0)),
        replace(rot, change=(replace(rot.change[0], word=0),)),
        replace(sub, change=(replace(sub.change[0], left=False),)),
    ):
        with pytest.raises(ValueError):
            candidate.verify(p)
    for alt in ("j8p4", "j8x0", "j16x4"):
        with pytest.raises(ValueError):
            rot.verify(slots.base.path(alt))
    for op, n, x in [
        ("minus", 5, 0),
        ("plus", 1, tile_recurrence.LIMIT),
        ("minus", False, 1),
        ("untrusted", 32, 7),
        ("xor", 4, False),
    ]:
        with pytest.raises(ValueError):
            tile_recurrence.Move(op, n, False).apply(x)
    for invalid in ("pj8x1", "pj16p4", "xj8x0", "pj8x4\n", False):
        with pytest.raises(ValueError):
            slots.symbol(invalid)
