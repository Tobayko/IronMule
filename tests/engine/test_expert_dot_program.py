"""Verify the finite grammar, signed range, liveness and per-byte wiring."""

import pytest

from ironmule import expert_dot_program as dot


def test_independent_derivation_count_and_critical_paths():
    # Extend a shorter expression or sum any two nonempty intervals.
    sizes = [0, 1]
    for width in range(2, 9):
        sizes.append(
            sizes[-1] + sum(sizes[k] * sizes[width - k] for k in range(1, width))
        )
    summary = dot.report()
    assert summary["trees"] == sizes[8] == 8558
    assert [row[:3] for row in summary["frontier"]] == [
        [8, 8, 1],
        [9, 5, 2],
        [11, 4, 3],
    ]
    assert [item.cost for item in dot.programs()] == [
        dot.Cost(8, 8, 1),
        dot.Cost(9, 5, 2),
    ]
    assert summary["bounds"] == [-61440, 60960]
    assert not any(summary[k] for k in ("device", "service", "grant"))


def test_no_unsigned_alias_cross_nibble_cancellation_or_dead_subtrees():
    for candidate in dot.programs():
        for high in (True, False):
            for signed in (-128, -127, -1, 1, 127):
                column = bytes([signed % 256]) * 32
                assert (
                    candidate.evaluate(b"\xff" * 32, column, high) == signed * 15 * 32
                )
                for index in range(32):
                    x = bytearray(32)
                    y = bytearray(32)
                    y[index] = signed % 256
                    x[index] = 0x9E
                    x[(index + 1) % 32] = 0xC4
                    assert candidate.evaluate(bytes(x), bytes(y), high) == signed * (
                        9 if high else 14
                    )
        x = bytes(range(0, 256, 8))
        y = bytes(reversed(range(0, 256, 8)))
        for high in (True, False):
            # int.from_bytes(...,signed=True) is independent of the emitter.
            expected = sum(
                ((v // (16 if high else 1)) % 16)
                * int.from_bytes(y[i : i + 1], "little", signed=True)
                for i, v in enumerate(x)
            )
            assert candidate.evaluate(x, y, high) == expected
        for at, (op, left, right) in enumerate(candidate.code):
            for change in ((op, left, at), (op, False, right), (2, left, right)):
                with pytest.raises(ValueError):
                    dot.Reduction(
                        candidate.code[:at] + (change,) + candidate.code[at + 1 :]
                    )
        with pytest.raises(ValueError):
            dot.Reduction((*candidate.code, (dot.ADD, len(candidate.code) - 1, 0)))
        with pytest.raises(ValueError):
            candidate.evaluate(x, y, 1)
