"""Fail closed on lost packets and prove inverse semantics with no second plane."""

import pytest

from ironmule import expert_cycle_program as program


def test_transport_uses_one_live_scratch_buffer_and_exact_stores():
    for form in program.period.choices():
        for direction in (False, True):
            steps, proof = program.compile_moves(form, direction)
            p = list(range(18)) + [None]
            for a, b in steps:
                p[a] = p[b]
                if b == 18:
                    p[18] = None
            assert p[18] is None
            expected = form.physical if not direction else form.destinations
            assert tuple(p[:18]) == expected
            assert proof["scratch"] == 16 and proof["packets"] == form.score[0]
            assert len(steps) == form.score[0] + len(form.cycles(direction))
            assert program.render(form, direction).count("__builtin_memcpy(") == len(
                steps
            )


def test_deletions_shortcuts_and_incorrect_direction_reject():
    for form in program.period.choices()[:2]:
        for direction in (False, True):
            steps, _ = program.compile_moves(form, direction)
            assert len(steps) == 10
            for i, (a, b) in enumerate(steps):
                for replacement in (
                    (),
                    ((a, b), (a, b)),
                    ((b, a),),
                    ((a, a),),
                    ((a, (b + 1) % 19),),
                    ((a, 19),),
                    ((True, b),),
                ):
                    with pytest.raises(ValueError):
                        program.verify(
                            form, direction, steps[:i] + replacement + steps[i + 1 :]
                        )
            with pytest.raises(ValueError):
                program.verify(form, not direction, steps)
    with pytest.raises(ValueError):
        program.compile_moves(program.period.ORIGINAL, False)
    with pytest.raises(ValueError):
        program.compile_moves(program.period.choices()[0], 0)
