"""The variant may specialize only an operation proved by its caller."""

import itertools
from dataclasses import replace

import pytest

from ironmule import expert_constant_route as rule
from lab.portable_gpu import dream_uniform669_cuda as emitter


def test_all_distinct_partial_assignments_and_other_enum_values():
    """Any changed, ambiguous or incomplete equality loses the source binding."""
    root = emitter.PROP
    assert root.value == 2 and root.constant == "GGML_GLU_OP_SWIGLU"
    assert len(set(root.candidates())) == 8
    for a in emitter.arms():
        expected = tuple(
            root.constant if a.index & (1 << i) else root.formal for i in range(3)
        )
        assert a.assignments == expected
        assert emitter.proof(a)["matched"] == a.index.bit_count()
        assert a.wire()["cases"] == 48
    assert len({a.wire()["control"] for a in emitter.arms()}) == 1
    for bad in (
        {"symbols": root.symbols + (root.constant,)},
        {"uses": tuple(reversed(root.uses))},
        {"formal": "rogue"},
        {"actual": "args.fusion.glu_limit"},
        {"equality": f"{root.actual} != {root.constant}"},
        {"equality": root.equality + " || passthrough"},
        {"equality": "(" + root.equality + ") && fallback"},
        {"equality": root.equality + "_UNBOUND"},
    ):
        with pytest.raises(ValueError):
            replace(root, **bad)
    for proposal in itertools.product((root.formal, *root.symbols), repeat=3):
        if any(s not in (root.formal, root.constant) for s in proposal):
            with pytest.raises(ValueError):
                root.prove(proposal)


def test_elision_charges_each_reached_warp_once():
    """Unknown costs, duplicated charges and fractions are not issued-work evidence."""
    count = (4128, 3120, 8496)
    per = (5, 5, 8)
    savings = rule.footprint(count, per, 8, 325553232)
    assert savings == (0, 165120, 124800, 289920, 543744, 708864, 668544, 833664)
    for args in (
        (count[:2], per, 8, 100),
        (count, per, 8, savings[7]),
        (count, (5, True, 8), 8, 10**9),
        (count, per, 0, 10**9),
        ((1, -1, 1), per, 8, 10**9),
    ):
        with pytest.raises(ValueError):
            rule.footprint(*args)
