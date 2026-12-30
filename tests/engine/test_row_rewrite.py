"""Copy order is a correctness condition when sparse results expand in place."""

from random import Random

import pytest

from ironmule.row_reuse import partition
from ironmule.row_rewrite import Schedule, synthesize


def test_overwrite_witness_rejects_an_unsafe_lowering():
    programs, checks = synthesize()
    assert programs == (Schedule(False, False), Schedule(True, True))
    assert [r["tested"] for r in checks] == [1155, 1155, 5, 1155]
    assert [r["counterexample"] for r in checks if r["counterexample"]] == [
        {"rows": [0, 0, 2], "wrong_slot": 2}
    ]
    plan = partition((3,), [0, 0, 2], [0, 0, 2])
    assert Schedule(True, False).simulate(plan) == ((0, 1), (0, 0, 1), 2)
    assert programs[1].simulate(plan) == ((0, 1), (0, 0, 1), None)
    with pytest.raises(ValueError):
        Schedule(1, True)


def test_packed_destinations_never_use_another_request_as_scratch():
    rng = Random(17091)
    for sizes in (
        (55, 55),
        (26, 55),
        (320,),
        (1, 3, 7, 2, 9),
        (160, 160),
        (37, 37),
        (1,) * 16,
    ):
        for count in (1, 2, 7, 19, 337):
            values = [rng.randrange(count) for _ in range(sum(sizes))]
            nodes = [values.index(v) for v in values]
            plan = partition(sizes, nodes, nodes)
            for program in (Schedule(True, True), Schedule(False, False)):
                sent, read, corruption = program.simulate(plan)
                assert corruption is None
                on = [p for p, n in enumerate(sizes) for _ in range(n)]
                assert [on[k] for k in sent] == [on[k] for k in plan.rows]
                assert [on[k] for k in read] == on
                assert len(set(sent)) == len(sent)
