"""Verify branch bounds by exhaustive tiny DAGs and reject invalid shortcuts."""

from itertools import combinations, product

import pytest

from ironmule import expert_issue_paths as paths
from lab.portable_gpu import dream_tensor630_paths as flow


def test_issue_interval_matches_every_enumerated_branch_path():
    for n in range(1, 7):
        options = [
            tuple(y for k in (1, 2) for y in combinations(range(i + 1, n + 1), k))
            for i in range(n)
        ]
        for edges in product(*options):
            stack = [(0, 0)]
            lengths = []
            while stack:
                node, steps = stack.pop()
                if node == n:
                    lengths.append(steps)
                else:
                    stack.extend((j, steps + 1) for j in edges[node])
            assert paths.lengths(edges) == (min(lengths), max(lengths))
    actual = paths.profile(((1,),), 5, 673, 4, ((1, 2), (2,)))
    assert (actual["min_path"], actual["max_path"]) == (2698, 2699)


def test_refuse_edges_outside_interval_or_reductions_with_no_back_edge():
    for bad in ((), ((0,),), ((1, 1),), ((2,),), ((True,),), ((1,), ()), ((1,), (0,))):
        with pytest.raises(ValueError):
            paths.lengths(bad)
    for count in (1, -1, 0, True):
        with pytest.raises(ValueError):
            paths.profile(((1,),), 10, count, 4, ((1,),))
    good = [("@P0", "BRA", ["0x20"]), ("", "FADD", ["RZ"]), ("", "EXIT", [""])]
    assert paths.lengths(flow.dag(good, 0, 3)) == (2, 3)
    for op in ("BRX", "CALL.REL.NOINC", "BPT.TRAP", "RET", "NOP"):
        with pytest.raises(ValueError):
            flow.dag([good[0], ("", op, [""]), good[2]], 0, 3)
    for jump in ("0x21", "0x30", "0x0", "-0x10"):
        with pytest.raises(ValueError):
            flow.dag([("@P0", "BRA", [jump]), *good[1:]], 0, 3)
