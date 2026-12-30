"""A reordered loop must preserve convergence, source member, and FP update sequence."""

import pytest

from lab.portable_gpu import dream_narrow608_stage as issue


def test_reject_moved_barrier_and_mutated_lane_or_subblock():
    for a in issue.arms():
        code = issue.lower(a)
        assert issue.restore(a, code)
        assert issue.identity(a)["early_exchanges"] == (9 * a.extent if a.early else 0)
        changes = [
            ("c6,d6,ds6", "c6,d7,ds6"),
            (">(source.x)", ">(source.y)"),
            ("<1>(source);", "<0>(source);"),
            ("if (column<live) {", "if (column<=live) {"),
            (issue.WAIT, ""),
            ("=pull599_", "=pull598_"),
        ]
        for old, new in changes:
            assert old in code
            with pytest.raises(ValueError):
                issue.restore(a, code.replace(old, new, 1))
        replaced = code.replace(issue.WAIT, "").replace(
            issue.DONE, issue.WAIT + issue.DONE
        )
        assert len(code) == len(replaced)
        with pytest.raises(ValueError):
            issue.restore(a, replaced)
