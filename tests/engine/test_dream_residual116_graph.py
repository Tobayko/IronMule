"""Crossing spans count only within the requested gap."""

import pytest

from lab.portable_gpu import dream_residual116_graph as graph


def test_clip_worker_envelopes_and_preserve_uncovered_time():
    nodes = [
        (["MUL_MAT_ID", "q4_K", 2048, 512], [0, 0, 1, 7], [0, 0, 2, 9]),
        (["MUL_MAT", "q8_0", 2048, 8192], [0, 0, 11, 19], [0, 0, 12, 17]),
        (["MUL_MAT_ID", "q4_K", 2048, 512], [0, 0, 20, 25], [0, 0, 21, 26]),
    ]
    family, shapes = graph.window(6, 23, nodes)
    assert family == {"expert_edges": 6, "uncovered": 3, "dense": 8}
    assert shapes.total() == 14
    nodes[1][1][2] = 8
    with pytest.raises(ValueError, match="overlap"):
        graph.window(6, 23, nodes)


def test_diagnostic_refuses_unrelated_or_mutated_graph():
    with pytest.raises(ValueError, match="unbound"):
        graph.audit(b"{}", b"{}")
