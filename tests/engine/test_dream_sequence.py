"""Crossed-stream CPU lab. Never relax either reference or repeat a claim."""

from copy import deepcopy

import numpy as np
import pytest

from lab.portable_gpu import dream_sequence_memory as memory

audit = memory.audit
study = memory.study
panel = study.panel
search = memory.search
trace = audit.trace


def assignments(a, b):
    # Expert 255 at the first and last rank. Distractors do not overlap.
    ids = np.vstack(
        [np.tile(np.arange(8), (26, 1)), np.tile(np.arange(8, 16), (26, 1))]
    )
    ids[:a, 0] = 255
    ids[26 : 26 + b, 7] = 255
    return ids


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (0, 8, [(0, 8, 0)] * 4),
        (2, 3, [(-2, -3, 0)] * 4),
        (4, 4, [(4, 4, 0)] + [(-4, -4, 0)] * 3),
        (7, 8, [(7, 8, 0), (-7, -8, 0), (-7, 8, 1), (-7, 8, 1)]),
        (9, 2, [(9, 2, 0), (-9, -2, 0), (9, -2, 1), (9, -2, 1)]),
        (8, 8, [(8, 8, 0)] * 3 + [(8, 8, 1)]),
        (17, 16, [(17, 16, 0)] * 3 + [(17, 16, 1)]),
    ],
)
def test_all_arms_at_boundary_and_highest_id(a, b, expected):
    ids = assignments(a, b)
    for k, target in enumerate(expected):
        counts, split = trace.dispatch(ids, 26, 2, k)
        assert (*counts[:, 255], int(split[255])) == target
        rev, other = trace.dispatch(np.roll(ids, 26, axis=0), 26, 2, k)
        assert np.array_equal(rev, counts[::-1]) and np.array_equal(other, split)


def test_one_missing_worker_or_unreported_split_is_rejected():
    ids = assignments(8, 7)
    tab, bits = trace.dispatch(ids, 26, 2, 2)
    counts = np.stack([tab, tab])
    splits = np.stack([bits, bits])
    trace.checked_actions(ids, 26, 2, 2, counts, splits)
    splits[1, 255] = False
    with pytest.raises(ValueError, match="per-thread"):
        trace.checked_actions(ids, 26, 2, 2, counts, splits)
    counts[0, 1, 255] = 7
    with pytest.raises(ValueError, match="per-thread"):
        trace.checked_actions(ids, 26, 2, 2, counts, np.stack([bits, bits]))


@pytest.mark.parametrize(
    "arm", ("serial", "chunk", "joint", "minimum", "adaptive", "split")
)
def test_logical_55_26_follows_its_own_positions_and_physical_order(arm):
    for swap in [False, True]:
        calls = panel.schedule("mixed", arm, swap)
        for logical, n in enumerate([55, 26]):
            actual = [
                (slot, j)
                for c in calls
                for s, slot, start, count in c
                if s == logical
                for j in range(start, start + count)
            ]
            assert actual == [(logical ^ swap, j) for j in range(n)]
        assert [len(c) for c in calls] == (
            {"serial": [1, 1], "chunk": [1, 1, 1]}.get(arm, [2, 1])
        )
        assert calls[0][0][1] == 0


def test_forecast_does_not_count_input_mismatch_as_success():
    stage = {k: "a" for k in trace.old.CHECKS}
    reference = {"trace": [{"layers": [{"tiled": "0", "stage": stage}]}]}
    changed = deepcopy(reference)
    z = changed["trace"][0]["layers"][0]
    z["stage"]["down"] = "b"
    z["tiled"] = "1"
    assert audit.forecast(changed, reference)["passed"]
    z["stage"]["gate"] = "c"
    assert not audit.forecast(changed, reference)["passed"]


def test_reference_mismatch_after_first_token_blocks_both_stream_match():
    s = {"prefill": [[1, 2]], "decode": [[3, 4], [5, 6]]}
    other = deepcopy(s)
    other["decode"][-1][0] = 42
    a, b = audit.contrasts([s, other], [s, s])
    assert a["endpoints"] and b["argmax"] and b["prefill"] and not b["endpoints"]


def test_late_slot_regression_blocks_exactness_even_if_initial_matches():
    rows = [
        {
            "key": ["copy", 0, 1, "adaptive", i],
            "splits": [1, 2, 3],
            "slot_exact": True,
            "exact_segment": True,
        }
        for i in [0, 1]
    ]
    assert search.mask_score(rows) == 6
    rows[1]["slot_exact"] = False
    assert search.mask_score(rows) is None
    with pytest.raises(ValueError, match="order"):
        search.mask_score(rows[:1])


def test_no_solution_is_not_a_tie_or_a_free_win():
    empty = search.score(dict.fromkeys(panel.ARMS), "adaptive")
    assert (
        not empty["best"]
        and not any(empty["first"].values())
        and empty["random_hits"] == 0
    )
    actual = search.score(
        {"joint": None, "minimum": None, "adaptive": 2, "split": 2}, "adaptive"
    )
    assert actual["random_hits"] == 2 and actual["first"] == {
        "grid": 2,
        "coordinate": None,
        "dream": 2,
    }
    assert search.score(dict.fromkeys(panel.ARMS, 0), "adaptive")["random_hits"] == 3


def test_prespecified_choices_ignore_current_outcomes_and_unidentified_priors():
    assert len(list(panel.jobs(True))) == 132 and len(list(panel.jobs(False))) == 60
    with pytest.raises(ValueError, match="unidentified"):
        study.rank([], None)
    with pytest.raises(ValueError, match="missing linked"):
        study.proposal(type("Empty", (), {"entries": lambda self, kind: iter(())})())


def test_history_corruption_prevents_inference_instead_of_granting_a_retry(tmp_path):
    with pytest.raises(ValueError, match="missing bounded"):
        study.collect(tmp_path, tmp_path, tmp_path, tmp_path)
    assert not (tmp_path / "sequence").exists()
    assert not (tmp_path / "experience").exists()
