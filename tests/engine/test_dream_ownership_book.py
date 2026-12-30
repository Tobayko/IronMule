"""Synthetic boundary. One weak layer cannot be masked by a better pooled median."""

from dataclasses import replace

import pytest

from ironmule._experience_store import encode, sha
from ironmule.trial_policy import Trial
from lab.portable_gpu import dream_ownership_book as book


def test_stricter_replay_only_adds_vetoes_and_preserves_every_six_call_cost():
    labels = {}
    values = []
    for layer in range(4):
        calls = []
        for a in book.audit.schedule("timed", 1, 0, layer):
            cost = 100 if not a else 98 if a == 1 and layer == 0 else 90
            calls.append([a, cost, 121, 5, 7, 0, 120, 125])
        values.append(calls)
    for a in range(1, 9):
        labels[1, 0, a] = Trial(
            1 - 90 / 100, 1 - (98 if a == 1 else 90) / 100, True, 4 * 6 * 120
        )

    def run():
        return book._panel(
            1, 0, values, labels, tuple(sha(encode(i)) for i in range(8)), sha(b"test")
        )

    task, extra = run()
    assert extra == [[1, 0, 1]]
    assert not task.responses[0].label().success
    assert all(x.label().success for x in task.responses[1:])
    assert all(x.cost == 4 * 6 * 120 for x in task.responses)
    good = labels[1, 0, 2]
    for altered in (
        replace(good, success=False),
        replace(good, elapsed=good.elapsed - 1),
        replace(good, worst=0.01),
    ):
        labels[1, 0, 2] = altered
        with pytest.raises(ValueError):
            run()
    labels[1, 0, 2] = good
    values[-1].pop()
    with pytest.raises(ValueError):
        run()
