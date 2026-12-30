"""Structural fixtures only. The measured panel is verified separately."""

from copy import deepcopy

import pytest

from ironmule import order_feedback
from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_order104_panel as panel
from lab.portable_gpu import dream_order104_review as review


def example(i, arm, inputs):
    # Rebuild the worker contract without using the validator's grouping tables.
    jobs = [[None, None, [], n] for n in panel.LENGTHS]
    singles = [[i] for i in range(10, 14)]
    pair = [[14, 15]]
    late = singles + pair if arm == "B" else pair + singles
    groups = [[2, 3], [4, 5], [7, 8], [1], [6], [9], [0], *late, list(range(10))]
    groups.extend([list(range(16)) for _ in range(10)])
    groups.append(list(range(10, 16)))
    calls = []
    cursor = 1000 + i
    for k, slots in enumerate(groups):
        if k == 7:
            release = cursor - 1
        stop = cursor + 1000 * len(slots)
        incoming = []
        outgoing = []
        for rank, slot in enumerate(slots):
            j = panel.SLOTS[slot]
            job = jobs[j]
            n = len(job[2])
            if not n:
                incoming.append([job[3], 0, inputs[j]["prompt"]])
                job[0] = stop + rank + 1
            else:
                incoming.append([1, job[3] + n - 1, job[2][-1]])
            if n == 11:
                job[1] = stop + rank + 1
            token = sha(encode([j, n]))
            job[2].append(token)
            outgoing.append(token)
        calls.append(
            {
                "start": cursor,
                "stop": stop,
                "slots": slots,
                "inputs": incoming,
                "out": outgoing,
                "kind": "P" if k < 12 else "D",
            }
        )
        cursor = stop + 100
    return {
        "i": i,
        "arm": arm,
        "release": release,
        "end": cursor,
        "jobs": jobs,
        "reasons": ["length"] * 16,
        "ordered": int(arm == "B"),
        "calls": calls,
    }


@pytest.fixture()
def experiment():
    inputs = [
        {"length": n, "prompt": sha(encode(j))} for j, n in enumerate(panel.LENGTHS)
    ]
    rows = [example(i, arm, inputs) for i, arm in enumerate("AAAAAAAAABBABAAB")]
    p = review.worker.estimate(rows[:8])
    lines = [f"{i} {r['arm']} 24 {r['ordered']}" for i, r in enumerate(rows)]
    lines.insert(8, "forecast " + sha(encode(p)))
    return rows, inputs, p, ("\n".join(lines) + "\n").encode()


def test_veto_and_bounded_alternative(experiment):
    r = review.assess(*experiment)
    assert r["tradeoff"] and r["veto"] and r["first_token_harm"] == [13, 15]
    assert r["forecasts"]["late26"]["forecast"] == -2000
    assert r["forecasts"]["late26"]["residuals"] == [-100] * 4
    assert r["forecasts"]["late55"]["residuals"] == [400] * 4
    # The second member of the final pair emits one tick later.
    assert r["groups"]["late"]["checks"][0]["paired"] == [1] * 4
    assert r["groups"]["wave"]["checks"][0]["paired"] == [2, 0, 0, 2]
    assert not r["forecasts"]["late"]["direction_supported"]
    advice = review.followup(r)
    assert advice["slots"] == [14, 15] and advice["max_proposals"] == 1
    assert not advice["allow_order_only"]
    for entry in (r, advice):
        assert all(entry[k] is False for k in review.study.p.plan.DENY)
    r["first_token_harm"].remove(13)
    assert review.followup(r)["max_proposals"] == 0


@pytest.mark.parametrize(
    "path,value",
    [
        (("i",), True),
        (("arm",), "A"),
        (("ordered",), True),
        (("reasons", 4), "eos"),
        (("jobs", 7, 1), 9),
        (("jobs", 10, 0), 0),
        (("release",), 1),
        (("calls", 7, "start"), 1),
        (("calls", 0, "kind"), "D"),
        (("calls", 6, "slots", 0), False),
        (("calls", 7, "slots", 0), 14),
        (("calls", 11, "inputs", 0, 2), "f" * 64),
        (("calls", 22, "out", 2), "c" * 64),
        (("calls", 23, "inputs", 0, 1), 1),
        (("calls", 23, "inputs", 0, 2), "e" * 64),
        (("jobs", 15, 2, 11), "a" * 64),
        (("extra",), 0),
    ],
)
def test_bad_native_history_is_not_a_lesson(experiment, path, value):
    target = experiment[0][9]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        review.assess(*experiment)


def test_matching_token_change_and_replayed_timing(experiment):
    rows, inputs, p, log = experiment
    copied = deepcopy(rows)
    copied[1] = deepcopy(rows[0])
    copied[1]["i"] = 1
    with pytest.raises(ValueError, match="duplicate"):
        review.assess(copied, inputs, p, log)
    # A self-consistent native receipt must still match the controls.
    rows[15]["calls"][-1]["out"][-1] = rows[15]["jobs"][15][2][-1] = "f" * 64
    with pytest.raises(ValueError, match="continuation"):
        review.assess(*experiment)


def test_forecast_does_not_peek(experiment):
    rows, inputs, p, log = experiment
    with pytest.raises(ValueError):
        review.worker.estimate(rows[:7] + rows[9:10])
    changed = {**p, "late26": -2100}
    matching = log.replace(sha(encode(p)).encode(), sha(encode(changed)).encode())
    with pytest.raises(ValueError, match="prediction"):
        review.assess(rows, inputs, changed, matching)
    with pytest.raises(ValueError, match="boundary"):
        review.assess(rows, inputs, p, log.replace(b"forecast", b"after"))


def test_strict_placebo_edge_and_null():
    rows = [[100, 1000] for _ in panel.ARMS]
    for i, arm in enumerate(panel.ARMS):
        if arm == "B":
            rows[i] = [80, 1020]
    rows[1] = [120, 1020]
    a, b = order_feedback.compare(rows)["checks"]
    assert not a["separated"] and not b["harm"] and b["losses"] == 4
    rows[1] = [119, 1019]
    a, b = order_feedback.compare(rows)["checks"]
    assert a["separated"] and b["harm"]
    assert not order_feedback.prediction_error(b, 0)["direction_supported"]
    assert not order_feedback.prediction_error(b, -20)["direction_supported"]
    rows[8][0] = True
    with pytest.raises(ValueError):
        order_feedback.compare(rows)


def test_bound_is_finite_and_never_treated_as_a_measurement():
    r = order_feedback.serial_bound([4, 1, 1, 2, 1])
    assert (r["permutations"], r["no_delayed_call"], r["strict_improvements"]) == (
        120,
        1,
        0,
    )
    assert not r["measured"]
    for durations in ([1] * 7, [1, True], [1, 0], [1, -1], [1]):
        with pytest.raises(ValueError):
            order_feedback.serial_bound(durations)
