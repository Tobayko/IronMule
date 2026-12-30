"""Check the feed-back edge and both reference contracts on crafted data."""

import copy

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_partition_repair_study as study

audit = study.audit


def _arm(swap):
    mode = next(m for m in audit.orders("stock") if m[-1][-1] == swap and m[0] == "B")
    prompt = [{"prompt": sha(encode(k)), "length": 55} for k in range(2)]
    picks = [[10, 20, 30], [11, 21, 31]]
    streams = []
    steps = []
    for j in range(2):
        tags = [[sha(encode([x, j])), sha(encode(x))] for x in picks[j]]
        streams.append(
            {
                "calls": [
                    {
                        "slot": j ^ swap,
                        "span": [0, 55],
                        "selected": [54, 109],
                        "output": tags[0],
                        "spare": None,
                    }
                ],
                "decode": tags[1:],
            }
        )
    for k in range(3):
        slots = [j ^ swap for j in range(2)]
        inputs = [
            prompt[j]["prompt"] if k == 0 else sha(encode([picks[j][k - 1]]))
            for j in slots
        ]
        steps.append(
            {
                "input": inputs,
                "rows": 110 if k == 0 else 2,
                "native": [2 + 2 * k, 3 + 2 * k],
                "slots": [0, 1],
            }
        )
    record = {
        "case": {"key": mode[2], "streams": streams},
        "arm": "stock",
        "role": "B",
        "steps": steps,
        "span": [1, 9],
        "answers": picks,
    }
    return prompt, mode, record


@pytest.mark.parametrize("swap", [0, 1])
def test_greedy_token_must_reach_the_next_native_call_in_the_right_slot(swap):
    inputs, mode, record = _arm(swap)
    assert audit.one(record, inputs, mode, False, 0) == 9
    for pos in (0, 1, 2):
        forged = copy.deepcopy(record)
        forged["steps"][pos]["input"].reverse()
        with pytest.raises(ValueError):
            audit.one(forged, inputs, mode, False, 0)
        forged = copy.deepcopy(record)
        forged["answers"][0][pos] += 1
        with pytest.raises(ValueError):
            audit.one(forged, inputs, mode, False, 0)
    with pytest.raises(ValueError):
        audit.one(record, inputs, mode, True, 0)


def test_partial_repair_and_swapped_regression_do_not_satisfy_both_controls():
    matches = dict.fromkeys(study.KEYS, 0)
    row = {
        k: {"stock": matches.copy(), "serial": matches.copy()} for k in study.ARM_LABELS
    }
    for arm, loss in zip(audit.ARMS, (2, 1, 2, 0), strict=True):
        row[arm]["serial"]["paths"] = loss
    effect = study._factorial(row)["paths"]
    assert effect == {
        "expert": -1,
        "router": 0,
        "both": -2,
        "interaction": -1,
        "both_required": True,
    }
    panels = [
        {
            "placements": [{"arms": copy.deepcopy(row)} for _ in range(2)],
            "moved": {name: {"paths": 0} for name in study.ARM_LABELS},
        }
        for _ in range(5)
    ]
    key = audit.ARMS[-1]
    panels[1]["placements"][1]["arms"][key]["stock"]["paths"] = 2
    summary = study.summarize(panels)[key]
    assert all(summary["matches"]["serial"]["paths"])
    assert summary["both"]["paths"] == [True, False, True, True, True]
    assert all(summary["both"]["tokens"])
    with pytest.raises(ValueError):
        study.summarize(panels[:-1])
