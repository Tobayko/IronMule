"""Replayed fixtures are never performance evidence. Exercise strict per-cell vetoes."""
import pytest

from lab.portable_gpu import profile_panel, profile_repeat as trial


SPEC = {"arms": {key: {"binary": key} for key in trial.ARMS}}


def rows(n=26):
    return [dict(block=block, mode=trial.MODE, arm=arm, binary=key, output="output",
                 timings=[dict(launch=[256+n, 8, 1, 32, 8, 1, 40992],
                               us=[t + i * .0001] * 41) for t in (9, 10, 11)])
            for i, (block, _, arm, key) in enumerate(trial._schedule())]


@pytest.mark.parametrize("fault", ["omit", "extra", "shape", "repeat", "frame", "role", "timing", "kernel", "answer"])
def test_all_three_blocks_are_mandatory(fault):
    records = rows()
    last = records[-1]
    if fault == "omit":
        records.pop()
    elif fault == "extra":
        records.append(last)
    elif fault == "shape":
        last["timings"][2]["launch"][0] -= 1
    elif fault == "repeat":
        last["block"] -= 1
    elif fault == "frame":
        last["timings"] = records[2]["timings"]
    elif fault == "role":
        last["arm"] = "B"
    elif fault == "timing":
        last["timings"][1]["us"][-1] = float("nan")
    elif fault == "kernel":
        last["binary"] = trial.MODE
    else:
        last["output"] = "wrong"
    with pytest.raises(ValueError):
        trial.score(26, records, SPEC, "output")


def test_a_single_tie_against_last_control_rejects_all_180():
    results = {}
    for n in profile_panel.LENGTHS:
        frame = rows(n)
        for record in frame:
            if record["arm"] == "B":
                for case in record["timings"]:
                    case["us"] = [t * .9 for t in case["us"]]
        results[n] = trial.score(n, frame, SPEC, "output")
    assert trial.rank(results)["isolated_pick"] == trial.MODE
    frame[-3]["timings"][1]["us"] = [8.8] * 41
    frame[-1]["timings"][1]["us"] = [8.8] * 41
    results[n] = trial.score(n, frame, SPEC, "output")
    verdict = trial.rank(results)
    assert verdict["summary"][trial.MODE]["wins"] == 179
    assert verdict["summary"][trial.MODE]["ties"] == 1
    assert verdict["isolated_pick"] is None
