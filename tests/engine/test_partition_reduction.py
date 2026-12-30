"""Exercise reduction outside the studied sizes without using inference."""

from copy import deepcopy

import pytest

from ironmule import partition_probe as probe
from ironmule import partition_reduction as reduction
from ironmule._experience_store import encode, sha


def synthetic(which):
    lengths = [11, 11, 11, 17, 18, 11, 11, 11, 11, 12]
    case = dict.fromkeys(("hardware", "model", "engine", "parent"), sha(b"synthetic"))
    case.update(
        format=reduction.FORMAT,
        sizes=lengths,
        cut=5,
        inputs=[sha(encode(i)) for i in range(10)],
        base=[],
        cross=[],
    )
    for origin in (10, 5):
        history = []
        for step in probe.interventions(lengths, origin, 2, boundary=5):
            alone = step["pair"] not in step["prefill"]
            split = len(step["decode"]) > 1
            answers = []
            for j in range(len(lengths)):
                change = j == 2 and which(alone, split)
                tokens = [j, 100 + j + int(change)]
                answers.append(
                    {"tokens": tokens, "logits": [sha(encode(t)) for t in tokens]}
                )
            history.append({"layout": step, "answers": answers})
        case["base"].append(deepcopy(history[0]["answers"]))
        case["cross"].append(history)
    return case


def evaluate(case):
    buf = encode(case) + b"\n"
    return reduction.report(buf, sha(buf))


def test_select_only_the_actual_intervention_on_novel_lengths():
    a = evaluate(synthetic(lambda single, split: single))
    assert a["diagnosis"] == "prefill_pairing" and a["pairs"] == [[2, 5], [1, 2]]
    assert a["experiments"] == 28 and a["position"] == 1 and a["client"] == 2
    assert a["next"] == "compare_joint_and_separate_in_isolation"
    assert not a["verified_raw_evidence"] and not any(
        a[k] for k in reduction.RESTRICTED
    )
    for formula, cause in (
        (lambda x, y: y, "decode_partition"),
        (lambda x, y: x and y, "unresolved"),
    ):
        result = evaluate(synthetic(formula))
        assert (
            result["diagnosis"] == cause
            and result["next"] == "pause"
            and result["pairs"] == []
        )


def test_rehashed_missing_or_incoherent_arms_cannot_support_a_followup():
    good = synthetic(lambda x, y: x)
    for j in (0, 1):
        for i in range(len(good["cross"][j])):
            other = deepcopy(good)
            other["cross"][j].pop(i)
            with pytest.raises(ValueError):
                evaluate(other)
    for event in ("role", "answers", "hash", "extra", "cut", "input", "seal", "prior"):
        bad = deepcopy(good)
        if event == "role":
            bad["cross"][0][3]["layout"]["role"] = "A"
        elif event == "answers":
            bad["cross"][1][5]["answers"][7]["logits"][0] = sha(b"unknown")
        elif event == "hash":
            bad["cross"][1][1]["answers"][2]["tokens"][0] = 33
        elif event == "extra":
            bad["activation_allowed"] = True
        elif event == "cut":
            bad["cut"] = True
        elif event == "input":
            bad["inputs"][3] = bad["inputs"][0]
        elif event == "seal":
            bad["hardware"] = "stale"
        else:
            bad["base"][1][2]["tokens"][1] = 99
        with pytest.raises(ValueError):
            evaluate(bad)


def test_wrong_or_ambiguous_evidence_requires_a_fresh_diagnosis():
    duplicate = synthetic(lambda x, y: x)
    prefix = encode(duplicate)[:-1]
    raw = prefix + b',"cut":5}\n'
    with pytest.raises(ValueError):
        reduction.report(raw, sha(raw))
    raw = encode(duplicate) + b"\n"
    with pytest.raises(ValueError):
        reduction.report(raw, sha(raw[:-1]))
    with pytest.raises(ValueError):
        evaluate(synthetic(lambda x, y: False))
