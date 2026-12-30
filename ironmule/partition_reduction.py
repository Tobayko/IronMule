"""Reduce a matched change of output to a bounded follow-up experiment.

The data-only report is for a single cold two-token workload with a
changed request. It can describe an intervention or abstain. It has no
path to configuration, scheduling, billing or serving state.
"""

import json

from . import partition_probe as probe
from ._experience_store import encode, sha
from .trial_history import digest, integer, require

FORMAT = "cold-partition-contrast-v1"
LIMIT = 512 * 1024
RESTRICTED = dict.fromkeys(
    (
        "activation_allowed",
        "launch_allowed",
        "g2",
        "hardware_transfer",
        "train",
        "serving_change",
        "proof_of_speed",
    ),
    False,
)


def _same(x, y):
    require(encode(x) == encode(y))


def _response(row, n):
    require(type(row) is list and len(row) == n)
    for result in row:
        _keys(result, ("tokens", "logits"))
        picks, values = result["tokens"], result["logits"]
        require(
            type(picks) is list
            and len(picks) == 2
            and all(integer(t, 0, 248319) for t in picks)
        )
        require(
            type(values) is list and len(values) == 2 and all(digest(v) for v in values)
        )


def _keys(row, names):
    require(type(row) is dict and set(row) == set(names))


def _baseline(data):
    base = data["base"]
    require(type(base) is list and len(base) == 2)
    labels = data["inputs"]
    require(
        type(labels) is list
        and 4 <= len(labels) <= 16
        and all(digest(v) for v in labels)
        and len(labels) == len(set(labels))
    )
    n = len(labels)
    for item in base:
        _response(item, n)
    require(
        type(data["sizes"]) is list
        and len(data["sizes"]) == n
        and all(integer(t, 4, 160) for t in data["sizes"])
    )
    require(integer(data["cut"], 2, n - 2))
    changes = probe.discordant(
        *[
            [{**r, "input": label} for label, r in zip(labels, arm, strict=True)]
            for arm in base
        ]
    )
    require(len(changes) == 1)
    return n, changes[0]


def _cross(data, n, index, sample, left, constraints):
    first = n if index == 0 else data["cut"]
    k = sample["client"]
    plan = probe.interventions(data["sizes"], first, k, boundary=data["cut"])
    require(plan and type(left) is list and len(left) == len(plan))
    controls, logits, prefixes = constraints
    picks = []
    target_slot = None
    for step, reading in zip(plan, left, strict=True):
        _keys(reading, ("layout", "answers"))
        _same(step, reading["layout"])
        answers = reading["answers"]
        _response(answers, n)
        for response in answers:
            for tag, token in zip(response["logits"], response["tokens"], strict=True):
                require(logits.setdefault(tag, token) == token)
        shape = sha(encode([step["order"], step["prefill"], step["decode"]]))
        _same(controls.setdefault(shape, answers), answers)
        graph = sha(encode([step["order"], step["prefill"]]))
        heads = [(a["logits"][0], a["tokens"][0]) for a in answers]
        _same(prefixes.setdefault(graph, heads), heads)
        is_single = step["pair"] not in step["prefill"]
        split = len(step["decode"]) > 1
        if step["role"] == "original" or (
            len(plan) == 12 and split == bool(index) and step["role"] != "B"
        ):
            _same(answers, data["base"][index])
        require(step["order"].index(k) in step["pair"])
        pair = [step["order"][s] for s in step["pair"]]
        if target_slot is None:
            target_slot = pair
        _same(pair, target_slot)
        picks.append((is_single, split, answers[k]["tokens"]))
    is_single = plan[0]["pair"] not in plan[0]["prefill"]
    return is_single, picks, target_slot


def reduce(data):
    """Check all levels and repetitions. Only stable single-factor changes reduce."""
    _keys(
        data,
        (
            "format",
            "hardware",
            "model",
            "engine",
            "parent",
            "inputs",
            "base",
            "cut",
            "sizes",
            "cross",
        ),
    )
    require(
        data["format"] == FORMAT
        and all(digest(data[k]) for k in ("hardware", "model", "engine", "parent"))
    )
    n, change = _baseline(data)
    require(type(data["cross"]) is list and len(data["cross"]) == 2)
    constraints = ({}, {}, {})
    contexts = [
        _cross(data, n, i, change, rows, constraints)
        for i, rows in enumerate(data["cross"])
    ]
    clients = change["client"]
    paired_effect = contexts[0][0] != contexts[1][0]
    split_effect = True
    for _, picks, _ in contexts:
        for single, split, tokens in picks:
            joint = int(single != contexts[0][0])
            paired_effect &= tokens == data["base"][joint][clients]["tokens"]
            split_effect &= tokens == data["base"][int(split)][clients]["tokens"]
    require(not (paired_effect and split_effect))
    cause = (
        "prefill_pairing"
        if paired_effect
        else "decode_partition"
        if split_effect
        else "unresolved"
    )
    probes = []
    if paired_effect:
        for _, _, pair in contexts:
            if pair not in probes:
                probes.append(pair)
    return {
        "scope": "supplied_cpu_contrast",
        "diagnosis": cause,
        "client": clients,
        "position": change["token"],
        "experiments": sum(len(c[1]) for c in contexts),
        "pairs": probes,
        "force_tokens": False,
        "lower_level_cause": "unknown",
        "next": "compare_joint_and_separate_in_isolation" if probes else "pause",
        "binding": {k: data[k] for k in ("hardware", "model", "engine", "parent")},
        "verified_raw_evidence": False,
        **RESTRICTED,
    }


def report(payload, expected):
    require(
        type(payload) is bytes
        and 0 < len(payload) <= LIMIT
        and digest(expected)
        and sha(payload) == expected
    )
    try:
        data = json.loads(payload)
        require(encode(data) + b"\n" == payload)
        return reduce(data)
    except (TypeError, OverflowError, RecursionError) as err:
        raise ValueError("unreadable partition evidence") from err
