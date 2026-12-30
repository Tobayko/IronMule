"""Cross-check a reduced product proposal with the full isolated study."""

from ironmule import partition_reduction as reduction
from ironmule._experience_store import encode, sha

from . import dream_partition_effects as effects
from .dream_match import need

gate = effects.gate
same = gate.same


def responses(a):
    return [
        {"tokens": tokens, "logits": logits}
        for tokens, logits in zip(a["tokens"], a["logits"], strict=True)
    ]


def case_file(raw, rows):
    # The catalog has two retained mixed contexts. The other two cases
    # are scope controls and cannot change the choice of follow-up inputs.
    anchors = gate.oracle.anchors(raw)
    marks = gate.check.identity("stock")
    sizes = gate.panels.CASES[7][0]
    _sizes, cut, _, _ = gate.panels.CASES[9]
    same(_sizes, sizes)
    baseline = []
    cross = []
    for case in (7, 9):
        key = anchors[case]
        baseline.append(responses({"tokens": key["answers"], "logits": key["logits"]}))
        cross.append(
            [
                {"layout": v["spec"], "answers": responses(v["answers"])}
                for v in rows
                if v["case"] == case
            ]
        )
    return {
        "format": reduction.FORMAT,
        "hardware": marks["cpu"],
        "model": marks["model"],
        "engine": sha(encode(marks)),
        "parent": gate.PROTOCOL,
        "inputs": [k["prompt"] for k in anchors[7]["inputs"]],
        "base": baseline,
        "sizes": list(sizes),
        "cut": cut,
        "cross": cross,
    }


def followup(raw, rows, analysis):
    case = case_file(raw, rows)
    payload = encode(case) + b"\n"
    advice = reduction.report(payload, sha(payload))
    same(advice["diagnosis"], analysis["result"]["local_cause"])
    same([advice["client"], advice["position"], advice["experiments"]], [9, 1, 28])
    same(advice["binding"]["parent"], analysis["protocol"])
    need(
        not any(analysis["rights"].values())
        and not any(advice[k] for k in reduction.RESTRICTED),
        "diagnostic only",
    )
    if advice["diagnosis"] != "prefill_pairing":
        same(advice["pairs"], [])
        return payload, advice, []
    pairs = []
    for source in (7, 9):
        picked = [
            a["spec"]
            for a in rows
            if a["case"] == source and a["spec"]["pair"] in a["spec"]["prefill"]
        ]
        need(bool(picked), "no paired observation")
        cohort = [picked[0]["order"][i] for i in picked[0]["pair"]]
        for spec in picked:
            same([spec["order"][i] for i in spec["pair"]], cohort)
        pairs.append(cohort)
    same(pairs, advice["pairs"])
    fixtures = [
        [{"prompt": case["inputs"][i], "length": case["sizes"][i]} for i in pair]
        for pair in pairs
    ]
    return payload, advice, fixtures
