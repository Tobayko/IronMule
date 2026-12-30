"""Negative controls on real, already sealed observer records.

Rejection for a broken checksum cannot stand in for semantic validation.
Perform all corruptions inside a decoded record without changing its source.
"""

from copy import deepcopy

from ironmule._experience_store import encode, sha

from . import dream_ledger450_verify as verified
from .dream_match import need

graph = verified.graph


def _attacks(entry, workers, metrics):
    begin = next(i for i, e in enumerate(workers[0]["edges"]) if e[1] == 0)
    between = next(i for i, e in enumerate(workers[0]["edges"]) if e[1] == 1)
    last = next(i for i, e in enumerate(workers[0]["edges"]) if e[1] == 2)
    for k, j in (("inner", begin), ("outer", between), ("join", last)):
        for t in (0, 1, 2):
            bad = deepcopy(workers)
            for lane in bad if t == 2 else bad[t : t + 1]:
                del lane["edges"][j]
            yield f"omit_{k}_{t}", entry, bad, metrics
    for j, k in (
        (0, "type"),
        (4, "shape"),
        (6, "order"),
        (8, "route"),
        (9, "graph"),
        (10, "timestamp"),
    ):
        bad = deepcopy(workers)
        for lane in bad:
            data = lane["graph"][
                0
                if j != 4
                else next(i for i, n in enumerate(lane["graph"]) if n[0] == "MUL_MAT")
            ]
            data[j] = "UNKNOWN" if j == 0 else data[11] if j == 10 else data[j] + 1
        yield "both_" + k, entry, bad, metrics
    bad = deepcopy(workers)
    bad[1]["graph"][1][7] += 1
    yield "split_route", entry, bad, metrics
    bad = deepcopy(workers)
    for lane in bad:
        lane["edges"].insert(begin, deepcopy(lane["edges"][begin]))
    yield "repeat_wait", entry, bad, metrics
    bad = deepcopy(workers)
    bad[1]["edges"][begin][2] = bad[0]["edges"][begin][3] + 1
    yield "false_overlap", entry, bad, metrics
    bad = deepcopy(workers)
    bad[0]["graph"][3][12] = 0
    yield "reset_cpu", entry, bad, metrics
    bad = deepcopy(entry)
    bad["dense"][0]["ledger"][0] = list(bad["dense"][0]["ledger"][1])
    yield "incorrect_parent", bad, workers, metrics
    bad = deepcopy(metrics)
    bad["clocks"]["residual"] -= 1
    bad["clocks"]["dense"] += 1
    yield "double_assign", entry, workers, bad


def verify(raw):
    need(
        sha(raw["accepted450.json"])
        == "7610a79bef773bd9af0b330351c09e4f69bdb99281f700cd54e0b418e08a474a",
        "unsealed observer",
    )
    acceptance = verified.load(raw, "accepted450")
    gold = {}
    for tag in verified.EXPECTED:
        key = f"proof450-{tag}-0.z"
        need(sha(raw[key]) == acceptance["sealed"][key], "unbound panel")
        panel = verified.unpack(raw[key])["panels"][0]
        cursor = 0
        for event, (mode, enabled) in zip(
            panel["records"], verified.EXPECTED[tag], strict=True
        ):
            record = event["record"]
            sizes = verified.CASES[0]
            m, cursor = verified.audit.validate(record, sizes, tag, mode, gold, cursor)
            if tag == "observer" and enabled and mode == "bundle":
                trial, workers, metrics = record["trial"], event["timeline"], m
    baseline = graph.account(trial, workers, metrics)
    failures = {}
    for kind, entry, timeline, cost in _attacks(trial, workers, metrics):
        try:
            graph.account(entry, timeline, cost)
        except ValueError as exc:
            need(kind not in failures and str(exc), "unidentified failure")
            failures[kind] = str(exc)
        else:
            raise ValueError(f"unrejected trace defect {kind}")
    need(
        len(failures) == 21 and baseline == graph.account(trial, workers, metrics),
        "incomplete corruption checks",
    )
    return {"graph": sha(encode(baseline)), "rejected": failures, "unchanged": True}
