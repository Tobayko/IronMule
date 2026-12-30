"""Verify the frozen cross-module regression split and the dual CPU trace."""

import re
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_occupancy654_replay as judge
from .dream_match import need
from .dream_pairs494_counters import get, same

SUITE = "d3e9aa7bcedfe23a7b435eee4eccbd5427793311a72ada44d8878248dd75511a"
PARTITION = {
    "champion_restart_and_rollback": 31,
    "reference_and_signing": 20,
    "added": 124,
    "bounded_dispatch": 20,
    "both_orders_and_identity": 69,
    "training_and_carry": 25,
}
RIGHTS = {"device": False, "grant": False, "service": False}


def pins(raw, expected):
    need(
        type(expected) is dict
        and bool(expected)
        and all(k in raw and sha(raw[k]) == v for k, v in expected.items()),
        "changed evidence",
    )


def no_rights(*claims):
    for message in claims:
        need(all(message[k] is False for k in RIGHTS), "foreign authority")


def tests(raw):
    record = get(raw, "runinfo670")
    suite = get(raw, "suite670")
    no_rights(record, suite)
    need(
        sha(encode(suite)) == SUITE
        and suite["eligible"] is False
        and record["tests"] == 289,
        "unfrozen regression set",
    )
    pins(raw, record["pins"])
    pins(raw, suite["pins"])
    cases = raw["collect670.log"].decode().splitlines()
    need(
        len(cases) == 291 and cases[-2:] == ["", "289 tests collected in 16.86s"],
        "collection changed",
    )
    cases = cases[:-2]
    selected = raw["selectors670.txt"].decode().splitlines()
    candidates = raw["files670.txt"].decode().splitlines()
    assigned = {k: kind for kind, group in suite["groups"].items() for k in group}
    need(
        selected == suite["selectors"] == sorted(assigned)
        and candidates == suite["current"]
        and len(set(selected)) == len(selected) == 83
        and len(set(cases)) == 289
        and all("::" in x for x in cases)
        and len(candidates) == 183,
        "foreign selectors",
    )
    groups = Counter(row.split("::")[0] for row in cases)
    need(sorted(groups) == selected, "uncollected tests")
    actual = Counter(assigned[row.split("::")[0]] for row in cases)
    same(actual, PARTITION)
    result = raw["regression670.log"].decode().splitlines()
    need(
        result[-1] == "289 passed in 316.17s (0:05:16)"
        and re.fullmatch(r"\.{289}", "".join(x.split()[0] for x in result[:-1])),
        "partial regression",
    )
    return dict(
        passed=len(cases),
        counts=dict(actual),
        selected=len(selected),
        products=len(candidates),
        transcript=sha(raw["regression670.log"]),
        **RIGHTS,
    )


def faults(raw, label, types, count):
    note = get(raw, "mutate" + label)
    seen = get(raw, "witness" + label)["observed"]
    no_rights(note, seen)
    rejected = note["rejected"]
    need(
        note["evidence" if label == "641" else "data"]
        == sha(raw["witness" + label + ".json"])
        and note["method"] == sha(raw["challenge" + label + ".py"])
        and note["verified"] == sha(encode(seen))
        and type(rejected) is dict
        and len(rejected) == types
        and all(type(v) is int and v > 0 for v in rejected.values())
        and sum(rejected.values()) == count,
        "wrong fault ledger",
    )
    if label == "654":
        same(note["replaced"], dict.fromkeys(judge.LIMITS, 2))
    return {
        "evidence_faults": count,
        "families": types,
        "root_faults": 14 if label == "654" else 0,
    }


def replay(raw):
    first = get(raw, "witness641")
    newer = get(raw, "witness654")
    pins(raw, first["data"])
    pins(raw, newer["data"])
    no_rights(first, newer)
    observed = judge.observe(raw, *judge.basis(raw, newer["roots"]))
    same(observed, newer["observed"])
    same(
        newer["orders"],
        {f"rows654-{i:03}.z": sha(raw[f"rows654-{i:03}.z"]) for i in range(246)},
    )
    parent = first["observed"]
    need(
        parent["words"] == 87220224
        and parent["workers"] == 4188
        and parent["layers"] == 159
        and observed["words"] == 58257408
        and observed["retained"] == 77107200,
        "different replay size",
    )
    return dict(
        parent=parent,
        treatment=observed,
        first=faults(raw, "641", 32, 113871),
        second=faults(raw, "654", 58, 96678),
        gate=sha(raw["gate653.json"]),
        tests=tests(raw),
        timing_scope="offline_cpu_diagnostics",
        end_to_end=None,
        g2=False,
        **RIGHTS,
    )
