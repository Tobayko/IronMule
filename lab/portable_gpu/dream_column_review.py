"""Audit host computation, aliasing and every raw wall and thread-CPU interval.

A public replay checks consistency and provenance hashes. No CPU comparison
can authorize a serving change. Parent-side, immutable receipts remain
necessary to establish that these clocks were actually collected.
"""

from __future__ import annotations

import itertools
from fractions import Fraction
from pathlib import Path
from statistics import median

from . import dream_column_race as race

binding, oracle, d, need = race.binding, race.oracle, race.stock, race.need
strict, sha, integer = (
    binding.original.strict,
    binding.original.sha,
    binding.original.integer,
)
actions = race.ACTIONS
CLOCKS = ("wall", "cpu")
NOT_RUN = {"gpu": False, "service": False, "g2": False, "accepted": False}
SOURCE = "c5f0f84185bfc596852fbfd1af455345c54fb0658c56f7f5a6d4f9b598166aca"
PLANS = {
    "plan785.md": "f6753537cc18b258d2176a2305fb33c08cbf04cd97ca79ea5fb5894bc16aa06a",
    "score785.md": "0581193b4fa0b7ef397fa2caca2aa747164299c93a7f13b98c2dd2f5ded60b5d",
}


def designs():
    """Reconstruct work from the independently verified V737 census."""
    path = Path(__file__).parent / "results/q4k-expert-dispatch-20261230.json"
    manifest = binding.read_plan(path.read_bytes())
    panels = []
    for row in manifest["panels"]:
        entries = []
        seen = {}
        for j, label in enumerate(actions):
            reused = label == "reuse"
            task = row["policies"]["both" if reused else label]
            pairs = task["paired_owners"]
            counts = [
                task["fold"],
                task["single"],
                0 if reused else pairs,
                pairs // 2 if reused else 0,
            ]
            key = (task["descriptors"], bool(reused and pairs))
            alias = seen.setdefault(key, j)
            need(
                task["fold"] + task["single"] + task["empty"] + pairs == row["n"] + 256
                and not pairs % 2,
                "broken ownership",
            )
            entries.append((alias, counts))
        panels.append(
            {"aliases": [a for a, _ in entries], "counts": [c for _, c in entries]}
        )
    return panels


def assigned(i, part):
    """Enumerate both orders afresh from the public salt."""
    labels = list(actions[1:])
    for turn in range(5) if not part else range(5, 11):
        pairs = list(itertools.product(labels, ("ABA", "BAA")))
        for key, order in d.rank(pairs, ["cross-column", i, turn]):
            yield turn, actions.index(key), order


def decode(row, i, part, design):
    """Rebuild the complete binary transcript, including the five warmups."""
    group = list(assigned(i, part))
    plan = list(range(5)) + [
        k if letter == "B" else 0 for _, k, o in group for letter in o
    ]
    fixed = {
        "panel": i,
        "part": part,
        "calls": len(plan),
        "order": d.digest(bytes(plan)),
        "output": oracle.PANELS[i],
        **design,
    }
    need(
        type(row) is dict
        and set(row) == {*fixed, "input", "raw", "elapsed_ns", "windows"}
        and d.encode({k: row[k] for k in fixed}) == d.encode(fixed)
        and type(row["windows"]) is list
        and len(row["windows"]) == len(plan),
        "missing window or wrong dispatch",
    )
    sha(row["input"])
    transcript = bytearray()
    spent = 0
    for j, (k, times) in enumerate(zip(plan, row["windows"], strict=True)):
        need(type(times) is list and len(times) == 2, "wrong clocks")
        wall, cpu = map(integer, times)
        need(0 < wall <= 30 * 10**9 and 0 < cpu <= wall + 100_000, "invalid clock")
        spent += wall
        transcript += race.REPLY.pack(
            j,
            k,
            design["aliases"][k],
            *design["counts"][k],
            wall,
            cpu,
            bytes.fromhex(fixed["output"]),
        )
    need(
        d.digest(transcript) == sha(row["raw"])
        and spent <= integer(row["elapsed_ns"]) < 240 * 10**9,
        "clock transcript or parent time changed",
    )
    return [
        (turn, k, order, row["windows"][5 + 3 * j : 8 + 3 * j])
        for j, (turn, k, order) in enumerate(group)
    ]


def compare(rows):
    """Record both control positions separately on both clocks."""
    ratios, records = [], []
    for order, clock in itertools.product(("ABA", "BAA"), range(2)):
        data = [triple for _, o, triple in rows if o == order]
        need(len(data) == 11, "missing bracket")
        pos = order.index("B")
        candidate = [x[pos][clock] for x in data]
        for j, control in enumerate(i for i, s in enumerate(order) if s == "A"):
            baseline = [x[control][clock] for x in data]
            r = binding.original.comparison(candidate, baseline)
            records.append(dict(order=order, clock=CLOCKS[clock], control=j, **r))
            ratios.append(Fraction(r["candidate_ns"][0], r["control_ns"][0]))
    return records, median(ratios)


def analyze(panel, design, rows):
    """Return all observations. Equal work is noise, never an improvement."""
    trials, full = [], []
    for part in range(2):
        full += decode(rows[part], panel, part, design)
    for k in range(1, len(actions)):
        chosen = [(r, o, x) for r, j, o, x in full if k == j]
        need(
            sorted((r, o) for r, o, _ in chosen)
            == list(itertools.product(range(11), ("ABA", "BAA"))),
            "missing trial",
        )
        comparisons, ratio = compare(chosen)
        active = design["aliases"][k] == k
        worst = max(x["median_delta_ppm"] for x in comparisons)
        passed = active and all(x["pass"] for x in comparisons)
        wall = sum(t[0] for _, _, s in chosen for t in s)
        trials.append(
            {
                "arm": k,
                "distinct": active,
                "strict": passed,
                "gain": max(-worst, 0) if passed else 0,
                "worst": worst,
                "ns": wall,
                "ratio": [ratio.numerator, ratio.denominator],
                "checks": comparisons,
            }
        )
    differences = []
    for order, clock in itertools.product(("ABA", "BAA"), range(2)):

        def values(label, order=order, clock=clock):
            return [
                x[order.index("B")][clock]
                for _, k, o, x in full
                if k == label and o == order
            ]

        differences.append(binding.original.comparison(values(4), values(3)))
    return {
        "panel": panel,
        "trials": trials,
        **design,
        "reuse_vs_both": differences if design["aliases"][4] == 4 else None,
    }


def review_build(build, checked):
    flags = race.host.FLAGS + (race.host.CHECKED if checked else ())
    need(
        type(build) is dict
        and set(build) == {"source", "flags", "binary"}
        and build["source"] == SOURCE
        and build["flags"]
        == [*flags, "-DINDEPENDENT=0", "/probe.cpp", "-lcrypto", "-o", "/out/cpu"],
        "wrong build",
    )
    return sha(build["binary"])


def verify_preflight(proof):
    need(
        type(proof) is dict
        and set(proof) == {"plans", "preflight", "control", "build"}
        and proof["plans"] == PLANS
        and type(proof["preflight"]) is list,
        "invalid checked trial",
    )
    checked = review_build(proof["build"], True)
    fields = designs()
    order = race.TRAIN + race.HELD
    for i, row in zip(order, proof["preflight"], strict=True):
        expected = {
            "panel": i,
            "part": None,
            "output": oracle.PANELS[i],
            "input": sha(row["input"]),
            "order": d.digest(bytes(range(5))),
            "calls": 5,
            **fields[i],
        }
        need(d.encode(row) == d.encode(expected), "sanitized case missing")
    arg = proof["control"]
    first = next(i for i in order if fields[i]["aliases"][4] == 4)
    need(
        d.encode(arg)
        == d.encode({"rejected": True, "panel": first, "input": sha(arg["input"])})
        and arg["input"] not in [r["input"] for r in proof["preflight"]],
        "missing malformed pair",
    )
    return checked


def replay(raw, proof, *, held):
    """Separate training and holdout readers never accept a pooled trace."""
    doc = strict(raw)
    need(type(held) is bool and d.digest(race.source()) == SOURCE, "unknown run")
    checked = verify_preflight(proof)
    ids = race.HELD if held else race.TRAIN
    fixed = {
        "schema": "ironmule.column-race/1",
        "manifest": binding.MANIFEST,
        "evidence": oracle.EVIDENCE,
        "preflight": d.digest(d.encode(proof)),
        "held": held,
        "cpu": 2,
        "order": list(ids),
        **NOT_RUN,
    }
    need(
        type(doc) is dict
        and set(doc) == {*fixed, "build", "rows", "elapsed_ns"}
        and d.encode({k: doc[k] for k in fixed}) == d.encode(fixed)
        and type(doc["rows"]) is list
        and len(doc["rows"]) == 16
        and review_build(doc["build"], False) != checked,
        "unverified host sweep",
    )
    data = doc["rows"]
    shapes = designs()
    outcomes = [
        analyze(i, shapes[i], data[2 * j : 2 * j + 2]) for j, i in enumerate(ids)
    ]
    need(
        len({r["input"] for r in data}) == len({r["raw"] for r in data}) == len(data)
        and sum(integer(r["elapsed_ns"]) for r in data)
        <= integer(doc["elapsed_ns"])
        <= 4200 * 10**9,
        "reused panel or impossible duration",
    )
    return outcomes
