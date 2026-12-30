"""Independent check of equal-cost curves, pre/post commitments and omissions."""

import json
from itertools import combinations
from math import fsum, isclose

from ironmule._experience_store import encode, sha

from . import dream_coverage598_repair as ablation
from . import dream_coverage598_search as race
from .dream_match import need
from .dream_pairs494_counters import digest, get, same, unpack

labels = race.labels
archive = labels.archive
FROZEN = "1a7ace9fcb1957155410eba4b42ea33ff2e65f96a8225ea1d7b2444837667e53"
RESULT = "00c4103c2ca0face4d15799ca7d95f0dc2c948de2dbda432afc1dbbae30b7e65"


def curve(sample, policy, order):
    """Price a finite menu using subsets, independent of the order formula."""
    items = sample.results
    n = len(items)
    durations = [r.elapsed_ns for r in items]
    gains = [r.utility for r in items]
    fixed = sample.fixed_ns
    if policy != "uniform":
        count = 1 if policy == "fixed" else n
        need(
            type(order) is list
            and len(order) == len(set(order)) == count
            and all(type(i) is int and 0 <= i < n for i in order),
            "wrong purchase sequence",
        )
    survival = 1
    hit_cost = 0
    hit_slot = 0
    for slots in range(1, n + 1):
        used = min(slots, len(order)) if order is not None else slots
        subsets = (
            list(combinations(range(n), slots)) if order is None else [order[:used]]
        )
        all_costs = [fixed + sum(durations[i] for i in picked) for picked in subsets]
        rewards = [max(gains[i] for i in picked) for picked in subsets]
        count = len(rewards)
        incomplete = sum(not q for q in rewards) / count
        failed = (
            fsum(x for x, q in zip(all_costs, rewards, strict=True) if not q) / count
        )
        # A first hit at this depth follows an all-failure prefix. Count
        # every possible unique terminal success within the current subset.
        if order is None:
            terminals = fsum(
                cost
                for cost, subset in zip(all_costs, subsets, strict=True)
                if sum(gains[k] > 0 for k in subset) == 1
            )
            hit_cost += terminals / (count * slots)
        elif survival and not incomplete:
            hit_cost = all_costs[0]
        hit_slot += (survival - incomplete) * slots
        survival = incomplete
        yield {
            "hit": 1 - incomplete,
            "best": fsum(rewards) / count,
            "used": used,
            "first": hit_slot,
            "elapsed": fsum(all_costs) / count,
            "on_hit_ns": hit_cost,
            "until_ns": hit_cost + failed,
            "until": hit_slot + incomplete * used,
        }


def verify_call(sample, call):
    need(
        sample.name == call["name"]
        and sha(encode(sample.design())) == call["design"]
        and sha(encode(sample.measurements())) == call["responses"]
        and call["setup"] == sample.fixed_ns
        and call["choices"] == len(sample.results)
        and call["oracle"] == max(v.utility for v in sample.results)
        and set(call["curves"]) == set(race.METHODS)
        and set(call["purchases"]) == set(race.METHODS[:-1])
        and set(call["predictions"]) == set(race.LEARNED)
        and all(digest(v) for v in call["predictions"].values()),
        "different menu or prior",
    )
    comparisons = 0
    for name in race.METHODS:
        order = None
        if name != "uniform":
            details = call["purchases"][name]
            order = details["selected"]
            need(digest(details["sequence"]), "missing transaction log")
        actual = call["curves"][name]
        need(len(actual) == len(sample.results), "stopped before the agreed budget")
        for a, b in zip(actual, curve(sample, name, order), strict=True):
            need(
                a.keys() == b.keys()
                and all(
                    type(x) in (int, float)
                    and isclose(x, b[k], rel_tol=1e-13, abs_tol=1e-11)
                    for k, x in a.items()
                ),
                "unequal accounting",
            )
            comparisons += 1
    return comparisons


def validate(raw, plots):
    summary = get(raw, "comparison598")
    before = get(raw, "before598")
    opening = get(raw, "open598")
    need(
        sha(raw["comparison598.json"]) == RESULT
        and sha(raw["before598.json"]) == FROZEN
        and summary["meta"] == sha(encode(before))
        and before["signals"] == list(race.METHODS)
        and all(sha(raw[k]) == v for k, v in before["pins"].items())
        and all(
            sha(raw[k.rsplit("/", 1)[1]]) == v for k, v in before["modules"].items()
        ),
        "changed inputs",
    )
    same(
        opening,
        {
            "when": summary["start"],
            "contract": summary["meta"],
            "device": False,
            "service": False,
        },
    )
    need(
        summary["end"]
        > summary["start"] + sum(v["elapsed_ns"] for v in summary["timing"].values())
        and all(
            type(x) is int and x > 0
            for row in summary["timing"].values()
            for x in row.values()
        )
        and summary["scope"] == "cpu_static_rankings"
        and summary["usd"] == 0
        and not any(
            summary[k]
            for k in (
                "measurement_qualified",
                "performance_claim",
                "automatic_selection",
                "device",
                "service",
                "grant",
                "retrospective_signal",
            )
        ),
        "unapproved adoption or timing",
    )
    streams = {}
    counts = {}
    for mode in ("build", "inspect"):
        blob = raw[f"search598-{mode}.z"]
        need(sha(blob) == summary["streams"][mode], "changed replay")
        text = unpack(blob)
        stream = json.loads(text)
        need(
            encode(stream) == text
            and stream["mode"] == mode
            and stream["cap_ns"] == labels.CAP[mode]
            and stream["common_ns"] == labels.COMMON[mode]
            and not stream["studies"][0]["calls"],
            "incorrect budget",
        )
        streams[mode] = stream
        size = 0
        total = 0
        for tag, item in zip(archive.STUDIES, stream["studies"], strict=True):
            group = plots[tag][mode]
            need(
                item["tag"] == tag
                and item["history"] == size
                and item["teaching"]["study"]
                == sha(encode([v.design() for v in group])),
                "not an older prefix",
            )
            if size:
                for choice, entry in zip(group, item["calls"], strict=True):
                    total += verify_call(choice, entry)
            size += sum(len(v.results) for v in group)
        need(
            stream["observations"] == size
            and total == (44 if mode == "build" else 352) * len(race.METHODS),
            "incomplete policy proof",
        )
        counts[mode] = total
        same(race.summarize(stream), summary["results"][mode])
    return streams, counts


def check(raw):
    units, aliases = archive.recover(raw)
    plots = labels.panels(units)
    streams, counts = validate(raw, plots)
    source = get(raw, "panels597")
    totals = sum(q.compiled_ns + sum(q.checks) for q in units)
    need(
        totals == 851459814991
        and len(aliases) == source["excluded"] == 4
        and sum(q.compiled_ns for q in aliases)
        == source["duplicate_compile_ns"]
        == 51324836460
        and sha(raw["panels597.json"])
        == "073fa9e9d796e6f5d6a72c2e9b336efe4e71bf4afc27437450c277d5667f62e1",
        "unexpected costs",
    )
    for mode in streams:
        series = [row for table in plots.values() for row in table[mode]]
        info = source["panels"][mode]
        need(
            sha(encode([p.design() for p in series])) == info["proposals"]
            and sha(encode([p.measurements() for p in series])) == info["replay"]
            and totals == info["work_ns"],
            "unregistered dataset",
        )
    omissions = ablation.interval(raw, streams["inspect"])
    correction = ablation.repair(raw)
    diagonal = ablation.interaction(raw)
    same(
        get(raw, "learning598"),
        {
            "block": omissions,
            "repair": correction,
            "interactions": diagonal,
            "retrospective_only": True,
            "device": False,
            "grant": False,
            "service": False,
            "deploy": False,
        },
    )
    report = get(raw, "comparison598")
    return {
        "results": {
            k: {
                "comparison_passed": q["comparison_passed"],
                "episodes": q["episodes"],
                "opportunities": q["opportunities"],
                "drops": q["dropped"],
                "ahead": q["ahead"],
                "calibration": q["calibration"],
                "policies": {
                    n: {
                        "area": entry["area"],
                        "four": entry["slots"]["4"],
                        "brier": entry.get("brier"),
                        "online": entry.get("online_brier"),
                    }
                    for n, entry in q["totals"].items()
                },
            }
            for k, q in report["results"].items()
        },
        "timing": report["timing"],
        "total_archived_ns": totals,
        "excluded_ns": source["duplicate_compile_ns"],
        "audited": counts,
        "unique_images": sum(len(q.rows) for q in units),
        "archived_passes": sum(sum(q.passed) for q in units),
        "memory_effect": omissions["effects"]["negative_rank"],
        "targeted": correction,
        "interactions": diagonal,
        "advantage": False,
        "retrospective": True,
        "adopt": False,
        "new_production_labels": 0,
        "new_compiles": 0,
        "device": False,
        "service": False,
        "grant": False,
    }
