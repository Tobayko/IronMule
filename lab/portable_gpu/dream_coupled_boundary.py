"""Falsify the clock model against a real, separate CPU intervention.

Neither endpoint alignment identifies mediation. Conditional measurements
cannot be used to predict kernel speedups or dispatch an unseen request.
"""

import json
from statistics import fmean, median

from ironmule._experience_store import encode, sha

from . import dream_coupled_memory as memory
from . import dream_match_study as worker

p, need = memory.p, memory.need
PARENT = "1b5bfec1f7353054354121327c7dc7bc0d2545f4c309c0c7dc7cbea2140c2d9f"
PLAN = "c6d6332a81c001bef59629cd46ccaf1891aad46ce80641ce2d32a9656beb16ba"


def partition(calls, boundary, end):
    need(type(boundary) is type(end) is int and 0 < boundary <= end, "boundary order")
    last = boundary
    parts = {"boundary": boundary, "shared": 0, "solo": 0}
    for _, a, b, _, members, _ in calls:
        need(
            type(a) is type(b) is int
            and last <= a < b
            and 1 <= len(members) <= 2
            and len(set(members)) == len(members),
            "native overlap",
        )
        last = b
        parts["shared" if len(members) == 2 else "solo"] += max(0, min(end, b) - a)
    parts["remaining"] = end - sum(parts.values())
    need(parts["remaining"] >= 0, "double counting")
    return parts


def clocks(wave, observations):
    jobs = observations["jobs"]
    cut = max(j["native_end"] for j in jobs)
    calls = wave["calls"]
    index = next(i for i, row in enumerate(calls) if row[2] == cut)
    need(index in (0, 1) and len(calls[index + 1][4]) == 2, "shared boundary")
    return [
        dict(
            partition(calls[index + 1 :], cut, j["terminal"]),
            visible=j["visible"],
            end=j["terminal"],
            prompt=j["prompt"],
        )
        for j in jobs
    ]


def contrast(x, y):
    need(x["prompt"] == y["prompt"], "request mismatch")
    delta = {
        k: x[k] - y[k]
        for k in ("boundary", "shared", "solo", "remaining", "visible", "end")
    }
    need(
        sum(delta[k] for k in ("boundary", "shared", "solo", "remaining"))
        == delta["end"],
        "missing time",
    )
    return {
        "delta_ns": delta,
        "absolute_error_ns": {
            "zero": abs(delta["end"]),
            "own_first": abs(delta["end"] - delta["visible"]),
            "common": abs(delta["end"] - delta["boundary"]),
        },
    }


def summarize(cases, slot, comparison):
    need(cases, "missing cells")
    channels = ("BA", "BX") if comparison == "intervention" else ("AX",)

    def average(key):
        return fmean(
            fmean(row[c][slot]["absolute_error_ns"][key] for c in channels)
            for row in cases
        )

    errors = {k: average(k) for k in ("zero", "own_first", "common")}
    return {
        "cases": len(cases),
        "mae_ns": errors,
        "common_better": errors["common"] < min(errors["zero"], errors["own_first"]),
    }


def check_cpu():
    raw = worker.read()
    study = worker.assess(raw, worker.design())
    cases = []
    for i, cell in enumerate(study["panels"]):
        observed = {
            k: clocks(w, cell["metrics"][k])
            for k, w in zip(cell["order"], raw["waves"][3 * i : 3 * i + 3], strict=True)
        }
        matched = {
            a + b: [
                contrast(x, y) for x, y in zip(observed[a], observed[b], strict=True)
            ]
            for a, b in ("BA", "BX", "AX")
        }
        cases.append({"seed": cell["seed"], "type": cell["type"], **matched})
    by_type = {}
    for kind in ("invert", "split"):
        rows = [r for r in cases if r["type"] == kind]
        by_type[kind] = {
            method: [
                {
                    "seed": seed,
                    "slot": slot,
                    **summarize([r for r in rows if r["seed"] == seed], slot, method),
                }
                for seed in p.http.SEEDS
                for slot in (0, 1)
            ]
            for method in ("intervention", "placebo")
        }
    return {
        "source": worker.PIN,
        "cases": cases,
        "scores": by_type,
        "survives": all(r["common_better"] for r in by_type["invert"]["intervention"]),
        "uses_post_intervention_clocks": True,
        "causal_proof": False,
        "service_eligible": False,
    }


def coverage(report):
    trials = [t for c in report["cards"][:16] for t in c]
    need(
        len(trials) == 48 and all(t["throughput_gated"] for t in trials),
        "primary coverage",
    )
    results = []
    for i, pair in enumerate(report["pairs"]):
        series = [t["both"]["pairs"][i] for t in trials]
        if None in series:
            continue
        positive = [x for x in series if x > 0]
        controls = [[x["pairs"][i] for x in t["placebos"]] for t in trials]
        comparable = [
            (t, max(c)) for t, c in zip(series, controls, strict=True) if None not in c
        ]
        results.append(
            {
                "pair": pair,
                "median_positive": median(positive) if positive else None,
                "max": max(series),
                "matched_controls": len(comparable),
                "larger_than_both_placebos": sum(a > b for a, b in comparable),
            }
        )
    return results


def analyze(result):
    return {
        "post_hoc": True,
        "cpu": check_cpu(),
        "covers_all": coverage(result["report"]),
        "new_measurement": False,
        "causal_proof": False,
        **p.plan.DENY,
    }


def remember(store, folder):
    with p.locked(store) as db:
        deps = memory.parent(db)
        lesson, proof, claim = [
            p.plan.record(db, "coupled_" + k) for k in ("lesson", "evidence", "claim")
        ]
        need(
            sha(encode(lesson["payload"])) == PARENT
            and lesson["payload"]["retire"]
            and lesson["dependencies"] == [proof["id"], claim["id"], *deps]
            and proof["dependencies"] == [claim["id"], *deps]
            and claim["dependencies"] == deps
            and encode(claim["payload"]) == encode(memory.plan()),
            "unbound lesson",
        )
        result = json.loads(db.read_artifact(proof["id"], "outcomes.json"))
        need(
            sha(encode(result))
            == lesson["payload"]["evidence"]
            == proof["payload"]["review"]["evidence"],
            "changed evidence",
        )
        plan = memory.prior.bounds.inputs._pinned(folder / "boundary-plan.md", PLAN)
        report = analyze(result)
        raw = encode(report) + b"\n"
        payload = {
            "parent": PARENT,
            "diagnostic": sha(raw),
            "post_hoc": True,
            "common_better": report["cpu"]["survives"],
            "http_repair_sets": report["covers_all"],
            "selection_prior": None,
            "causal_proof": False,
            "keep_dispatch_checks": lesson["payload"]["keep_dispatch_checks"],
            **p.plan.DENY,
        }
        p.plan.save(
            db,
            "coupled_boundary",
            p.scope("coupled_boundary", "match_study", "match_review"),
            payload,
            [lesson["id"], proof["id"], claim["id"]],
            {"boundary.json": raw, "boundary-plan.md": plan},
        )
        return report, payload
