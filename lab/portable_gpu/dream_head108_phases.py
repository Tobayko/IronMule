"""Locate delayed pairs on a serial engine trace and design a disambiguating probe.

An elapsed call includes its projection. Only subtract a projection when its
native receipt is present. Non-selected calls remain whole. No attribution
of unobserved internals or import of timings from other runs.
"""

from ironmule._experience_store import encode, sha

from . import dream_head108_memory as prior
from .dream_match import need

PARENT = "922bdd16d1a29160a189c01698c3e7697c8bd55afa219603a478c827a9014935"


def split(row):
    """Report one partition per target job. The two jobs share execution."""
    prior.check.validate_calls(row)
    calls = row["calls"]
    idx = row["pair"]["ordinal"]
    initial = row["case"][2]
    targets = (13, 15) if initial else (0, 1)
    start = 0
    count = 0
    while count < initial:
        need(calls[start][0], "decode before join")
        count += calls[start][1]
        start += 1
    need(count == initial and start <= idx, "ambiguous release")
    release = row["release_ns"] or 0
    lead = release - sum(c[2] for c in calls[:start])
    need(lead >= 0 and bool(lead) == bool(initial), "bad lead")
    phases = {
        name: 0
        for name in (
            "early_head",
            "early_rest",
            "early_stock",
            "early_gap",
            "queue_head",
            "queue_rest",
            "queue_stock",
            "first_gap",
            "pair_head",
            "pair_rest",
            "later_head",
            "later_rest",
            "later_stock",
            "decode_head",
            "decode_rest",
            "decode_stock",
            "last_gap",
            "tail",
        )
    }
    phases["early_gap"] = lead
    for i, (prompt, _n, elapsed, r) in enumerate(calls):
        phase = (
            "early"
            if i < start
            else "queue"
            if i < idx
            else "pair"
            if i == idx
            else "later"
            if prompt
            else "decode"
        )
        if r:
            phases[phase + "_head"] += r[1]
            phases[phase + "_rest"] += elapsed - r[1]
        else:
            need(i != idx, "missing pair receipt")
            phases[phase + "_stock"] += elapsed
    total_in = sum(c[2] for c in calls[start : idx + 1])
    total_out = sum(c[2] for c in calls[idx + 1 :])
    jobs = []
    for j in targets:
        first, last = row["requests"][j]
        bins = dict(
            phases,
            first_gap=first - total_in,
            last_gap=last - first - total_out,
            tail=row["wave_ns"] - release - last,
        )
        need(
            min(bins.values()) >= 0 and sum(bins.values()) == row["wave_ns"],
            "impossible request clock",
        )
        ceiling = bins["queue_head"] + bins["pair_head"]
        need(0 < ceiling < first, "wrong exposure")
        jobs.append(
            {
                "job": j,
                "first": first,
                "last": last,
                "bins": bins,
                "floor_first": first - ceiling,
            }
        )
    return {
        "arm": row["arm"],
        "wave": row["wave_ns"],
        "pair": row["pair"]["ns"],
        "process_pair_separate": row["pair"]["process_ns"],
        "jobs": jobs,
    }


def contrast(triple):
    need(
        [v["arm"] for v in triple] in (["A", "B", "AA"], ["B", "A", "AA"]),
        "missing order",
    )
    arms = {v["arm"]: v for v in triple}
    cand = arms["B"]
    result = {}
    for ref in ("A", "AA"):
        baseline = arms[ref]
        jobs = []
        for a, b in zip(baseline["jobs"], cand["jobs"], strict=True):
            need(a["job"] == b["job"], "different targets")
            change = {key: t - a["bins"][key] for key, t in b["bins"].items()}
            need(
                sum(change.values()) == cand["wave"] - baseline["wave"],
                "nonadditive change",
            )
            jobs.append(
                {
                    "job": a["job"],
                    "delta": change,
                    "first_delta": b["first"] - a["first"],
                    "last_delta": b["last"] - a["last"],
                    "first_unreachable_by_heads": b["floor_first"] >= a["first"],
                    "pair_unreachable_by_head": b["bins"]["pair_rest"]
                    >= baseline["pair"],
                }
            )
        result[ref] = jobs
    return result


def locate(records):
    prior.check.compare(records)
    result = []
    for i in range(0, len(records), 6):
        rows = [split(row) for row in records[i : i + 6]]
        directions = [contrast(rows[:3]), contrast(rows[3:])]
        jobs = [j for d in directions for control in d.values() for j in control]
        excess = all(
            j["first_unreachable_by_heads"] and j["pair_unreachable_by_head"]
            for j in jobs
        )
        untouched = all(
            j["delta"]["later_stock"] + j["delta"]["decode_stock"] > 0 for j in jobs
        )
        exposure = all(
            v["jobs"][0]["bins"]["early_head"] + v["jobs"][0]["bins"]["queue_head"] > 0
            for v in rows
        )
        result.append(
            {
                "case": records[i]["case"],
                "rows": rows,
                "contrasts": directions,
                "head_alone_insufficient": excess,
                "untouched_slower": untouched,
                "prior_exposure": exposure,
            }
        )
    return result


def design(groups):
    # A previous change can affect later calls. Require the complete pattern
    # against both controls and in both directions before targeting carryover.
    affected = [
        r for r in groups if r["head_alone_insufficient"] and r["prior_exposure"]
    ]
    if len(affected) != 1:
        return None
    item = affected[0]
    return {
        "case": item["case"],
        "design": "earlier_x_target",
        "masks": [[0, 0], [1, 0], [0, 1], [1, 1]],
        "after_target": "stock",
        "primary": "pair_rest",
        "secondary": "release_relative_first",
        "require_fresh_inputs": True,
        "strict_orders": [["A", "B", "AA"], ["B", "A", "AA"]],
        "alternative": "shared_slowdown"
        if item["untouched_slower"]
        else "pair_local_variation",
        "require_full_checks": True,
        "max_proposals": 1,
    }


def report(data):
    need(sha(encode(prior.diagnose(data))) == PARENT, "foreign lesson")
    rows = data["timed108"]["records"]
    cases = locate(rows)
    return {
        "source": prior.PINS["timed108.json"],
        "parent": PARENT,
        "evidence": "post_hoc_clock_partition",
        "units": "ns",
        "cases": cases,
        "next": design(cases),
        "cause_confirmed": False,
        "service_gain": None,
        "gpu_effect": None,
        **prior.p.plan.DENY,
    }


def recommend(store, folder, identity, source):
    advice = prior.next_probe(store, folder, identity, source)
    need(
        advice["observe"] == "separate_prefill_expert_work_from_head_costs",
        "wrong study",
    )
    return report(prior.reconcile(prior.read(folder)))
