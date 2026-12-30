"""Choose a falsifiable follow-up by algorithmic headroom on observed routes.

Do not infer memory throughput or latency from SM86 instruction work.
Count the unmatched/control panels but keep them out of the decision.
"""

from ironmule import expert_width_budget as width
from ironmule._experience_store import encode, sha
from ironmule.expert_seam_cost import Layout

from . import dream_frontier588_projection as model
from .dream_match import need
from .dream_pairs494_counters import get, same


def indices(source, rows):
    if source == "original":
        sets = {
            "primary": list(range(9)),
            "original": list(range(66)),
            "repeat": list(range(66, 87)),
            "all": list(range(87)),
        }
    else:
        sets = {
            key: [i for i, row in enumerate(rows) if row["identity"]["call"] in calls]
            for key, calls in model.traffic.GROUPS.items()
        }
        for k in range(24):
            sets[f"call_{k}"] = [
                i for i, row in enumerate(rows) if row["identity"]["call"] == k
            ]
    for key, field in (("ordered", "ids"), ("distinct", "map")):
        selected = {}
        for i, row in enumerate(rows):
            selected.setdefault(row["identity"][field], i)
        sets[key] = list(selected.values())
    return sets


def priorities(raw):
    forecast = get(raw, "census588")
    rate = get(raw, "before593")["prices"]
    table = tuple(rate[str(i)] for i in range(17))
    fresh = get(raw, "bound591")["records"]
    report = {}
    for source, file, n, rows in zip(
        ("original", "expanded"),
        ("maps481", "maps571"),
        (87, 159),
        forecast["panels"],
        strict=True,
    ):
        hits = [
            tuple(h)
            for call in get(raw, file)
            for group in call["blocks"]
            for h in group
        ]
        need(len(hits) == n == len(rows), "missing map")
        work = []
        for i, (h, doc) in enumerate(zip(hits, rows, strict=True)):
            anchor = doc["identity"]
            route = Layout.count(h)
            need(
                anchor["index"] == i
                and sha(encode(list(h))) == anchor["map"]
                and route.columns == anchor["n"]
                and route.paired == doc["groups"]
                and route.single == doc["singles"],
                "changed route",
            )
            work.append(route.widths)
            if source == "expanded":
                same(list(route.widths), fresh[i]["widths"])
        panels = indices(source, rows)
        need(panels.keys() == forecast[source].keys(), "missing subgroup")
        panel = {}
        for label, chosen in panels.items():
            same(model.summary([rows[i] for i in chosen]), forecast[source][label])
            hist = tuple(sum(work[i][w] for i in chosen) for w in range(17))
            amounts = forecast[source][label]["totals"]["v583"]
            result = width.screen(hist, table, amounts)
            panel[label] = {
                "hist": list(hist),
                "layers": len(chosen),
                "index": sha(encode(chosen)),
                **result,
            }
        report[source] = panel
    # The original 55+55 is the sole selector. Expanded cases include
    # repeated stress and have already informed the V583 search.
    selected = report["original"]["primary"]["rank"]
    need(selected and len(set(selected)) == len(selected), "no scope")
    choices = selected[:2]
    targets = {
        "original": ["all", "distinct"],
        "expanded": [
            "target",
            "call_0",
            "call_1",
            "four",
            "eight",
            "overlap",
            "sixteen",
        ],
    }
    transfer = {
        f"{k}.{tag}": report[k][tag]["rank"][:2] == choices
        for k, labels in targets.items()
        for tag in labels
    }
    return {
        "panels": report,
        "selector": "original.primary",
        "target": choices,
        "top_two_agree": transfer,
        "algorithm": "integer_dp4a_two_ordered_fp32_updates",
        "device": False,
        "cause_confirmed": False,
        "throughput": None,
        "ttft": None,
        "grant": False,
        "service": False,
    }
