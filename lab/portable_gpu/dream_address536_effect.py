"""Evaluate the complete address experiment with the earlier gate unchanged.

An unsupported observation or a different packaging control stops selection.
Equivalent machine bodies can supply an outcome but not independent evidence.
"""

from collections import Counter

from ironmule import expert_address as search
from ironmule._experience_store import encode, sha
from ironmule.trial_ablation import _corners

from . import dream_nibble522_census as cert
from .dream_match import need
from .dream_pairs494_counters import same

gate = cert.gate
PATHS = ("single", "pair")


def worker_name(tag):
    need(len(tag) == 6 and tag[0] in "1234567", "unexpected inspection tag")
    return "sass535" + tag[0] + cert.monitor.name(tag[1:]).removeprefix("sass517")


def bind(a, meta, src, receipt, stream, ptx):
    step = receipt["step"]
    original = receipt["image"]
    if src[:3] == "535":
        name = worker_name(src[3:])
        need(original["unit"] == src[4:], "unknown source")
    else:
        need(
            src[:3] in ("517", "522") and src[3:] == original["unit"],
            "unbound reference",
        )
        name = (cert.monitor.name if src.startswith("517") else cert.name)(
            original["unit"]
        )
    need(
        sha(encode(step)) == receipt["seal"]
        and meta["unit"] == a.key
        and all(meta[k] == original[k] for k in ("bytes", "code", "stack", "frame"))
        and step["tag"] == name
        and step["status"] == 0
        and type(step["status"]) is int
        and step["stderr"] == sha(b"")
        and step["stdout"] == sha(stream)
        and step["children"] == []
        and sha(ptx) == meta["entry"]
        and meta["section"] == cert.image.section(a),
        "wrong disassembly",
    )
    return cert.image.listing(meta, stream)


def inspect(a, meta, dec, ptx, refs):
    row = gate.inspect(a, meta, dec, ptx)
    row["emitted"] = cert.ptx_order(a, ptx, True)
    row["scheduled"] = cert.placement(a, dec, row)
    return row, gate.classify(a, row, refs["ec"])


def measures(item, outcome):
    values = {"pressure": outcome.pressure, "eligible": int(not outcome.veto)}
    for path in PATHS:
        timetable = item["schedule"][path]
        events = item["scheduled"][path]
        values.update(
            {
                path + "_lead": timetable["lead"],
                path + "_use": min(t["span"] for t in timetable["steps"]),
                path + "_sites": item["body"]["loops"][path]["sites"],
                path + "_before": sum(t["before"] for t in events),
                path + "_independent": min(t["arithmetic"] for t in events),
            }
        )
    return values


def contrast(records, arms):
    catalogue = {}
    for mask in range(1, 8):
        summaries = {}
        edges = []
        for base in range(8):
            if mask & base:
                continue
            coefficients = _corners(mask, base)
            need(
                len(coefficients) == 2 ** mask.bit_count()
                and sum(v for _, v in coefficients) == 0,
                "unbalanced contrast",
            )
            for arm in arms:
                tags = [str(i) + arm for i, _ in coefficients]
                terms = [records[k] for k in tags]
                original = terms[0]["metrics"]
                need(
                    all(t["metrics"].keys() == original.keys() for t in terms),
                    "incomplete panel",
                )
                physical = [t["image"] for t in terms]
                delta = {
                    field: sum(
                        records[str(i) + arm]["metrics"][field] * w
                        for i, w in coefficients
                    )
                    for field in original
                }
                edges.append(
                    {
                        "arm": arm,
                        "base": base,
                        "unique": len(set(physical)),
                        "matched": tags,
                        "delta": delta,
                    }
                )
        fields = edges[0]["delta"].keys()
        for field in fields:
            vals = [x["delta"][field] for x in edges]
            summaries[field] = {
                "increased": sum(v > 0 for v in vals),
                "decreased": sum(v < 0 for v in vals),
                "unchanged": vals.count(0),
                "sum": sum(vals),
                "range": [min(vals), max(vals)],
            }
        catalogue[str(mask)] = {
            "effects": summaries,
            "edges": edges,
            "alias_edges": sum(v["unique"] != len(v["matched"]) for v in edges),
        }
    return catalogue


def summary(original, plan, details, labels):
    same(search.plan(original), plan)
    arms = plan["controls"]
    order = [k + arm for k in plan["treatments"] for arm in arms]
    need(
        len(order) == 64 and set(order) == set(labels) == set(details), "partial study"
    )
    records = {}
    grouped = {}
    aliases = {}
    for tag in order:
        label = labels[tag]
        row = details[tag]
        metrics = measures(row, label)
        need(
            label.action.key == tag[1:] and row["body"]["code"] == label.code,
            "swapped label",
        )
        if tag[0] == "0":
            same(row, original["details"][tag[1:]])
            same(label.record(), original["labels"][tag[1:]])
        records[tag] = {
            "image": label.code,
            "metrics": metrics,
            "label": label.record(),
        }
        aliases.setdefault(label.code, []).append(tag)
    for k in plan["treatments"]:
        members = [k + x for x in arms]
        group = Counter(m for tag in members for m in labels[tag].veto)
        grouped[k] = {
            "veto": dict(group),
            "pass": sum(not labels[tag].veto for tag in members),
            "min_pair": min(labels[tag].lead[1] for tag in members) + 20,
            "max_pair": max(labels[tag].lead[1] for tag in members) + 20,
            "before": sum(
                records[tag]["metrics"]["pair_before"] > 0 for tag in members
            ),
            "images": len({labels[tag].code for tag in members}),
        }
    eligible = sorted(
        (k for k in order if not labels[k].veto),
        key=lambda k: (labels[k].rank[:-1], -min(labels[k].lead), k),
    )
    winner = eligible[0] if eligible else None
    # Hold the mask, compensation and input layout constant. Drop every
    # proper subset of the chosen edits in the precommitted cube.
    subsets = {}
    if winner:
        others = [
            j for j in range(8) if j != int(winner[0]) and j & ~int(winner[0]) == 0
        ]
        subsets = {str(j): labels[str(j) + winner[1:]].record() for j in others}
    return {
        "by_cell": records,
        "groups": grouped,
        "matched": contrast(records, arms),
        "arm_order": order,
        "eligible": eligible,
        "winner": winner,
        "subsets": subsets,
        "distinct": len(aliases),
        "aliases": [v for v in aliases.values() if len(v) > 1],
        "level": "effect_on_compiled_code_only",
        "hardware_cause": None,
        "device": False,
        "service": False,
        "grant": False,
        "g2": False,
        "ttft": None,
    }
