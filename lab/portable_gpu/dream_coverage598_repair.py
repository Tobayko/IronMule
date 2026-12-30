"""Diagnose a missed purchase with input deletions and matched source ablations.

The effects concern a fixed offline ranking on a known family. The 8 cases
are related compiler outputs. No hardware extrapolation or future policy
selection follows from this analysis.
"""

from collections import Counter
from math import fsum

from ironmule import trial_influence as influence
from ironmule._experience_store import encode, sha

from . import dream_coverage597_archive as archive
from .dream_match import need
from .dream_pairs494_counters import digest, get, same


def interval(raw, log):
    s = get(raw, "subsets598")
    units = log["studies"][5]
    tags = archive.STUDIES[:5]
    need(
        tuple(s["choices"]) == tags
        and s["study"] == units["tag"] == 562
        and len(units["calls"]) == 8
        and s["source"] == sha(raw["comparison598.json"])
        and s["script"] == sha(raw["subsets598.py"])
        and s["protocol"] == sha(raw["repair598.md"])
        and s["retrospective"] is True
        and not any(s[k] for k in ("rerun", "device", "grant", "service"))
        and len(s["rows"]) == 32
        and all(type(s[k]) is int and s[k] > 0 for k in ("effort_ns", "cpu_ns")),
        "untied study omission",
    )
    axes = tuple(map(str, tags))
    metrics = {k: {} for k in ("negative_rank", "negative_brier", "credit")}
    ranks = []
    for mask in range(32):
        row = s["rows"][str(mask)]
        chosen = [tag for i, tag in enumerate(tags) if mask & (1 << i)]
        checks = row["checks"]
        need(
            row["tags"] == chosen
            and digest(row["training"])
            and len(checks) == 8
            and row["labels"]
            == sum(log["studies"][tags.index(t)]["teaching"]["size"] for t in chosen),
            "different study membership",
        )
        for record, reference in zip(checks, units["calls"], strict=True):
            where = record["position"]
            need(
                type(where) is int
                and sorted(record["order"]) == list(range(8))
                and where == record["order"].index(archive.ARMS.index("x_pg9")) + 1
                and record["credit"] == (23 if where <= 4 else 0)
                and type(record["brier"]) is float
                and 0 <= record["brier"] <= 1
                and all(digest(record[k]) for k in ("proposal", "evidence")),
                "uncommitted search",
            )
            if mask in (0, 16, 31):
                arm = {0: "cold", 16: "recent", 31: "dream"}[mask]
                need(
                    row["training"] == reference["training"][arm]
                    and record["order"] == reference["purchases"][arm]["selected"]
                    and record["evidence"] == reference["purchases"][arm]["sequence"]
                    and record["proposal"] == reference["predictions"][arm]
                    and record["brier"]
                    == fsum(v["brier"] for v in reference["forecast_errors"][arm]) / 8,
                    "changed anchor",
                )
        ranks.append([t["position"] for t in checks])
        for k, field, q in [
            ("negative_rank", "position", -1),
            ("negative_brier", "brier", -1),
            ("credit", "credit", 1),
        ]:
            metrics[k][mask] = q * fsum(v[field] for v in checks) / 8
    return {
        "ranks": ranks,
        "effects": {k: influence.contrast(axes, x) for k, x in metrics.items()},
        "omissions": 32,
        "historical_only": True,
        "independent_replications": 0,
    }


def shortlist(before, plan):
    """Use only the original declared transformation and its direct parents."""
    hints = {}
    for i, variant in enumerate(plan["variants"]):
        source = variant["source"]
        need(
            variant["operator"] in ("+", "|")
            and source == str(variant["row"])
            and plan["next"] == "merge_static_row",
            "unknown intended repair",
        )
        bank = before["by_cell"]
        parent = sha(encode([bank[source + k]["image"] for k in archive.ARMS]))
        rows = []
        identities = {}
        for arm in archive.ARMS:
            proposal = str(i) + arm
            previous = bank[source + arm]
            issues = set(previous["label"]["veto"])
            issues.update(previous["additional"])
            if previous["extra"] != {"IADD3.X": 1}:
                issues.add("other_opcode")
            rows.append(
                (
                    parent,
                    previous["image"],
                    tuple(sorted(issues)),
                    min(previous["label"]["sites"]),
                )
            )
            identities[previous["image"]] = proposal
        selected = influence.target(parent, "opcode", tuple(rows))
        hints[str(i)] = [identities[k] for k in selected]
    return hints


def changed(before, after):
    a = before["metrics"]
    b = after["metrics"]
    need(a.keys() == b.keys(), "incompatible metrics")
    return {k: b[k] - v for k, v in a.items()}


def repair(raw):
    a, b = (archive._read(raw, j) for j in (559, 562))
    first = a["matched559.json"]
    plan = b["begin560.json"]["plan"]
    frozen = shortlist(first, plan)
    next_panel = b["matched562.json"]
    contrast = {}
    sides = Counter()
    for i, proposal in enumerate(plan["variants"]):
        source = proposal["source"]
        for arm in archive.ARMS:
            key = str(i) + arm
            old = source + arm
            parent = first["by_cell"][old]
            child = next_panel["by_cell"][key]
            delta = changed(parent, child)
            expected = next_panel["changes"][key]
            need(
                expected["parent"] == parent["image"]
                and expected["before"] == parent["extra"]
                and expected["after"] == child["extra"],
                "not direct neighbors",
            )
            same(delta, expected["delta"])
            diff = sorted(k for k in delta if k != "eligible" and delta[k])
            sides.update(diff)
            contrast[key] = {
                "source": old,
                "direct": key in frozen[str(i)],
                "passed": key in next_panel["eligible"],
                "remaining": child["label"]["veto"] + child["additional"],
                "changed": diff,
            }
    chosen = [k for k, v in contrast.items() if v["direct"]]
    need(
        len(contrast) == 64
        and len(chosen) == 8
        and all(contrast[k]["source"] in plan["focus"] for k in chosen),
        "not the declared intervention",
    )
    return {
        "trials": len(contrast),
        "suggested": chosen,
        "successes": sum(contrast[k]["passed"] for k in chosen),
        "other_qualified": sum(
            v["passed"] and not v["direct"] for v in contrast.values()
        ),
        "matched_parents": len({contrast[k]["source"] for k in chosen}),
        "side_effect_counts": dict(sides),
        "stable": sum(not r["changed"] for r in contrast.values()),
        "stable_suggested": sum(not contrast[k]["changed"] for k in chosen),
        "detail": sha(encode(contrast)),
        "chargeable": False,
        "retrospective": True,
    }


def interaction(raw):
    """Compare both depth stages, each separately, and neither."""
    base, both, one = (
        archive._read(raw, k)[f"matched{k}.json"] for k in (576, 579, 582)
    )
    design = archive._read(raw, 582)["begin580.json"]["plan"]
    fields = Counter()
    n = 0
    for name, pair in one["contrasts"].items():
        origin = base["by_cell"][design["corners"][name]["parent"]]
        total = both["by_cell"][name]
        entries = [one["by_cell"][k] for k in pair["keys"]]
        summed = changed(origin, total)
        steps = [changed(origin, entry) for entry in entries]
        same(pair["delta"], steps)
        residual = {k: q - steps[0][k] - steps[1][k] for k, q in summed.items()}
        same(residual, pair["interaction"])
        fields.update(k for k, v in residual.items() if v)
        n += 1
    choices = one["predict"]["predicted"]
    details = {
        k: one["by_cell"][k]["metrics"]["pair_lead"] for k in choices + one["eligible"]
    }
    return {
        "sets": n,
        "nonadditive": dict(fields),
        "focus": choices,
        "leads": details,
        "forecast_hits": sum(k in one["eligible"] for k in choices),
        "actual": one["eligible"],
        "reuse": False,
        "hardware_cause": False,
    }
