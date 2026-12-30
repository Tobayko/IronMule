"""Evaluate each layer and both orders with unchanged Q8 gates."""

from ironmule._experience_store import encode, sha

from . import dream_colpair_verify as audit
from . import dream_slab_study as prior
from .dream_match import need

same = audit.same
rank = prior.rank
robust = prior.robust
ARMS = prior.ARMS
response = prior.response
FLOOR = prior.FLOOR


def summary(samples):
    result = prior.summary(samples)
    result["tile_witness"] = result.pop("actual_continuations")
    return result


def contrasts(rows):
    # Use the exact same orientation and stimulus pairing as the previous
    # factorial. Only the meaning of the three factors changes here.
    labels = {
        "four_pairs": "favor_activation",
        "narrow_activation": "alternate",
        "continued": "unsigned_weight",
    }
    return {
        "_and_".join(labels[term] for term in old.split("_and_")): r
        for old, r in prior.contrasts(rows).items()
    }


def cells(values, forward):
    rows = []
    ids = list(range(8, 16) if forward else range(8))
    need(type(forward) is bool and sorted(values) == ids, "unregistered width set")
    for i in ids:
        audit.panel.vector(values[i], 2)
        for k, (_, _, count) in enumerate(audit.SHAPES):
            audit.panel.vector(values[i][k], count)
            for layer, seq in enumerate(values[i][k]):
                same([v[0] for v in seq], audit.schedule("timed", i, k, layer))
                for slot in range(8):
                    a, b, aa, other, control, second = seq[slot * 6 : slot * 6 + 6]
                    rows.append(
                        {
                            "case": i,
                            "width": audit.WIDTHS[i],
                            "kind": k,
                            "layer": layer,
                            "program": b[0],
                            "slot": slot,
                            "directions": [
                                prior.triple([a, b, aa]),
                                prior.triple([control, other, second]),
                            ],
                        }
                    )
    need(len(rows) == 448, "wrong layer coverage")
    return rows


def screen(values, *, forward):
    records = cells(values, forward)
    shapes = {}
    ns = cpu = acquisition = acquisition_cpu = 0
    for k, (depth, m, count) in enumerate(audit.SHAPES):
        rows = [r for r in records if r["kind"] == k]
        arms = {}
        for a in ARMS:
            samples = [r for r in rows if r["program"] == a]
            total = summary(samples)
            arms[str(a)] = {
                "all": total,
                "cases": {
                    str(i): summary([r for r in samples if r["case"] == i])
                    for i in sorted(values)
                },
            }
            ns += sum(total["total"])
            cpu += sum(total["cpu"])
            acquisition += total["acquisition_ns"]
            acquisition_cpu += total["acquisition_cpu_ns"]
            expected = sum(
                2 * count * 2 * audit.accounting(audit.WIDTHS[i], a, m)[1]
                for i in values
            )
            need(total["tile_witness"] == expected, "incorrect measured path")
        shapes[str(k)] = {
            "input": depth * 32,
            "output": m,
            "calls": count,
            "programs": arms,
            "contrasts": contrasts(rows),
            "discovery": None if forward else rank(arms, count),
        }
    need(0 < ns <= acquisition and 0 < cpu <= acquisition_cpu, "incomplete clocks")
    return {
        "cases": sorted(values),
        "shapes": shapes,
        "series": sha(encode(records)),
        "measured_ns": ns,
        "measured_cpu_ns": cpu,
        "windows": len(records) * 6,
        "acquisition_ns": acquisition,
        "acquisition_cpu_ns": acquisition_cpu,
        "scope": "input_pair_q8_cpu_only",
        "held_out": forward,
        "adopt": False,
        "cause_confirmed": False,
        "g2": False,
        "usd": 0,
    }, records
