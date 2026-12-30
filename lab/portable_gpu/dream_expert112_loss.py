"""Diagnose both outcomes without mistaking alignment with an interval for cause."""

from . import dream_expert112_check as pair
from .dream_match import need


def partition(row):
    """Split prefill by actual execution intervals, including both worker tails."""
    values, parts = pair.measure(row)
    need(row["mode"] in (3, 5), "not a consuming measurement")
    left, right = row["window"]
    cursor = left
    phases = {}
    for i, ((a,), (b,)) in enumerate(row["ops"]):
        start = min(a[2], b[2])
        end = max(a[3], b[3])
        phases[f"gap{i}"] = start - cursor
        phases[f"dot{i}"] = end - start
        cursor = end
    phases["tail"] = right - cursor
    need(
        min(phases.values()) >= 0
        and sum(phases.values()) == values["prefill"]
        and sum(v for k, v in phases.items() if k.startswith("dot")) == parts["dot"],
        "misattribution",
    )
    return phases


def explain(timed, comparison):
    rows = timed["records"]
    need(
        len(rows) == 30 and len(comparison["contrasts"]) == 10, "incomplete comparison"
    )
    outcomes = []
    for i, c in enumerate(comparison["contrasts"]):
        direction = i % 2
        order = (4, 3, 5) if direction else (0, 1, 2)
        a, b, aa = [rows[6 * (i // 2) + j] for j in order]
        triple = [a, b, aa]
        need(
            [r["mode"] for r in triple] == [5, 3, 5]
            and all(r["case"] == c["case"] for r in triple)
            and c["direction"] == direction,
            "reordered",
        )
        phases = list(map(partition, triple))
        wall = [sum(v.values()) for v in phases]
        need(wall == c["ns"]["prefill"], "changed comparison")
        # For diagnostics retain both baselines and never mix their fastest parts.
        differences = []
        for j in (0, 2):
            diff = {k: phases[1][k] - phases[j][k] for k in phases[1]}
            dot = sum(v for k, v in diff.items() if k.startswith("dot"))
            rest = sum(diff.values()) - dot
            need(dot + rest == wall[1] - wall[j], "unexplained time")
            differences.append(
                {"phases": diff, "dot": dot, "residual": rest, "net": dot + rest}
            )
        strict = int(wall[2] < wall[0])
        main = differences[strict]
        outcomes.append(
            {
                "case": c["case"],
                "order": direction,
                "deltas": differences,
                "lower_control": strict,
                "vetoes": c["misses"],
                "offset": main["dot"] < 0 <= main["net"],
                "earlier_gap": main["phases"]["gap0"],
            }
        )
    losses = [x for x in outcomes if x["offset"]]
    if losses:
        gaps = {
            k: sum(max(0, x["deltas"][x["lower_control"]]["phases"][k]) for x in losses)
            for k in partition(rows[0])
            if not k.startswith("dot")
        }
        target = max(gaps, key=gaps.get)
        step = "profile_residual"
    else:
        target = None
        step = "measure_full_depth" if comparison["all_positive"] else "pause"
    return {
        "outcomes": outcomes,
        "offsets": len(losses),
        "next": step,
        "interval": target,
        "cause_confirmed": False,
        "service_transfer": None,
        "adopt": False,
    }
