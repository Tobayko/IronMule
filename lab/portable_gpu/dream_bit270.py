"""Analyze the frozen ports separately, including the direct ablation of grouping."""

from . import dream_bit268 as check
from . import dream_tiles266 as base
from .dream_match import need

LABELS = check.emit.LABELS


def group(row):
    if row["set"] == "new":
        return "blind_none" if row["pairs"] == 0 else "blind_pairs"
    return base.group(row)


def analyze(book, runs):
    need(
        set(runs) == set(check.ROUNDS)
        and all(len(r) == 30 * check.COUNT for r in runs.values()),
        "incomplete intervention",
    )
    rows = []
    for i, r in enumerate(book["panels"]):
        arms = base.comparisons(runs, i, n_arms=len(LABELS), rounds=check.ROUNDS)
        record = base.panel(r, arms, labels=LABELS)
        record["group"] = group(r)
        rows.append(record)
    groups = {}
    for name in (
        "equal",
        "mixed_pairs",
        "mixed_none",
        "synthetic",
        "blind_none",
        "blind_pairs",
    ):
        items = [r for r in rows if r["group"] == name]
        groups[name] = base.summarize(items, labels=LABELS)
        if name in ("equal", "mixed_pairs", "mixed_none"):
            for split in ("fit", "reserved"):
                groups[name + "_" + split] = base.summarize(
                    [r for r in items if r["set"] == split], labels=LABELS
                )
    need(
        [
            groups[k]["count"]
            for k in (
                "equal",
                "mixed_pairs",
                "mixed_none",
                "synthetic",
                "blind_none",
                "blind_pairs",
            )
        ]
        == [24, 16, 8, 12, 4, 8],
        "changed strata",
    )
    clocks = []
    for j in check.ROUNDS:
        pairs = list(runs[j].values())
        clocks.append(
            {
                "round": j,
                "wall_ns": sum(w for w, _ in pairs),
                "thread_ns": sum(c for _, c in pairs),
                "clock_difference_ns": base.stats([w - c for w, c in pairs]),
                "negative_clock_differences": sum(w < c for w, c in pairs),
            }
        )
    objective = {}
    for name in ("mixed_none", "blind_none"):
        objective[name] = {
            "median_positive": all(
                groups[name][k]["worst_ppm"]["median"] > 0 for k in ("M_vs_A", "M_vs_K")
            ),
            "all_panels_strict": all(
                groups[name][k]["strict"] == groups[name]["count"]
                for k in ("M_vs_A", "M_vs_K")
            ),
        }
    overview = {
        "counts": {
            "panels": len(rows),
            "checked": 6 * len(rows),
            "warmups": 30 * len(rows),
            "measured": sum(map(len, runs.values())),
        },
        "groups": groups,
        "timing": clocks,
        "forecast": objective,
        "arms": list(LABELS),
        "passing_service_arms": None,
        "adopt": False,
        "service_transfer": False,
        "gpu_timing": None,
        "cost_usd": 0,
    }
    return rows, overview
