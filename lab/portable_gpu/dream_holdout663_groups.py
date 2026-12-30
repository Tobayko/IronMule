"""Whole-cohort review of the fixed reader intervention on the fresh CPU inputs."""

from ironmule._experience_store import encode, sha

from . import dream_holdout662_learning as learning
from . import dream_holdout663_cost as pricing
from .dream_match import need
from .dream_pairs494_counters import same

scope = learning.scope
LABELS = pricing.LABELS


def _section(rows):
    need(rows, "empty slice")

    def sum_fields(items):
        return {name: sum(v[name] for v in items) for name in items[0]}

    total = {k: sum_fields([q["totals"][k] for q in rows]) for k in LABELS}
    reader = {k: sum_fields([q["reader"][k] for q in rows]) for k in LABELS}
    writer = sum_fields([q["writer"]["tagged"]["metrics"] for q in rows])
    bands = {}
    for label in pricing.charge.NAMES:
        reports = [r["bands"][label] for r in rows]
        bands[label] = {
            **{
                key: sum(q[key] for q in reports)
                for key in ("groups", "assignments", "blocks")
            },
            "work": sum_fields([q["work"] for q in reports]),
        }
    jobs = sum_fields([q["expected"] for q in rows])
    changes = bands["3-4"]
    need(
        jobs["changed"] == changes["groups"]
        and jobs["changed_words"] == changes["assignments"] * 1024,
        "wrong shape",
    )
    same(reader["v646"], sum_fields([row["work"] for row in bands.values()]))
    for key in LABELS:
        same(total[key], {k: writer[k] + reader[key][k] for k in writer})
    before, middle, after = [total[key]["issued"] for key in LABELS]
    need(
        middle - after == 41280 * jobs["changed"] and before >= middle >= after > 0,
        "invalid intervention",
    )
    zero = [q["identity"]["index"] for q in rows if not q["expected"]["changed"]]
    return {
        "count": len(rows),
        "first": rows[0]["identity"]["index"],
        "last": rows[-1]["identity"]["index"],
        "writer": writer,
        "reader": reader,
        "bands": bands,
        "totals": total,
        "volume": jobs,
        "unchanged": zero,
        "less": len(rows) - len(zero),
        "change_v632": [middle - after, middle],
        "change_v583": [before - after, before],
    }


def combine(rows, binding):
    need(type(rows) is list and len(rows) == len(binding) == 111, "incomplete workload")
    same([r["identity"] for r in rows], binding)
    expected = []
    for call, widths in enumerate(scope.WIDTHS):
        for part, n in enumerate(widths):
            for layer in range(3):
                expected.append((call, part, n, layer))
    for i, r in enumerate(rows):
        rec = r["identity"]
        need(
            rec["index"] == i
            and r["layer"]["index"] == i
            and tuple(rec[k] for k in ("call", "segment", "n", "layer")) == expected[i],
            "reordered cohort",
        )
        need(
            r["layer"]["assigned"] == 8 * rec["n"]
            and r["writer"]["tagged"]["ids"] == rec["ids"],
            "substituted input",
        )
        need(
            r["totals"]["v583"]["issued"]
            >= r["totals"]["v632"]["issued"]
            >= r["totals"]["v646"]["issued"],
            "individual regression",
        )
        need(
            r["totals"]["v632"]["issued"] - r["totals"]["v646"]["issued"]
            == r["expected"]["changed"] * 41280,
            "wrong individual saving",
        )
    keys = (
        learning.COHORTS
        | learning.DELAYED
        | {f"call_{i}": (i,) for i in range(len(scope.LENGTHS))}
    )
    groups = {
        k: _section([row for row in rows if row["identity"]["call"] in calls])
        for k, calls in keys.items()
    }
    full = _section(rows)
    for k in ("count", "less"):
        need(
            sum(groups[t][k] for t in learning.COHORTS) == full[k]
            and sum(groups[t][k] for t in learning.DELAYED) == groups["delayed"][k],
            "double-counted cohort",
        )
    for effort in ("writer", "volume"):
        same(
            full[effort],
            {
                i: sum(groups[t][effort][i] for t in learning.COHORTS)
                for i in full[effort]
            },
        )
    need(
        full["volume"]["submitted_words"] == 67944 * 1024
        and full["volume"]["submitted_ctas"] == (256 * 111 + 2831 * 3) * 8,
        "omission",
    )
    gain, reference = groups["55+55"]["change_v632"]
    positive = all(groups[t]["less"] for t in learning.COHORTS)
    return {
        "schema": "ironmule.holdout-dispatch/1",
        "readers": "model_from_shape_traces",
        "source": sha(encode(rows)),
        "groups": groups,
        "complete": full,
        "threshold_met": gain * 100 >= 3 * reference,
        "all_primary_lower": positive,
        "unchanged_graphs": [
            i
            for i in range(37)
            if all(not r["expected"]["changed"] for r in rows[3 * i : 3 * i + 3])
        ],
        "next": "isolated_reader"
        if gain * 100 >= 3 * reference and positive
        else "pause",
        "grant": False,
        "service": False,
        "device": False,
        "g2": False,
        "physical_time": None,
    }
