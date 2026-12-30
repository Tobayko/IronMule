"""All paired outcomes of the prospective CPU crossover, with no promotion."""

from collections import Counter
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_dense_live_study as previous
from . import dream_joint_archive as archive
from .dream_match import need

live = archive.live
same = live.same
paired = previous.paired
VIEWS = previous.VIEWS
CONTROLS = ("off", "dense", "sparse", "shadow")
BILL = ("parent", "dense", "sparse", "residual", "wrapper", "decode", "checks", "outer")


def partition(entry):
    """Residual includes any operator whose instrumentation is off in this arm."""
    clocks = entry["clocks"]
    parts = {k: clocks.get(k, 0) for k in BILL[:5]}
    parts.update({k: entry[k] for k in BILL[5:]})
    same(sum(parts.values()), entry["ns"]["wall"])
    return parts


def comparison(i, cycle, slot, control, direction, rows, prediction):
    n = len(live.CASES[i])
    need(len(rows) == 3 and all(x["n"] == n for x in rows), "unmatched set")
    calls = 4 * (len(live.check.layout(live.CASES[i])[1]) - 1)
    for name in ("dense", "sparse"):
        count = "matrix_calls" if name == "dense" else "sparse_calls"
        expected = calls if control in (name, "shadow") else 0
        same([v[count] for v in rows], [expected, calls, expected])
    columns = [previous.metrics(v | {"projections": 0}) for v in rows]
    same(sorted(columns[0]), sorted(columns[1]))
    same(sorted(columns[0]), sorted(columns[2]))
    values = {k: [col[k] for col in columns] for k in sorted(columns[0])}
    need(all(t > 0 for triple in values.values() for t in triple), "nonpositive time")
    savings = {k: 1 - y / min(x, z) for k, (x, y, z) in values.items()}
    ordered = [{k: 1 - v[1] / v[j] for k, v in values.items()} for j in (0, 2)]
    spread = {k: abs(x - z) / min(x, z) for k, (x, _, z) in values.items()}
    slots = [f"{label}{seq}" for seq in range(n) for label in ("first", "finish")]
    misses = [
        k for k in (*paired.METRICS, *slots) if values[k][1] >= min(values[k][::2])
    ]
    savings["min_slot"] = min(savings[k] for k in slots)
    # Store every path separately. Only shadow enables the same timers on all
    # three arms, hence only shadow differences can be called sub-operation gaps.
    bills = [partition(v) for v in rows]
    anchors = [{k: bills[1][k] - bills[j][k] for k in BILL} for j in (0, 2)]
    for j, diff in zip((0, 2), anchors, strict=True):
        same(sum(diff.values()), values["wall"][1] - values["wall"][j])
    return {
        "case": i,
        "cycle": cycle,
        "slot": slot,
        "control": control,
        "direction": direction,
        "elapsed": values,
        "vs_controls": ordered,
        "saving": savings,
        "spread": spread,
        "outputs": 2 * n,
        "output_tps": [2_000_000_000 * n / v for v in values["wall"]],
        "violations": misses,
        "clocks": [v["clocks"] for v in rows],
        "partitions": bills,
        "component_delta_ns": anchors if control == "shadow" else None,
        "forecast_error": savings["wall"] - prediction[control]
        if control in prediction and i in VIEWS["55"]
        else None,
    }


def contrast(cells, key):
    """Range of y11 - y10 - y01 + y00 across ALL same-panel observations.

    Different legs have separate engine executions. These are descriptive
    brackets, not confidence intervals and not evidence on other devices.
    """
    same(sorted(cells), sorted(CONTROLS))
    y11 = [cells[k]["elapsed"][key][1] for k in CONTROLS]
    y10, y01, y00 = (cells[k]["elapsed"][key][::2] for k in ("dense", "sparse", "off"))
    lower = min(y11) - max(y10) - max(y01) + min(y00)
    upper = max(y11) - min(y10) - min(y01) + max(y00)
    middle = median(y11) - median(y10) - median(y01) + median(y00)
    need(lower <= middle <= upper, "nonconvex contrast")
    return {
        "lower": lower,
        "center": middle,
        "upper": upper,
        "state": "subadditive_savings"
        if lower > 0
        else "superadditive_savings"
        if upper < 0
        else "unresolved",
    }


def gather(waves, prediction):
    series = []
    effects = []
    for group in waves:
        case, cycle = group["case"], group["cycle"]
        schedule = live.schedule("timed", case, cycle)
        rows = group["records"]
        live.vector(rows, 24)
        by_direction = [{}, {}]
        for j in range(0, 24, 6):
            control = schedule[j]
            same(
                schedule[j : j + 6],
                [control, "both", control, "both", control, control],
            )
            for d, idx in enumerate(((0, 1, 2), (4, 3, 5))):
                obs = comparison(
                    case,
                    cycle,
                    j // 6,
                    control,
                    d,
                    [rows[j + k] for k in idx],
                    prediction,
                )
                by_direction[d][control] = obs
                series.append(obs)
        for d, cells in enumerate(by_direction):
            effects.append(
                {
                    "case": case,
                    "cycle": cycle,
                    "direction": d,
                    "terms": {
                        k: contrast(cells, k)
                        for k in (*paired.METRICS, "cpu", "decode")
                    },
                }
            )
    need(len(series) == 384 and len(effects) == 96, "incomplete factorial")
    return series, effects


def summarize(series, effects):
    views = {}
    for name, ids in VIEWS.items():
        subset = [r for r in series if r["case"] in ids]
        observations = [r for r in effects if r["case"] in ids]
        report = {}
        for arm in CONTROLS:
            cases = [r for r in subset if r["control"] == arm]
            leg = previous.aggregate(cases)
            need(leg["n"] == 6 * len(ids), "incomplete subset")
            leg["passes_by_position"] = [
                [len(selected), sum(not r["violations"] for r in selected)]
                for j in range(4)
                for selected in ([r for r in cases if r["slot"] == j],)
            ]
            if arm == "shadow":
                attribution = {}
                for block in BILL:
                    deltas = [
                        r["component_delta_ns"][
                            int(r["elapsed"]["wall"][2] < r["elapsed"]["wall"][0])
                        ][block]
                        for r in cases
                    ]
                    attribution[block] = {
                        "total": sum(deltas),
                        "median": median(deltas),
                    }
                same(
                    sum(v["total"] for v in attribution.values()),
                    sum(
                        r["elapsed"]["wall"][1] - min(r["elapsed"]["wall"][::2])
                        for r in cases
                    ),
                )
                leg["vs_faster_wall_ns"] = attribution
            report[arm] = leg
        report["interaction"] = {}
        for k in ("wall", "first", "prefill", "finish", "decode"):
            vals = [r["terms"][k] for r in observations]
            report["interaction"][k] = {
                "median_ns": median(v["center"] for v in vals),
                "states": dict(Counter(v["state"] for v in vals)),
            }
        views[name] = report
    return views


def score(raw):
    q, waves, resources = archive.evidence(raw, True)
    same({"criteria": q, "resources": resources}, archive.load(raw, "receipts355"))
    prediction = archive.load(raw, "forecast353")["prediction"]
    series, effects = gather(waves, prediction)
    views = summarize(series, effects)
    forecasts = {}
    for k, target in prediction.items():
        actual = views["55"][k]["savings"]["wall"]["median"]
        errors = [
            r["forecast_error"]
            for r in series
            if r["control"] == k and r["case"] in VIEWS["55"]
        ]
        need(len(errors) == 18, "forecast count")
        forecasts[k] = {
            "prediction": target,
            "actual": actual,
            "error": actual - target,
            "absolute_error": paired.dist([abs(v) for v in errors]),
        }
    tokens = 3 * sum(v["outputs"] for v in series)
    need(tokens == 3 * 24 * 2 * 68 and len(series) * 3 == 1152, "missing generation")
    resources.update(
        service_windows=1152,
        output_tokens=tokens,
        checked_logits=tokens * 248320,
        measured_wall_ns=sum(sum(r["elapsed"]["wall"]) for r in series),
        measured_cpu_ns=sum(sum(r["elapsed"]["cpu"]) for r in series),
        candidate_dense_calls=sum(
            v["matrix_calls"]
            for g in waves
            for j, v in enumerate(g["records"])
            if j % 6 in (1, 3)
        ),
        candidate_sparse_calls=sum(
            v["sparse_calls"]
            for g in waves
            for j, v in enumerate(g["records"])
            if j % 6 in (1, 3)
        ),
    )
    need(
        0
        < resources["measured_wall_ns"]
        < resources["process_wall_ns"] - resources["preflight_ns"]
        and resources["candidate_dense_calls"]
        == resources["candidate_sparse_calls"]
        == 42 * 4 * 3 * 8,
        "unverified service work",
    )
    return (
        {
            "protocol": archive.PLAN,
            "preflight": q,
            "resource": resources,
            "series": sha(encode(series)),
            "effects": sha(encode(effects)),
            "views": views,
            "forecasts": forecasts,
            "passes_four_blocks": all(
                views["all"][k]["passed"] == 96 for k in CONTROLS
            ),
            "status": "cold_cpu_four_blocks_35b_excerpt",
            "cause_confirmed": False,
            "hardware_limit": False,
            "training_labels": 0,
            "adopt": False,
            "g2": False,
            "usd": 0,
        },
        series,
        effects,
    )
