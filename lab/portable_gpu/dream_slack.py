"""Decompose historical service losses without substituting a Watcher metric."""

from math import isfinite
from statistics import median

from . import dream_slack_data as data

need, controls = data.need, data.CONTROLS
history = data.history
T = ("ttft_p95_ms", "latency_p95_ms")


def required(first, end, caps):
    """Minimum changes with other requests fixed, no prediction of achievable speed."""
    need(
        all(
            type(v) in (float, int) and isfinite(v) and v > 0
            for v in (first, end, *caps)
        )
        and first <= end
        and caps[0] <= caps[1],
        "clock order",
    )
    first_gap = max(0.0, first - caps[0])
    end_gap = max(0.0, end - caps[1])
    return {
        "first_ms": first_gap,
        "end_ms": end_gap,
        # Counterfactual: removing only the TTFT excess shifts the
        # entire remaining stream by the same amount, duration fixed.
        "remaining_ms": max(0.0, end_gap - first_gap),
        "uniform_shift_ms": max(first_gap, end_gap),
    }


def contrast(first, end):
    b, e = first["B"], end["B"]
    return {
        c: {
            "first_ms": b - first[c],
            "end_ms": e - end[c],
            "after_first_ms": (e - b) - (end[c] - first[c]),
            "reference_ms": end[c],
        }
        for c in controls
    }


def wave(label, kind, firsts, ends, caps):
    requests = []
    for i, k in enumerate(kind):
        first = {a: v[i] for a, v in firsts.items()}
        end = {a: v[i] for a, v in ends.items()}
        for a in history.parent.ARMS:
            need(0 < first[a] <= end[a] and isfinite(end[a]), "request clock")
        requests.append(
            {
                "kind": k,
                "index": i,
                "first": first,
                "end": end,
                "delta": contrast(first, end),
                "minimum": required(first["B"], end["B"], caps),
            }
        )
    return {"wave": label, "caps": caps, "jobs": requests}


def block(row, obs, extra):
    history.parent.diagnose(obs)
    need(
        extra["copy_output"] == [[120, 120]] * 4 and extra["mixed_output"] == [6, 3],
        "output count",
    )
    pairs = obs["pairs"]
    waves = []
    # n=8 and n=18 respectively. p95 in both strata equals their maximum.
    caps = [min(obs["performance"]["2"][k][c] for c in controls) for k in T]
    for j, w in enumerate(history.parent.WAVES):
        sample = {a: r[j] for a, r in pairs.items()}
        kind = "joint" if sample["B"]["prefill_delta"] == [1, 2, 298] else "split"
        waves.append(
            wave(
                w,
                [kind] * 2,
                {a: r["ttft_ms"] for a, r in sample.items()},
                {a: r["latency_ms"] for a, r in sample.items()},
                caps,
            )
        )
    mixed = [min(obs["mixed"][c][k] for c in controls) for k in T]
    waves.append(
        wave(
            "55/26",
            ["55", "26"],
            obs["tail_55_26_ttft_ms"],
            extra["mixed_end_ms"],
            mixed,
        )
    )
    for job in waves[-1]["jobs"]:
        for a in history.parent.ARMS:
            need(
                job["first"][a] <= obs["mixed"][a][T[0]]
                and job["end"][a] <= obs["mixed"][a][T[1]],
                "mixed maxima",
            )
    return {
        "board": row["device"],
        "source": row["observation"],
        "seed": obs["seed"],
        "order": obs["order"],
        "waves": waves,
    }


def collect():
    records = history.load()
    summary = history.parent.analyze(records)
    extra = data.load()
    need(
        extra.keys() == {r["observation"] for r in records}
        and summary["devices"] == 18,
        "different history",
    )
    return [
        block(r, obs, x)
        for r in records
        for obs, x in zip(r["rounds"], extra[r["observation"]], strict=True)
    ]


def both(job, field, sign):
    return all(sign * job["delta"][c][field] > 0 for c in controls)


def summary(blocks):
    mixed = []
    misses = []
    spread = {"joint": [], "split": []}
    for b in blocks:
        for w in b["waves"][:-1]:
            x, y = w["jobs"]
            spread[x["kind"]].append(abs(x["first"]["B"] - y["first"]["B"]))
            if any(j["minimum"]["uniform_shift_ms"] > 0 for j in w["jobs"]):
                misses.append({**{k: v for k, v in b.items() if k != "waves"}, **w})
        mixed.append(b["waves"][-1]["jobs"])
    opposed = [
        (a, b) for a, b in mixed if both(a, "first_ms", -1) and both(b, "first_ms", 1)
    ]
    return {
        "two_copy_excess": misses,
        "first_gap_ms": {
            k: {"waves": len(v), "low": min(v), "median": median(v), "high": max(v)}
            for k, v in spread.items()
        },
        "mixed": {
            "waves": len(mixed),
            "opposed": len(opposed),
            "late_26_ends_later": sum(both(b, "end_ms", 1) for _, b in opposed),
            "late_26_ends_earlier": sum(both(b, "end_ms", -1) for _, b in opposed),
            "early_55_ends_earlier": sum(both(a, "end_ms", -1) for a, _ in opposed),
            "late_26_shorter_after_first": sum(
                both(b, "after_first_ms", -1) for _, b in opposed
            ),
            "tail_p95_excess_jobs": sum(
                j["minimum"]["uniform_shift_ms"] > 0 for pair in mixed for j in pair
            ),
        },
    }
