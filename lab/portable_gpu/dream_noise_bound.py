"""Which measured regressions cannot be fixed by changing the 55/26 wave alone?"""

import json
from io import BytesIO
from math import isfinite
from statistics import median
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_noise_archive as archive

need = archive.need


def detail(source):
    out = []
    for arm in archive.ARMS:
        (raw,) = [a for a in source["arms"] if a["name"] == arm]
        waves = raw["result"]["quality_waves"]
        need([w["width"] for w in waves] == [16, 2], "mixed shape")
        out.append(
            [
                [
                    r["prompt_tokens"],
                    r["completion_tokens"],
                    r["ttft_ms"],
                    r["latency_ms"],
                    r["correct"],
                ]
                for w in waves
                for r in w["requests"]
            ]
        )
    return out


def attach(path, projection):
    """Read only the exact bytes that passed full generation verification."""
    raw = archive.bundle._read(path.absolute(), archive.bundle._MAX_TOTAL + (1 << 20))
    need(sha(raw) == projection["bundle"], "transfer digest")
    with ZipFile(BytesIO(raw)) as z:
        records = {}
        for filename in z.namelist():
            if filename.endswith("/archive.json"):
                a = json.loads(z.read(filename))
                records[sha(encode(a))] = a
        need(
            set(records)
            == {projection["parent"], *[a["trial"] for a in projection["attempts"]]},
            "trial scope",
        )
        for attempt in projection["attempts"]:
            for row, source in zip(
                attempt["rounds"], records[attempt["trial"]]["rounds"], strict=True
            ):
                need(
                    row["seed"] == source["seed"] and "mixed_requests" not in row,
                    "wrong wave",
                )
                row["mixed_requests"] = detail(source)
                check(row)


def check(row):
    clocks = row["values"]
    triples = row["mixed_requests"]
    need(len(triples) == 3, "missing arm")
    for i, events in enumerate(triples):
        need(
            len(events) == 18 and [r[0] for r in events[-2:]] == [55, 26], "mixed batch"
        )
        waves = []
        for group in (events[:16], events[16:]):
            requests = []
            for n, k, t, l, correct in group:
                need(
                    type(n) is type(k) is int
                    and min(n, k) > 0
                    and correct is True
                    and all(type(x) in (float, int) and isfinite(x) for x in (t, l))
                    and 0 < t <= l,
                    "request",
                )
                requests.append(
                    {
                        "ttft_ms": t,
                        "latency_ms": l,
                        "completion_tokens": k,
                        "correct": correct,
                    }
                )
            waves.append(
                {
                    "requests": requests,
                    "elapsed_s": max(r["latency_ms"] for r in requests) / 1000,
                }
            )
        stats = archive.paired_35b._metrics(waves)
        need(
            all(stats[m] == clocks["mixed." + m][i] for m in archive.METRICS)
            and [v[2] for v in events[16:]]
            == [clocks[k + ".ttft_ms"][i] for k in ("55", "26")],
            "clock mismatch",
        )


def bound(row):
    """Keep the original first 16 and the output token count fixed.

    Nearest-rank p95 of 18 is rank 18. Even an arbitrarily fast last wave
    cannot bring the first wave's maximum below the stronger control.
    The throughput ceiling uses zero elapsed seconds for the last wave,
    so equality with the required rate is also infeasible at positive time.
    """
    check(row)
    events = row["mixed_requests"][1]
    result = {}
    for key, index in (("ttft", 2), ("latency", 3)):
        a, b, x = row["values"]["mixed." + key + "_p95_ms"]
        first = [e[index] for e in events[:16]]
        last = [e[index] for e in events[16:]]
        need(max(first + last) == b, "p95 rank")
        goal = min(a, x)
        result[key] = {
            "first_sets_max": max(first) > max(last),
            "lost": b > goal,
            "first_excess_ms": max(0, max(first) - goal),
            "earlier_violations": sum(v > goal for v in first),
            "first_worse_than_both": max(first) > max(a, x),
        }
    a, b, x = row["values"]["mixed.output_tps"]
    total = sum(e[1] for e in events)
    left = max(e[3] for e in events[:16]) / 1000
    right = max(e[3] for e in events[16:]) / 1000
    need(total / (left + right) == b, "throughput")
    result.update(
        mixed_tps_gated=row["mixed_tps_gated"],
        tps_loss=b < max(a, x),
        tps_blocked=total / left <= max(a, x),
        required_tail_cut_fraction=max(0, (left + right - total / max(a, x)) / right),
        pair_only_insufficient=any(
            result[k]["earlier_violations"] for k in ("ttft", "latency")
        )
        or (row["mixed_tps_gated"] and total / left <= max(a, x)),
    )
    return result


def summarize(attempts):
    pairs = [[bound(r) for r in t["rounds"]] for t in attempts]
    rows = [r for p in pairs for r in p]
    result = {
        "attempts": len(pairs),
        "periods": len(rows),
        "blocked_any": sum(any(r["pair_only_insufficient"] for r in p) for p in pairs),
        "blocked_both": sum(all(r["pair_only_insufficient"] for r in p) for p in pairs),
        "tps_lost": sum(r["tps_loss"] for r in rows),
        "tps_blocked": sum(r["tps_blocked"] for r in rows),
        "tps_not_in_historical_gate": sum(not r["mixed_tps_gated"] for r in rows),
    }
    for k in ("ttft", "latency"):
        failures = [r[k] for r in rows if r[k]["lost"]]
        blocked = [r for r in failures if r["earlier_violations"]]
        result[k] = {
            "lost": len(failures),
            "first_sets_max": sum(r[k]["first_sets_max"] for r in rows),
            "blocked": len(blocked),
            "blocked_against_both": sum(r["first_worse_than_both"] for r in blocked),
            "median_earlier_violations": median(
                r["earlier_violations"] for r in blocked
            )
            if blocked
            else None,
            "median_earlier_excess_ms": median(r["first_excess_ms"] for r in blocked)
            if blocked
            else None,
        }
    return result
