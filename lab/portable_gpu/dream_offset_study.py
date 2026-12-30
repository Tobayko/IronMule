"""Paired schedule sensitivity and an identical-code clock check.

A deterministic diagnostic for a fixed archive. This module cannot
train, change a threshold, nominate code, or start a measurement.
"""

from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_offset_archive as audit
from .dream_match import need

PLAN = "96599e9bf0e90d013f42c8899c3f641d6315cd0e6d7d1c63fd918b79a7b0b097"
RULES = "1dc63a090882be5ce350ca033888e19bbde5f34c7292f7043a77c8e6a76ef8d0"
MATCHED = {2: 1, 8: 7, 9: 7, 10: 7, 12: 11, 13: 11, 15: 14, 17: 16}
SUMMARY = (
    "wall",
    "prefill",
    "first",
    "finish",
    "ttft_median",
    "ttft_p95",
    "latency_median",
    "latency_p95",
)
TERMS = ("ahead", "own", "wrapper", "instrument", "callback", "other")


def _value_map(rows, fn=median):
    need(rows and all(set(x) == set(rows[0]) for x in rows), "missing diagnostic")
    return {k: fn(x[k] for x in rows) for k in rows[0]}


def _client(cost):
    parts = cost["first"]
    first = sum(parts.values())
    remainder = sum(cost["remaining"].values())
    ahead = parts["other_prefill"] + parts["other_decode"]
    residual = first - ahead - parts["own_prefill"]
    need(first > 0 and remainder > 0 and residual >= 0, "zero endpoint")
    return {
        "first": first,
        "finish": first + remainder,
        "wait": cost["wait_ns"],
        "before": cost["until_prefill_ns"],
        "before_share": cost["until_prefill_ns"] / first,
        "queue": cost["admitted_until_call_ns"],
        "native_wait": cost["native_until_admission_ns"],
        "native_queue": cost["native_in_queue_ns"],
        "ahead": ahead,
        "ahead_share": ahead / first,
        "own": parts["own_prefill"],
        "own_share": parts["own_prefill"] / first,
        "non_native": residual,
        "non_native_share": residual / first,
        "wrapper": parts["wrapper"],
        "callback": parts["callback"],
        "instrument": parts["instrument"],
        "other": parts["other"],
    }


def _counter(clients, endpoint, term, factor):
    # Conditional on the original sequence of boundaries, scale only
    # the contribution on each measured path. Recompute the maximum.
    old = max(c[endpoint] for c in clients)
    new = max(c[endpoint] - c[term] * factor for c in clients)
    need(0 <= new <= old, "invalid path reduction")
    return (old - new) / old


def wave(row, initial):
    clients = [_client(x) for x in row["clients"]]
    n = len(clients)
    metrics = row["metrics"]
    need(
        all(
            sum(c[k] for k in TERMS) == c["first"]
            and c["first"] == metrics[f"first{i}"]
            and c["finish"] == metrics[f"finish{i}"]
            for i, c in enumerate(clients)
        ),
        "broken phase partition",
    )
    worst = {
        key: max(range(n), key=lambda j: clients[j][key]) for key in ("first", "finish")
    }
    need(
        metrics["first"] == metrics["ttft_p95"]
        and metrics["finish"] == metrics["latency_p95"],
        "wrong p95",
    )
    cohorts = {"early": _value_map(clients[:initial]), "all": _value_map(clients)}
    if initial < n:
        cohorts["late"] = _value_map(clients[initial:])
    ceilings = {}
    for endpoint in ("first", "finish"):
        ceilings[endpoint] = {k: _counter(clients, endpoint, k, 0.5) for k in TERMS}
        ceilings[endpoint]["no_non_native"] = _counter(
            clients, endpoint, "non_native", 1.0
        )
    return {
        "metrics": {k: metrics[k] for k in SUMMARY},
        "clients": clients,
        "slowest": worst,
        "wall": row["wall"],
        "caller_cpu_in_native": row["caller_cpu_in_native"],
        "process_cpu": row["process_cpu"],
        "tokens_per_s": 2 * n * 10**9 / metrics["wall"],
        "cohorts": cohorts,
        "ceilings": ceilings,
    }


def collapse(rows):
    need(len(rows) == 6, "missing order")
    return {
        "medians": _value_map([x["metrics"] for x in rows]),
        "client_medians": [
            _value_map([row["clients"][i] for row in rows])
            for i in range(len(rows[0]["clients"]))
        ],
        "cohorts": {
            k: _value_map([x["cohorts"][k] for x in rows]) for k in rows[0]["cohorts"]
        },
        "peak_ratios": {
            key: _value_map([x["clients"][x["slowest"][key]] for x in rows])
            for key in ("first", "finish")
        },
        "median_tokens_per_s": median(row["tokens_per_s"] for row in rows),
        "combined_wall": _value_map([x["wall"] for x in rows], sum),
        "cpu_ns": sum(x["process_cpu"] for x in rows),
        "caller_ns": sum(x["caller_cpu_in_native"] for x in rows),
        "ceilings": {
            k: _value_map([x["ceilings"][k] for x in rows]) for k in ("first", "finish")
        },
    }


def align(i, j, base, histories):
    """Align via input content even if the request and slot indices differ."""

    def distribution(case):
        current = base[case]
        sizes, initial, _, _ = audit.CASES[case]
        order, calls = audit.ledger.audit.layout(sizes, initial)
        distributions = current["answer"]["distributions"]
        per_client = [[] for _ in range(len(sizes))]
        cursor = 0
        for _, slots in calls:
            for slot in slots:
                per_client[order[slot]].append(distributions[cursor])
                cursor += 1
        need(
            all(len(x) == 2 for x in per_client) and cursor == len(distributions),
            "unmatched logits",
        )
        return {
            entry["prompt"]: (pos, current["answer"]["by_client"][pos], per_client[pos])
            for pos, entry in enumerate(current["inputs"])
        }

    now, earlier = distribution(i), distribution(j)
    need(
        set(now) == set(earlier) and len(now) == len(audit.CASES[i][0]),
        "unmatched arrival workload",
    )
    changes = []
    for key, (a, out, logits) in now.items():
        b, prior, hashes = earlier[key]
        path = [
            {
                k: x["clients"][a][k] - y["clients"][b][k]
                for k in ("wait", "before", "first", "finish")
            }
            for x, y in zip(histories[i], histories[j], strict=True)
        ]
        changes.append(
            {
                "current": a,
                "original": b,
                "prompt": key,
                "answers_identical": out == prior,
                "same_logits": [u == v for u, v in zip(logits, hashes, strict=True)],
                "deltas": path,
                "medians": _value_map(path),
            }
        )
    return changes


def bracket(values):
    need(
        len(values) == 6
        and all(type(x) in (float, int) and 0 < x < 2**63 for x in values),
        "incomplete clock series",
    )

    def one(a, b, aa):
        best = min(a, aa)
        return {
            "margin": (best - b) / best,
            "spread": abs(a - aa) / best,
            "sign": 1 if b < best else (-1 if b > max(a, aa) else 0),
        }

    return [one(*values[:3]), one(values[4], values[3], values[5])]


def _stats(items):
    def series(which):
        out = [item[which] for item in items]
        count = {
            n: sum(x["sign"] == s for x in out)
            for n, s in (("lower", 1), ("higher", -1), ("ambiguous", 0))
        }
        for k in ("spread", "margin"):
            seq = sorted(x[k] for x in out)
            count[k] = {
                "min": min(seq),
                "median": median(seq),
                "p95": audit.ledger.audit.paired.quantile(seq),
                "max": max(seq),
            }
        return count

    return {
        "series": len(items),
        "orders": [series(i) for i in range(2)],
        "both_lower": sum(a["sign"] == b["sign"] == 1 for a, b in items),
        "both_higher": sum(a["sign"] == b["sign"] == -1 for a, b in items),
        "reversed": sum(a["sign"] * b["sign"] == -1 for a, b in items),
        "changed": sum(a["sign"] != b["sign"] for a, b in items),
    }


def null_checks(histories):
    out = {
        k: [bracket([row["metrics"][k] for row in case]) for case in histories]
        for k in SUMMARY
    }
    for k in ("first", "finish"):
        out["every_" + k] = [
            bracket([row["clients"][i][k] for row in case])
            for case in histories
            for i in range(len(case[0]["clients"]))
        ]
    return {k: _stats(v) for k, v in out.items()}, out


def analyze(raw):
    q, reference, records, resources = audit.evidence(raw, PLAN, True)
    stamp = audit.archive.load(raw, "precommit399")
    need(
        sha(raw["precommit399.json"]) == RULES
        and stamp["protocol"] == PLAN
        and stamp["method"] == sha(raw["pre399.md"])
        and audit.check.number(stamp["stamp"])
        and audit.archive.load(raw, "plan398")["stamp"] < stamp["stamp"] < q["end_ns"],
        "lost study rules",
    )
    audit.same(
        audit.archive.load(raw, "receipts398"), {"criteria": q, "resources": resources}
    )
    monitor = audit.archive.unpack(raw["monitor398.z"])
    need(
        all(
            monitor[k.removesuffix("-end.json")]["end"]["end"] < stamp["stamp"]
            and "timed" not in k
            for k in stamp["seen"]
        ),
        "unexpected view of measurement",
    )
    histories = []
    for i, session in enumerate(records["timed"]):
        audit.same(session["case"], i)
        histories.append([wave(r, audit.CASES[i][1]) for r in session["rows"]])
    samples = [collapse(v) for v in histories]
    aligned = {str(i): align(i, j, reference, histories) for i, j in MATCHED.items()}
    offsets = {}
    for i, j in MATCHED.items():
        changes = aligned[str(i)]
        parts = {"all": changes}
        initial = audit.CASES[i][1]
        if initial < len(changes):
            parts.update({"early": changes[:initial], "late": changes[initial:]})
        offsets[str(i)] = {
            "counterpart": j,
            "n": len(changes),
            "changed_answers": sum(not x["answers_identical"] for x in changes),
            "changed_logits": sum(2 - sum(x["same_logits"]) for x in changes),
            "delta_ns": {
                k: _value_map([x["medians"] for x in v]) for k, v in parts.items()
            },
        }
    sensitivity, raw_null = null_checks(histories)
    wall = sum(sum(k["combined_wall"].values()) for k in samples)
    paths = sum(len(c["clients"]) for x in histories for c in x)
    need(
        wall == sum(c["metrics"]["wall"] for x in histories for c in x)
        and len(histories) == 20
        and paths == q["jobs"] * 6 == 936,
        "clock reconstruction",
    )
    claimed = {
        "sessions": records,
        "matches": aligned,
        "waves": histories,
        "sham": raw_null,
    }
    return {
        "scope": audit.SCOPE,
        "rights": audit.WRITES,
        "positions": sum(map(len, histories)),
        "paths": paths,
        "tokens": paths * 2,
        "calls": sum(
            len(audit.ledger.audit.layout(sizes, first)[1]) * 6
            for sizes, first, _, _ in audit.CASES
        ),
        "callbacks": sum(30 for _, _, delay, _ in audit.CASES if delay),
        "resources": resources,
        "wall": _value_map([k["combined_wall"] for k in samples], sum),
        "total_ns": wall,
        "process_cpu_ns": sum(k["cpu_ns"] for k in samples),
        "caller_cpu_in_native_ns": sum(k["caller_ns"] for k in samples),
        "preparation_ns": sum(k["preparation_ns"] for k in records["timed"]),
        "tokenization_ns": sum(k["tokenization_ns"] for k in records["timed"]),
        "cases": samples,
        "identical": sensitivity,
        "matches": offsets,
        "next": "investigate_only",
        "trace": sha(encode(claimed)),
        "usd": 0,
    }, claimed
