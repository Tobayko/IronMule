"""Reconstruct the numerical learning target AFTER an independent verdict.

Only raw paired HTTP evidence enters this adapter. It has no write or serving
operation. The categorical status and numeric effects are separate targets.
"""

from __future__ import annotations

from ironmule import performance_metrics as pm
from ironmule._experience_store import encode, sha

from . import paired_35b as protocol
from . import paired_watch as observer

VERSION = "http-performance-1"
ARMS = ("A", "B", "AA")
PRINCIPAL = tuple(map(str, protocol.WIDTHS)) + ("aggregate", "mixed")
DETAIL = ("mixed.head", "mixed.pair")
METRICS = protocol.HIGHER + protocol.LOWER
AXES = tuple(
    f"{order}/{load}/{metric}"
    for order in pm.ORDERS
    for load in PRINCIPAL
    for metric in METRICS
)
REPORT = (
    "output_tps",
    "per_user_tps",
    "requests_per_s",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_max_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_max_ms",
    "goodput_tps",
)
POLICY = "retrospective-control-p95"


def _check(rule):
    if not rule:
        raise ValueError("unverified performance observation")


def _loads(result):
    copy = result["copy_waves"]
    mixed = result["quality_waves"]
    _check([wave["width"] for wave in mixed] == [16, 2])
    return {
        **{str(w): [x for x in copy if x["width"] == w] for w in protocol.WIDTHS},
        "aggregate": copy,
        "mixed": mixed,
        "mixed.head": [mixed[0]],
        "mixed.pair": [mixed[1]],
    }


def _service(waves):
    # A and AA alone set both analytical reference thresholds, never B.
    controls = [pm.measure(waves[s]) for s in ("A", "AA")]
    return pm.Service(
        *(min(r[k] for r in controls) for k in ("ttft_p95_ms", "latency_p95_ms")),
        POLICY,
    )


def _point(rows, key):
    a, b, aa = [rows[k][key] for k in ARMS]
    _check(min(a, b, aa) > 0)
    higher = key in pm.MAXIMUM
    control = (max if higher else min)(a, aa)
    gain = (b - control if higher else control - b) / control
    return {
        "A": a,
        "candidate": b,
        "AA": aa,
        "stronger_control": control,
        "relative_gain": gain,
    }


def _canonical(scope):
    return {
        k: scope[k]
        for k in ("model", "gguf_sha256", "hardware", "runtime", "workloads")
    }


def replay(archive, verdict):
    """Check all six arms, old gate coverage, answer identity and both orders."""
    _check(
        type(verdict) is dict
        and verdict.get("status") in ("passed", "veto")
        and encode(observer.judge(archive)) == encode(verdict)
    )
    source = sha(encode(archive))
    scope = archive["scope"]
    comparable = sha(
        encode(
            [
                VERSION,
                source,
                _canonical(scope),
                archive.get("champion"),
                archive.get("origin_binary"),
            ]
        )
    )
    groups = {
        p: {"scope": comparable, "orders": {}, "quality": True}
        for p in ("parent", "trial")
    }
    data = {}
    truth, spread, mask = [], [], []
    match = True
    count = 0
    for order, seed, period, judged in zip(
        pm.ORDERS, protocol.SEEDS, archive["rounds"], verdict["rounds"], strict=True
    ):
        _check(period["seed"] == judged["seed"] == seed and judged["order"] == order)
        arms = {arm["name"]: arm["result"] for arm in period["arms"]}
        _check(",".join(arms) == order)
        answers = {a: observer._answers(r) for a, r in arms.items()}
        count += sum(map(len, answers.values()))
        match &= answers["A"] == answers["AA"] == answers["B"]
        if answers["A"] != answers["AA"]:
            groups["parent"]["quality"] = False
        sections = {a: _loads(r) for a, r in arms.items()}
        for g in groups.values():
            g["orders"][order] = {}
        data[order] = {}
        for load in PRINCIPAL + DETAIL:
            waves = {a: sections[a][load] for a in ARMS}
            service = _service(waves)
            rows = {a: pm.measure(ws, service) for a, ws in waves.items()}
            data[order][load] = rows
            # A and AA are two repeats of the SAME parent. Compare B against
            # each one, in each order. Do not select a convenient repeat.
            for control in ("A", "AA"):
                key = f"{control}/{load}"
                groups["parent"]["orders"][order][key] = rows[control]
                groups["trial"]["orders"][order][key] = rows["B"]
            if load in DETAIL:
                continue
            for metric in METRICS:
                point = _point(rows, metric)
                tested = True
                if load == "mixed":
                    tested = metric in judged["quality"]["A"]
                    for arm in ARMS:
                        quality = judged["quality"][arm]
                        _check(
                            (metric in quality) == tested
                            and (not tested or rows[arm][metric] == quality[metric])
                        )
                else:
                    _check(encode(point) == encode(judged["performance"][load][metric]))
                truth.append(point["relative_gain"])
                a, aa = point["A"], point["AA"]
                spread.append(abs(a - aa) / max(a, aa))
                mask.append(tested)
    _check(
        count == 636
        and len(truth) == len(AXES)
        and (match or verdict["passed"] is False)
    )
    groups["trial"]["quality"] = match
    front = pm.frontier(groups)
    return {
        "version": VERSION,
        "trial": source,
        "watcher": sha(encode(verdict)),
        "status": verdict["status"],
        "reasons": list(verdict["reasons"]),
        "answers": count,
        "identity": match,
        "axes": sha(encode(AXES)),
        "gain": truth,
        "noise": spread,
        "tested": mask,
        "pareto": front,
        "metrics": data,
        "permission": False,
    }


def compact(report):
    """The journal already contains the raw trial. Bind the reproducible view."""
    return {
        **{k: v for k, v in report.items() if k != "metrics"},
        "metrics_sha256": sha(encode(report["metrics"])),
    }
