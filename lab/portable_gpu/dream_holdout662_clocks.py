"""Host attribution for the four-block CPU excerpt.

The observation callback executes inside decode. No wall ceiling is
computed from its instrumented intervals. Tokenization includes building
the token lists and slicing, while prepare and record include checks
installed by the harness. Only the control intervals around the unmodified
fill, decode and selection calls enter the conditional wall bound.
"""

from fractions import Fraction

from ironmule._experience_store import encode, sha

from . import dream_holdout661_verify as scope
from .dream_holdout662_learning import COHORTS, DELAYED
from .dream_match import need

FIELDS = ("wall_ns", "process_ns", "thread_low_ns", "thread_high_ns")
NATIVE = ("fill", "native", "select")


def _ratio(a, b):
    f = Fraction(a, b)
    return [f.numerator, f.denominator]


def _profile(ledger, calls, instrumented):
    records = ledger["records"]
    need(len(records) == 20 and len(calls) == len(set(calls)) > 0, "invalid controls")
    phases = {
        k: {
            field: sum(records[i]["phases"][k][field] for i in calls)
            for field in FIELDS
        }
        for k in scope.PHASES
    }
    wall = {k: v["wall_ns"] for k, v in phases.items()}
    active = sum(wall[k] for k in NATIVE)
    intervals = sum(records[i]["elapsed_ns"] for i in calls)
    sampled = sum(records[i]["sampled_wall_ns"] for i in calls)
    need(
        active > wall["native"] > 0 and sum(wall.values()) + sampled == intervals,
        "nonexclusive charges",
    )
    need(
        sum(row["process_ns"] for row in phases.values())
        == sum(records[i]["process_ns"] for i in calls),
        "process overlap",
    )
    bound = None
    if not instrumented:
        bound = {}
        for key, removed in (
            ("fill", wall["fill"]),
            ("select", wall["select"]),
            ("joint", active - wall["native"]),
        ):
            bound[key] = {
                "min_saved_ns": 0,
                "max_saved_ns": removed,
                "max_share": _ratio(removed, active),
                "min_speed_ratio": [1, 1],
                "max_speed_ratio": _ratio(active, active - removed),
            }
    return {
        "calls": list(calls),
        "native_tokens": sum(sum(scope.LENGTHS[i]) for i in calls),
        "outputs": sum(len(scope.LENGTHS[i]) for i in calls),
        "spans": phases,
        "sum_intervals_ns": intervals,
        "clock_wall_ns": sampled,
        "active_wall_ns": active,
        "ideal_elision": bound,
    }


def report(item):
    clocks = scope.clock(item)
    ledger = clocks["observed_calls"]
    encoding = clocks["prompt_encoding"]
    before = item["doc"]["tokenization"]
    records = item["doc"]["records"]
    first, last = records[0]["marks"][0], records[-1]["marks"][-1]
    measured = item["end"]["monitor"]["elapsed_ns"]
    outer = item["end"]["stamp"] - item["begin"]["start"]
    receipt_end = last[4] - before[0][0]
    need(outer >= measured >= receipt_end > 0, "outer clock mismatch")
    role = item["doc"]["role"]
    need(role in scope.ORDERS, "unknown role")
    observed = role == "B"
    panel = _profile(ledger, tuple(range(20)), observed)
    wall = dict(
        tokenize=encoding["phases"]["tokenize"]["wall_ns"],
        encoding_probes=encoding["sampled_wall_ns"],
        between_encoding_and_first=first[0] - before[-1][4],
        between_calls=ledger["between_wall_ns"],
        call_probes=ledger["sampled_wall_ns"],
        **ledger["phases_wall_ns"],
        outside_sample=measured - receipt_end,
    )
    need(sum(wall.values()) == measured and min(wall.values()) >= 0, "clock overlap")
    need(
        panel["sum_intervals_ns"] + wall["between_calls"] == ledger["elapsed_ns"],
        "call overlap",
    )
    need(panel["native_tokens"] == 2831 and panel["outputs"] == 177, "wrong workload")
    cpu = last[2] - before[0][2]
    need(
        cpu == encoding["process_ns"] + first[2] - before[-1][2] + ledger["process_ns"],
        "work overlap",
    )
    cohorts = {
        name: _profile(ledger, group, observed)
        for name, group in (COHORTS | DELAYED).items()
    }
    for key in (
        "native_tokens",
        "outputs",
        "sum_intervals_ns",
        "clock_wall_ns",
        "active_wall_ns",
    ):
        need(
            sum(cohorts[k][key] for k in COHORTS) == panel[key]
            and sum(cohorts[k][key] for k in DELAYED) == cohorts["delayed"][key],
            "cohort mismatch",
        )
    return {
        "role": role,
        "instrumented": observed,
        "monitor_ns": measured,
        "caller_outer_ns": outer,
        "sampled_continuous_ns": receipt_end,
        "monitor_breakdown_ns": wall,
        "sampled_process_ns": cpu,
        "thread_bracket_ns": [last[1] - before[0][3], last[3] - before[0][1]],
        "calls_continuous_ns": ledger["elapsed_ns"],
        "disjoint_calls": panel,
        "cohorts": cohorts,
        "source_sha256": sha(encode(clocks)),
    }


def audit(groups, baseline):
    scope.same([g["doc"]["role"] for g in groups], list(scope.ORDERS))
    reports = list(map(report, groups))
    raw = [scope.clock(g) for g in groups]
    need(
        baseline["clocks"] == sha(encode(raw))
        and sum(r["monitor_ns"] for r in reports) == baseline["elapsed_ns"],
        "mismatched timeline",
    )
    controls = [i for i, r in enumerate(reports) if not r["instrumented"]]
    shadow = [i for i, r in enumerate(reports) if r["instrumented"]]
    scope.same(controls, [0, 2, 4, 5])
    scope.same(shadow, [1, 3])
    return {
        "schema": "ironmule.holdout-host/1",
        "panels": reports,
        "controls": controls,
        "instrumented": shadow,
        "work_unit": "CPU excerpt",
        "network": None,
        "service_latency": None,
        "gil_wait": None,
        "device_idle": None,
        "service": False,
        "device": False,
        "grant": False,
    }
