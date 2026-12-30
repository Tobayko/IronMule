"""Frozen transfer hypothesis and all-pair analysis on four CPU blocks only."""

from collections import defaultdict
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_serving331_check as check
from .dream_match import need

PRIOR = (
    "73282bd6d9e727227597faeaff5949505dba748c67afaba1e73da29354855df6",
    "861ff070ecbae404b58cee6e2c5f80163a3de6fa6d01d7e17ccb01aaecde0b28",
    "6f3d02484f1ecceb39bd1832f280f3a70346a17201b3aff2843eb99a14a26d3b",
)
DENY = {
    "adopt": False,
    "change_watcher": False,
    "release": False,
    "g2": False,
    "device_execution": False,
    "gpu_effect": None,
    "serving_effect": None,
    "cause_confirmed": False,
    "launch_authorized": False,
}
GROUPS = (
    "equal55",
    "equal26",
    "unequal55_26",
    "new_equal",
    "new_unequal",
    "four",
    "eight",
    "sixteen",
)
FIELDS = (
    "matrix",
    "worker",
    "prefill",
    "first",
    "finish",
    "wall",
    "cpu",
    "ttft_p95",
    "latency_p95",
    "ttft_median",
    "latency_median",
    "min_slot",
    "decode",
    "probes",
    "outer",
)
METRICS = (
    "wall",
    "first",
    "finish",
    "prefill",
    "ttft_p95",
    "latency_p95",
    "ttft_median",
    "latency_median",
)


def family(sizes):
    if len(sizes) > 2:
        return {4: "four", 8: "eight", 16: "sixteen"}[len(sizes)]
    if sizes[0] == sizes[1]:
        return {55: "equal55", 26: "equal26"}.get(sizes[0], "new_equal")
    return "unequal55_26" if sorted(sizes) == [26, 55] else "new_unequal"


def forecast(assessment, predecessor, isolated):
    need(
        tuple(sha(encode(row) + b"\n") for row in (assessment, predecessor, isolated))
        == PRIOR,
        "different prior",
    )
    first = assessment["cases"][0]
    fraction = first["matrix_share"]
    previous = predecessor["arms"]["3"]["median_saving"]
    xyz = isolated["equal"]["arms"]["XYZ"]["gain_ppm"]["median"] / 1_000_000
    # Conditional on like-for-like composition. The prior has a different study,
    # worker count (isolated arm) and clock window. This is a forecast, not credit.
    left = fraction * (1 - previous)
    residual = left / (1 - fraction * previous)
    need(0 < xyz < 1 and 0 < residual < fraction < 1, "bad component share")
    return {
        "scope": "observed_cold_four_block_cpu_excerpt",
        "inputs": list(PRIOR),
        "prior_full_share": fraction,
        "m_matrix_gain": previous,
        "xyz_matrix_gain_against_m": xyz,
        "conditional_m_share": residual,
        "expected_prefill_gain": {
            "M": residual * xyz,
            "GGML": fraction * previous + left * xyz,
        },
        "series": check.ROUNDS,
        "cases": [list(v) for v in check.CASES],
        "groups": list(GROUPS),
        "metrics": list(METRICS),
        "controls": ["GGML", "M"],
        "test": "XYZ",
        "output_tokens_per_request": 2,
        "max_rss_kib": 5 * 1024 * 1024,
        "orders": ["A B AA", "B A AA"],
        "strict": "all slots and all metrics in both orders below each control in every wave",
        "max_attempts": 1,
        "trials": check.ROUNDS * len(check.CASES) * 12,
        "eligible_for": "new_hypothesis_only",
        "repeat_on_loss": False,
        **DENY,
    }


def quantile(values):
    seq = sorted(values)
    need(bool(seq), "empty distribution")
    return seq[(95 * len(seq) + 99) // 100 - 1]


def dist(values):
    return {
        "min": min(values),
        "median": median(values),
        "p95": quantile(values),
        "max": max(values),
    }


def observations(run, n):
    ns = run["ns"]
    first = [ns[f"first{i}"] for i in range(n)]
    finish = [ns[f"finish{i}"] for i in range(n)]
    return {
        **ns,
        "ttft_p95": quantile(first),
        "ttft_median": median(first),
        "latency_p95": quantile(finish),
        "latency_median": median(finish),
        "cpu": run["cpu"],
        "matrix": run["matrix"],
        "worker": run["phases"]["worker_ns"],
        **{k: run["phases"][k] for k in ("decode", "probes", "outer")},
    }


def compare(case, cycle, parent, direction, trio, expect):
    sizes = check.CASES[case]
    rows = [observations(v, len(sizes)) for v in trio]
    keys = sorted(rows[0])
    triples = {k: [r[k] for r in rows] for k in keys}
    gain = {k: 1 - b / min(a, aa) for k, (a, b, aa) in triples.items()}
    spread = {k: 1 - min(a, aa) / max(a, aa) for k, (a, b, aa) in triples.items()}
    slots = [k for k in keys if k.startswith(("first", "finish")) and k[-1].isdigit()]
    gain["min_slot"] = min(gain[k] for k in slots)
    misses = [k for k in (*METRICS, *slots) if gain[k] <= 0]
    group = family(sizes)
    return {
        "case": case,
        "cycle": cycle,
        "parent": parent,
        "direction": direction,
        "family": group,
        "values": triples,
        "gain": gain,
        "spread": spread,
        "misses": misses,
        "error": gain["prefill"] - expect[parent] if group == "equal55" else None,
    }


def gather(timed, stock, traces, plan):
    need(type(timed) is list and len(timed) == 4 * check.ROUNDS, "all parts required")
    triples = []
    by_mode = defaultdict(list)
    for index, doc in enumerate(timed):
        need(doc["rss_kib"] <= plan["max_rss_kib"], "memory gate")
        cycle, part = divmod(index, 4)
        values = check.panel(doc, "timed", index, stock[part], traces)
        for k, runs in values.items():
            modes = check.schedule("timed", k, cycle)
            for mode, row in zip(modes, runs, strict=True):
                by_mode[mode].append(row)
            for off in (0, 6):
                parent = {5: "GGML", 2: "M"}[modes[off]]
                for i, order in enumerate(((0, 1, 2), (4, 3, 5))):
                    triples.append(
                        compare(
                            k,
                            cycle,
                            parent,
                            i,
                            [runs[off + j] for j in order],
                            plan["expected_prefill_gain"],
                        )
                    )
    need(
        len(triples) * 3 == plan["trials"]
        and {k: len(v) for k, v in by_mode.items()}
        == dict.fromkeys((2, 3, 5), plan["trials"] // 3),
        "unbalanced arms",
    )
    return triples, by_mode


def overview(series):
    pairs = defaultdict(list)
    for row in series:
        pairs[row["case"], row["cycle"]].append(row)
    need(
        all(sorted(v["direction"] for v in p) == [0, 1] for p in pairs.values()),
        "missing order",
    )
    errors = [r["error"] for r in series if r["error"] is not None]
    misses = defaultdict(int)
    for row in series:
        for metric in row["misses"]:
            misses[metric] += 1
    return {
        "directions": len(series),
        "strict": sum(not r["misses"] for r in series),
        "pairs": len(pairs),
        "strict_pairs": sum(all(not r["misses"] for r in p) for p in pairs.values()),
        "misses": dict(sorted(misses.items())),
        "mae_55": sum(abs(e) for e in errors) / len(errors) if errors else None,
        "metrics": {
            k: {
                **dist([r["gain"][k] for r in series]),
                "positive": sum(r["gain"][k] > 0 for r in series),
                "median_control_spread": median(r["spread"][k] for r in series)
                if k != "min_slot"
                else None,
            }
            for k in FIELDS
        },
    }


def assess(timed, stock, checked, exact, plan, prior):
    check.same(plan, forecast(*prior))
    correctness, traces = check.correctness(stock, checked, exact)
    triples, by_mode = gather(timed, stock, traces, plan)
    summary = {}
    for parent in ("GGML", "M"):
        selected = [t for t in triples if t["parent"] == parent]
        summary[parent] = {
            group: overview([t for t in selected if group in ("all", t["family"])])
            for group in (*GROUPS, "all")
        }
    need(len(timed) == 12 and len(triples) == 240, "incomplete comparison")
    return {
        "check": correctness,
        "summary": summary,
        "all_positive": all(not t["misses"] for t in triples),
        "runs": sum(map(len, by_mode.values())),
        "max_rss_kib": max(d["rss_kib"] for d in timed),
        "process_ns": sum(t["cpu"] for rows in by_mode.values() for t in rows),
        "wall_ns": sum(t["ns"]["wall"] for rows in by_mode.values() for t in rows),
        "contrasts": sha(encode(triples)),
        "plan": sha(encode(plan)),
        "permit": False,
        **DENY,
    }, triples
