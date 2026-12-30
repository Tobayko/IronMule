"""Learn from verified G1 trials before a G2 screen is possible.

This diagnostic uses post-execution counters. It cannot change the measured
verdict, the current generation, the next runtime configuration or a lease.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from statistics import fmean

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import generation_bundle as bundle
from . import paired_35b, paired_watch

VERSION = "dream.parent.2"
TAILS = ("ttft_p95_ms", "latency_p95_ms")
WAVES = (1, 2, 13, 14)
ARMS = ("A", "B", "AA")
NO_AUTH = {
    "g2": False,
    "causal_proof": False,
    "serving_authorized": False,
    "launch_authorized": False,
}


def _require(ok, label):
    if not ok:
        raise ValueError(f"invalid parent diagnostic ({label})")


def _pairs(arm):
    """The preceding snapshot is the immediately preceding wave at ANY width."""
    waves = arm["result"]["copy_waves"]
    pairs = []
    for i, wave in enumerate(waves):
        if wave["width"] != 2:
            continue
        rows = wave["requests"]
        _require([r["prompt_tokens"] for r in rows] == [149, 149], "prompt size")
        worker = wave["worker"]
        prev = waves[i - 1]["worker"]["prefill"] if i else None
        delta = [
            worker["prefill"][k] - (prev[k] if prev else 0)
            for k in ("calls", "prompts", "rows")
        ]
        _require(delta in ([0, 0, 0], [1, 2, 298]), "partial group")
        if arm["name"] == "B":
            arrivals = worker["arrivals"]
            event = arrivals["events"][-1]
            _require(
                arrivals["version"] == "fifo-enqueue-v2-drain-v1"
                and (event["depth"], event["streamed"], event["first_us"] is None)
                in ((1, 1, False), (2, 0, True)),
                "incomparable enqueue timestamp",
            )
        pairs.append(
            {
                "wave": i + 1,
                "prefill_delta": delta,
                "first_us": worker["arrivals"]["events"][-1]["first_us"],
                "ttft_ms": [r["ttft_ms"] for r in rows],
                "latency_ms": [r["latency_ms"] for r in rows],
            }
        )
    _require(tuple(w["wave"] for w in pairs) == WAVES, "wave order")
    return pairs


def _round(source, report):
    pairs = {a["name"]: _pairs(a) for a in source["arms"]}
    tail = {}
    for arm in source["arms"]:
        rows = arm["result"]["quality_waves"][-1]["requests"]
        _require([r["prompt_tokens"] for r in rows] == [55, 26], "mixed tail")
        tail[arm["name"]] = [r["ttft_ms"] for r in rows]
    return {
        "seed": report["seed"],
        "order": report["order"],
        "pairs": pairs,
        "tail_55_26_ttft_ms": tail,
        "performance": report["performance"],
        "mixed": report["quality"],
    }


def observe(path, digest):
    """The caller supplies a trusted transport pin. Regrade the entire study first."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "trial"
        verified = bundle.unpack(Path(path).absolute(), root, digest)
        (trial,) = bundle._folders(root)
        archive = bundle._json(trial / "archive.json")
        verdict = bundle._json(trial / "verdict.json")
    scope = archive["scope"]
    _require(
        archive["champion"] is None
        and "strategy" not in scope
        and scope["shape"] == [256, 64]
        and scope["hardware"]["gpu"] == "NVIDIA RTX A6000"
        and verified["answers"] == 636
        and verified["promotions"] == int(verdict["passed"])
        and verdict["status"] in ("passed", "veto"),
        "unmatched G1",
    )
    cohort = {
        k: scope[k]
        for k in ("generated_sha256", "gguf_sha256", "model", "shape", "workloads")
    }
    rounds = [
        _round(src, rep)
        for src, rep in zip(archive["rounds"], verdict["rounds"], strict=True)
    ]
    return {
        "bundle": digest,
        "observation": sha(encode(archive)),
        "cohort": cohort,
        "device": scope["hardware"]["device_sha256"],
        "runtime": sha(encode(scope["runtime"])),
        "binary": sha(encode(scope["binary"])),
        "answers": verified["answers"],
        "watcher": verdict["status"],
        "reasons": verdict["reasons"],
        "rounds": rounds,
        **NO_AUTH,
    }


def _tails(pairs, skip=None):
    # Reuse the Watcher's nearest rank. At n=8 (or 6) p95 equals the maximum.
    return {
        arm: {
            metric: max(
                x
                for w in pairs[arm]
                if w["wave"] != skip
                for x in w[metric.replace("_p95", "")]
            )
            for metric in TAILS
        }
        for arm in ARMS
    }


def _losses(tails):
    return [k for k in TAILS if tails["B"][k] > min(tails["A"][k], tails["AA"][k])]


def split_tail(r):
    """Preserve both final requests. These single answers are not p95 samples."""
    times = r["tail_55_26_ttft_ms"]

    def direction(i):
        a, b, aa = (times[name][i] for name in ARMS)
        return "faster" if b < min(a, aa) else "slower" if b > max(a, aa) else "between"

    return {"55": direction(0), "26": direction(1)}


def diagnose(r):
    """Leave out each entire matched wave in all arms for sensitivity only."""
    pairs = r["pairs"]
    for arm in ARMS:
        _require(
            all(
                w["prefill_delta"] in ([0, 0, 0], [1, 2, 298])
                and len(w["ttft_ms"]) == len(w["latency_ms"]) == 2
                and all(
                    0 < t <= l
                    for t, l in zip(w["ttft_ms"], w["latency_ms"], strict=True)
                )
                for w in pairs[arm]
            ),
            "invalid pair",
        )
        _require(tuple(w["wave"] for w in pairs[arm]) == WAVES, "misaligned wave")
    full = _tails(pairs)
    for k in TAILS:
        official = r["performance"]["2"][k]
        _require(
            all(full[a][k] == official["candidate" if a == "B" else a] for a in ARMS),
            "official p95 mismatch",
        )
    losses = _losses(full)
    removals = [
        {"wave": w, "remaining_losses": _losses(_tails(pairs, w))} for w in WAVES
    ]
    sensitive = [x["wave"] for x in removals if losses and not x["remaining_losses"]]
    misses = [w["wave"] for w in pairs["B"] if w["prefill_delta"] == [0, 0, 0]]
    return {
        "mixed_tail": split_tail(r),
        "losses": losses,
        "without_wave": removals,
        "ungrouped": misses,
        "localized": len(sensitive) == 1
        and sensitive == misses
        and tuple(losses) == TAILS,
    }


def predict(training, device, order, ungrouped):
    """Score only after observing dispatch. No target clocks, labels or card history."""
    grouped = {}
    for row in training:
        _require(row["device"] != device, "device leakage")
        for r in row["rounds"]:
            if r["order"] == order:
                diagnostic = diagnose(r)
                grouped.setdefault(row["device"], []).append(
                    (bool(diagnostic["ungrouped"]), bool(diagnostic["losses"]))
                )

    def estimate(condition):
        # Each card has one vote. Shrink sparse rates with one half-count per class.
        rates = []
        for entries in grouped.values():
            values = [
                loss for miss, loss in entries if condition is None or miss == condition
            ]
            if values:
                rates.append(fmean(values))
        return (sum(rates) + 0.5) / (len(rates) + 1), len(rates)

    blind, total = estimate(None)
    p, support = estimate(ungrouped)
    return {
        "without_grouping": blind,
        "with_grouping": p if support else blind,
        "matched_devices": support,
        "training_devices": total,
    }


def check_gap_hypothesis(rows):
    """Falsify a single FIFO cutoff, without fitting it to the target device.

    first_us measures time from queue observation to insertion. Only split
    arrivals have a gap. A pre-existing pair is not a zero-microsecond gap.
    """
    report = {}
    for arms in paired_watch.ORDERS:
        order = ",".join(arms)
        samples = [
            (row["device"], w["first_us"], w["prefill_delta"] == [0, 0, 0])
            for row in rows
            for r in row["rounds"]
            if r["order"] == order
            for w in r["pairs"]["B"]
            if w["first_us"] is not None
        ]
        misses = [gap for _, gap, miss in samples if miss]
        groups = [gap for _, gap, miss in samples if not miss]
        shortest = min(misses, default=None)
        longest = max(groups, default=None)
        errors = {"false_alarms": 0, "missed_splits": 0, "abstentions": 0}
        for device, gap, miss in samples:
            threshold = min(
                (g for d, g, m in samples if d != device and m), default=None
            )
            if threshold is None:
                errors["abstentions"] += 1
            elif (gap >= threshold) != miss:
                errors["missed_splits" if miss else "false_alarms"] += 1
        report[order] = {
            "observed": len(samples),
            "shortest_miss_us": shortest,
            "longest_grouped_us": longest,
            "contradiction": shortest is not None
            and longest is not None
            and longest >= shortest,
            "device_held_out": errors,
        }
    return report


def analyze(rows):
    _require(len({r["device"] for r in rows}) >= 2, "independent boards required")
    _require(len({encode(r["cohort"]) for r in rows}) == 1, "changed workload or G1")
    for field in ("observation", "bundle", "rounds"):
        _require(
            len({sha(encode(r[field])) for r in rows}) == len(rows), "repeated evidence"
        )
    cases, scores, signals = [], {}, set()
    for row in rows:
        device = row["device"]
        train = [x for x in rows if x["device"] != device]
        _require(
            [r["seed"] for r in row["rounds"]] == list(paired_35b.SEEDS)
            and [r["order"] for r in row["rounds"]]
            == [",".join(a) for a in paired_watch.ORDERS],
            "unmatched orders",
        )
        for r in row["rounds"]:
            missing = any(w["prefill_delta"] == [0, 0, 0] for w in r["pairs"]["B"])
            forecast = predict(train, device, r["order"], missing)
            actual = diagnose(r)
            if actual["localized"]:
                signals.add((device, r["order"]))
            for model in ("without_grouping", "with_grouping"):
                scores.setdefault(model, {}).setdefault(device, []).append(
                    (forecast[model] - bool(actual["losses"])) ** 2
                )
            cases.append(
                {
                    "observation": row["observation"],
                    "order": r["order"],
                    "forecast": forecast,
                    **actual,
                }
            )
    brier = {m: fmean(fmean(v) for v in hosts.values()) for m, hosts in scores.items()}
    tradeoff = {"55": "faster", "26": "slower"}
    mixed = sum(c["mixed_tail"] == tradeoff for c in cases)
    boards = len({d for d, _ in signals})
    orders = sorted({o for _, o in signals})
    unconfirmed = sum(bool(c["ungrouped"]) and not c["localized"] for c in cases)
    return {
        "fifo_gap": check_gap_hypothesis(rows),
        "opposed_55_26": mixed,
        "misses_without_localization": unconfirmed,
        "scope": "retrospective post-dispatch diagnostic, not a pre-run prediction",
        "version": VERSION,
        "studies": len(rows),
        "devices": len({r["device"] for r in rows}),
        "cases": cases,
        "brier": brier,
        "localized_devices": boards,
        "localized_orders": orders,
        "next_experiment": counterexperiment()
        if boards >= 2 and not unconfirmed
        else None,
        **NO_AUTH,
    }


def counterexperiment():
    """A bounded, falsifiable plan, never an executable serving change."""
    return {
        "hypothesis": "A single bounded second take can recover missed paired prefill",
        "arms": ["unchanged", "one_bounded_retry", "unchanged_repeat"],
        "orders": [list(o) for o in paired_watch.ORDERS],
        "cross_each_seed": list(paired_35b.SEEDS),
        "prompt_tokens": [149, 149],
        "skew_us": [0, 1000, 2000, 4000],
        "retry_ceiling_us": 2000,
        "clock_origin": "first empty take",
        "include_true_singleton": True,
        "measure": [
            "second_ready_us",
            "prefill_delta",
            "accuracy",
            "output_tps",
            *TAILS,
        ],
        "reject_if": [
            "no reproducible grouping recovery and tail improvement in both orders",
            "singleton regression",
            "accuracy or throughput loss",
            "budget exhausted",
        ],
        "max_sweeps": 1,
        **NO_AUTH,
    }


def remember(memory: Memory, rows):
    """Link one result to each immutable input. A restart is not another trial."""
    memory.verify()
    rows = sorted(rows, key=lambda x: x["observation"])
    report = analyze(rows)
    scope = {"version": VERSION, "cohort": rows[0]["cohort"]}
    inputs = [memory.append("parent.observation", scope, row) for row in rows]
    return memory.append("parent.analysis", scope, report, dependencies=inputs)
