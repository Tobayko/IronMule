"""Reconstruct equal-length pairs on the first mixed wave of two G1 controls.

The pinned V72 transfers were already fully regraded. Re-open only their
verified archive members, bind the waveform and keep no text or worker IDs.
"""

from collections import Counter, defaultdict
from io import BytesIO
from itertools import combinations
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from ironmule import arrival_policy
from ironmule._experience_store import encode, sha

from . import arrival_watch
from . import dream_noise_bound as bounds
from . import dream_noise_http as noise
from .training_history import _json

PIN = "b13617e80355d9af741c5879dbcde5409c262f8e5f39c278dd4e7eb7ee41a564"
COUNTS = {"31": 47, "26": 17, "both": 8, "same": 40}
VERSION = "dream.wave.controls.1"


def load():
    return noise.read("rtx-a6000-wave", PIN)


def _need(ok, why):
    if not ok:
        raise ValueError(f"unverified first mixed wave ({why})")


def _missing(widths, calls, prompts, rows):
    """Deduce paired lengths, never request identity or execution order."""
    _need(
        all(type(x) is int and x >= 0 for x in (calls, prompts, rows))
        and prompts == 2 * calls,
        "non-pair",
    )
    possible = [w for w, n in Counter(widths).items() for _ in range(n // 2)]
    _need(len(widths) == 16 and len(possible) == 6 and calls <= 6, "shape")
    omitted = {
        tuple(sorted(sel))
        for sel in combinations(possible, 6 - calls)
        if 2 * (sum(possible) - sum(sel)) == rows
    }
    _need(len(omitted) == 1, "impossible or ambiguous coverage")
    (lost,) = omitted
    _need(lost in ((), (26,), (31,), (26, 31)), "unregistered missing pair")
    return set(lost)


def _control(result):
    previous = result["copy_waves"][-1]["worker"]
    wave = result["quality_waves"][0]
    current = wave["worker"]
    old, new = previous["arrivals"], current["arrivals"]
    _need(
        new["version"] == arrival_policy.DRAIN
        and new["groups"] - old["groups"] == 1
        and current["requests"]["completed"] - previous["requests"]["completed"] == 16
        and current["compact"] - previous["compact"]
        == sum(r["completion_tokens"] for r in wave["requests"])
        == 62
        and previous["fallback"] == current["fallback"] == 0
        and all(
            w["prefill"]["enabled"] is True and w["prefill"]["mode"] == "all"
            for w in (previous, current)
        ),
        "G1 telemetry",
    )
    delta = {
        k: current["prefill"][k] - previous["prefill"][k]
        for k in ("calls", "prompts", "rows")
    }
    _need(
        all(
            previous["prefill"].get(k) == current["prefill"].get(k)
            for k in ("pair_checks", "pair_caught", "pair_waits", "pair_max_us")
        ),
        "unexpected rendezvous",
    )
    _missing([r["prompt_tokens"] for r in wave["requests"]], **delta)
    arrival_watch.wave(
        previous, current, {}, 16, 16 - delta["prompts"], elapsed_s=wave["elapsed_s"]
    )
    e = new["events"][-1]
    _need(
        e["scan_us"] is None
        and not e["limit_ms"]
        and e["depth"] + e["streamed"] == 16
        and type(e["first_us"]) is int
        and e["first_us"] <= wave["elapsed_s"] * 1e6 + 1,
        "control FIFO",
    )
    return {**delta, "depth": e["depth"], "first_us": e["first_us"]}


def _extract(raw, study):
    _need(sha(raw) == study["bundle"], "bundle")
    with ZipFile(BytesIO(raw)) as z:
        records = {}
        for name in z.namelist():
            if name.endswith("/archive.json"):
                a = _json(z.read(name))
                key = sha(encode(a))
                _need(key not in records, "duplicate trial")
                records[key] = a
    _need(
        set(records) == {study["parent"], *[a["trial"] for a in study["attempts"]]},
        "incomplete transfer",
    )
    parent = records[study["parent"]]
    _need(
        parent["champion"] is None
        and parent["scope"]["hardware"]["device_sha256"] == study["device"],
        "parent",
    )
    for attempt in study["attempts"]:
        trial = records[attempt["trial"]]
        _need(encode(trial["champion"]) == encode(parent["scope"]), "wrong G1")
        controls = []
        for p, r in zip(attempt["rounds"], trial["rounds"], strict=True):
            arms = {a["name"]: a["result"] for a in r["arms"]}
            _need(
                p["order"] == ",".join(arms)
                and p["seed"] == r["seed"]
                and encode(bounds.detail(r)) == encode(p["mixed_requests"]),
                "HTTP period",
            )
            _need(
                len(
                    {
                        encode(
                            [
                                (row["prompt_sha256"], row["answer_sha256"])
                                for row in a["quality_waves"][0]["requests"]
                            ]
                        )
                        for a in arms.values()
                    }
                )
                == 1,
                "unpaired tasks",
            )
            controls.append([_control(arms[key]) for key in ("A", "AA")])
        yield attempt["trial"], controls


def projection(root: Path):
    """Extract counters from the supplied private study root. Timings stay in the sealed V72 input."""
    pins, http = noise.inputs(), noise.history()
    noise.validate(http, pins, noise.archive.origin.load())
    controls = {}
    for part in ("main", "separate"):
        for name, study in zip(sorted(pins[part]), http[part], strict=True):
            folder = (
                root / name / ("pilot/observation" if part == "main" else "analysis")
            )
            path = folder / (
                "g2.zip" if name in ("mixed-35b", "a6000-retest") else "last.zip"
            )
            raw = noise.archive.bundle._read(
                path.absolute(), noise.archive.bundle._MAX_TOTAL + (1 << 20)
            )
            for key, rows in _extract(raw, study):
                _need(key not in controls, "repeated child")
                controls[key] = rows
    out = {
        "version": VERSION,
        "history": noise.HISTORY,
        "sources": noise.PINS,
        "controls": controls,
    }
    _need(sha(encode(out) + b"\n") == PIN, "archive projection")
    return out


def _pair(p, counters, device):
    # No B measurement enters any contrast. The timing origin is a shared
    # HTTP barrier per arm, not the scheduler's FIFO or CUDA clock.
    bounds.check(p)
    a, _, aa = (arm[:16] for arm in p["mixed_requests"])
    _need([r[:2] for r in a] == [r[:2] for r in aa], "task shape")
    widths = [r[0] for r in a]
    targets = [i for i, w in enumerate(widths) if w == 55]
    _need(len(targets) == 5, "long prompt count")
    missing = []
    for c in counters:
        _need(
            type(c["depth"]) is type(c["first_us"]) is int
            and 1 <= c["depth"] < 16
            and c["first_us"] >= 0,
            "arrival",
        )
        missing.append(_missing(widths, c["calls"], c["prompts"], c["rows"]))
    left, right = missing
    change = left ^ right
    label = (
        "same" if not change else "both" if len(change) > 1 else str(next(iter(change)))
    )
    # An A/AA drift, not an intervention estimate, when neither or both differ.
    i = 0 if len(change) == 1 and left > right else 1
    orientation = ("A" if i else "AA") if len(change) == 1 else "drift"
    other, ref = (a, aa) if i == 0 else (aa, a)
    slot = max(targets, key=lambda s: other[s][3])
    first = other[slot][2] - ref[slot][2]

    # The maxima may come from different tasks. Decomposition is only
    # descriptive, aligned to the last completion on the less grouped side (AA for drift).
    def peak(slots, k):
        return max(other[s][k] for s in slots) - max(ref[s][k] for s in slots)

    effects = {
        "latency55": peak(targets, 3),
        "ttft55": peak(targets, 2),
        "latency16": peak(range(16), 3),
        "ttft16": peak(range(16), 2),
        "matched_first55": first,
        "matched_remainder55": other[slot][3] - ref[slot][3] - first,
        "fifo_first_gap": (counters[i]["first_us"] - counters[1 - i]["first_us"])
        / 1000,
    }
    return {
        "device": device,
        "order": p["order"],
        "group": label,
        "more_grouped": orientation,
        "same_depth": counters[0]["depth"] == counters[1]["depth"],
        "effects": effects,
    }


def _summarize(rows):
    by_device = defaultdict(list)
    for r in rows:
        by_device[r["device"]].append(r["effects"])
    if not rows:
        return {"pairs": 0, "devices": 0}
    out = {"pairs": len(rows), "devices": len(by_device), "effects_ms": {}}
    for key in rows[0]["effects"]:
        effects = [median(e[key] for e in h) for h in by_device.values()]
        dropped = (
            [median(effects[:i] + effects[i + 1 :]) for i in range(len(effects))]
            if len(effects) > 1
            else []
        )
        out["effects_ms"][key] = {
            "device_median": median(effects),
            "positive_devices": sum(v > 0 for v in effects),
            "leave_one_range": [min(dropped), max(dropped)] if dropped else None,
            "median_abs_within_device": median(
                median(abs(e[key]) for e in h) for h in by_device.values()
            ),
        }
    return out


def _report(rows):
    groups = {}
    for key in COUNTS:
        subset = [r for r in rows if r["group"] == key]
        groups[key] = {
            **_summarize(subset),
            "same_depth": _summarize([r for r in subset if r["same_depth"]]),
            "by_order": {
                order: _summarize([r for r in subset if r["order"] == order])
                for order in noise.margin.ORDERS
            },
        }
        if key in ("31", "26"):
            groups[key]["more_grouped"] = {
                arm: _summarize([r for r in subset if r["more_grouped"] == arm])
                for arm in ("A", "AA")
            }
    return groups


def review(projection, http):
    """Recompute all contrasts from sealed counters and V72 HTTP timings."""
    _need(
        sha(encode(projection) + b"\n") == PIN
        and sha(encode(http) + b"\n") == noise.HISTORY,
        "input digests",
    )
    _need(
        projection["version"] == VERSION
        and projection["history"] == noise.HISTORY
        and projection["sources"] == noise.PINS,
        "experiment",
    )
    noise.validate(http, noise.inputs(), noise.archive.origin.load())
    controls = projection["controls"]
    seen = set()
    counts = Counter()
    report = {}
    for part in ("main", "separate"):
        rows = []
        for study in http[part]:
            for attempt in study["attempts"]:
                key = attempt["trial"]
                _need(key in controls and key not in seen, "trial coverage")
                seen.add(key)
                for period, c in zip(attempt["rounds"], controls[key], strict=True):
                    rows.append(_pair(period, c, study["device"]))
        counts.update(r["group"] for r in rows)
        report[part] = _report(rows)
    _need(counts == COUNTS and seen == set(controls), "contrast coverage")
    return {
        "version": VERSION,
        "projection_sha256": PIN,
        "history_sha256": noise.HISTORY,
        "counts": dict(counts),
        **report,
        "primary": "main.31.latency55",
        "signed_ms": "less grouped minus more grouped for one changed length",
        "drift_ms": "AA minus A for same and both. Both is confounded.",
        "unit": "median of within-device medians",
        "post_hoc": True,
        "cause_proven": False,
        "rank_change": False,
        **noise.plan.DENY,
    }
