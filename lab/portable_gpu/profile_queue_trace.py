"""Recompute CPU diagnostics from three immutable studies. Never import code from a study."""

from __future__ import annotations

import io
import json
import zipfile
from collections import Counter
from itertools import pairwise, product
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import generation_bundle, paired_35b, paired_watch
from .pair_first_worker import CPU_LIBS, MODEL

# Independent local receipts, not user-supplied checksums in the input directory.
PINS = {
    "55": "2170d112658fbf916c853957cc9de05665ecbad017b34c11b6d8bfba9df1e4d9",
    "56": "539690ab4470945c51e83a36beef217c11c8afd8d330874264f5c236db19f60e",
    "57": "f5d40dff2ecb00453a7830d29aabdcb858d83e92138a750f2988e4db8aa5d010",
}
REFERENCE = "cac4c880fdb37a5d7c23bade3243a6ce7e05d7857d362f1daba6bc7b15536f4a"
TREE = "bb58a190124cb4f21c12bddea24e9ff616eb999d"
LEADS = (31, 26)
ORDERS = (("A", "B", "S", "AA"), ("B", "A", "S", "AA"))


def require(ok, label):
    if not ok:
        raise ValueError(f"unverified queue history ({label})")


def _load(folder, version, files):
    path = Path(folder) / f"IronMule-V{version}-Nachweise.zip"
    raw = generation_bundle._read(path, 256 << 10)
    require(sha(raw) == PINS[version], "unrecognized archive")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        require(z.read("final.tree") == (TREE + "\n").encode(), "source tree")
        require(
            sha(z.read("native.json" if version == "55" else "reference.json")) == REFERENCE, "reference changed"
        )
        return [json.loads(z.read(name + ".json"), object_pairs_hook=paired_watch._unique_pairs) for name in files]


def _identity(doc, native, debug):
    require(
        doc["g2"] is doc["serving_authorized"] is False
        and type(doc["gpu_runs"]) is int
        and doc["gpu_runs"] == 0
        and doc["diagnostic"] is debug
        and doc["model"] == MODEL
        and native.keys() == CPU_LIBS
        and doc["native"] == native,
        "identity or authority",
    )


def _result(row):
    return {k: row[k] for k in ("prompt", "length", "answer", "tokens", "correct", "stop")}


def _inputs(ref, arm):
    rows = arm["requests"]
    require(
        len(rows) == 16
        and sorted(x["id"] for x in rows) == list(range(16))
        and rows[0]["length"] == arm["lead"]
        and encode([_result(x) for x in rows]) == encode([ref[x["id"]] for x in rows]),
        "stream drift",
    )


def _metrics(rows, elapsed, first):
    require(0 < min(first) <= max(first) <= elapsed and len(first) == len(rows) == 16, "timing")
    correct = sum(row["correct"] is True for row in rows)
    # This importer only knows the rejected 0.8B fixture. An improvement
    # requires a new review, never a positive observation from this path.
    require(correct < 16, "unexpected quality")
    return {
        "elapsed_ns": elapsed,
        "ttft_p95_ns": max(first),
        "correct": correct,
        "output_tps": 1e9 * sum(len(r["tokens"]) for r in rows) / elapsed,
    }


def _cold(docs, native):
    refs, cells = {}, []
    cases = list(product(paired_35b.SEEDS, paired_watch.ORDERS))
    require(len({sha(encode(doc)) for doc in docs}) == 2, "repeat")
    for run, doc in enumerate(docs):
        _identity(doc, native, False)
        for period, (seed, order) in zip(doc["periods"], cases, strict=True):
            require(period["seed"] == seed and tuple(period["order"]) == order, "control order")
            arms = {}
            for name in order:
                sample = period["arms"][name]
                rows = [_result(x) for x in sample["requests"]]
                require(
                    len({r["prompt"] for r in rows}) == 16
                    and all(r["stop"] == "eos" for r in rows)
                    and encode(refs.setdefault(seed, rows)) == encode(rows),
                    "reference answers",
                )
                arms[name] = _metrics(rows, sample["elapsed_ns"], sample["first_ns"])
            cells.append({"study": "55", "run": run, "seed": seed, "order": order, "arms": arms})
    return refs, cells


def _events(row):
    trace = row["trace"]
    require(
        all(type(e[0]) is int and e[0] > 0 for e in trace)
        and all(a[0] < b[0] for a, b in pairwise(trace))
        and trace[-1][1:] == ["closed"],
        "clock or terminal frame",
    )
    return trace


def _admissions(docs, refs, native):
    cases = list(product(paired_35b.SEEDS, (31, 55, 26, 35, 30, 27), ("ready", "during")))
    shapes = {}
    for reverse, doc in zip((False, True), docs, strict=True):
        _identity(doc, native, True)
        require(doc["reverse"] is reverse, "restart")
        for (seed, n, phase), row in zip(cases[::-1] if reverse else cases, doc["records"], strict=True):
            require((row["seed"], row["lead"], row["phase"]) == (seed, n, phase), "admission order")
            _inputs(refs[seed], row)
            trace = _events(row)
            before = [e[1] for e in trace[: next(i for i, e in enumerate(trace) if e[1] == "return")]]
            expected = (
                ["sending", "queued", "poll", "received"] + ["claim"] * 16 + ["prepare", "enter", "split"]
                if phase == "ready"
                else ["poll", "received", "claim", "prepare", "enter", "split", "sending", "queued"]
            )
            require(before == expected, "admission boundary")
            sizes = Counter(x["length"] for x in row["requests"][int(phase == "during") :])
            pairs = sum(k // 2 for k in sizes.values())
            counts = {
                "calls": pairs,
                "prompts": 2 * pairs,
                "rows": sum(2 * n * (k // 2) for n, k in sizes.items()),
            }
            require(encode(counts) == encode(row["counters"]), "pair counters")
            shapes[seed, n, phase] = pairs
    return [
        {"seed": seed, "lead": lead, "pairs": [shapes[seed, lead, p] for p in ("ready", "during")]}
        for seed, lead in product(paired_35b.SEEDS, LEADS)
    ]


def _calls(trace):
    """Match actual native durations to their preparation, not to the subsequent emit."""
    calls = []
    for i, event in enumerate(trace):
        if event[1] != "prepare":
            continue
        begin = trace[i + 1]
        # The producer enqueues the suffix inside the lead invocation.
        end = trace[i + 4 if not calls else i + 2]
        require(begin[1:] == ["enter"] and end[1:] == ["return", 0], "native execution")
        calls.append((event, begin[0], end[0]))
    return calls


def _timed(row, short, long):
    trace = _events(row)
    (queued,) = [e[0] for e in trace if e[1] == "queued"]
    first = {e[2]: e[0] - (queued if e[2] else trace[0][0]) for e in trace if e[1] == "emit" and e[3] == 1}
    result = _metrics(row["requests"], trace[-1][0] - trace[0][0], list(first.values()))
    result["long_first_ns"] = first[long]
    calls = _calls(trace)
    if row["arm"] == "B":
        (p,) = [i for i, (e, _, _) in enumerate(calls) if e[-1] == "prefix"]
        (q,) = [i for i, (e, _, _) in enumerate(calls) if e[-1] == "tail"]
        require(
            q > p + 1 and calls[p][0][2:4] == [[short], [1, 2]] and calls[q][0][2:4] == [[0, long], [0, 1]],
            "prefix and continuation",
        )
        selected = [calls[p], calls[q]]
        result["gap_ns"] = calls[q][0][0] - calls[p][2]
        result["intervening"] = [e[4] for e, _, _ in calls[p + 1 : q]]
    else:
        selected = [
            (e, a, b)
            for e, a, b in calls
            if (e[2] in ([long], [short]) and e[4] > 1) or (e[2] == [0] and e[4] == 1)
        ]
        require(len(selected) == 3, "separate calls")
    result["matched_native_ns"] = sum(b - a for _, a, b in selected)
    return result


def _fused(doc, refs, native):
    _identity(doc, native, False)
    rows = iter(doc["records"])
    require(len(doc["records"]) == 32, "timed sample count")
    for order, seed, lead in product(ORDERS, paired_35b.SEEDS, LEADS):
        wave = {}
        for arm in order:
            row = next(rows)
            require(
                (row["arm"], row["seed"], row["lead"], row["phase"]) == (arm, seed, lead, "during"),
                "swapped arm or input",
            )
            _inputs(refs[seed], row)
            wave[arm] = row
        prefix, tail = [e for e in wave["B"]["trace"] if e[1] == "prepare" and e[-1] in ("prefix", "tail")]
        short, long = prefix[2][0], tail[2][1]
        require(
            all(encode(w["requests"]) == encode(wave["B"]["requests"]) for w in wave.values()),
            "different task order",
        )
        arms = {arm: _timed(item, short, long) for arm, item in wave.items()}
        yield {"study": "57", "seed": seed, "lead": lead, "order": order, "arms": arms}


def read(folder):
    """Verify exact original inputs before deriving comparisons. Diagnostics carry no times into Dream."""
    base, first, second = _load(folder, "55", ("native", "timed", "repeat"))
    native = base["native"]
    _identity(base, native, True)
    refs, cold = _cold([first, second], native)
    admissions = _admissions(_load(folder, "56", ("initial", "restart")), refs, native)
    (timed,) = _load(folder, "57", ("timed",))
    fused = list(_fused(timed, refs, native))
    scope = {
        "tree": TREE,
        "model": MODEL,
        "native": native,
        "archives": PINS,
        "workload": sha(encode([[seed, [r["prompt"] for r in refs[seed]]] for seed in paired_35b.SEEDS])),
        "reference": REFERENCE,
        "measurement_cpu": None,
    }
    return scope, {"cold": cold, "admissions": admissions, "fused": fused}
