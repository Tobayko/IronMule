"""Archived kernel-family exposure, never a cache-pointer or speedup claim."""

import json
from collections import Counter, defaultdict
from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import sha

from . import dream_cache145 as cache
from .dream_match import need

host = cache.host
decode = host.check.decode
GATHER = "void k_get_rows_float"
STORE = "void k_set_rows<"
COPY = "void cpy_scalar<"
CATEGORIES = (
    "gather",
    "store",
    "copy",
    "q4",
    "q5",
    "q8",
    "fix8",
    "other",
    "mixed",
    "uncovered",
)


def category(name):
    if name.startswith(GATHER):
        return "gather"
    if name.startswith(STORE):
        return "store"
    if name.startswith(COPY):
        return "copy"
    if "mul_mat_q<(ggml_type)12," in name:
        return "q4"
    if "mul_mat_q<(ggml_type)13," in name:
        return "q5"
    if "mul_mat_q<(ggml_type)8," in name:
        return "q8"
    if "mul_mat_q_stream_k_fixup<(ggml_type)8," in name:
        return "fix8"
    return "other"


def split(batch, symbols, widths):
    """Check all launches and partition wall time, counting each interval once."""
    events = batch["events"]
    span = batch["span_ns"]
    first = decode.partition(events, span)
    kinds = [category(name) for name, _, _ in symbols]
    active = Counter()
    counts = Counter()
    fetch = Counter()
    changes = defaultdict(Counter)
    changes[span] = Counter()
    for start, length, code in events:
        need(type(code) is int and 0 <= code < len(kinds), "unknown kernel")
        k = kinds[code]
        counts[k] += 1
        changes[start][k] += 1
        changes[start + length][k] -= 1
        if k == "gather":
            _, grid, block = symbols[code]
            need(block == [256, 1, 1] and grid[2] == 1, "changed gather")
            fetch[grid[0], grid[1]] += 1
    expected = Counter()
    for width in widths:
        expected[width, 8] += 2
        expected[width, 512] += 30
        # In this pinned capture 24 candidate vector blocks per row need
        # at least 128 total. Width 7 falsified an initial width-16-only rule.
        expected[width, 24 if width * 24 >= 128 else 96] += 30
    need(
        expected == fetch
        and counts["copy"] == 40 * len(widths)
        and counts["store"] == 20 * len(widths),
        "unexpected row operations",
    )
    durations = dict.fromkeys(CATEGORIES, 0)
    prev = 0
    for at, updates in sorted(changes.items()):
        kinds_at_once = [k for k, n in active.items() if n]
        key = (
            "uncovered"
            if not kinds_at_once
            else "mixed"
            if len(kinds_at_once) > 1
            else kinds_at_once[0]
        )
        durations[key] += at - prev
        active.update(updates)
        need(all(n >= 0 for n in active.values()), "unpaired kernel")
        prev = at
    need(
        not any(active.values())
        and sum(durations.values()) == span
        and first["uncovered_ns"] == durations["uncovered"],
        "time mismatch",
    )
    return durations


def total(rows):
    need(rows, "missing cost group")
    result = {k: sum(item["ns"][k] for item in rows) for k in CATEGORIES}
    return {
        "markers": len(rows),
        "ns": result,
        "span_ns": sum(result.values()),
        "row_only_ns": sum(result[k] for k in ("gather", "store", "copy")),
        "row_or_mixed_ns": sum(result[k] for k in ("gather", "store", "copy", "mixed")),
    }


def audit(raw, reference, schedule, cells):
    """Use applied widths from the CPU fixture. No claims about actual GPU buffers."""
    need(sha(raw) == decode.cov.PROFILE, "unexpected device profile")
    waves = decode.cov.routes._reference(reference)["waves"]
    reader = cache.Reader(cells)
    reader.expect(0xC145)
    rows = []
    segments = 0
    with ZipFile(BytesIO(raw)) as z:
        need(
            set(z.namelist()) == {"scope.json", *(name + ".json" for name in waves)},
            "incomplete capture",
        )
        for label, case in sorted(schedule.items()):
            # Consume even unmarked tail calls and the synthetic holdouts.
            cuts = []
            for submit in case["boundary"]:
                widths = []
                size = 0
                while n := reader.take()[0]:
                    width, _, _, span, _ = reader.take(5)
                    need(
                        1 <= n <= 512 and 1 <= width == span <= 16,
                        "invalid applied width",
                    )
                    reader.take(n * 2)
                    reader.take(span + 16)
                    widths.append(width)
                    size += n
                need(size == len(submit), "incomplete cache witness")
                cuts.append(widths)
            if label in host.HOLD:
                continue
            wave = json.loads(z.read(label + ".json"))
            ref = waves[label]
            need(
                wave["profiled"] == wave["reference"] == ref["reference"]
                and wave["outside"] == {"count": 0, "duration_ns": 0},
                "different capture",
            )
            shapes = decode.cov.trace.calls(ref)
            for i, (shape, batch, widths) in enumerate(
                zip(shapes, wave["batches"], cuts[: len(shapes)], strict=True)
            ):
                need(
                    all(batch[k] == v for k, v in shape.items())
                    and sum(widths) == shape["logits"],
                    "different shape",
                )
                times = split(batch, wave["symbols"], widths)
                rows.append(
                    {
                        "label": label,
                        "marker": i,
                        "prompt": shape["prompt"],
                        "widths": widths,
                        "ns": times,
                    }
                )
                segments += len(widths)
    reader.expect(0xC146)
    pairs = [r for r in rows if r["prompt"] == 110 and r["widths"] == [2]]
    need(len(rows) == 152 and len(pairs) == 12 and segments == 192, "incomplete study")
    misses = [
        [r["label"], r["marker"]]
        for r in pairs
        if total([r])["row_or_mixed_ns"] >= r["ns"]["q4"]
    ]
    return {
        "profile": sha(raw),
        "metadata": sha(cells),
        "segments": segments,
        "all": total(rows),
        "prefill": total([r for r in rows if r["prompt"]]),
        "decode": total([r for r in rows if not r["prompt"]]),
        "pair55": total(pairs),
        "pairs_by_seed": {
            k: total([r for r in pairs if r["label"].startswith(k + "-")])
            for k in host.check.cost.SEEDS
        },
        "prediction_misses": misses,
        "rows": rows,
        "device_ids_observed": False,
        "prospective": False,
        "gain": None,
        "training_labels": 0,
        "next": "pause",
    }
