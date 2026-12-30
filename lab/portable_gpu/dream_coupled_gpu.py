"""Reconcile CUPTI intervals with the old trace. No kernels are launched.

Exclusive means a family is active and no *different* family is active.
Uncovered marker time includes synchronization and instrumentation. It
does not measure host idle time or a saving obtainable by changing code.
"""

from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from ironmule._experience_store import sha

from . import dream_coupled_clocks as clocks
from . import dream_delta_gpu as capture
from . import training_history as history

need = clocks.need
FAMILIES = ("q4_matrix", "q5_matrix", "q4_vector", "q5_vector", "other")


def family(name):
    for suffix in (12, 13):
        for op, kind in (
            ("mul_mat_q", "matrix"),
            ("mul_mat_vec_q_moe", "vector"),
            ("mul_mat_vec_q", "vector"),
        ):
            if name.startswith(f"void {op}<(ggml_type){suffix},"):
                return f"q{suffix - 8}_{kind}"
    return "other"


def sweep(span, events, labels):
    need(type(span) is int and span > 0 and events, "missing marker")
    edges = []
    last = -1
    total = 0
    for start, length, sym in events:
        need(
            all(type(v) is int for v in (start, length, sym))
            and last <= start
            and 0 <= start < start + length <= span
            and 0 <= sym < len(labels)
            and labels[sym] in FAMILIES,
            "invalid event",
        )
        last = start
        edges.extend([(start, labels[sym], 1), (start + length, labels[sym], -1)])
        total += length
    active = Counter()
    exclusive = Counter()
    previous = busy = shared = multiple = 0
    for at, k, change in sorted(edges):
        size = at - previous
        if active:
            busy += size
            if len(active) > 1:
                shared += size
            else:
                exclusive[next(iter(active))] += size
            if active.total() > 1:
                multiple += size
        active[k] += change
        need(active[k] >= 0, "unpaired event")
        if not active[k]:
            del active[k]
        previous = at
    need(
        not active
        and sum(exclusive.values()) + shared == busy <= span
        and total >= busy,
        "timeline mismatch",
    )
    return {
        "span_ns": span,
        "sum_ns": total,
        "union_ns": busy,
        "uncovered_ns": span - busy,
        "multi_event_ns": multiple,
        "cross_family_ns": shared,
        "events": len(events),
        **{k + "_only_ns": exclusive[k] for k in FAMILIES},
    }


def extract(path):
    path = Path(path).absolute()
    raw = capture.generation_bundle._read(path, 4 << 20)
    need(sha(raw) == capture.CAPTURE, "capture changed")
    old = capture.profile_dream.analyze_20261221(raw)
    groups = {}
    with ZipFile(BytesIO(raw)) as z:
        for key, reference in old["waves"].items():
            data = history._json(z.read(key + ".json"))
            labels = [family(s[0]) for s in data["symbols"]]
            records = []
            for b in data["batches"]:
                phase = capture.profile_dream._phase(b)
                records.append(
                    {
                        "phase": phase,
                        "prompt": b["prompt"],
                        "decode": b["decode"],
                        **sweep(b["span_ns"], b["events"], labels),
                    }
                )
            for phase, receipt in reference["phases"].items():
                calls = [r for r in records if r["phase"] == phase]
                need(
                    len(calls) == receipt["batches"]
                    and all(
                        sum(b[k] for b in calls) == receipt[m]
                        for k, m in (
                            ("sum_ns", "sum_ns"),
                            ("union_ns", "union_ns"),
                            ("events", "kernels"),
                        )
                    ),
                    "phase coverage",
                )
            groups[key] = records
    return summarize(groups)


def summarize(groups):
    all_rows = [b for group in groups.values() for b in group]
    need(
        len(groups) == 12 and sum(b["events"] for b in all_rows) == 369399,
        "incomplete capture",
    )
    focus = {}
    for seed in clocks.http.archive.paired_35b.SEEDS:

        def get(name, s=seed):
            return groups[f"{s}-{name}"]

        tail = get("tail2")
        need(
            [b["prompt"] for b in tail[:2]] == [55, 26]
            and [b["decode"] for b in tail[2:4]] == [2, 2],
            "tail scope",
        )
        copy = get("copy2")
        need(
            [b["decode"] for b in copy[1:3]] == [2, 2] and copy[0]["prompt"] == 298,
            "copy scope",
        )
        for label, wave, width, n in (
            ("mixed110", "mixed16", 110, 2),
            ("mixed55", "mixed16", 55, 1),
            ("stagger110", "7+9", 110, 2),
            ("stagger26", "7+9", 26, 2),
            ("stagger55", "7+9", 55, 1),
        ):
            rows = [r for r in get(wave) if r["prompt"] == width and not r["decode"]]
            need(len(rows) == n, "unmatched prefill")
            focus.setdefault(label, []).extend(rows)
        for label, rows in (
            ("tail55", tail[:1]),
            ("tail26", tail[1:2]),
            ("shared", tail[2:4]),
            ("copy", copy[1:3]),
        ):
            focus.setdefault(label, []).extend(rows)

    def totals(rows):
        return {
            "calls": len(rows),
            **{
                k: sum(r[k] for r in rows)
                for k in rows[0]
                if k.endswith("_ns") or k == "events"
            },
        }

    return {
        "source": capture.CAPTURE,
        "all": totals(all_rows),
        "focus": {k: totals(r) for k, r in focus.items()},
        "groups": groups,
        "http_linked": False,
        "speedup_estimate": False,
    }
