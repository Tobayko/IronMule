"""Cross-check each decode step against *other-seed* single segments.

Timings describe archived windows only. No timing is held constant or
transferred between their distinct admission histories.
"""

import json
from collections import Counter
from functools import cache
from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_decode137 as decode
from .dream_match import need

cov = decode.cov
SEEDS = ("44021", "44117")
TIME = ("uncovered_ns", "single_ns", "overlap_ns", "span_ns")


def opposite(label):
    seed = label.split("-", 1)[0]
    need(seed in SEEDS, "unknown capture seed")
    return SEEDS[1 - SEEDS.index(seed)]


def unambiguous(signatures, width, templates):
    """Count parses up to two, including ambiguous dictionaries and paths."""
    need(
        type(width) is int
        and 1 <= width <= 16
        and templates
        and all(
            type(w) is int and 1 <= w <= 16 and seq for w, seq in templates.items()
        ),
        "invalid partition input",
    )

    @cache
    def visit(i, left):
        if left == 0:
            return [()] if i == len(signatures) else []
        found = []
        for w, seq in templates.items():
            stop = i + len(seq)
            if w <= left and signatures[i:stop] == seq:
                for tail in visit(stop, left - w):
                    found.append((w, *tail))
                    if len(found) == 2:
                        return found
        return found

    paths = visit(0, width)
    need(len(paths) == 1, "unknown or ambiguous decode partition")
    return list(paths[0])


def split_time(batch, parts):
    """Partition uncovered time further without charging it to a kernel."""
    events = batch["events"]
    result = decode.partition(events, batch["span_ns"])
    prior = 0
    gaps = 0
    offset = 0
    for _, lo, hi in parts:
        need(
            lo == offset and lo < hi <= len(events) and events[lo][0] >= prior,
            "overlapping or incomplete segments",
        )
        if lo:
            gaps += events[lo][0] - prior
        prior = max(t + d for t, d, _ in events[lo:hi])
        offset = hi
    need(offset == len(events), "unused event")
    outside = events[0][0] + batch["span_ns"] - prior
    internal = result["uncovered_ns"] - outside - gaps
    need(internal >= 0, "inconsistent gaps")
    return dict(result, edge_ns=outside, between_ns=gaps, inside_ns=internal)


def aggregate(rows):
    need(rows, "empty slice")
    fields = (*TIME, "edge_ns", "between_ns", "inside_ns")
    total = {k: sum(r["time"][k] for r in rows) for k in fields}
    need(
        total["uncovered_ns"] == sum(total[k] for k in fields[4:])
        and total["span_ns"] == sum(total[k] for k in fields[:3]),
        "time mismatch",
    )
    return {
        "markers": len(rows),
        "segments": sum(len(r["widths"]) for r in rows),
        "kernels": sum(r["events"] for r in rows),
        "overlapping": sum(r["time"]["overlap_ns"] > 0 for r in rows),
        **total,
    }


def audit(raw, reference):
    samples = list(decode.panels(raw, reference))
    templates = {seed: {} for seed in SEEDS}
    support = {seed: Counter() for seed in SEEDS}
    for label, _, _, parts, seq, _ in samples:
        if len(parts) == 1:
            seed = label.split("-", 1)[0]
            key = parts[0][0]
            need(templates[seed].setdefault(key, seq) == seq, "within-seed conflict")
            support[seed][str(key)] += 1
    rows = []
    for label, index, history, parts, seq, batch in samples:
        width = batch["decode"]
        source = opposite(label)
        dictionary = templates[source]
        need(
            unambiguous(seq, width, dictionary) == history["widths"]
            and all(dictionary[n] == seq[lo:hi] for n, lo, hi in parts),
            "different aligned groups",
        )
        rows.append(
            {
                "label": label,
                "marker": index,
                "source": source,
                "step": history["step"],
                "inferred_slots": history["live"],
                "widths": history["widths"],
                "events": len(seq),
                "decode": width,
                "time": split_time(batch, parts),
                "fingerprint": sha(encode(seq)),
            }
        )
    split = [r for r in rows if len(r["widths"]) > 1]
    total = aggregate(rows)
    fragmented = aggregate(split)
    need(
        total["markers"] == 76
        and total["kernels"] == 199603
        and all(sum(r["source"] == seed for r in rows) == 38 for seed in SEEDS),
        "missing seed or kernel",
    )
    # Keep every width-seven contrast and label the different histories.
    sevens = [r for r in rows if r["decode"] == 7]
    pairs = []
    for seed in SEEDS:

        def select(wave, step, seed=seed):
            match = [
                r
                for r in sevens
                if r["label"] == seed + "-" + wave and r["step"] == step
            ]
            need(len(match) == 1, "missing contrast")
            return match[0]

        a, b = select("7+9", 1), select("2+14", 4)
        pairs.append(
            {
                "seed": seed,
                "early": a["time"]["span_ns"],
                "late": b["time"]["span_ns"],
                "early_segments": a["widths"],
                "late_segments": b["widths"],
                "delta_ns": {k: b["time"][k] - a["time"][k] for k in TIME},
            }
        )
    # The upper bound unrealistically deletes *entire* fragmented markers.
    ceiling = {
        "numerator_ns": fragmented["span_ns"],
        "denominator_ns": total["span_ns"],
        "scope": "archived_decode_windows_only",
        "feasible_saving_known": False,
    }
    return {
        "archive": cov.PROFILE,
        "basis": {
            s: {str(n): cov.stamp(seq) for n, seq in t.items()}
            for s, t in templates.items()
        },
        "support": {s: dict(x) for s, x in support.items()},
        "all": total,
        "fragmented": fragmented,
        "seven": pairs,
        "rows": rows,
        "ceiling": ceiling,
        "slot_ids_recorded": False,
        "http_timing": False,
        "device_cause_confirmed": False,
        "transferable": False,
        "performance_evidence": False,
    }


def exposure(raw, report):
    """Fixed-work arithmetic for the measured windows. No end-to-end inference."""
    need(sha(raw) == report["archive"] == cov.PROFILE, "unexpected windows")
    prefill = decode_ns = 0
    with ZipFile(BytesIO(raw)) as z:
        for name in z.namelist():
            if name == "scope.json":
                continue
            for b in json.loads(z.read(name))["batches"]:
                need(bool(b["prompt"]) != bool(b["decode"]), "mixed phase")
                if b["prompt"]:
                    prefill += b["span_ns"]
                else:
                    decode_ns += b["span_ns"]
    need(decode_ns == report["all"]["span_ns"] and prefill > 0, "duration drift")
    total = prefill + decode_ns
    gaps = report["all"]["between_ns"]
    choices = {}
    for row in report["rows"]:
        choices.setdefault(str(row["decode"]), set()).add(tuple(row["widths"]))
    ambiguous = sorted(int(k) for k, v in choices.items() if len(v) > 1)
    return {
        "prefill_ns": prefill,
        "decode_ns": decode_ns,
        "all_marked_ns": total,
        "boundary_gaps_ns": gaps,
        "boundary_fraction_all": gaps / total,
        "boundary_fraction_decode": gaps / decode_ns,
        "fragmented_fraction_decode": report["fragmented"]["span_ns"] / decode_ns,
        "ambiguous_widths": ambiguous,
        "ambiguous_markers": sum(r["decode"] in ambiguous for r in report["rows"]),
        "phase": "archived_synchronized_markers",
        "ttft_gain": None,
        "throughput_gain": None,
        "can_remove_gaps": None,
    }
