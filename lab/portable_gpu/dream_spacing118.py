"""Read-only V77 CUPTI accounting for the archived 110-row, two-logit prompts."""

from collections import Counter
from io import BytesIO
from itertools import pairwise
from statistics import median
from zipfile import ZipFile

from ironmule._experience_store import sha

from . import dream_carry109_gpu as device
from .dream_match import need

CAPTURE = device.gpu.capture.CAPTURE
SEEDS = (44021, 44117)
WAVES = ("mixed16", "7+9", "2+14")
GRIDS = {84: 110, 32: 137, 8: 60}
DENSE = tuple(f"q8_grid_{x}" for x in GRIDS)
CATEGORIES = ("q4", "q5", *DENSE, "fixup", "convert", "other", "overlap", "uncovered")


def label(symbol):
    name, grid, block = symbol
    if name.startswith(("quantize_q8_1(", "void quantize_mmq_q8_1<")):
        return "convert"
    if not name.startswith(("void mul_mat_q<", "void mul_mat_q_stream_k_fixup<")):
        return "other"
    for family, (match, shape) in device.SPECIALIZATIONS.items():
        if name.startswith(match):
            need(grid == shape and block == [32, 8, 1], "foreign MMQ shape")
            return family[:2]
    size = grid[0]
    need(size in GRIDS, "unknown grid")
    tile = "128, true" if size == 8 else "112, false"
    args = f"<(ggml_type)8, {tile}, (ggml_prec)30"
    if name.startswith("void mul_mat_q_stream_k_fixup" + args + ">("):
        need(grid == [size, 4, 1] and block == [32, 4, 1], "fixup grid")
        return "fixup"
    need(
        name.startswith("void mul_mat_q" + args + ", false, false>(")
        and grid == [size, 1, 1]
        and block == [32, 8, 1],
        "unknown MMQ",
    )
    return f"q8_grid_{size}"


def split(span, events):
    """Sweep half-open spans once, cutting at each start and end of Q4_K MMQ.

    Overlap of any two events, including two with the same label, is its
    own category. These interior windows have no presumed tensor mapping.
    """
    need(type(span) is int and span > 0, "invalid span")
    edges = []
    cuts = [0]
    last = -1
    for start, length, kind in events:
        need(
            type(start) is int
            and type(length) is int
            and 0 <= start < span
            and last <= start
            and 0 < length <= span - start
            and kind in CATEGORIES[:-2],
            "invalid event",
        )
        last = start
        stop = start + length
        if kind == "q4":
            need(cuts[-1] <= start, "overlapping anchors")
            cuts.extend((start, stop))
        edges.extend(((start, 1, kind), (stop, -1, kind)))
    need(len(cuts) > 1, "no anchor")
    cuts.append(span)
    edges.sort()
    active = Counter()
    offset = 0
    pieces = []
    for begin, end in pairwise(cuts):
        piece = Counter(dict.fromkeys(CATEGORIES, 0))
        cursor = begin

        def add(duration, bucket=piece):
            if duration:
                kind = (
                    "uncovered"
                    if not active
                    else next(iter(active))
                    if active.total() == 1
                    else "overlap"
                )
                bucket[kind] += duration

        while offset < len(edges) and edges[offset][0] <= end:
            at, delta, kind = edges[offset]
            add(at - cursor)
            active[kind] += delta
            need(active[kind] >= 0, "unpaired event")
            if not active[kind]:
                del active[kind]
            cursor = at
            offset += 1
        add(end - cursor)
        need(piece.total() == end - begin and min(piece.values()) >= 0, "clock overlap")
        pieces.append(piece)
    need(
        not active and offset == len(edges) and sum(x.total() for x in pieces) == span,
        "incomplete marker",
    )
    return pieces


def report_marker(batch, symbols):
    old = device.marker(batch, symbols)
    events = [
        (start, length, label(symbols[index]))
        for start, length, index in batch["events"]
    ]
    counts = Counter(x[2] for x in events)
    need(
        len(events) == 2241
        and counts["q4"] == counts["q5"] == 39
        and counts["fixup"] == sum(GRIDS.values())
        and all(counts[f"q8_grid_{k}"] == v for k, v in GRIDS.items()),
        "incomplete device trace",
    )
    for j, (_, _, kind) in enumerate(events):
        if kind == "fixup":
            need(
                j > 0
                and events[j - 1][2] in DENSE
                and symbols[batch["events"][j - 1][2]][1][0]
                == symbols[batch["events"][j][2]][1][0],
                "unpaired fixup",
            )
    pieces = split(batch["span_ns"], events)
    total = Counter()
    gaps = pieces[2:-1:2]
    anchors = pieces[1:-1:2]
    for piece in pieces:
        total.update(piece)
    need(
        len(gaps) == 38
        and len(anchors) == 39
        and all(t.total() == t["q4"] for t in anchors)
        and total["q4"] == old["q4_ns"]
        and total["q5"] == old["q5_ns"]
        and total["uncovered"] == old["uncovered_ns"]
        and total["overlap"] == old["cross_family_ns"] == 0,
        "changed V109 marker",
    )
    inner = Counter()
    for gap in gaps:
        need(gap["q4"] == 0 and gap["q5"] > 0, "missing interior projection")
        inner.update(gap)
    need(pieces[-1]["q5"] > 0 and pieces[0]["q5"] == 0, "missing suffix")
    return {
        "span_ns": total.total(),
        "total_ns": dict(total),
        "prefix_ns": dict(pieces[0]),
        "q4_anchors_ns": [p.total() for p in anchors],
        "suffix_ns": dict(pieces[-1]),
        "gaps_ns": [dict(p) for p in gaps],
        "interior_ns": dict(inner),
        "dense_ns": sum(inner[k] for k in DENSE),
        "q5_ns": inner["q5"],
        "gap_count": len(gaps),
        "event_count": len(events),
    }


def summarize(rows):
    need(rows, "empty device group")
    span = sum(r["span_ns"] for r in rows)
    interior = Counter()
    for row in rows:
        interior.update(row["interior_ns"])
    dense = sum(interior[k] for k in DENSE)
    q5 = interior["q5"]
    return {
        "markers": len(rows),
        "gaps": sum(r["gap_count"] for r in rows),
        "marker_ns": span,
        "within_ns": interior.total(),
        "dense_ns": dense,
        "q5_ns": q5,
        "dense_above_q5": sum(r["dense_ns"] > r["q5_ns"] for r in rows),
        "dense_median_share": median(
            r["dense_ns"] / sum(r["interior_ns"].values()) for r in rows
        ),
        "q5_median_share": median(
            r["q5_ns"] / sum(r["interior_ns"].values()) for r in rows
        ),
        "if_dense_twice_as_fast": dense / (2 * span),
        "if_q5_twice_as_fast": q5 / (2 * span),
        "breakdown_ns": dict(interior),
    }


def audit(raw):
    need(sha(raw) == CAPTURE, "wrong CUPTI archive")
    rows = []
    with ZipFile(BytesIO(raw)) as z:
        need(len(set(z.namelist())) == len(z.namelist()), "duplicate capture")
        for seed in SEEDS:
            for wave in WAVES:
                data = device.gpu.history._json(z.read(f"{seed}-{wave}.json"))
                selected = [
                    (i, b) for i, b in enumerate(data["batches"]) if b["prompt"] == 110
                ]
                need(len(selected) == 2, "missing paired marker")
                for i, b in selected:
                    rows.append(
                        {
                            "seed": seed,
                            "wave": wave,
                            "ordinal": i,
                            **report_marker(b, data["symbols"]),
                        }
                    )
    groups = {
        str(seed): summarize([r for r in rows if r["seed"] == seed]) for seed in SEEDS
    }
    by_wave = {w: summarize([r for r in rows if r["wave"] == w]) for w in WAVES}
    return {
        "source": CAPTURE,
        "hardware": "RTX A6000",
        "version": 77,
        "rows": rows,
        "groups": groups,
        "waves": by_wave,
        "all": summarize(rows),
        "matched_tensor": False,
        "service_transfer": None,
        "cause_confirmed": False,
        "next": "pause",
        **device.parent.p.plan.DENY,
    }
