"""Decode grouping diagnostics, restricted to the cold, non-speculative V77 layout.

Admission and completion order predict membership. Do not select slot IDs
by kernel count, time or expert assignments. No use in serving or training.
"""

import json
import struct
from collections import Counter
from io import BytesIO
from itertools import groupby
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_coverage134 as cov
from .dream_match import need

SOURCE = "e3800e8c761b715e345b4277585dff5d17b603f7607f51ef556b429460e4764a"
PARTIAL = "void im_compact_partial<256, 64>(float const*, int, unsigned long long*)"
FINISH = "im_compact_finish(unsigned long long const*, int, int*)"
FIRST = {"copy2": 2, "copy4": 4, "tail2": 2, "mixed16": 16, "7+9": 7, "2+14": 2}


def groups(slots):
    """Consecutive IDs only. One output token per ID, with no padding."""
    need(
        0 < len(slots) <= 16
        and all(type(i) is int and 0 <= i < 16 for i in slots)
        and list(slots) == sorted(set(slots)),
        "invalid live IDs",
    )
    return [
        sum(1 for _ in run)
        for _, run in groupby(enumerate(slots), lambda item: item[1] - item[0])
    ]


def masks(data):
    """Independent check of all 16-slot subsets with and without sequential splitting."""
    need(type(data) is bytes and len(data) == 65535 * 4, "incomplete mask table")
    changed = 0
    for mask, (native, control) in enumerate(struct.iter_unpack("<HH", data), 1):
        need(
            native == (mask & ~(mask << 1)) and control == (mask & -mask),
            "wrong native boundary",
        )
        changed += native != control
    return {
        "masks": 65535,
        "changed": changed,
        "unchanged": 65535 - changed,
        "digest": sha(data),
    }


def reconstruct(lengths, counts, first, limit):
    """Post-hoc reconstruction. Response lengths are not known to a live planner."""
    n = len(lengths)
    need(
        type(first) is int
        and type(limit) is int
        and 1 <= first <= n <= 16
        and len(counts) == n
        and 1 <= limit <= 8
        and all(type(v) is int and v > 0 for v in [*lengths, *counts]),
        "admission shape",
    )
    # V77 admits the entire suffix after the first token of the initial wave.
    # No ID may have been freed when that suffix is assigned.
    need(first == n or min(counts[:first]) >= 2, "ambiguous reuse")
    queue = sorted(range(first), key=lengths.__getitem__) + sorted(
        range(first, n), key=lengths.__getitem__
    )
    history = []
    for step in range(1, limit + 1):
        live = []
        for slot, job in enumerate(queue):
            age = step - int(slot >= first)
            if 1 <= age < counts[job]:
                live.append(slot)
        if not live:
            break
        history.append({"step": step, "live": live, "widths": groups(live)})
    return history


def prediction(label, ref):
    case = label.split("-", 1)[1]
    need(
        case in FIRST and len(ref["lengths"]) == (16 if "+" in case else FIRST[case]),
        "unknown wave",
    )
    need(
        all(
            r["correct"] is True and r["reason"] in ("eos", "length")
            for r in ref["reference"]
        ),
        "reference failure",
    )
    result = reconstruct(
        ref["lengths"],
        [r["tokens"] for r in ref["reference"]],
        FIRST[case],
        cov.trace.kernel.DECODE_STEPS,
    )
    expected = [s["decode"] for s in cov.trace.calls(ref) if s["decode"]]
    need([len(r["live"]) for r in result] == expected, "unexplained row count")
    return result


def segment(symbols, width):
    """A complete AM1 output reduction marks one segment in this build.

    Only valid for decode, where every row requests one logit. The reduction
    grid, not a heuristic based on the number of kernels, gives its width.
    """
    need(type(width) is int and 1 <= width <= 16, "decode width")
    widths = []
    last = 0
    checked = []
    for index, (name, grid, block) in enumerate(symbols):
        if "im_compact_" not in name:
            continue
        if name == PARTIAL:
            need(
                index + 1 < len(symbols) and symbols[index + 1][0] == FINISH,
                "incomplete reduction",
            )
            continue
        need(
            name == FINISH and index > last and symbols[index - 1][0] == PARTIAL,
            "missing partial",
        )
        n = grid[0]
        need(
            type(n) is int
            and 1 <= n <= width
            and encode(symbols[index - 1 : index + 1])
            == encode(
                [[PARTIAL, [64, n, 1], [256, 1, 1]], [FINISH, [n, 1, 1], [32, 1, 1]]]
            ),
            "mismatched output grids",
        )
        widths.append(n)
        checked.append((n, last, index + 1))
        last = index + 1
    need(sum(widths) == width and last == len(symbols), "incomplete segment coverage")
    return checked


def partition(events, span):
    """Half-open intervals. Never sum simultaneous kernels twice."""
    need(type(span) is int and span > 0 and events, "empty marker")
    edges = Counter()
    before = 0
    for left, ns, _ in events:
        need(
            type(left) is int
            and type(ns) is int
            and before <= left
            and 0 < ns <= span - left,
            "bad kernel clock",
        )
        before = left
        edges[left] += 1
        edges[left + ns] -= 1
    bins = [0, 0, 0]
    depth = last = 0
    for at, change in sorted(edges.items()):
        bins[min(2, depth)] += at - last
        depth += change
        last = at
    bins[0] += span - last
    need(depth == 0 and sum(bins) == span, "invalid partition")
    return dict(
        zip(("uncovered_ns", "single_ns", "overlap_ns"), bins, strict=True),
        span_ns=span,
    )


def panels(raw, reference):
    need(type(raw) is bytes and sha(raw) == cov.PROFILE, "unexpected profile")
    waves = cov.routes._reference(reference)["waves"]
    with ZipFile(BytesIO(raw)) as archive:
        need(
            set(archive.namelist()) == {"scope.json", *(k + ".json" for k in waves)},
            "incomplete archive",
        )
        scope = json.loads(archive.read("scope.json"))
        need(
            scope["source"] == SOURCE
            and scope["serving_authorized"] is False
            and scope["model"] == cov.routes.paired_watch.MODEL_SHA256,
            "unexpected profile source",
        )
        for label, ref in sorted(waves.items()):
            # Construct the partitions before reading this wave's kernel activity.
            predicted = iter(prediction(label, ref))
            wave = json.loads(archive.read(label + ".json"))
            need(
                wave["profiled"] == wave["reference"] == ref["reference"]
                and all(
                    wave[k] == ref[k]
                    for k in ("full_shapes", "prompt_sha256", "lengths")
                )
                and wave["outside"] == {"count": 0, "duration_ns": 0},
                "different native capture",
            )
            symbols = wave["symbols"]
            hashed = [sha(encode(s)) for s in symbols]
            for i, (shape, batch) in enumerate(
                zip(cov.trace.calls(ref), wave["batches"], strict=True)
            ):
                need(all(batch[k] == v for k, v in shape.items()), "changed shape")
                if not shape["decode"]:
                    continue
                need(
                    not shape["prompt"] and shape["logits"] == shape["decode"],
                    "unsupported decode",
                )
                inferred = next(predicted)
                seq = [idx for _, _, idx in batch["events"]]
                signatures = [hashed[idx] for idx in seq]
                parts = segment([symbols[idx] for idx in seq], shape["decode"])
                need(
                    inferred["widths"] == [n for n, _, _ in parts],
                    "different native grouping",
                )
                yield label, i, inferred, parts, signatures, batch
            need(next(predicted, None) is None, "missing marker")
