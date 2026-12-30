"""Bounded input to the cold CPU transfer diagnostic.

A file is evidence *for replay*. An independent worker audit must bind the
actual device, program, prompts and numerical checks upstream. An external
import cannot establish those facts or authorize execution.
"""

from __future__ import annotations

import json
from itertools import pairwise

from ._experience_store import encode, sha
from .trial_evidence import LIMIT, ORDERS
from .trial_history import digest, integer, require

FORMAT = "cold-engine-exposure-v1"
FAMILIES = ("initial", "dense", "sparse", "parent")
CONTROLS = ("off", "dense", "sparse", "shadow", "both", "sham")
SPLITS = ("selection", "holdout")
IDENTITIES = (
    "hardware",
    "model",
    "binary",
    "predecessor",
    "program",
    "plan",
    "verification",
    "observations",
)
MAX_CLOCK = 2**63 - 1
# Six physical observations. Tuples on the right normalize (A, B, AA).
TRIPLETS = ((0, 1, 2), (4, 3, 5))


def _keys(x, keys):
    require(type(x) is dict and set(x) == set(keys))


def _vec(x, n, lo=1, hi=MAX_CLOCK):
    require(type(x) is list and len(x) == n and all(integer(v, lo, hi) for v in x))


def _exposure(row, lengths):
    """Validate a partition of prefill and *when* the work becomes available."""
    first = row["first"]
    prefill = cpu = initial = preceding = 0
    delivered = set()
    layout = []
    for segment in row["prefills"]:
        _keys(segment, ("begin", "end", "slots", "saved", "wall", "cpu"))
        left = segment["begin"]
        right = segment["end"]
        slots = segment["slots"]
        n = len(lengths)
        require(
            integer(left, preceding + 1, row["wall"] - 1)
            and integer(right, left + 1, row["wall"])
        )
        require(type(slots) is list and len(slots) in (1, 2))
        _vec(slots, len(slots), 0, n - 1)
        require(
            len(set(slots)) == len(slots)
            and not delivered.intersection(slots)
            and len({lengths[v] for v in slots}) == 1
            and min(first[v] for v in slots) >= right
        )
        preceding = max(first[v] for v in slots)
        delivered.update(slots)
        width = sum(lengths[s] for s in slots)
        # One or more distinct rows per request, and the same six-row tile for each worker.
        require(width <= 320 and integer(segment["saved"], 0, (width + 5) // 6 - 1))
        # The parent grouped path cannot execute above 128 rows. Both
        # ledgers must record exactly zero there, and positive work below.
        for clock in ("wall", "cpu"):
            values = segment[clock]
            _vec(values, len(FAMILIES), 0)
            require(all(v > 0 for v in values[:-1]))
            require((values[-1] > 0) == (width <= 128))
        require(sum(segment["wall"]) < right - left)
        prefill += right - left
        cpu += sum(segment["cpu"])
        initial += segment["wall"][0]
        layout.append((tuple(slots), segment["saved"]))
    require(
        len(delivered) == len(lengths)
        and prefill == row["prefill"]
        and initial == row["initial"]
        and cpu <= row["cpu"]
    )
    return tuple(layout)


def _wave(row, arm, lengths, previous):
    _keys(
        row,
        (
            "arm",
            "start",
            "span",
            "wall",
            "cpu",
            "prefill",
            "first",
            "finish",
            "initial",
            "prefills",
        ),
    )
    require(row["arm"] == arm)
    require(
        all(
            integer(row[k], 1, MAX_CLOCK)
            for k in ("start", "span", "wall", "cpu", "prefill")
        )
    )
    end = row["start"] + row["span"]
    require(
        previous < row["start"]
        and end <= MAX_CLOCK
        and row["span"] > row["wall"] > row["prefill"]
    )
    for key in ("first", "finish"):
        _vec(row[key], len(lengths), 1, row["wall"])
    require(row["prefill"] < max(row["first"]) < min(row["finish"]))
    require(
        integer(row["initial"], 1, row["prefill"] - 1)
        if arm not in ("off", "sparse")
        else integer(row["initial"], 0, 0)
    )
    require(type(row["prefills"]) is list)
    if arm == "bundle":
        require(0 < len(row["prefills"]) <= len(lengths))
        return end, _exposure(row, lengths)
    require(not row["prefills"])
    return end, None


def _task(task, spans):
    _keys(task, ("split", "sample", "lengths", "blocks"))
    require(digest(task["sample"]) and task["split"] in SPLITS)
    lengths = task["lengths"]
    require(type(lengths) is list and 1 <= len(lengths) <= 16)
    _vec(lengths, len(lengths), 2, 320)
    blocks = task["blocks"]
    require(type(blocks) is list and len(blocks) == 3 * len(CONTROLS))
    seen = set()
    positions = set()
    layouts = set()
    previous = 0
    for j, block in enumerate(blocks):
        _keys(block, ("control", "cycle", "slot", "runs"))
        cycle, slot = divmod(j, len(CONTROLS))
        base = block["control"]
        require(
            integer(block["cycle"], cycle, cycle)
            and integer(block["slot"], slot, slot)
            and type(base) is str
            and base in CONTROLS
        )
        seen.add((cycle, base))
        positions.add((slot, base))
        require(type(block["runs"]) is list and len(block["runs"]) == 6)
        order = (base, "bundle", base, "bundle", base, base)
        for row, arm in zip(block["runs"], order, strict=True):
            previous, layout = _wave(row, arm, lengths, previous)
            spans.append((row["start"], previous, cycle))
            if layout is not None:
                layouts.add(layout)
    require(len(seen) == len(positions) == len(blocks) and len(layouts) == 1)


def decode(payload, expected):
    """Read one canonical, bounded archive. No pickles, paths or executable code."""
    require(
        type(payload) is bytes
        and 0 < len(payload) <= LIMIT
        and digest(expected)
        and sha(payload) == expected
    )
    try:
        data = json.loads(payload)
        require(encode(data) + b"\n" == payload)
        _keys(data, ("schema", "identity", "tasks", "orders", "families", "controls"))
        require(
            data["schema"] == FORMAT
            and data["orders"] == list(ORDERS)
            and data["families"] == list(FAMILIES)
            and data["controls"] == list(CONTROLS)
        )
        identity = data["identity"]
        _keys(identity, IDENTITIES)
        require(
            all(digest(v) for v in identity.values())
            and len(set(identity.values())) == len(identity)
        )
        tasks = data["tasks"]
        require(type(tasks) is list and 2 <= len(tasks) <= 64)
        spans = []
        for task in tasks:
            _task(task, spans)
        require(
            {t["split"] for t in tasks} == set(SPLITS)
            and len({t["sample"] for t in tasks}) == len(tasks)
        )
        spans.sort()
        require(all(a[1] < b[0] and a[2] <= b[2] for a, b in pairwise(spans)))
        return data
    except (TypeError, KeyError, IndexError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid CPU engine evidence") from exc
