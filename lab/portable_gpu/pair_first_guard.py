"""Reconstruct the native calls of the fixed pair-first worker experiments.

The caller supplies decoded, authenticated observations from the isolated worker.
This module checks scheduling and matching outputs only. It cannot certify speed
or authorize serving. It has no dependency on the scheduler or engine.
"""
from re import compile as pattern

_MIXED = ([31, 55, 26, 30, 55, 31, 27, 30, 31, 55, 26, 35, 30, 55, 31, 55],
          [31, 55, 26, 30, 55, 31, 27, 31, 31, 55, 26, 35, 31, 55, 31, 55])
_FIELDS = {"arm", "split", "release", "lengths", "prompts", "outputs", "trace", "counts", "route"}
_DIGEST = pattern("[a-f0-9]{64}")


def _require(ok, reason):
    if not ok:
        raise ValueError(f"invalid pair-first evidence: {reason}")


def _same(got, expected):
    """JSON shapes and values. In particular neither booleans nor floats are counts."""
    if type(got) is not type(expected):
        return False
    if type(expected) is dict:
        return got.keys() == expected.keys() and all(_same(got[k], v) for k, v in expected.items())
    if type(expected) is list:
        return len(got) == len(expected) and all(_same(a, b) for a, b in zip(got, expected, strict=True))
    return got == expected


def _stages(wave, lengths):
    split = wave["split"]
    early = list(range(split))
    suffix = list(range(split, len(lengths)))
    # These are the only three eligible prefixes on the pinned workload.
    # A and AA always take the original admission, even on a late release.
    first = []
    route = None
    if wave["arm"] == "B":
        if split in (7, 10, 13):
            sizes = lengths[:split]
            shortest = min(n for n in sizes if sizes.count(n) >= 2)
            first = [i for i in early if lengths[i] == shortest][:2]
        route = {"selected": bool(first), "first_indices": first, "first_pair_executed": bool(first),
                 "released": split - 2 if first else 0,
                 "joined": len(suffix) if first and wave["release"] == "first" else 0,
                 "performance_evidence": False, "serving_authorized": False}
    _require(_same(wave["route"], route), "assignment or activation")
    if not first:
        return [early], suffix
    rest = [item for item in early if item not in first]
    if wave["release"] == "late":
        return [first, rest], suffix
    return [first], rest + suffix


def _groups(stage, lengths, free):
    """Use the lowest free slots, including verified, previously retired streams."""
    order = sorted(stage, key=lengths.__getitem__)
    slots = sorted(free)[:len(order)]
    _require(len(slots) == len(order), "missing slots")
    free.difference_update(slots)
    pairs, singles = [], []
    pos = 0
    while pos < len(order):
        size = lengths[order[pos]]
        if (pos + 1 < len(order) and lengths[order[pos + 1]] == size
                and slots[pos + 1] == slots[pos] + 1):
            pairs.append({"kind": "pair", "items": order[pos:pos + 2],
                          "slots": slots[pos:pos + 2], "rows": size * 2})
            pos += 2
        else:
            singles.append(order[pos])
            pos += 1
    return pairs, singles


def validate(wave, *, early_stops=()):
    """Require the exact native membership, row counts, slot order and observed join."""
    _require(type(wave) is dict and wave.keys() == _FIELDS, "wave fields")
    arm, split, release = wave["arm"], wave["split"], wave["release"]
    _require(type(arm) is str and arm in ("A", "B", "AA"), "unknown arm")
    _require(type(split) is int and split in (2, 3, 7, 10, 13), "unknown split")
    _require(type(release) is str and (release == "first" or release == "late" and split in (7, 10)),
             "release trigger")
    lengths = wave["lengths"]
    workloads = ([149] * 4,) if split == 3 else _MIXED
    _require(any(_same(lengths, known) for known in workloads), "workload")
    width = len(lengths)
    for field in ("prompts", "outputs"):
        values = wave[field]
        _require(type(values) is list and len(values) == width
                 and all(type(v) is str and _DIGEST.fullmatch(v) for v in values), field)
    _require(len(set(wave["prompts"])) == width, "duplicate prompt")

    # The caller binds two-token stops to the full output of the controls.
    # The receipt itself is never authority to reclaim another stream.
    _require(type(early_stops) in (tuple, list) and len(early_stops) <= width
             and all(type(i) is int and 0 <= i < width for i in early_stops)
             and len(set(early_stops)) == len(early_stops), "two-token stops")
    pre, post = _stages(wave, lengths)
    trace = wave["trace"]
    _require(type(trace) is list and width + 2 <= len(trace) <= width + 2 + width // 2, "trace size")
    events = iter(trace)
    calls = rows = delivered = 0
    free = set(range(16))

    def delivery(allowed):
        nonlocal delivered
        event = next(events, None)
        _require(type(event) is dict and event.keys() == {"kind", "item"}
                 and type(event["kind"]) is str and event["kind"] == "first"
                 and type(event["item"]) is int and event["item"] in allowed, "first token")
        delivered += 1
        if delivered == (1 if release == "first" else split):
            _require(_same(next(events, None), {"kind": "release", "width": width - split}), "suffix release")
        return event["item"]

    for index, stage in enumerate([*pre, post]):
        if index == len(pre):
            retired = []
            if len(pre) == 2:
                # Only the delayed B probe has already decoded a second token
                # on the initial pair at this admission boundary.
                retired = [[slot, i, 2] for slot, i in enumerate(pre[0]) if i in early_stops]
            join = {"kind": "join", "width": width - split, "retired": retired}
            _require(_same(next(events, None), join), "join boundary or retirement")
            free.update(slot for slot, _, _ in retired)
        pairs, singles = _groups(stage, lengths, free)
        for expected in pairs:
            _require(_same(next(events, None), expected), "native call")
            for item in expected["items"]:
                delivery((item,))
            calls += 1
            rows += expected["rows"]
        # In a cold first admission, the engine buffers the first singleton
        # for the final native call. Later admissions already have decode rows
        # from live jobs, so every singleton is delivered in sorted order.
        if index == 0 and singles:
            singles.append(singles.pop(0))
        for item in singles:
            delivery((item,))
    _require(len(trace) == width + calls + 2, "extra events")
    _require(_same(wave["counts"], {"calls": calls, "prompts": 2 * calls, "rows": rows}), "native counters")


def validate_case(waves, *, early_stops=()):
    """Check one complete order against both local controls, request by request."""
    _require(type(waves) is list and len(waves) == 3, "three arms required")
    for wave in waves:
        validate(wave, early_stops=early_stops)
    _require([w["arm"] for w in waves] in (["A", "B", "AA"], ["B", "A", "AA"]), "arm order")
    for key in ("split", "release", "lengths", "prompts", "outputs"):
        _require(all(_same(w[key], waves[0][key]) for w in waves[1:]), f"unmatched {key}")
