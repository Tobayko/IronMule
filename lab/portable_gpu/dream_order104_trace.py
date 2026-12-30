"""Replay each V104 native invocation against the original request slots."""

from ironmule._experience_store import DIGEST

from .dream_order104_panel import ARMS, LENGTHS, SLOTS

_EARLY = [[2, 3], [4, 5], [7, 8], [1], [6], [9], [0]]
_LATE = [[14, 15], [10], [11], [12], [13]]
_DECODE = [list(range(10))] + [list(range(16))] * 10 + [list(range(10, 16))]


def _need(ok, reason):
    if not ok:
        raise ValueError(f"V104 trace mismatch ({reason})")


def _fields(obj, names):
    _need(type(obj) is dict and obj.keys() == set(names.split()), "schema")


def _items(seq, size):
    _need(type(seq) is list and len(seq) == size, "list length")
    return seq


def _digest(value):
    _need(type(value) is str and DIGEST.fullmatch(value), "digest")
    return value


def _integer(value):
    _need(type(value) is int, "integer")
    return value


def _jobs(row):
    release, end = _integer(row["release"]), _integer(row["end"])
    _need(0 < release < end < 120_000_000_000, "wave interval")
    _need(_items(row["reasons"], 16) == ["length"] * 16, "termination")
    sequences = []
    for j, job in enumerate(_items(row["jobs"], 16)):
        first, finish, tokens, length = _items(job, 4)
        _need(_integer(length) == LENGTHS[j], "job length")
        _need(0 < _integer(first) < _integer(finish) < end, "job interval")
        _need(first < release < finish if j < 10 else release < first, "arrival")
        sequences.append([_digest(t) for t in _items(tokens, 12)])
    return sequences


def _calls(row, inputs):
    # The first decode tick serves only early requests. Late jobs have just
    # emitted their first token and require a final tick of their own.
    late = _LATE if row["arm"] == "A" else _LATE[1:] + _LATE[:1]
    expected = _EARLY + late + _DECODE
    depth = [0] * 16
    previous = 0
    intervals = []
    for i, (call, slots) in enumerate(
        zip(_items(row["calls"], len(expected)), expected, strict=True)
    ):
        _fields(call, "start stop kind slots inputs out")
        start, stop = _integer(call["start"]), _integer(call["stop"])
        if i == len(_EARLY):
            _need(previous < row["release"] < start, "admission")
        _need(previous < start < stop < row["end"], "call interval")
        intervals.append((start, stop))
        previous = stop
        prefill = i < len(_EARLY) + len(late)
        _need(call["kind"] == ("P" if prefill else "D"), "stage")
        size = len(slots)
        actual = [_integer(s) for s in _items(call["slots"], size)]
        _need(actual == slots, "slot order")
        for slot, parts, output in zip(
            slots, _items(call["inputs"], size), _items(call["out"], size), strict=True
        ):
            j = SLOTS[slot]
            first, finish, tokens, length = row["jobs"][j]
            n = depth[slot]
            _need((n == 0) == prefill and n < 12, "token count")
            count, offset, digest = _items(parts, 3)
            source = (
                (length, 0, inputs[j]["prompt"])
                if prefill
                else (1, length + n - 1, tokens[n - 1])
            )
            _need(
                (_integer(count), _integer(offset), _digest(digest)) == source, "input"
            )
            _need(_digest(output) == tokens[n], "output")
            depth[slot] += 1
            if prefill or depth[slot] == 12:
                observed = first if prefill else finish
                _need(previous < observed < row["end"], "emission")
                previous = observed
    _need(depth == [12] * 16, "incomplete decode")
    return tuple(intervals)


def validate(rows, inputs):
    """Raise ValueError on an incomplete, altered or replayed wave."""
    prompts = set()
    for j, entry in enumerate(_items(inputs, 16)):
        _fields(entry, "length prompt")
        _need(_integer(entry["length"]) == LENGTHS[j], "prompt length")
        prompts.add(_digest(entry["prompt"]))
    _need(len(prompts) == 16, "duplicate prompt")
    seen = set()
    reference = None
    for i, row in enumerate(_items(rows, len(ARMS))):
        _fields(row, "i arm release end jobs reasons ordered calls")
        _need(_integer(row["i"]) == i and row["arm"] == ARMS[i], "arm")
        _need(_integer(row["ordered"]) == int(ARMS[i] == "B"), "dispatch")
        sequences = _jobs(row)
        if reference is None:
            reference = sequences
        _need(sequences == reference, "changed continuation")
        times = _calls(row, inputs)
        _need(times not in seen, "duplicate call timings")
        seen.add(times)
