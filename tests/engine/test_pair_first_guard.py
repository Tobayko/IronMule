"""Synthetic ordering tests for native first-pair receipts. No speed or GPU claim."""
from copy import deepcopy
from itertools import product

import pytest

from lab.portable_gpu import pair_first_guard as guard

_LONG = [149] * 4
_ONE = [31, 55, 26, 30, 55, 31, 27, 30, 31, 55, 26, 35, 30, 55, 31, 55]
_TWO = [31, 55, 26, 30, 55, 31, 27, 31, 31, 55, 26, 35, 31, 55, 31, 55]

# Each triple gives two job indices and their first KV slot. Integers
# denote singleton delivery, and None denotes an actual admission.
_PAIRS = {
    (1, 2): (394, [1, 0, None, (2, 10, 2), (3, 7, 5), (5, 8, 8), (4, 9, 12), (13, 15, 14), 6, 12, 14, 11]),
    (2, 2): (396, [1, 0, None, (2, 10, 2), (5, 7, 6), (8, 12, 8), (4, 9, 12), (13, 15, 14), 6, 3, 14, 11]),
    (0, 3): (298, [(0, 1, 0), 2, None, 3]),
    (1, 7): (404, [(0, 5, 3), (1, 4, 5), 6, 3, 2, None, (7, 12, 8), (8, 14, 10), (9, 13, 13), 10, 11, 15]),
    (2, 7): (406, [(0, 5, 3), (1, 4, 5), 6, 3, 2, None, (7, 8, 8), (12, 14, 10), (9, 13, 13), 10, 11, 15]),
    (1, 10): (342, [(3, 7, 2), (0, 5, 4), (1, 4, 7), 6, 8, 9, 2, None, (13, 15, 14), 10, 12, 14, 11]),
    (2, 10): (406, [(0, 5, 3), (7, 8, 5), (1, 4, 7), 6, 3, 9, 2, None, (12, 14, 11), (13, 15, 14), 10, 11]),
    (1, 13): (394, [(2, 10, 0), (3, 7, 3), (0, 5, 6), (1, 4, 10), 12, 8, 11, 9, 6, None, (13, 15, 14), 14]),
    (2, 13): (396, [(2, 10, 0), (0, 5, 4), (7, 8, 6), (1, 4, 10), 3, 12, 11, 9, 6, None, (13, 15, 14), 14]),
}
_FAST = {
    (1, 7): [(0, 5, 0), None, (2, 10, 2), (3, 7, 5), (8, 14, 8), (1, 4, 11), (9, 13, 13), 6, 12, 11, 15],
    (1, 10): [(3, 7, 0), None, (2, 10, 2), (0, 5, 6), (8, 14, 8), (1, 4, 11), (9, 13, 13), 6, 12, 11, 15],
    (1, 13): [(2, 10, 0), None, (3, 7, 3), (0, 5, 6), (8, 14, 8), (1, 4, 11), (9, 13, 13), 6, 12, 11, 15],
    (2, 7): [(0, 5, 0), None, (2, 10, 2), (7, 8, 6), (12, 14, 8), (1, 4, 11), (9, 13, 13), 6, 3, 11, 15],
    (2, 10): [(0, 5, 0), None, (2, 10, 2), (7, 8, 6), (12, 14, 8), (1, 4, 11), (9, 13, 13), 6, 3, 11, 15],
    (2, 13): [(2, 10, 0), None, (0, 5, 4), (7, 8, 6), (12, 14, 8), (1, 4, 11), (9, 13, 13), 6, 3, 11, 15],
}


def _wave(arm="B", seed=1, split=7, release="first"):
    lengths = [_LONG, _ONE, _TWO][seed].copy()
    n = len(lengths)
    rows, order = _PAIRS[seed, split]
    active = arm == "B" and split in (7, 10, 13)
    if active:
        if release == "first":
            rows, order = (456 if seed == 1 else 458), _FAST[seed, split]
        else:
            order = [(order[0][0], order[0][1], 0), *order[1:]]
            # The first single now runs with the leading pair already active.
            pos = next(i for i, v in enumerate(order) if isinstance(v, int))
            order.insert(pos, order.pop(order.index(None) - 1))
    route = None
    if arm == "B":
        route = {"selected": active, "first_indices": list(order[0][:2]) if active else [],
                 "first_pair_executed": active, "released": split - 2 if active else 0,
                 "joined": n - split if active and release == "first" else 0,
                 "serving_authorized": False, "performance_evidence": False}
    trace = []
    calls = 0
    for step in order:
        if step is None:
            trace.append({"kind": "join", "width": n - split, "retired": []})
        elif isinstance(step, int):
            trace.append({"kind": "first", "item": step})
        else:
            i, j, slot = step
            calls += 1
            trace.append({"kind": "pair", "items": [i, j], "slots": [slot, slot + 1], "rows": lengths[i] * 2})
            trace.extend([{"kind": "first", "item": i}, {"kind": "first", "item": j}])
    at = [k for k, event in enumerate(trace) if event["kind"] == "first"]
    trigger = at[0 if release == "first" else split - 1]
    trace.insert(trigger + 1, {"kind": "release", "width": n - split})
    return {"arm": arm, "split": split, "release": release, "lengths": lengths,
            "prompts": [f"{i:064x}" for i in range(n)], "outputs": [f"{i+100:064x}" for i in range(n)],
            "trace": trace, "route": route, "counts": {"calls": calls, "prompts": 2 * calls, "rows": rows}}


@pytest.mark.parametrize("seed,split", _PAIRS)
@pytest.mark.parametrize("order", [("A", "B", "AA"), ("B", "A", "AA")])
def test_exact_native_order_and_rows(seed, split, order):
    assert guard.validate_case([_wave(arm, seed, split) for arm in order]) is None


@pytest.mark.parametrize("seed,split", list(product((1, 2), (7, 10))))
def test_late_join_must_not_earn_a_sixth_pair(seed, split):
    waves = [_wave(arm, seed, split, "late") for arm in ("A", "B", "AA")]
    assert guard.validate_case(waves) is None
    assert waves[1]["counts"] == waves[0]["counts"] == waves[2]["counts"]
    assert waves[1]["route"]["joined"] == 0
    for field in ("counts", "route", "trace"):
        with pytest.raises(ValueError):
            guard.validate({**waves[1], field: _wave("B", seed, split)[field]})


@pytest.mark.parametrize("path,value", [
    (("split",), 7.0), (("split",), 9), (("arm",), "C"), (("release",), None),
    (("lengths", 0), 31.0), (("lengths",), [31] * 16), (("lengths",), _TWO),
    (("prompts", 3), f"{2:064x}"), (("outputs", 5), "G"*64), (("route",), None),
    (("route", "first_indices"), [5, 0]), (("route", "selected"), 1), (("route", "released"), 4),
    (("route", "joined"), 0), (("route", "first_pair_executed"), False), (("route", "serving_authorized"), True),
    (("route", "performance_evidence"), True), (("trace", 4, "width"), 8), (("trace", 1, "item"), 5),
    (("trace", 1, "item"), False), (("trace", 0, "slots"), [2, 3]), (("trace", 0, "slots"), [0, 2]),
    (("trace", 0, "items"), [8, 14]), (("trace", 5, "items"), [10, 2]), (("trace", 0, "items"), (0, 5)),
    (("trace", 0, "slots", 1), True), (("counts", "calls"), 5), (("counts", "rows"), 456.),
    (("counts", "prompts"), 11),
])
def test_bad_identity_or_native_trace_never_passes(path, value):
    wave = _wave()
    field = wave
    for part in path[:-1]:
        field = field[part]
    field[path[-1]] = value
    with pytest.raises(ValueError):
        guard.validate(wave)


@pytest.mark.parametrize("fault", [
    "wave", "wrong-position", "missing", "extra", "out-of-order", "pre-release", "rows", "hidden",
    "dup", "causality", "missing-suffix", "trailing",
])
def test_aggregate_counters_are_insufficient(fault):
    wave = _wave()
    trace = wave["trace"]
    if fault == "wave":
        wave = None
    elif fault == "wrong-position":
        wave["lengths"][0], wave["lengths"][1] = wave["lengths"][1], wave["lengths"][0]
    elif fault == "missing":
        del wave["outputs"]
    elif fault == "extra":
        wave["speedup"] = True
    elif fault == "out-of-order":
        trace[1], trace[3] = trace[3], trace[1]
    elif fault == "pre-release":
        trace[2], trace[3] = trace[3], trace[2]
    elif fault == "rows":
        trace[0]["rows"] -= 2
        trace[5]["rows"] += 2
    elif fault == "hidden":
        trace[-1]["extra"] = 0
    elif fault == "dup":
        trace[-1] = trace[-2]
    elif fault == "causality":
        trace[4], trace[5] = trace[5], trace[4]
    elif fault == "missing-suffix":
        trace.pop()
    elif fault == "trailing":
        trace.append(None)
    with pytest.raises(ValueError):
        guard.validate(wave)


def test_each_control_must_match_every_fingerprint_and_arrival_condition():
    waves = [_wave(a) for a in ("B", "A", "AA")]
    for invalid in (waves[1:], waves[::-1], [waves[0], waves[1], waves[1]], waves + [waves[2]]):
        with pytest.raises(ValueError):
            guard.validate_case(invalid)
    for index in range(3):
        for key in ("prompts", "outputs"):
            swap = deepcopy(waves)
            values = swap[index][key]
            values[0], values[5] = values[5], values[0]
            assert guard.validate(swap[index]) is None
            with pytest.raises(ValueError):
                guard.validate_case(swap)
        for replacement in (_wave(waves[index]["arm"], seed=2), _wave(waves[index]["arm"], split=10),
                            _wave(waves[index]["arm"], release="late")):
            changed = waves.copy()
            changed[index] = replacement
            with pytest.raises(ValueError):
                guard.validate_case(changed)


def test_controls_cannot_be_relabelled_even_with_the_same_number_of_pairs():
    forged = _wave("B", release="late")
    forged.update(arm="A", route=None)
    with pytest.raises(ValueError):
        guard.validate(forged)
    for split in (2, 3):
        ordinary = _wave("B", seed=int(split == 2), split=split)
        ordinary["route"]["first_pair_executed"] = True
        with pytest.raises(ValueError):
            guard.validate(ordinary)


def _retired(wave, rows):
    join = next(e for e in wave["trace"] if e["kind"] == "join")
    join["retired"] = rows


@pytest.mark.parametrize("seed,split", list(product((1, 2), (7, 10))))
@pytest.mark.parametrize("slot", [0, 1])
def test_one_stop_releases_the_lowest_slot_and_shifts_the_suffix(seed, split, slot):
    waves = [_wave(a, seed, split, "late") for a in ("B", "A", "AA")]
    candidate = waves[0]
    stopped = candidate["route"]["first_indices"][slot]
    before = deepcopy(candidate)
    # The first suffix job is a singleton. The other jobs shift by one.
    _retired(candidate, [[slot, stopped, 2]])
    for event in candidate["trace"]:
        if event["kind"] == "pair" and min(event["items"]) >= split:
            event["slots"] = [s - 1 for s in event["slots"]]
    stops = [15, stopped, 2]  # other stops are not yet eligible for slot reuse
    assert guard.validate_case(waves, early_stops=stops) is None
    with pytest.raises(ValueError):
        guard.validate_case(waves)
    with pytest.raises(ValueError):
        guard.validate(before, early_stops=stops)
    _retired(before, [[slot, stopped, 2]])
    with pytest.raises(ValueError):
        guard.validate(before, early_stops=stops)


@pytest.mark.parametrize("seed", [1, 2])
def test_both_slots_reused_cannot_claim_pairs_across_a_gap(seed):
    waves = [_wave(a, seed, 7, "late") for a in ("A", "B", "AA")]
    candidate = waves[1]
    _retired(candidate, [[0, 0, 2], [1, 5, 2]])
    stops = (5, 0)
    with pytest.raises(ValueError):
        guard.validate_case(waves, early_stops=stops)
    # Suffix slots start 0,1,7,8,... . The job in slot 1 loses its
    # previous partner. Jobs in slots 7 and 8 form the next pair.
    trace = candidate["trace"]
    del trace[next(i for i, e in enumerate(trace) if e["kind"] == "join") + 1:]
    pairs = [(8, 14, 8), (9, 13, 11)] if seed == 1 else [(8, 12, 7), (9, 13, 11)]
    for i, j, slot in pairs:
        trace.extend([{"kind": "pair", "items": [i, j], "slots": [slot, slot + 1],
                       "rows": 2 * candidate["lengths"][i]},
                      {"kind": "first", "item": i}, {"kind": "first", "item": j}])
    for item in (10, 7, 12 if seed == 1 else 14, 11, 15):
        trace.append({"kind": "first", "item": item})
    candidate["counts"] = {"calls": 4, "prompts": 8, "rows": 344}
    assert guard.validate_case(waves, early_stops=stops) is None
    _retired(candidate, [[1, 5, 2], [0, 0, 2]])
    with pytest.raises(ValueError):
        guard.validate_case(waves, early_stops=stops)


@pytest.mark.parametrize("invalid", [(0, 0), (False,), (-1,), [16], [1.0], None, {1}, "0"])
def test_invalid_stop_evidence_is_never_an_empty_list(invalid):
    with pytest.raises(ValueError):
        guard.validate(_wave(), early_stops=invalid)


@pytest.mark.parametrize("arm,release", [("A", "first"), ("A", "late"), ("B", "first"), ("AA", "late")])
def test_two_token_outputs_cannot_retire_before_a_second_decode(arm, release):
    wave = _wave(arm, release=release)
    assert guard.validate(wave, early_stops=(0, 5)) is None
    _retired(wave, [[0, 0, 2]])
    with pytest.raises(ValueError):
        guard.validate(wave, early_stops=(0, 5))


@pytest.mark.parametrize("release", ["first", "late"])
def test_release_is_distinct_from_admission_and_has_one_exact_trigger(release):
    trace = (wave := _wave("B", release=release))["trace"]
    at = next(i for i, e in enumerate(trace) if e["kind"] == "release")
    for pos in (at - 1, at + 1):
        changed = deepcopy(trace)
        changed[pos], changed[at] = changed[at], changed[pos]
        with pytest.raises(ValueError):
            guard.validate({**wave, "trace": changed})
    trace[at]["width"] -= 1
    with pytest.raises(ValueError):
        guard.validate(wave)
    del trace[at]
    with pytest.raises(ValueError):
        guard.validate(wave)

@pytest.mark.parametrize("arm,release", [("B", "late"), ("A", "first"), ("AA", "late"), ("B", "first")])
def test_singleton_swaps_cannot_hide_behind_unchanged_native_totals(arm, release):
    wave = _wave(arm, 1, 7, release)
    guard.validate(wave)
    trace = wave["trace"]
    start = next(i for i, event in enumerate(trace) if event["kind"] == "join")
    trace[-2], trace[-1] = trace[-1], trace[-2]
    with pytest.raises(ValueError, match="first token"):
        guard.validate(wave)
    if release == "late":
        trace[-2], trace[-1] = trace[-1], trace[-2]
        trace[start-4], trace[start-3] = trace[start-3], trace[start-4]
        with pytest.raises(ValueError, match="first token"):
            guard.validate(wave)
