"""Reconcile both orders of the isolated hybrid cache counterexperiments."""

import itertools

from ironmule._experience_store import sha

from . import dream_cache145 as cache
from .dream_match import need


def removals(reader):
    """Same surviving positions after the two sequences of calls."""
    reader.expect(0xC146)
    cases = []
    for order, slot, index in itertools.product(range(2), (0, 1, 7, 15), range(2)):
        early = order ^ index
        need(reader.take(2) == (slot, early), "changed removal order")
        values = reader.take(8)
        need(values[::2] == (2, 3, 4, 5), "changed logical prefix")
        cells = values[1::2]
        after = reader.take(3)
        need(
            cells == ((2, 3, 0, 1) if early else (2, 3, 4, 5))
            and after == ((4, 5, 6) if early else (0, 1, 6)),
            "unexplained reuse",
        )
        cases.append(
            {
                "id": slot,
                "early": bool(early),
                "surviving": list(cells),
                "next": list(after),
            }
        )
    return cases


def contrast(reader, failed):
    """Retain every arm. No selection by effect direction or padding."""
    reader.expect(0xCA46 if failed else 0xC147)
    trials = []
    ids = (0, 1, 7, 12) if failed else (0, 1, 7, 15)
    for order, slot, length, delta in itertools.product(
        range(2), ids, (55, 255), range(-1, 4)
    ):
        arms = {}
        for arm in (2, 1, 0) if order else (0, 1, 2):
            row = reader.take(6)
            need(row[:4] == (slot, length, delta + 1, arm), "changed schedule")
            cell, pad = row[4:]
            need(
                length <= cell < cache.STRIDE and pad == (cell // 256 + 1) * 256,
                "impossible K/V extent",
            )
            arms[arm] = (cell, pad)
        need(arms[0] == arms[2] == (length, 256), "reset or baseline mismatch")
        trials.append(
            {
                "order": order,
                "id": slot,
                "length": length,
                "delta": delta,
                "control": list(arms[0]),
                "test": list(arms[1]),
                "reset": list(arms[2]),
            }
        )
    reader.expect(0xCA47 if failed else 0xC148)
    return trials


def compare(before, after):
    need(len(before) == len(after) == 80, "missing matched controls")
    changes = padding = 0
    predictions = {}
    for old, new in zip(before, after, strict=True):
        key = old["id"], old["length"], old["delta"]
        s, length, delta = key
        expected = length + (delta if s and delta in (1, 2) else 0)
        need(
            old["test"] == [expected, 256 * (1 + expected // 256)],
            "unexpected original effect",
        )
        need(new == dict(old, test=old["control"]), "residual or unrelated change")
        if old["order"] == 0:
            need(key not in predictions, "duplicate key")
            predictions[key] = old["test"]
        else:
            need(predictions.pop(key, None) == old["test"], "order-dependent effect")
        changes += old["test"] != old["control"]
        padding += old["test"][1] != old["control"][1]
    need(not predictions and changes == 24 and padding == 12, "incomplete contrast")
    return {
        "triples": len(before),
        "distinct_conditions": 40,
        "moved": changes,
        "wider": padding,
        "residual": 0,
        "before": before,
        "after_all_equal_to_control": True,
    }


def study(data, original, rebuilt, corrected):
    need(
        rebuilt.startswith(original) and len(corrected) == len(rebuilt) > len(original),
        "different rebuild",
    )
    before = cache.Reader(rebuilt)
    after = cache.Reader(corrected)
    waves = cache.read_waves(before, data)
    need(waves == cache.read_waves(after, data), "changed normal replay")
    prefix = removals(before)
    need(removals(after) == prefix, "changed prefix response")
    need(rebuilt[: before.offset] == corrected[: after.offset], "normal bytes changed")
    first = compare(contrast(before, False), contrast(after, False))
    need(before.offset == after.offset == len(original), "abandon boundary")
    second = compare(contrast(before, True), contrast(after, True))
    need(before.offset == after.offset == len(rebuilt), "trailing observations")
    return {
        "waves": waves,
        "prefix": prefix,
        "abandoned": first,
        "failed": second,
        "stock": sha(original),
        "rebuilt": sha(rebuilt),
        "intervention": sha(corrected),
        "cost_usd": 0,
        "gate_change": False,
        "training_labels": 0,
        "next": "pause",
    }
