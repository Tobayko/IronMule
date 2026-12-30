"""Estimate mismatch risk once per logical prompt, never per crossed pair."""

from fractions import Fraction
from itertools import product

from . import dream_output_panel as panel
from .dream_match import need

MODES = ("pooled", "wave", "stream", "both")
CELLS = tuple(product(panel.SIZES, range(2)))
KEYS = tuple(product(panel.SIZES, range(2), range(2)))


def collapse(observations):
    expected = {(*key, s) for key in KEYS for s in (0, 1)}
    need(
        set(observations) == expected
        and all(type(v) is bool for v in observations.values()),
        "incomplete labels",
    )
    labels = {}
    for (wave, i, j, s), v in observations.items():
        key = wave, s, (i, j)[s]
        if labels.setdefault(key, v) != v:
            return None
    return labels


def risk(labels, mode, cell, omit=None):
    need(mode in MODES and set(labels) == set(KEYS) and cell in CELLS, "risk groups")

    def group(w, s):
        return (
            w if mode in ("wave", "both") else None,
            s if mode in ("stream", "both") else None,
        )

    matched = [
        v
        for (w, s, i), v in labels.items()
        if i != omit and group(w, s) == group(*cell)
    ]
    need(matched and all(type(x) is bool for x in matched), "empty risk fold")
    return Fraction(1 + sum(matched), 2 + len(matched))


def loss(labels, predict, index):
    cases = [
        (predict((w, s)) - int(y)) ** 2 for (w, s, i), y in labels.items() if i == index
    ]
    need(len(cases) == 4 and set(labels) == set(KEYS), "missing held-out group")
    return sum(cases) / 4


def learn(differences):
    failures = set()
    for w, i, j, s, call, end in differences:
        key = (w, i, j, s)
        need(
            (w, i, j) in KEYS
            and s in (0, 1)
            and call == 0
            and end == (w == "copy" or s == 1)
            and key not in failures,
            "ambiguous parent",
        )
        failures.add(key)
    labels = collapse(
        {(*key, s): (*key, s) in failures for key in KEYS for s in (0, 1)}
    )
    need(labels is not None and 0 < sum(labels.values()) < 8, "inconsistent parent")
    errors = {
        mode: [
            loss(labels, lambda c, m=mode, i=index: risk(labels, m, c, i), index)
            for index in range(2)
        ]
        for mode in MODES
    }
    best = min(MODES, key=lambda m: sum(errors[m]))
    scores = {m: [str(risk(labels, m, c)) for c in CELLS] for m in MODES}
    stream = {
        w: max((0, 1), key=lambda s: risk(labels, best, (w, s))) for w in panel.SIZES
    }
    return {
        "unique": len(labels),
        "changes": sum(labels.values()),
        "cells": [list(c) for c in CELLS],
        "validation": {m: list(map(str, x)) for m, x in errors.items()},
        "chosen": best,
        "scores": scores,
        "probe_stream": stream,
    }
