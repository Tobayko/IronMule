"""Diagnostic-only contracts. No service or device is required."""

from dataclasses import replace
from fractions import Fraction
from statistics import mean

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_framing194 as frame
from lab.portable_gpu import dream_graph195 as graph

c = frame.cohort
key = sha(b"key")
track = (0, 1, 7, 11, 7)


def test_same_tile_count_and_busy_experts_need_not_mean_same_reuse():
    a = list(range(8))
    b = list(range(8, 16))

    def row_counts(ns):
        start = 0
        for e, n in enumerate(ns):
            yield e, start, start + n, 0
            start += n

    x = c.features([a, a, a, b], row_counts([3] * 8 + [1] * 8), 8)
    y = c.features([a, a, b, b], row_counts([2] * 16), 8)
    assert x["active"] == y["active"] == x["experts"] == y["experts"] == 16
    assert (x["pairs"], y["pairs"]) == (24, 16)
    with pytest.raises(ValueError, match="different routing"):
        c.features([a, a, a, b], row_counts([2] * 16), 8)


@pytest.mark.parametrize(
    "kind",
    [
        "stream",
        "pid",
        "extra",
        "host_alias",
        "new_kernel",
        "duplicate",
        "copy",
        "partial",
        "loss",
    ],
)
def test_foreign_or_unattributed_activity_is_not_charged_to_our_marker(kind):
    marker = {
        "ph": "X",
        "cat": "user_annotation",
        "name": c.reader.PREFIX + key,
        "pid": 11,
        "tid": 7,
        "ts": 10,
        "dur": 40,
    }
    host = {
        "ph": "X",
        "cat": "cuda_runtime",
        "name": "cudaLaunchKernel",
        "pid": 11,
        "tid": 7,
        "ts": 11,
        "dur": 1,
        "args": {"correlation": 1},
    }
    device = {
        "ph": "X",
        "cat": "kernel",
        "name": "projection",
        "ts": 14,
        "dur": 2,
        "args": {
            "device": 0,
            "context": 1,
            "stream": 7,
            "correlation": 1,
            "grid": [1] * 3,
            "block": [32, 1, 1],
        },
    }
    events = [device, host, marker]
    data = {"traceEvents": events}
    assert c.events(encode(data), key, track)[1:] == ({1: "projection"}, 10000)
    if kind == "stream":
        device["args"]["stream"] = 8
    elif kind == "pid":
        marker["pid"] = True
    elif kind == "extra":
        device["stream"] = 5
    elif kind == "host_alias":
        host["args"]["device"] = 1
    elif kind == "new_kernel":
        events.append(device.copy())
    elif kind == "duplicate":
        events.append(marker.copy())
    elif kind == "copy":
        host.update(cat="gpu_memcpy")
    elif kind == "partial":
        host.update(ph="B")
    elif kind == "loss":
        data["dropped"] = 1
    with pytest.raises(ValueError):
        c.events(encode(data), key, track)


def test_commitment_binds_inputs_track_order_and_wall():
    scope = frame.Scope(key, key, key, track)

    def anchor(s, idx=0, request=key):
        return s.anchor("label", idx, [request], b"manifest")

    tip = anchor(scope)
    assert (
        len(
            {
                tip,
                anchor(replace(scope, track=(*track[:4], 8))),
                anchor(scope, 1),
                anchor(scope, 0, sha(b"changed")),
            }
        )
        == 4
    )
    for bad in (True, -1, 0.0):
        with pytest.raises(ValueError):
            anchor(scope, bad)
    f = frame.Pass("A", (1, 2, 3, 4), b"raw", b"")
    assert (
        len(
            {
                f.commit(tip, 0),
                f.commit(tip, 4),
                replace(f, wall=(1, 2, 3, 5)).commit(tip, 0),
            }
        )
        == 3
    )
    for wrong in (
        replace(f, wall=(1, 2, 2, 4)),
        replace(f, packet=b"extra"),
        replace(f, role="B"),
    ):
        with pytest.raises(ValueError):
            wrong.commit(tip, 0)
    with pytest.raises(ValueError, match="overlapping passes"):
        frame.verify(
            None,
            b"manifest",
            scope,
            "label",
            0,
            [key],
            tuple(
                replace(f, role=k, packet=b"b" if k == "B" else b"")
                for k in c.reader.steps
            ),
            tip,
        )


def test_contrasts_do_not_transfer_routes_or_subtract_observer_cost_from_duration():
    def make(i, armed):
        clock = {
            "other_ns": 0,
            "gap_ns": 10 - i,
            "span_ns": 10 + i,
            "observer_ns": 2 * i if armed else 0,
            "roles": {k: [[0, 0, 0]] * 39 for k in c.positions.ROLES},
            "suffix": [0, 0, 0 if armed else 2 * i],
        }
        return {
            "clock": clock,
            "costs": [{}] * 39 if armed else [],
            "wall_ns": 20 + 3 * i,
        }

    passes = [make(i, k == "B") for i, k in enumerate(c.reader.steps)]
    out = frame.contrasts(passes)
    assert [(r["trial"], r["control"], r["wall_delta_ns"]) for r in out] == [
        (1, 0, 3),
        (1, 2, -3),
        (3, 4, -3),
        (3, 5, -6),
    ]
    assert [r["changes_ns"]["observer_ns"] for r in out] == [2, 2, 6, 6]
    passes[3]["clock"]["gap_ns"] += 1
    with pytest.raises(ValueError, match="inconsistent contrast"):
        frame.contrasts(passes)
    passes[0]["costs"] = [{}]
    with pytest.raises(ValueError, match="mixed roles"):
        frame.contrasts(passes)


def test_use_every_phase_and_compare_before_rounding():
    row = [13] * 4 + [10] * 37
    assert graph.ratio(row) == graph.LIMIT == Fraction(13, 10)
    row[-1] += 2**-20
    assert graph.ratio(row) < graph.LIMIT
    row = [(i + 1.5) / 7 for i in range(41)]
    assert graph.ratio(row) == sum(map(Fraction, row[:4])) / sum(
        mean(map(Fraction, row[i::4])) for i in range(4, 8)
    )


@pytest.mark.parametrize("bad", [[], [0], [True], [float("inf")], [float("nan")]])
def test_never_trim_bad_timing(bad):
    with pytest.raises(ValueError, match="incomplete"):
        graph.ratio([1] * 40 + bad)


def test_separated_controls_do_not_decide_when_explanations_agree():
    rows = [{"active": n, "pairs": p} for n, p in ((3, 2), (4, 7), (4, 5))]
    items = graph.contrast({"A": [1, 2, 4], "AA": [2, 3, 5], "B": [5, 3, 2]}, rows)
    assert [item["separated"] for item in items] == [0, 1, 1]
    result = graph.census(items)
    assert (
        result["opposed"],
        result["opposed_separated"],
        result["favor_tiles"],
        result["equal_active"],
    ) == (2, 1, 1, 1)
    assert result["position_B"] == 0 and result["position_strict"] == 2
