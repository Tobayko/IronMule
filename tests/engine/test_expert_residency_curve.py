"""Known optimal experts switch with new evidence. Check against stale and leaky comparisons."""

import json

import pytest

from ironmule import expert_profile, expert_residency
from ironmule import expert_residency_curve as study
from ironmule._experience_store import encode, sha


def row(role, hot, base):
    counts = [0] * 256
    for i in [hot, *range(base, base + 7)]:
        counts[i] = 8
    return {
        "split": role,
        "input": sha(encode(base)),
        "repeat": 0,
        "lengths": [8],
        "width": 8,
        "layers": [counts],
    }


def freeze(rows):
    data = (
        encode(
            {
                "schema": expert_profile.SCHEMA,
                "source": sha(encode(rows)),
                "observations": rows,
            }
        )
        + b"\n"
    )
    _, train, _ = expert_residency._vectors(data, sha(data))
    return data, sha(data), sha(encode(expert_residency._select(train, 1)))


def panels(hot):
    earlier = [row("discovery", 0, 8), row("discovery", 0, 15)]
    later = [row("discovery", 1, 22), row("discovery", 1, 29)]
    hold = [row("check", hot, 40 + i * 7) for i in range(12)]
    return freeze(earlier + hold), freeze(earlier + later + hold)


def test_paired_loss_and_stop_even_if_old_agent_won():
    good, bad = panels(1), panels(0)
    assert [a[2] for a in good] == [b[2] for b in bad]
    a = study.compare(*good, 1)
    assert a["next"] == "independent_replication" and a["extended"]["above_controls"]
    assert a["regret_reduction"] == [98304, 1] and a["extended"][
        "actual_minus_expected"
    ] == [0, 1]
    assert a["extended"]["recent"]["cold_net_regions"] == [24576, 1]
    b = study.compare(*bad, 1)
    assert b["next"] == "pause" and b["regret_reduction"] == [-98304, 1]
    assert b["extended"]["actual_minus_expected"] == [-98304, 1]
    tie = study.compare(*panels(2), 1)
    assert tie["next"] == "pause" and tie["regret_reduction"] == [0, 1]
    for s in (a, b, tie):
        assert not any(
            s[k]
            for k in (
                "adopt",
                "launch_authorized",
                "service_qualification",
                "transfer_grant",
                "g2",
            )
        )


def test_reject_swapped_orders_wrong_capacity_and_modified_input_shapes():
    a, b = panels(1)
    c, d = panels(0)
    for x, y, k in (
        (a, a, 1),
        (b, a, 1),
        (c, b, 1),
        (a, d, 1),
        (a, b, 2),
        (a, (*b[:2], a[2]), 1),
    ):
        with pytest.raises(ValueError):
            study.compare(x, y, k)
    for i in (0, -1):
        for what in ("lengths", "input", "order"):
            docs = json.loads(b[0])["observations"]
            if what == "order":
                j = i + 1 if i == 0 else i - 1
                docs[i], docs[j] = docs[j], docs[i]
            else:
                docs[i][what] = [3, 5] if what == "lengths" else sha(b"altered")
            with pytest.raises(ValueError):
                study.compare(a, freeze(docs), 1)
