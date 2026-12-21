"""Synthetic retry screens exercise probe allocation only. They cannot authorize serving."""
from collections import Counter
from copy import deepcopy

import pytest
from test_dual_policy import _start
from test_load_search import _measurement
from test_packet_policy import _scope
from test_wave_policy import BINARY

from ironmule import evolution
from ironmule._experience_store import encode


def _search(column, tried=()):
    scope, history = _scope()
    if column == 1:
        # Test the same allocation under a packet abstention and an eligible packet.
        runtime = scope["runtime"]
        del runtime["packet_dispatch"]
        advice = runtime.pop("packet_advice")
        runtime["narrow_advice"] = {k: v for k, v in advice.items() if k not in ("pairs", "packets")}
    screen = _start(scope, history)
    screen["tried"] = deepcopy(list(tried))
    original = encode(screen["tried"])
    seen = Counter()
    while (plan := evolution.next_plan(screen)) is not None:
        assert len(screen["rows"]) < 30
        key = encode(plan)
        binary = scope["binary"] if plan == screen["baseline"] else BINARY
        sample = _measurement(plan, binary, None, seen[key])
        if column == 0 and "layout" in plan:
            # Four-client P95 now improves more than two-client decode.
            sample["prefill"][2:4] = sample["p95"][2:4] = [100., 100.]
            sample["first_ms"][2:4] = [[100.] * 4, [100.] * 4]
        extra = {"digest": "3" * 64, "split": 7, "first_ms": [90.] * 16, "elapsed": 220.,
                 "pairs": 5, "short_calls": 429 if "layout" in plan else 0}
        if "bins" in plan:
            extra["moves"] = 1
        sample["mixed"]["stagger"] = extra
        screen["rows"].append({"plan": plan, "sample": sample})
        seen[key] += 1
    winner = evolution.winner(screen)
    evolution.validate_screen(screen, winner, scope, history=history)
    assert encode(screen["tried"]) == original
    assert winner not in tried and not seen.keys() & {encode(p) for p in tried}
    assert set(seen.values()) == {2}
    plans = [row["plan"] for row in screen["rows"]]
    assert plans[0] == plans[13] == screen["baseline"]
    for packed in (0, 1):
        assert sum("layout" in p and p["packed"] == packed and not p["burst"] for p in plans) == 2
    return plans


@pytest.mark.parametrize("column,packed", [(1, 0), (0, 1)])
def test_repeated_isolation_uses_only_the_other_unseen_column(column, packed):
    fresh = _search(column)
    assert len(fresh) == 30
    anchor = next(p for p in fresh if p["packed"] == packed and p.get("stripe_map") == [8, 16, 32])
    two, four = (dict(anchor, stripe_map=mapping) for mapping in ([0, 16, 32], [8, 0, 32]))
    first, other = (two, four) if column == 0 else (four, two)
    assert fresh.count(first) == 2 and other not in fresh

    # Neither another packing nor an earlier no-burst launch consumes this slot.
    assert _search(column, [dict(first, burst=0)]) == fresh
    retry = _search(column, [first])
    assert retry == [other if p == first else p for p in fresh]

    # With both columns exhausted, stop short. No duplicate or unrelated fill.
    exhausted = _search(column, [first, other])
    assert exhausted == [p for p in fresh if p != first]
