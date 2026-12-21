"""Synthetic measurements exercise bounded search and replay, never promotion."""
from collections import Counter
from copy import deepcopy

import pytest
from test_dual_policy import _start
from test_load_search import _measurement, _scope
from test_partial_search import HISTORY
from test_stagger_retry import ADVICE, FAILURES
from test_tail_search import TAIL
from test_wave_policy import BINARY

from ironmule import arrival_policy, evolution, ttft_policy, wave_policy
from ironmule._experience_store import encode


def _profile():
    scope, history = _scope()
    scope["runtime"].update(load_advice=deepcopy(ADVICE), stagger_dispatch=wave_policy.STAGGER_RETRY,
                            stagger_prefix=7, stagger_feedback=deepcopy(FAILURES),
                            partial_dispatch=arrival_policy.PARTIAL, partial_advice=deepcopy(HISTORY),
                            tail_dispatch=wave_policy.TAIL, tail_advice=deepcopy(TAIL),
                            early_dispatch=wave_policy.EARLY, width8="exact-eight-v1",
                            width_search="two-countermap-v1")
    return scope, history


def _run(*, fault=None, hybrids=0, legacy=False, tried=()):
    scope, history = _profile()
    if legacy:
        del scope["runtime"]["width_search"]
    screen = _start(scope, history)
    screen["tried"] = list(tried)
    seen = Counter()
    while (plan := evolution.next_plan(screen)) is not None:
        assert len(screen["rows"]) < 30
        key = encode(plan)
        binary = scope["binary"] if plan == screen["baseline"] else BINARY
        sample = _measurement(plan, binary, None, seen[key])
        extra = {"digest": "3" * 64, "split": 7, "first_ms": [90.] * 16, "elapsed": 220.,
                 "pairs": 5, "short_calls": 429 if "layout" in plan else 0}
        if "bins" in plan:
            extra["moves"] = 1
        panel = sample["mixed"]
        panel["stagger"] = extra
        if "layout" in plan and plan["packed"] >= hybrids:
            # Uniform optimum means the combined map needs no extra probes.
            sample["decode"][:6] = [7. if stripe == 8 else 10. for stripe in plan["stripe_map"] for _ in range(2)]
        if "layout" in plan and plan["stripe_map"][0] == 0:
            sample["decode"][:2] = [4., 4.]
            panel.update(first_ms=[[35.]*16, [40.]*16], elapsed=[120., 125.])
            extra.update(first_ms=[30.]*16, elapsed=115.)
            if seen[key]:
                if fault == "output":
                    extra["digest"] = "9"*64
                if fault == "split":
                    panel["split_digests"][1] = "5"*64
                if fault == "four":
                    sample["first_ms"][2][-1] = sample["p95"][2] = 161.
                if fault == "two":
                    sample["decode"][:2] = [3., 8.]
                if fault == "mixed":
                    extra.update(first_ms=[400.]*16, elapsed=500.)
                if fault == "throughput":
                    sample["decode"][6:8] = [25.]*2
                if fault == "nonburst" and not plan["burst"]:
                    sample["decode"][:2] = [2., 8.]
                    extra.update(first_ms=[10.]*16, elapsed=35.)
        screen["rows"].append({"plan": plan, "sample": sample})
        seen[key] += 1
    assert set(seen.values()) == {2}
    winner = evolution.winner(screen)
    evolution.validate_screen(screen, winner, scope, history=history)
    return scope, history, screen, winner


@pytest.mark.parametrize("hybrids", [0, 1, 2])
def test_spare_pairs_never_replace_a_legacy_check(hybrids):
    _, _, old, _ = _run(hybrids=hybrids, legacy=True)
    _, _, new, _ = _run(hybrids=hybrids)
    assert len(old["rows"]) == 26 + 2 * hybrids
    assert len(new["rows"]) == 30
    assert new["rows"][:len(old["rows"])-4] == old["rows"][:-4]
    assert new["wave"] == dict(old["wave"], width_search=ttft_policy.WIDTH_SEARCH)
    plans = [row["plan"] for row in new["rows"]]
    assert plans[0] == plans[13] == new["baseline"]
    additional = plans[len(old["rows"])-4:-4]
    assert len(additional) == 2 * (2 - hybrids)
    for packed in (0, 1):
        group = [p for p in plans if p["packed"] == packed and "layout" in p]
        assert sum("bins" in p and p["burst"] for p in group) == 2
        assert sum(p["burst"] and not p["stripe_map"][1] for p in group) == 2
        no_burst = [p for p in group if not p["burst"]]
        assert len(no_burst) == 2 and group.count(dict(no_burst[0], burst=1)) == 2
    for p in additional:
        assert p["burst"] and p["stripe_map"][0] == 0
        assert plans.count(dict(p, stripe_map=[8, *p["stripe_map"][1:]])) == 2


@pytest.mark.parametrize("fault", ["output", "split", "four", "two", "mixed", "throughput"])
def test_one_failed_repeat_cannot_nominate_a_two_off_variant(fault):
    assert _run(fault=fault)[-1]["stripe_map"][0] != 0


def test_two_off_can_win_but_a_faster_unsafe_no_burst_descendant_cannot():
    scope, history, screen, winner = _run(fault="nonburst")
    assert winner["stripe_map"] == [0, 8, 8] and winner["burst"] == 1
    tried = _run(tried=[winner])[2]
    assert all(r["plan"] != winner for r in tried["rows"])
    for fault in ("identity", "repeat", "dispatch"):
        broken = deepcopy(screen)
        if fault == "identity":
            del broken["wave"]["width_search"]
        if fault == "repeat":
            broken["rows"].pop(-5)
        if fault == "dispatch":
            row = next(r for r in broken["rows"] if r["plan"] == winner)
            row["sample"]["execution"]["stripe_calls"][0][2] = 1
        with pytest.raises(ValueError):
            evolution.validate_screen(broken, winner, scope, history=history)


@pytest.mark.parametrize("key", [
    "width_search", "width8", "partial_dispatch", "tail_dispatch", "early_dispatch", "mixed_lead",
    "odd_dispatch", "packet_dispatch", "narrow_advice", "late_pair_advice", "join_dispatch",
])
def test_search_cannot_inherit_an_incompatible_runtime(key):
    scope, history = _profile()
    scope["runtime"][key] = True
    with pytest.raises(ValueError, match="width-two"):
        _start(scope, history)
