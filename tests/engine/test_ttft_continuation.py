"""Synthetic selection evidence. A direct probe cannot measure a scheduler wait."""
import copy
from collections import Counter

import pytest
from test_layout_generation import routes
from test_wave_policy import BINARY, PARENT, RUNTIME, device_sample

from ironmule import (
    arrival_policy,
    evolution,
    layout_codegen,
    layout_policy,
    ttft_feedback,
    ttft_policy,
)
from ironmule._experience_store import encode, sha

PREVIOUS = "c" * 64
VERSION = "paired-continuation-v1"
WAIT = [0, 2, 0, 0, 0, 0, 0, 0]


def _setup(*, burst=1, legacy=False, prior=None, queued=False, old_wait=0):
    runtime = dict(RUNTIME, arrival_policy=arrival_policy.QUEUED if queued else arrival_policy.VERSION)
    if not legacy:
        runtime["continuation"] = VERSION
    base = dict(ttft_policy.DEFAULT, layout=layout_policy.select(routes(), PREVIOUS), burst=burst,
                stripe_map=[0, 8, 32], gather=old_wait, gather_map=[0, old_wait, 0, 0, 0, 0, 0, 0])
    champion = {"runtime": runtime, "hardware": {"cc": "8.6"},
                "binary": dict.fromkeys(BINARY, "d"*64), "strategy": base}
    orders = [[[3, 0, 600, 0, 2]], [[3, 0, 790, 0, 2]]]
    history = [{"status": "passed", "active": PARENT, "champion": PREVIOUS, "strategy": sha(encode(base)),
                "arrival_orders": orders if prior is None else prior}]
    if queued:
        history[0]["fifo_controls"] = [{"A": [3], "AA": [3]} for _ in range(2)]
    return champion, history


def _search(champion, history, *, attempts=(), slow=False):
    base = champion["strategy"]
    trials = [{"strategy": base}, *attempts]
    screen = ttft_policy.start(champion, trials, protocol=layout_policy.PROTOCOL, routes=routes(),
                               parent=PARENT, screen_binary=BINARY, active=PARENT, history=history)
    while (plan := evolution.next_plan(screen)) is not None:
        assert len(screen["rows"]) < 19
        control = plan == base
        sample = device_sample(plan, champion["binary"] if control else BINARY)
        # Uniform finalists favor burst=0 and fail to improve any incumbent
        # column. The synthesized map therefore keeps the original stripes.
        if "stripe_map" not in plan:
            step = 12. if plan["burst"] else 11.
        elif control:
            step = 9.
        elif plan["burst"] == base["burst"]:
            step = 15. if slow else 9.
        else:
            step = 10.
        sample["decode"] = [step]*10
        screen["rows"].append({"plan": plan, "sample": sample})
    winner = evolution.winner(screen)
    evolution.validate_screen(screen, winner, champion, history=history)
    return screen, winner


def _child(champion):
    return dict(champion["strategy"], layout=layout_policy.select(routes(), PARENT),
                gather=2, gather_map=WAIT.copy())


def test_g3_retains_the_qualified_mixed_launch_and_uses_only_the_new_wait_map():
    champion, history = _setup()
    original = copy.deepcopy(champion)
    screen, plan = _search(champion, history)
    assert champion == original and screen["baseline"] == original["strategy"]
    assert plan == _child(champion)
    assert plan["layout"]["parent"] == PARENT and screen["baseline"]["layout"]["parent"] == PREVIOUS
    assert len(screen["rows"]) == 19
    assert [row["plan"] for row in screen["rows"][-2:]] == [plan, plan]
    assert screen["rows"][-3]["plan"]["burst"] == 0
    assert [r["plan"] for r in screen["rows"]].count(plan) == 2
    # The nomination supplies no HTTP observations, even with both direct repeats.
    with pytest.raises(ValueError, match="incomplete paired"):
        ttft_feedback.observation(screen, plan, screen["rows"][-1]["sample"], [])
    interrupted = dict(screen, rows=screen["rows"][:-1])
    assert evolution.next_plan(interrupted) == plan and evolution.winner(interrupted) is None
    with pytest.raises(ValueError, match="incomplete"):
        evolution.validate_screen(interrupted, plan, champion, history=history)


def test_same_executable_hybrid_and_continuation_use_one_pair_of_probes():
    champion, history = _setup(burst=0)
    screen, plan = _search(champion, history)
    counts = Counter(ttft_policy._key(row["plan"]) for row in screen["rows"])
    assert plan == _child(champion) and counts[ttft_policy._key(plan)] == 2
    assert len(screen["rows"]) == 17


def test_a_slower_continuation_cannot_displace_the_other_finalist():
    champion, history = _setup()
    screen, winner = _search(champion, history, slow=True)
    assert len(screen["rows"]) == 19 and winner["burst"] == 0
    with pytest.raises(ValueError, match="misranked"):
        evolution.validate_screen(screen, _child(champion), champion, history=history)


def test_a_veto_is_remembered_across_parent_and_route_relabeling():
    champion, history = _setup()
    prior = _child(champion)
    prior["layout"].update(parent="8"*64, routing="9"*64)
    history.append({"status": "veto", "champion": PARENT, "active": PARENT,
                    "strategy": sha(encode(prior))})
    screen, plan = _search(champion, history, attempts=[{"status": "veto", "strategy": prior}])
    key = ttft_policy._key(prior)
    assert key == ttft_policy._key(_child(champion)) and key != ttft_policy._key(plan)
    assert all(ttft_policy._key(row["plan"]) != key for row in screen["rows"])


def test_no_counter_order_support_does_not_repeat_the_incumbent():
    champion, history = _setup(prior=[[[3, 0, 600, 0, 2]], []])
    screen, _ = _search(champion, history)
    assert screen["wave"]["arrival"]["gather_map"] == [0]*8
    key = ttft_policy._key(champion["strategy"])
    assert sum(ttft_policy._key(r["plan"]) == key for r in screen["rows"]) == 2


def test_fifo_wait_needs_both_controls_in_both_orders_and_replays_coverage():
    champion, history = _setup(queued=True)
    screen, plan = _search(champion, history)
    assert plan == _child(champion) and screen["wave"]["arrival"]["version"] == arrival_policy.QUEUED
    history[0]["fifo_controls"][1]["AA"] = []
    with pytest.raises(ValueError, match="wave policy"):
        evolution.validate_screen(screen, plan, champion, history=history)
    replay, _ = _search(champion, history)
    assert len(replay["rows"]) == 17 and all(row["plan"]["gather"] == 0 for row in replay["rows"])


def test_fifo_continuation_can_remove_a_wait_without_carrying_over_its_old_maximum():
    champion, history = _setup(queued=True, old_wait=4, prior=[[[3, 4, 0, 0, 0]], [[3, 4, 0, 0, 0]]])
    screen, plan = _search(champion, history)
    assert screen["baseline"]["gather"] == 4 and screen["baseline"]["gather_map"][1] == 4
    assert plan == dict(_child(champion), gather=0, gather_map=[0]*8)
    assert len(screen["rows"]) == 19


def test_changed_cuda_header_cannot_be_nominated_as_a_wait_only_continuation():
    champion, history = _setup(queued=True)
    layout = champion["strategy"]["layout"]
    bits = next(bits for bits in layout_codegen.DIGESTS if list(bits) != layout["bits"])
    layout.update(bits=list(bits), sha256=layout_codegen.digest(bits))
    history[0]["strategy"] = sha(encode(champion["strategy"]))
    screen, plan = _search(champion, history)
    assert plan["layout"]["sha256"] != layout["sha256"]
    assert len(screen["rows"]) == 17 and plan["burst"] == 0


def test_legacy_replay_preserves_the_original_search_and_rejects_protocol_changes():
    champion, history = _setup(legacy=True)
    screen, winner = _search(champion, history)
    assert len(screen["rows"]) == 17 and "continuation" not in screen["wave"]
    assert winner != _child(champion)
    champion["runtime"]["continuation"] = VERSION
    with pytest.raises(ValueError, match="wave policy"):
        evolution.validate_screen(screen, winner, champion, history=history)
    champion["runtime"]["continuation"] = "future"
    with pytest.raises(ValueError, match="continuation"):
        _search(champion, history)


def test_replay_rejects_substituted_wait_parent_and_duplicate_probe():
    champion, history = _setup()
    screen, winner = _search(champion, history)
    for fault in ("parent", "wait", "counter", "tokens", "order", "duplicate", "downgrade"):
        changed = copy.deepcopy(screen)
        rows = changed["rows"]
        if fault == "parent":
            rows[-1]["plan"]["layout"]["parent"] = PREVIOUS
        elif fault == "wait":
            rows[-1]["plan"]["gather_map"] = WAIT[::-1]
        elif fault == "counter":
            rows[-1]["sample"]["execution"]["stripe_calls"][2][4] = 0
        elif fault == "tokens":
            rows[-2]["sample"]["digest"] = "e"*64
            assert evolution.winner(changed) != winner
        elif fault == "order":
            rows[-3], rows[-2] = rows[-2], rows[-3]
        elif fault == "duplicate":
            rows.append(rows[-1])
        else:
            del changed["wave"]["continuation"]
        with pytest.raises(ValueError):
            evolution.validate_screen(changed, winner, champion, history=history)
