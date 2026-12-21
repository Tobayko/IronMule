"""CPU replay of the post-pair poll. These synthetic receipts confer no speed claim."""

from copy import deepcopy

import pytest
from test_early_watch import _rows, _write
from test_early_watch import trial as early_trial  # noqa: F401
from test_load_watch import load_trial  # noqa: F401
from test_odd_evidence import parity_trial  # noqa: F401
from test_packet_watch import trial as packet_trial  # noqa: F401
from test_paired_watch import archive  # noqa: F401
from test_partial_watch import _wide
from test_partial_watch import trial as partial_trial  # noqa: F401
from test_short_cuda_watch import _candidate
from test_short_cuda_watch import trial as cuda_trial  # noqa: F401
from test_wide_lead_evidence import _states, native_trial  # noqa: F401

from ironmule import wave_policy
from lab.portable_gpu import paired_watch, wave_watch

CHECK, CAUGHT = wave_watch.LATE_PAIR_FIELDS
VETO = "inactive late pair dispatch at four clients across both orders"
RECEIPT = {"full": "4" * 64, "delayed": "4" * 64, "checks": 1, "caught": 1,
           "pairs": [2, 2], "rows": [596, 596], "layout_calls": [78, 78]}


@pytest.fixture
def trial(packet_trial):  # noqa: F811
    for key in ("scope", "champion"):
        runtime = packet_trial[key]["runtime"]
        runtime.update(late_pair_dispatch=wave_policy.LATE_PAIR,
                       late_pair_advice={"source": "8" * 64, "current": runtime["packet_advice"]["source"],
                                         "studies": 2, "orders": 2})
    packet_trial["confirmation"]["late_pair"] = deepcopy(RECEIPT)
    for period in packet_trial["rounds"]:
        arm = _candidate(period)
        for state in _states(arm):
            state["prefill"].update({CHECK: 0, CAUGHT: 0})
        arm["after"] = deepcopy(_states(arm)[-1])
    return packet_trial


def _catch(arm, *, prefix=3, index=3):
    """Replace either the original early 3+1 catch or a wider ordinary copy."""
    states = _states(arm)
    width = arm["result"]["copy_waves"][index - 1]["width"]
    for i, state in enumerate(states[index:]):
        pf = state["prefill"]
        pf.update({CHECK: 1, CAUGHT: 1})
        if index == 3:
            pf["odd_caught"] = 0
            if prefix < 3:
                pf.update(odd_checks=0, odd_waits=0, odd_max_us=0)
        elif prefix == 3:
            pf["odd_checks"] += 1
            pf["odd_waits"] += 1
        if prefix == 1:
            pf["pair_checks"] += 1  # Immediate first poll found two siblings.
        if i < 16:
            row = state["arrivals"]["events"][-1 - i]
            row.update(depth=prefix, streamed=width - prefix, first_us=125, early=None)
            row["dispatch"]["consumers"] = prefix
            if prefix == 1:
                row.update(first_us=20, early=dict(_write([20, 23], 128), coalesced=0))
    arm["after"] = deepcopy(states[-1])


@pytest.mark.parametrize("orders", [(), (0,), (1,), (0, 1)])
@pytest.mark.parametrize("prefix", [1, 2, 3])
def test_fresh_four_client_catches_only_and_all_initial_prefixes(trial, orders, prefix):
    for i in orders:
        _catch(_candidate(trial["rounds"][i]), prefix=prefix)
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == ("passed" if orders else "veto"), verdict["reasons"]
    assert verdict["reasons"] == ([] if orders else [VETO])
    assert not verdict["observation"]["performance_regression"]
    assert all("late_pair_active" not in p for p in verdict["observation"]["pairing"]["orders"])
    assert [sum(p["late_pair_catches"]) for p in verdict["observation"]["late_pair_orders"]] == [
        int(i in orders) for i in range(2)]


@pytest.mark.parametrize("prefix", [1, 3])
def test_late_pair_cannot_replace_the_mandatory_first_admission(trial, prefix):
    arm = _candidate(trial["rounds"][0])
    _catch(arm, prefix=prefix)
    states = _states(arm)
    for state in states[3:]:
        if prefix == 3:
            state["prefill"].update(odd_checks=0, odd_waits=0, odd_caught=0, odd_max_us=0)
        else:
            state["prefill"]["pair_checks"] -= 1
    arm["after"] = deepcopy(states[-1])
    assert paired_watch.judge(trial)["status"] == "invalid"


def test_wider_true_catches_do_not_substitute_for_four_client_dispatch(trial):
    for period in trial["rounds"]:
        arm = _candidate(period)
        assert arm["result"]["copy_waves"][4]["width"] == 8
        _catch(arm, index=5)
        for row in _wide(arm):
            # One request reached the late quality command separately.
            row["early"] = dict(_write(row["early"]["gaps_us"][:-1], 32), coalesced=0)
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == "veto", verdict["reasons"]
    assert verdict["reasons"] == ["inactive full packet dispatch across both orders", VETO]


def test_narrow_scope_without_packet_has_the_same_four_client_guard(trial):
    for key in ("scope", "champion"):
        runtime = trial[key]["runtime"]
        del runtime["packet_dispatch"]
        advice = runtime.pop("packet_advice")
        runtime["narrow_advice"] = {k: v for k, v in advice.items() if k not in ("pairs", "packets")}
    for period in trial["rounds"]:
        arm = _candidate(period)
        _catch(arm)
        for row in _rows(arm):
            if row["early"]:
                del row["early"]["coalesced"]
    verdict = paired_watch.judge(trial)
    assert verdict["passed"], verdict["reasons"]


@pytest.mark.parametrize("fault", [
    "no confirmation", "no worker", "missing", "extra", "float", "negative", "bool", "overflow",
    "decreasing", "wrong owner", "warmup", "quality", "probe", "cache", "four initially",
    "odd caught first", "odd immediate", "two pairs missing", "split join", "earlier miss", "wrong version",
])
def test_merged_or_impossible_catches_cannot_qualify_even_after_a_good_order(trial, fault):
    _catch(_candidate(trial["rounds"][0]))
    period = trial["rounds"][1]
    arm = _candidate(period)
    _catch(arm, prefix=1 if fault in ("split join", "earlier miss") else 3)
    states = _states(arm)
    pf = states[3]["prefill"]
    event = states[3]["arrivals"]["events"][-1]
    if fault == "no confirmation":
        del trial["confirmation"]["late_pair"]
    elif fault == "no worker":
        for state in states:
            for key in (CHECK, CAUGHT):
                del state["prefill"][key]
    elif fault == "missing":
        del pf[CHECK]
    elif fault == "extra":
        pf["moe_late_pair_duplicates"] = 0
    elif fault == "float":
        pf[CAUGHT] = 1.0
    elif fault == "negative":
        pf[CAUGHT] = -1
    elif fault == "bool":
        pf[CHECK] = True
    elif fault == "overflow":
        pf[CHECK] = 2
    elif fault == "decreasing":
        states[4]["prefill"][CAUGHT] = 0
    elif fault == "wrong owner":
        period["arms"][2]["before"]["prefill"].update({CHECK: 0, CAUGHT: 0})
    elif fault == "warmup":
        states[0]["prefill"][CHECK] = 1
    elif fault == "quality":
        for state in states[-2:]:
            state["prefill"][CHECK] += 1
    elif fault in ("probe", "cache"):
        request = arm["result"]["copy_waves"][2]["requests"][0]
        request["hardware_probe" if fault == "probe" else "cached_tokens"] = 1
    elif fault == "four initially":
        event.update(depth=4, streamed=0, first_us=None)
        event["dispatch"]["consumers"] = 4
    elif fault in ("odd caught first", "odd immediate", "earlier miss"):
        for state in states[3:]:
            counts = state["prefill"]
            if fault == "odd caught first":
                counts["odd_caught"] = 1
            elif fault == "odd immediate":
                counts.update(odd_waits=0, odd_max_us=0)
            else:
                counts["pair_waits"] += 1
    elif fault == "two pairs missing":
        for state in states[3:]:
            counts = state["prefill"]
            for key, amount in (("calls", 1), ("moe_column_calls", 1), ("prompts", 2), ("rows", 298)):
                counts[key] -= amount
    elif fault == "split join":
        for i, state in enumerate(states[3:19]):
            row = state["arrivals"]["events"][-1 - i]
            row["early"] = dict(_write([20, 23, 24], 128), coalesced=0)
    else:
        trial["scope"]["runtime"]["late_pair_dispatch"] = "unknown"
    arm["after"] = deepcopy(states[-1])
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == "invalid", verdict["reasons"]
    assert "records" not in verdict


def test_legacy_cannot_smuggle_confirmation_or_worker_counters(packet_trial):  # noqa: F811
    candidate = _candidate(packet_trial["rounds"][0])
    assert paired_watch.judge(packet_trial)["passed"]
    packet_trial["confirmation"]["late_pair"] = deepcopy(RECEIPT)
    assert paired_watch.judge(packet_trial)["status"] == "invalid"
    del packet_trial["confirmation"]["late_pair"]
    candidate["before"]["prefill"].update({CHECK: 0, CAUGHT: 0})
    assert paired_watch.judge(packet_trial)["status"] == "invalid"


def _replay(prefixes, checks, caught, calls, *, prior=0, measured=True):
    """Isolate worker deltas for disjoint groups of identical, cold 149-token copies."""
    events = [{"depth": initial, "joined": 0, "streamed": late} for initial, late in prefixes]
    width = sum(initial + late for initial, late in prefixes)
    odds = sum(initial == 3 for initial, _ in prefixes)
    singles = sum(initial == 1 for initial, _ in prefixes)
    before = dict.fromkeys((CHECK, CAUGHT, "calls", "rows", *wave_watch.PAIR_FIELDS, *wave_watch.ODD_FIELDS), 0)
    after = {**before, CHECK: checks, CAUGHT: caught, "calls": calls, "rows": 298 * calls,
             "odd_checks": odds, "odd_waits": odds, "odd_caught": prior,
             "pair_checks": singles, "pair_waits": singles}
    old = {"requests": {"completed": 0}, "prefill": before, "arrivals": {"groups": 0, "events": []}}
    new = {"requests": {"completed": width}, "prefill": after, "argmax_on_device": True,
           "arrivals": {"groups": len(events), "events": events}}
    wave_watch._late_pair_wave(old, new, [{"prompt_tokens": 149}] * width, calls, 298 * calls,
                               enabled=True, copy=True, measured=measured)


def test_standalone_three_must_check_but_never_borrow_a_fourth_from_another_command():
    groups = [(3, 0), (1, 0)]
    _replay(groups, 1, 0, 1)
    _replay(groups, 0, 0, 1, measured=False)
    with pytest.raises(ValueError, match="late pair"):
        _replay(groups, 0, 0, 1)
    with pytest.raises(ValueError, match="late pair"):
        _replay(groups, 1, 1, 2)


def test_two_commands_cannot_share_a_poll_a_pair_or_an_earlier_rendezvous():
    groups = [(3, 1), (3, 1)]
    _replay(groups, 2, 1, 3)
    _replay(groups, 2, 2, 4)
    _replay(groups, 1, 1, 4, prior=1)
    for checks, hits, calls, prior in ((2, 1, 4, 0), (2, 2, 4, 1), (1, 1, 4, 0), (2, 2, 3, 0)):
        with pytest.raises(ValueError, match="late pair"):
            _replay(groups, checks, hits, calls, prior=prior)
