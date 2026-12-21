"""CPU replay of bounded odd-prefix waits in an opted-in dual-layout trial."""

import copy

import pytest
from test_pair_evidence import _readings
from test_paired_watch import archive  # noqa: F401
from test_short_cuda_watch import _candidate
from test_short_cuda_watch import trial as cuda_trial  # noqa: F401
from test_wide_lead_evidence import (
    _states,
    native_trial,  # noqa: F401
)

from ironmule import arrival_policy, layout_codegen
from lab.portable_gpu import paired_watch, wave_watch


def _set_odd(prefill, checks=0, waits=0, caught=0, max_us=0):
    prefill.update(zip(wave_watch.ODD_FIELDS, (checks, waits, caught, max_us), strict=True))


@pytest.fixture
def parity_trial(native_trial):  # noqa: F811
    data = native_trial
    for scope in (data["scope"], data["champion"]):
        scope["runtime"].update(dual_dispatch=arrival_policy.DUAL, parity_dispatch=arrival_policy.PARITY,
                                prefill_rendezvous=wave_watch.PAIR_RENDEZVOUS)
    plan = data["scope"]["strategy"]
    layout = plan["layout"]
    layout.update(dual=True, sha256=layout_codegen.digest(tuple(layout["bits"]),
                                                          short_bits=tuple(layout["short_bits"]), dual=True))
    for period in data["rounds"]:
        for arm in period["arms"]:
            _readings(arm)
            if arm["name"] != "B":
                continue
            history = []
            for index, state in enumerate(_states(arm)):
                row = copy.deepcopy(state["arrivals"]["events"][-1])
                if index == 3:
                    # The first four-request wave starts three and streams one.
                    row.update(depth=3, streamed=1, first_us=125)
                prefix = row["depth"] + row["joined"] + row["drained"]
                row["dispatch"].update(consumers=prefix, second_us=200 if prefix + row["streamed"] >= 2 else 0)
                history.append(row)
                state["arrivals"]["events"] = copy.deepcopy(history[-16:])
                state["strategy"] = plan
                _set_odd(state["prefill"], *(1, 1, 1, 150) if index >= 3 else ())
            arm["after"] = copy.deepcopy(_states(arm)[-1])
    return data


def test_v9_replays_odd_wait_and_existing_singleton_rendezvous_independently(parity_trial):
    verdict = paired_watch.judge(parity_trial)
    assert verdict["passed"], verdict["reasons"]
    first = parity_trial["rounds"][0]
    candidate = _candidate(first)["after"]["prefill"]
    assert candidate["pair_caught"] == candidate["odd_caught"] == 1
    for arm in first["arms"]:
        if arm["name"] != "B":
            assert arm["after"]["prefill"]["pair_caught"] == 1
            assert set(wave_watch.ODD_FIELDS).isdisjoint(arm["after"]["prefill"])


@pytest.mark.parametrize("fault", ["legacy", "unknown", "g1", "missing", "bool", "unbounded"])
def test_odd_readings_are_assigned_to_the_opted_strategy_and_typed(parity_trial, fault):
    runtime = [parity_trial[key]["runtime"] for key in ("scope", "champion")]
    candidate = _candidate(parity_trial["rounds"][0])
    if fault == "legacy":
        for fields in runtime:
            del fields["parity_dispatch"]
    elif fault == "unknown":
        for fields in runtime:
            fields["parity_dispatch"] = "unknown"
    elif fault == "g1":
        _set_odd(parity_trial["rounds"][0]["arms"][0]["before"]["prefill"])
    elif fault == "missing":
        del candidate["before"]["prefill"]["odd_checks"]
    elif fault == "bool":
        candidate["before"]["prefill"]["odd_max_us"] = False
    else:
        candidate["after"]["prefill"]["odd_max_us"] = 2001
    verdict = paired_watch.judge(parity_trial)
    assert verdict["status"] == "invalid", verdict["reasons"]
    if fault != "unknown":
        assert "odd prefill rendezvous" in verdict["reasons"][0]


@pytest.mark.parametrize("fault", ["mixed", "probe", "ragged", "too short"])
def test_odd_activity_is_confined_to_unprobed_homogeneous_long_copy(parity_trial, fault):
    candidate = _candidate(parity_trial["rounds"][0])
    if fault == "mixed":
        first, second = [wave["worker"] for wave in candidate["result"]["quality_waves"]]
        for state, index in ((first, -1), (second, -2)):
            row = state["arrivals"]["events"][index]
            row.update(depth=3, streamed=13)
            row["dispatch"]["consumers"] = 3
            state["prefill"]["odd_checks"] += 1
        candidate["after"] = copy.deepcopy(second)
    else:
        requests = candidate["result"]["copy_waves"][2]["requests"]
        if fault == "probe":
            requests[0]["hardware_probe"] = True
        else:
            for request in requests[:1] if fault == "ragged" else requests:
                request.update(prompt_tokens=64, total_tokens=64 + request["completion_tokens"])
    verdict = paired_watch.judge(parity_trial)
    assert verdict["status"] == "invalid", verdict["reasons"]
    assert verdict["reasons"] == ["odd prefill rendezvous used outside an eligible copy wave"]


def _fifo(depth, *, joined=0, drained=0, streamed=0, waited_us=0):
    return {"depth": depth, "joined": joined, "drained": drained, "streamed": streamed, "waited_us": waited_us}


def _snapshot(events, *, extra_groups=0, extra_requests=0, values=()):
    count = extra_requests + sum(row["depth"] + row["joined"] + row["drained"] + row["streamed"] for row in events)
    state = {"prefill": {}, "requests": {"completed": count},
             "arrivals": {"events": events, "groups": extra_groups + len(events)}}
    _set_odd(state["prefill"], *values)
    return state


@pytest.mark.parametrize("row,eligible", [
    (_fifo(1, streamed=3), False), (_fifo(2, drained=1, streamed=1), True),
    (_fifo(3, streamed=1), True), (_fifo(3, joined=1, streamed=1), False),
    (_fifo(4, drained=1, streamed=1, waited_us=15), False),
    (_fifo(14, drained=1, streamed=1), True), (_fifo(15, drained=1), False),
])
def test_odd_capacity_uses_the_initial_prefix_and_excludes_paid_waits(row, eligible):
    assert wave_watch._odd_capacity([row]) == (int(eligible), int(eligible))


@pytest.mark.parametrize("after", [(2, 1, 1, 100), (2, 1, 0, 101), (2, 2, 0, 99)])
def test_wave_requires_new_wait_for_a_catch_or_max_and_keeps_max_monotone(after):
    first = _fifo(3, streamed=1)
    previous = _snapshot([first], values=(1, 1, 0, 100))
    current = _snapshot([first, _fifo(3, streamed=1)], values=after)
    with pytest.raises(ValueError, match="invalid odd prefill rendezvous change"):
        wave_watch._odd_rendezvous_wave(previous, current, enabled=True, copy=True)


def test_a_retained_previous_stream_cannot_supply_a_new_catch():
    first = _fifo(3, streamed=1)
    previous = _snapshot([first], values=(1, 1, 0, 100))
    current = _snapshot([first, _fifo(3)], values=(2, 2, 1, 100))
    with pytest.raises(ValueError, match="per-wave FIFO odd-prefix coverage"):
        wave_watch._odd_rendezvous_wave(previous, current, enabled=True, copy=True)


def test_expired_wait_and_cold_origin_and_older_fifo_capacity():
    cold = {"prefill": None}
    assert wave_watch.odd_rendezvous_snapshot(cold, True, 0) is None
    waiting = _snapshot([_fifo(3)], values=(1, 1, 0, 0))
    assert wave_watch.odd_rendezvous_snapshot(waiting, True, 3) == (1, 1, 0, 0)
    retained = [_fifo(1)] * 16
    for extra, eligible in ((6, False), (7, True)):
        state = _snapshot(retained, extra_groups=2, extra_requests=extra, values=(2, 1, 1, 50))
        if eligible:
            assert wave_watch.odd_rendezvous_snapshot(state, True, 16 + extra) == (2, 1, 1, 50)
        else:
            with pytest.raises(ValueError, match="FIFO odd-prefix coverage"):
                wave_watch.odd_rendezvous_snapshot(state, True, 16 + extra)


def test_nonzero_gather_map_disables_odd_readings_but_not_unpaid_singletons(parity_trial):
    scope = parity_trial["scope"]
    plan = dict(scope["strategy"], gather=2, gather_map=[0, 2] + [0] * 6)
    assert not arrival_policy.parity_dispatch(scope, plan)
    assert wave_watch.pair_rendezvous_enabled(scope, plan, compact=True)
    worker = {"prefill": dict.fromkeys(wave_watch.ODD_FIELDS, 0)}
    with pytest.raises(ValueError, match="unexpected odd prefill rendezvous counters"):
        wave_watch.odd_rendezvous_snapshot(worker, False, 0)
