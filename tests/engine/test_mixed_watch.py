"""Synthetic HTTP counters only. No timing here qualifies a strategy."""
import copy

import pytest
from test_arrival_policy import attach
from test_layout_generation import routes
from test_paired_watch import _generation, archive  # noqa: F401
from test_wave_policy import PARENT, RUNTIME, readings

from ironmule import arrival_policy, layout_policy, ttft_policy
from lab.portable_gpu import arrival_watch, generation_history, paired_watch, wave_watch


def _arm(base, limit, name="B"):
    """Keep regular wave pairs and replace only the mixed worker dispatch."""
    data = _generation(base)
    scope = data["scope" if name == "B" else "champion"]
    scope["runtime"].update(RUNTIME, mixed_policy="short-prefill-v1", arrival_policy=arrival_policy.DRAIN)
    plan = dict(ttft_policy.DEFAULT, packed=1, layout=layout_policy.select(routes(), PARENT),
                gather_map=[0]*8, stripe_map=[0, 8, 32], short=limit)
    scope["strategy"] = plan
    arm = next(a for a in data["rounds"][0]["arms"] if a["name"] == name)
    readings(arm, plan)
    attach(arm)
    waves = arm["result"]["copy_waves"] + arm["result"]["quality_waves"]
    for state in [arm["before"], *(w["worker"] for w in waves)]:
        state["prefill"].update(moe_short_triples=0, moe_short_quads=0)
        state["arrivals"].update(version=arrival_policy.DRAIN, drain_checks=0, drained=0)
        for event in state["arrivals"]["events"]:
            event.update(scan_us=None, drain_us=None, drained=0, drain_gaps_us=[])
    lengths = [[26]*2 + [27] + [30]*3 + [31]*4 + [35] + [55]*5, [26, 55]]
    pf = copy.deepcopy(waves[-3]["worker"]["prefill"])
    quads = int(limit == 4)
    pf["moe_short_triples"] = 2
    pf["moe_short_quads"] = quads
    pf["calls"] += 6 - quads
    pf["moe_column_calls"] += 6 - quads
    pf["prompts"] += 14
    pf["rows"] += 2*26 + 3*30 + 4*31 + 5*55
    for wave, sizes in zip(waves[-2:], lengths, strict=True):
        wave["worker"]["prefill"] = copy.deepcopy(pf)
        for r, size in zip(wave["requests"], sizes, strict=True):
            r.update(prompt_tokens=size, total_tokens=size+r["completion_tokens"])
    arm["after"] = copy.deepcopy(waves[-1]["worker"])
    return arm, scope, plan


@pytest.mark.parametrize("name", ["B", "A", "AA"])
@pytest.mark.parametrize("limit", [3, 4])
def test_short_rectangles_in_measured_winner_or_inherited_control(archive, limit, name):  # noqa: F811
    arm, scope, plan = _arm(archive, limit, name)
    assert paired_watch._telemetry(arm, scope, "B") == -1
    assert wave_watch.check(arm, scope, plan)["missed"] == 0
    # Keep every counter feasible, but replace all wider calls with ordinary pairs.
    for state in [*(w["worker"] for w in arm["result"]["quality_waves"]), arm["after"]]:
        pf = state["prefill"]
        pf["calls"] += int(limit == 4)
        pf["moe_column_calls"] = pf["calls"]
        pf["moe_short_triples"] = pf["moe_short_quads"] = 0
        pf["prompts"] -= 2
        pf["rows"] -= 30 + 55
    with pytest.raises(ValueError, match="inactive mixed"):
        wave_watch.check(arm, scope, plan)


def test_startup_is_checked_but_needs_no_mixed_request(archive):  # noqa: F811
    arm, scope, _ = _arm(archive, 4)
    cold = copy.deepcopy(arm["before"])
    cold["requests"]["completed"] = 0
    cold["arrivals"].update(covered=0, groups=0, events=[])
    cold["prefill"] = None
    paired_watch.check_worker(cold, scope, "B", 0)
    pair = copy.deepcopy(arm["result"]["copy_waves"][0]["worker"])
    pair["requests"]["completed"] = 2
    pair["arrivals"].update(covered=2, groups=1, events=pair["arrivals"]["events"][-1:])
    generation_history.check_pair(pair, scope)
    pair["prefill"]["moe_short_triples"] = 1
    with pytest.raises(ValueError, match="short"):
        generation_history.check_pair(pair, scope)


@pytest.mark.parametrize("fault", ["bool", "missing", "extra", "type", "long", "policy", "absent", "quad"])
def test_worker_binds_both_short_counters_and_plan_to_the_protocol(archive, fault):  # noqa: F811
    arm, scope, plan = _arm(archive, 3)
    state = arm["after"]
    pf = state["prefill"]
    if fault == "bool":
        pf["moe_short_quads"] = False
    elif fault == "missing":
        del pf["moe_short_quads"]
    elif fault == "extra":
        del plan["short"]
    elif fault == "type":
        plan["short"] = 3.0
    elif fault == "long":
        plan["triple"] = 1
    elif fault == "policy":
        scope["runtime"]["mixed_policy"] = "unknown"
    elif fault == "absent":
        del scope["runtime"]["mixed_policy"]
    elif fault == "quad":
        pf.update(moe_short_quads=1, moe_short_triples=0)
    state["strategy"] = plan
    with pytest.raises(ValueError, match="short|mixed"):
        paired_watch.check_worker(state, scope, "B", 107)


@pytest.mark.parametrize("fault", ["copy", "rows", "type", "packed", "counts", "lengths"])
def test_short_wave_rejects_misattribution_even_with_correct_totals(archive, fault):  # noqa: F811
    arm, scope, plan = _arm(archive, 4)
    result = arm["result"]
    wave = result["quality_waves"][0]
    pf = wave["worker"]["prefill"]
    if fault == "copy":
        result["copy_waves"][-1]["worker"]["prefill"]["moe_short_triples"] = 1
    elif fault == "rows":
        pf["rows"] += 1
    elif fault == "type":
        pf["moe_short_quads"] = True
    elif fault == "packed":
        pf["moe_column_calls"] -= 1
    elif fault == "counts":
        pf.update(moe_short_quads=2, moe_short_triples=0)
    else:
        # A claimed quad cannot consist of four different lengths with the same sum.
        for row, n in zip(wave["requests"][6:10], (28, 29, 33, 34), strict=True):
            row["prompt_tokens"] = n
    with pytest.raises(ValueError):
        wave_watch.check(arm, scope, plan)


def test_eligibility_intervals_and_shared_fifo_capacity_are_exact():
    assert wave_watch._feasible([2]*3 + [64]*4, 2, 1, 262, short=4, quads=1)
    for n in (1, 65, 149):
        assert not wave_watch._feasible([n]*3, 1, 1, 3*n, short=3)
        assert not wave_watch._feasible([n]*4, 1, 0, 4*n, short=4, quads=1)
    assert not wave_watch._feasible([64]*4, 1, 0, 256, short=3, quads=1)
    arrival_watch._groups([4, 5], 9, 1, 1)
    for sizes in ([2, 2, 3, 2], [6, 2, 1], [4, 4, 1]):
        with pytest.raises(ValueError, match="FIFO groups"):
            arrival_watch._groups(sizes, 9, 1, 1)


@pytest.mark.parametrize("control", ["A", "AA"])
@pytest.mark.parametrize("orders", [(0,), (1,), (0, 1)])
def test_faster_mixed_median_cannot_hide_a_capacity_loss(archive, orders, control):  # noqa: F811
    from ironmule import mixed_policy
    from lab.portable_gpu import verify_generations

    data = _generation(archive)
    for i in orders:
        arm = next(a for a in data["rounds"][i]["arms"] if a["name"] == control)
        wave = arm["result"]["quality_waves"][1]
        for request in wave["requests"]:
            request.update(ttft_ms=20, latency_ms=40)
        wave["elapsed_s"] = 0.04
    for target in ("scope", "champion"):
        data[target]["runtime"]["mixed_policy"] = mixed_policy.LEGACY
    assert paired_watch.judge(data)["passed"]
    for target in ("scope", "champion"):
        data[target]["runtime"]["mixed_policy"] = mixed_policy.VERSION
    report = paired_watch.judge(data)
    assert report["status"] == "veto" and report["observation"]["performance_regression"]
    assert len(report["reasons"]) == 2 * len(orders)
    for i, row in enumerate(report["rounds"]):
        failures = {s.split(": ")[1] for s in report["reasons"] if s.startswith(row["order"] + ":")}
        assert failures == ({"quality output_tps regressed", "quality requests_per_s regressed"}
                            if i in orders else set())
        assert row["quality"]["B"]["ttft_p50_ms"] < row["quality"][control]["ttft_p50_ms"]
    diag = verify_generations._explain(report, {"training_rows": 90})
    assert [o["regressions"] for o in diag["orders"]] == [2 * int(i in orders) for i in range(2)]
    repeated = {r["metric"] for r in diag["repeated_losses"] if r["load"] == "quality"}
    assert repeated == ({"output_tps", "requests_per_s"} if len(orders) == 2 else set())


def test_throughput_guard_preserves_a_valid_candidate_and_rejects_bad_elapsed_time(archive):  # noqa: F811
    from ironmule import mixed_policy

    data = _generation(archive)
    for target in ("scope", "champion"):
        data[target]["runtime"]["mixed_policy"] = mixed_policy.VERSION
    result = paired_watch.judge(data)
    assert result["passed"] and not result["observation"]["performance_regression"]
    for row in result["rounds"]:
        assert {"output_tps", "per_user_tps", "requests_per_s"} <= row["quality"]["B"].keys()
    data["rounds"][0]["arms"][1]["result"]["quality_waves"][1]["elapsed_s"] = 0.001
    assert paired_watch.judge(data)["status"] == "invalid"


def _lead_trial(data, *, inactive=(), inherited=False, mode=1, protocol="staggered-lead-v1"):
    """Split the mixed wave after two arrivals. A prior winner may also use the lead."""
    data = _generation(data)
    scope, champion = data["scope"], data["champion"]
    plan = dict(ttft_policy.DEFAULT, packed=1, layout=layout_policy.select(routes(), PARENT),
                gather_map=[0]*8, stripe_map=[0, 8, 32], lead=mode)
    scope["strategy"] = plan
    champion.update(shape=scope["shape"], generated_sha256=scope["generated_sha256"])
    if inherited:
        champion["strategy"] = dict(plan, packed=0, lead=1)
    for target in (scope, champion):
        target["runtime"].update(RUNTIME, mixed_policy="short-prefill-v2", mixed_lead=protocol,
                                 arrival_policy=arrival_policy.QUEUED)
    for i, period in enumerate(data["rounds"]):
        for arm in period["arms"]:
            candidate = arm["name"] == "B"
            strategy = (scope if candidate else champion).get("strategy")
            readings(arm, strategy)
            attach(arm)
            result = arm["result"]
            states = [arm["before"]] + [w["worker"] for w in result["copy_waves"] + result["quality_waves"]]
            for state in states:
                state["arrivals"]["version"] = arrival_policy.QUEUED
                if strategy:
                    state["prefill"]["moe_leads"] = 0
            for offset, wave in enumerate(result["quality_waves"]):
                sizes = [26, 55] if offset else [26]*14 + [55]*2
                for r, length in zip(wave["requests"], sizes, strict=True):
                    r.update(prompt_tokens=length, total_tokens=length+r["completion_tokens"])
                state = wave["worker"]
                if candidate and i not in inactive:
                    state["arrivals"]["events"][-1-offset].update(depth=2, streamed=14, first_us=500)
                pf = state["prefill"]
                pf.update(calls=51, prompts=102, rows=44*298+12*26+2*55)
                if strategy:
                    pf["moe_leads"] = int(candidate and i not in inactive)
                    if strategy["packed"]:
                        pf["moe_column_calls"] = pf["calls"]
            arm["after"] = copy.deepcopy(states[-1])
    return data


@pytest.mark.parametrize("inactive", [(), (0,), (1,), (0, 1)])
@pytest.mark.parametrize("mode,protocol", [(1, "staggered-lead-v1"), (1, "staggered-lead-v2"), (2, "staggered-lead-v2")])
def test_inactive_mixed_lead_vetoes_only_the_candidate_order(archive, monkeypatch, inactive, mode, protocol):  # noqa: F811
    from ironmule import evolution
    from lab.portable_gpu import layout_check, mmvq_check

    data = _lead_trial(archive, inactive=inactive, inherited=True, mode=mode, protocol=protocol)
    # Isolate HTTP judgement from the separately tested direct and device probes.
    data.update(layout_test={}, screen={"rows": [{"sample": {}}], "screen_binary": {"libggml-cuda.so": "1"*64}},
                confirmation={})
    for module, name in ((evolution, "validate_screen"), (evolution, "check_sample"),
                         (ttft_policy, "check_dispatch"), (layout_policy, "execution"),
                         (layout_check, "check_receipt"), (mmvq_check, "check_receipt")):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: None)
    verdict = paired_watch.judge(data)
    assert verdict["status"] == ("veto" if inactive else "passed"), verdict["reasons"]
    assert verdict["reasons"] == [",".join(paired_watch.ORDERS[i]) + ": inactive mixed lead dispatch" for i in inactive]
    assert not verdict["observation"]["performance_regression"]
    assert all(set(r) == {"missed", "unmatched_waits"} for r in verdict["observation"]["pairing"]["orders"])


@pytest.mark.parametrize("fault", ["marker", "version", "type", "short", "triple", "layout", "warmup",
                                  "missing", "extra", "float", "copy", "full", "groups", "same", "long", "total"])
def test_lead_requires_partial_distinct_short_queue_and_exact_binding(archive, fault):  # noqa: F811
    data = _lead_trial(archive)
    scope = data["scope"]
    plan = scope["strategy"]
    arm = data["rounds"][0]["arms"][1]
    mixed = arm["result"]["quality_waves"][0]
    if fault == "marker":
        del scope["runtime"]["mixed_lead"]
    elif fault == "version":
        scope["runtime"]["mixed_policy"] = "short-prefill-v1"
    elif fault == "type":
        plan["lead"] = True
    elif fault == "short":
        plan["short"] = 3
    elif fault == "triple":
        plan["triple"] = 1
    elif fault == "layout":
        del plan["layout"]
    elif fault == "warmup":
        arm["before"]["prefill"]["moe_leads"] = 1
    elif fault == "missing":
        del arm["after"]["prefill"]["moe_leads"]
    elif fault == "extra":
        del plan["lead"]
    elif fault == "float":
        mixed["worker"]["prefill"]["moe_leads"] = 1.
    elif fault == "copy":
        arm["result"]["copy_waves"][-1]["worker"]["prefill"]["moe_leads"] = 1
    elif fault == "full":
        mixed["worker"]["arrivals"]["events"][-1].update(depth=16, streamed=0, first_us=None)
    elif fault == "groups":
        mixed["worker"]["prefill"]["moe_leads"] = 2
    elif fault in ("same", "long"):
        for row in mixed["requests"][-2:]:
            row["prompt_tokens"] = 26 if fault == "same" else 65
    else:
        arm["after"]["prefill"]["moe_leads"] = 2
    with pytest.raises(ValueError):
        paired_watch._telemetry(arm, scope, "B")
        wave_watch.check(arm, scope, plan)


def test_lead_uses_disjoint_short_prompt_capacity_and_one_start_per_group():
    before = {"arrivals": {"groups": 0}}
    after = {"arrivals": {"groups": 2, "events": [{"depth": 2, "joined": 0, "streamed": 0}] * 2}}
    wave_watch._lead_capacity(before, after, [2, 64, 2, 64], 2, 0)
    for lengths, pairs in (([2, 2, 2, 64], 0), ([2, 64, 2, 64], 1), ([2, 64, 1, 64], 0)):
        with pytest.raises(ValueError, match="lead"):
            wave_watch._lead_capacity(before, after, lengths, 2, pairs)


@pytest.mark.parametrize("mode,protocol", [(1, "staggered-lead-v1"), (2, "staggered-lead-v2")])
def test_lead_canary_ignores_absence_but_rejects_fictitious_dispatch(archive, mode, protocol):  # noqa: F811
    data = _lead_trial(archive, mode=mode, protocol=protocol)
    scope = data["scope"]
    arm = data["rounds"][0]["arms"][1]
    cold = copy.deepcopy(arm["before"])
    cold["requests"]["completed"] = 0
    cold["arrivals"].update(covered=0, groups=0, events=[])
    cold["prefill"] = None
    paired_watch.check_worker(cold, scope, "B", 0)
    pair = copy.deepcopy(arm["result"]["copy_waves"][0]["worker"])
    pair["requests"]["completed"] = 2
    pair["arrivals"].update(covered=2, groups=1, events=pair["arrivals"]["events"][-1:])
    generation_history.check_pair(pair, scope)
    pair["prefill"]["moe_leads"] = 1
    with pytest.raises(ValueError, match="lead"):
        generation_history.check_pair(pair, scope)


@pytest.mark.parametrize("mode,protocol", [
    (2, "staggered-lead-v1"), (2, "unknown"), (2.0, "staggered-lead-v2"),
    (True, "staggered-lead-v2"), (0, "staggered-lead-v2"), (3, "staggered-lead-v2"),
])
def test_lead_mode_must_be_authorized_by_the_bound_protocol(archive, mode, protocol):  # noqa: F811
    data = _lead_trial(archive, mode=mode, protocol=protocol)
    with pytest.raises(ValueError, match="lead"):
        paired_watch._telemetry(data["rounds"][0]["arms"][1], data["scope"], "B")


def test_deep_lead_cannot_move_a_dispatch_to_the_two_request_wave(archive):  # noqa: F811
    data = _lead_trial(archive, mode=2, protocol="staggered-lead-v2")
    arm, scope = data["rounds"][0]["arms"][1], data["scope"]
    # Keep the total and outputs unchanged. The later wave cannot reach five pending requests.
    arm["result"]["quality_waves"][0]["worker"]["prefill"]["moe_leads"] = 0
    paired_watch._telemetry(arm, scope, "B")
    with pytest.raises(ValueError, match="moe_leads"):
        wave_watch.check(arm, scope, scope["strategy"])


def test_deep_lead_requires_five_short_requests_per_distinct_partial_fifo_group():
    before = {"arrivals": {"groups": 0}}

    def check(events, lengths, leads=1):
        rows = [{"depth": initial, "joined": 0, "streamed": late} for initial, late in events]
        after = {"arrivals": {"groups": len(rows), "events": rows}}
        wave_watch._lead_capacity(before, after, lengths, leads, 0, pending=5)

    check([(5, 0)], [2]*4 + [64])
    check([(15, 1)], [2]*14 + [64, 149])
    check([(2, 3), (1, 4)], [2]*8 + [64]*2, 2)
    for events, lengths, leads in (
        ([(4, 0), (3, 1)], [2]*4 + [64]*4, 1),
        ([(16, 0)], [2]*8 + [64]*8, 1),
        ([(1, 4)], [2]*3 + [64, 65], 1),
        ([(8, 2)], [2]*6 + [64, 149, 149, 149], 1),
        ([(5, 0), (4, 1)], [2]*7 + [64]*2 + [65], 2),
        ([(6, 0), (4, 0)], [2]*8 + [64]*2, 2),
    ):
        with pytest.raises(ValueError, match="lead"):
            check(events, lengths, leads)
