"""Replay synthetic pre-reader writes without launching workers or claiming performance."""

from contextlib import contextmanager
from copy import deepcopy

import pytest
from test_load_watch import load_trial  # noqa: F401
from test_odd_evidence import parity_trial  # noqa: F401
from test_paired_watch import archive  # noqa: F401
from test_partial_watch import _wide
from test_partial_watch import trial as partial_trial  # noqa: F401
from test_short_cuda_watch import _candidate
from test_short_cuda_watch import trial as cuda_trial  # noqa: F401
from test_tail_binding import TAIL, binding  # noqa: F401
from test_wide_lead_evidence import (
    _states,
    native_trial,  # noqa: F401
)

from ironmule import arrival_policy, layout_policy, load_memory, wave_policy
from ironmule._experience_store import encode
from lab.portable_gpu import arrival_watch, generation_build, paired_watch


def _write(gaps, limit):
    return {"at_us": 30, "sent": len(gaps), "matched": len(gaps), "gaps_us": gaps, "max_tokens": limit}


def _rows(arm):
    for state in [*_states(arm), arm["after"]]:
        yield from state["arrivals"]["events"]


@pytest.fixture
def trial(partial_trial):  # noqa: F811
    for key in ("scope", "champion"):
        partial_trial[key]["runtime"].update(tail_dispatch=wave_policy.TAIL, tail_advice=deepcopy(TAIL),
                                              early_dispatch=wave_policy.EARLY)
    for period in partial_trial["rounds"]:
        for row in _rows(_candidate(period)):
            row["early"] = None
            if row["partial"]:
                # Held 2+6, two extra arrivals after the drain, then six later joins.
                row["early"] = _write([*row["partial"]["gaps_us"], 15, 28], 32)
            elif row["depth"] == 3 and row["streamed"] == 1:
                # A long four-request copy wave. Last request arrived before the write.
                row.update(first_us=20, early=_write([20], 128))
    return partial_trial


def test_runtime_requires_the_full_predecessor_and_explicit_version(monkeypatch, binding):  # noqa: F811
    monkeypatch.setenv("IRONMULE_EARLY_DISPATCH", wave_policy.EARLY)
    with pytest.raises(ValueError, match="unbound early"):
        binding(None)
    monkeypatch.setenv("IRONMULE_TAIL_ADVICE", encode(TAIL).decode())
    base = binding(None)
    assert base["runtime"]["early_dispatch"] == "pre-reader-v1"
    assert not arrival_policy.early_dispatch(base, None)
    with pytest.raises(ValueError, match="unbound early"):
        arrival_policy.early_dispatch({"runtime": dict(base["runtime"], early_advice={})}, None)
    for field in ("partial_dispatch", "partial_advice", "tail_dispatch", "tail_advice", "parity_dispatch"):
        invalid = deepcopy(base)
        del invalid["runtime"][field]
        with pytest.raises(ValueError):
            arrival_policy.early_dispatch(invalid, None)
    for wrong in ("", "1", "pre-reader-v2"):
        monkeypatch.setenv("IRONMULE_EARLY_DISPATCH", wrong)
        with pytest.raises(ValueError, match="unbound early"):
            binding(None)
    monkeypatch.delenv("IRONMULE_EARLY_DISPATCH")
    del base["runtime"]["early_dispatch"]
    assert binding(None) == base


def test_only_bound_no_wait_worker_gets_the_override(trial, monkeypatch, tmp_path):
    scope = trial["scope"]
    plan = scope["strategy"]
    snapshot = {"native": layout_policy.native(scope["binary"])}

    @contextmanager
    def fake_worker(*args, **kwargs):
        yield kwargs["overrides"]

    monkeypatch.setattr(generation_build, "_verified", lambda *_: tmp_path)
    monkeypatch.setattr(generation_build.trial_worker, "snapshot", lambda _: snapshot)
    monkeypatch.setattr(generation_build.trial_worker, "worker", fake_worker)
    monkeypatch.setenv("IRONMULE_MOE_EARLY", "spurious")
    assert "IRONMULE_MOE_EARLY" not in generation_build.trial_worker._environment(True)
    for candidate, strategy, assigned in (
            (False, plan, False), (True, plan, True), (True, dict(plan, burst=0), False),
            (True, dict(plan, gather=2, gather_map=[2] + [0] * 7), False)):
        if candidate:
            snapshot["strategy"] = strategy
        with generation_build.worker(tmp_path, dict(scope, strategy=strategy), None, tmp_path,
                                     candidate=candidate, timeout=1) as overrides:
            assert overrides.get("IRONMULE_MOE_EARLY") == (wave_policy.EARLY if assigned else None)
            assert overrides.get("IRONMULE_MOE_PARTIAL") == ("6" if assigned else None)


@pytest.mark.parametrize("mixed,copy", [(2, 2), (1, 0), (0, 1), (0, 0)])
def test_combined_activity_is_independent_of_per_order_speed_and_partial_veto(trial, mixed, copy):
    for index, period in enumerate(trial["rounds"]):
        arm = _candidate(period)
        for row in _rows(arm):
            if row["partial"] and index >= mixed:
                row.update(early=None, partial=None, first_us=15)
            elif row["early"] and not row["partial"] and index >= copy:
                row.update(early=None, first_us=25)
    result = paired_watch.judge(trial)
    reasons = []
    if not mixed:
        reasons.append("inactive partial stream dispatch across both orders")
    if not (mixed or copy):
        reasons.append("inactive early stream dispatch across both orders")
    assert result["status"] == ("veto" if reasons else "passed"), result["reasons"]
    assert result["reasons"] == reasons
    assert not result["observation"]["performance_regression"]


@pytest.mark.parametrize("bad", [
    {"at_us": 24}, {"at_us": 46}, {"at_us": 30.0}, {"matched": 7}, {"sent": True}, {"extra": 1},
    {"max_tokens": 65}, {"max_tokens": False}, {"gaps_us": [3, 3, 4, 4, 5, 5, 14, 28]},
    {"gaps_us": [3, 3, 4, 4, 5, 6, 15, 28]}, {"gaps_us": [3, 3, 4, 4, 5, 5, 15, 31]},
    {"gaps_us": [3, 3, 4, 4, 5, 5, 28, 27]}, {"gaps_us": [3, 3, 4, 4, 5, 5, 15.0, 28]},
    {"gaps_us": [3, 3, 4, 4, 5], "matched": 5, "sent": 5},
    {"gaps_us": [3, 3, 4, 4, 5, 5] + [15] * 9, "matched": 15, "sent": 15},
])
def test_held_identity_timing_and_handback_cannot_be_forged(trial, bad):
    arm = _candidate(trial["rounds"][1])
    for row in _wide(arm):
        row["early"].update(bad)
    assert paired_watch.judge(trial)["status"] == "invalid"


@pytest.mark.parametrize("fault", ["control", "old protocol", "missing", "dropped held", "edited later",
                                   "wrong mixed limit", "wrong copy limit", "missing copy", "probe", "nonstream"])
def test_replay_rejects_unassigned_and_misattributed_writes(trial, fault):
    period = trial["rounds"][0]
    arm = _candidate(period)
    if fault == "control":
        period["arms"][0]["before"]["arrivals"]["events"][0]["early"] = None
    elif fault == "old protocol":
        for key in ("scope", "champion"):
            del trial[key]["runtime"]["early_dispatch"]
    elif fault == "missing":
        del arm["before"]["arrivals"]["events"][0]["early"]
    elif fault == "edited later":
        _wide(arm)[0]["early"]["at_us"] += 1
    elif fault in ("dropped held", "wrong mixed limit"):
        for row in _wide(arm):
            if fault == "dropped held":
                row["early"] = None
            else:
                row["early"]["max_tokens"] = 33
    elif fault in ("probe", "nonstream"):
        request = arm["result"]["copy_waves"][2]["requests"][0]
        request.update({"hardware_probe": True} if fault == "probe" else {"stream": False})
    else:
        for row in _rows(arm):
            if row["early"] and not row["partial"]:
                if fault == "missing copy":
                    row["early"] = None
                else:
                    row["early"]["max_tokens"] = 127
    assert paired_watch.judge(trial)["status"] == "invalid"


def test_oddness_uses_real_consumers_after_direct_drain_and_strict_fifo(trial):
    plan = trial["scope"]["strategy"]
    arm = _candidate(trial["rounds"][0])
    row = arm["result"]["copy_waves"][2]["worker"]["arrivals"]["events"][-1]
    row.update(depth=2, drained=1, drain_gaps_us=[3], first_us=3)

    def verify():
        return arrival_watch._event(row, plan, drain=True, dispatch=True, dual=True, partial=6, early=True)

    assert verify() == 4
    row["early"]["gaps_us"] = [14]
    with pytest.raises(ValueError, match="predates"):
        verify()
    row["early"]["gaps_us"] = [15]
    row.update(depth=1, streamed=2)
    row["dispatch"]["consumers"] = 2
    with pytest.raises(ValueError, match="ineligible"):
        verify()


def test_copy_canary_may_fire_but_history_cannot_supply_a_measured_write(trial):
    arm = _candidate(trial["rounds"][0])
    state = arm["result"]["copy_waves"][2]["worker"]
    paired_watch.check_worker(state, trial["scope"], "B", state["requests"]["completed"])
    quiet = {"before": state,
             "result": {"copy_waves": arm["result"]["copy_waves"][3:4], "quality_waves": []}}
    assert not paired_watch._early_activity(quiet)
    state["arrivals"]["events"][-1]["early"]["max_tokens"] = 65
    with pytest.raises(ValueError, match="ineligible early copy"):
        paired_watch.check_worker(state, trial["scope"], "B", state["requests"]["completed"])


def _panels(arm):
    """Reduce only each wave's new event, excluding the warmup and the retained history."""
    def summarize(waves):
        events = [w["worker"]["arrivals"]["events"][-1] for w in waves]
        writes = [r for r in events if r["early"]]
        held = [r for r in events if r["partial"]]
        return {
            "waves": len(waves), "requests": sum(w["width"] for w in waves), "groups": len(events),
            "initial": sum(e["depth"] for e in events), "streamed": sum(e["streamed"] for e in events),
            "joined": 0, "drained": 0, "drain_checks": sum(e["scan_us"] is not None for e in events),
            "partial_enabled": True, "partial_count": len(held), "partial_held": sum(r["partial"]["matched"] for r in held),
            "partial_events_by_wave": [[deepcopy(r)] if r["partial"] else [] for r in events],
            "early_enabled": True, "early_count": len(writes), "early_sent": sum(r["early"]["sent"] for r in writes),
            "early_events_by_wave": [[deepcopy(r)] if r["early"] else [] for r in events],
        }

    copies = arm["result"]["copy_waves"]
    panels = {str(n): summarize([w for w in copies if w["width"] == n]) for n in (2, 4, 8, 16)}
    panels.update(aggregate=summarize(copies), quality=summarize(arm["result"]["quality_waves"]))
    return panels


def test_memory_reconciles_every_partition_and_never_credits_a_stale_or_reordered_write(trial):
    panels = _panels(_candidate(trial["rounds"][0]))
    load_memory._check_partial(panels, 6)
    load_memory._check_early(panels, True)
    with pytest.raises(ValueError):
        load_memory._check_early(panels, False)
    for fault in ("shift", "held", "time", "lost", "coverage", "limit", "bool", "handback"):
        altered = deepcopy(panels)
        quality = altered["quality"]
        row = altered["aggregate"]["early_events_by_wave"][2][0]
        if fault == "shift":
            altered["4"]["early_events_by_wave"].reverse()
        elif fault == "held":
            quality["partial_events_by_wave"][0][0]["early"]["at_us"] += 1
        elif fault == "time":
            row["early"]["at_us"] = 46
        elif fault == "lost":
            quality["early_count"] = 0
        elif fault == "coverage":
            row["streamed"] = 2
        elif fault == "limit":
            row["early"]["max_tokens"] = 32
        elif fault == "bool":
            altered["4"]["early_sent"] = True
        else:
            row["early"]["matched"] = 0
        with pytest.raises(ValueError):
            load_memory._check_early(altered, True)


def test_inactive_mixed_or_copy_only_cannot_become_qualified_on_memory_import():
    labels = ["inactive partial stream dispatch across both orders",
              "inactive early stream dispatch across both orders"]
    empty = {"quality": {"early_count": 0, "partial_count": 0}, "aggregate": {"early_count": 0}}
    data = {"orders": [{"arrivals": {"B": deepcopy(empty)}} for _ in range(2)],
            "reasons": labels, "qualified": False}
    load_memory._early_status(data, True)
    for bad in (labels[::-1], labels[:1], []):
        with pytest.raises(ValueError):
            load_memory._early_status(dict(data, reasons=bad, qualified=not bad), True)
    events = data["orders"][1]["arrivals"]["B"]
    events["aggregate"]["early_count"] = 1
    load_memory._early_status(dict(data, reasons=labels[:1]), True)
    with pytest.raises(ValueError):
        load_memory._early_status(dict(data, reasons=[], qualified=True), True)
    events["quality"].update(early_count=1, partial_count=1)
    load_memory._early_status(dict(data, reasons=[], qualified=True), True)
