"""Typed packet telemetry and fail-closed storage under the exact runtime binding."""
from contextlib import contextmanager
from copy import deepcopy

import pytest
from test_early_watch import _panels
from test_load_watch import load_trial  # noqa: F401
from test_odd_evidence import parity_trial  # noqa: F401
from test_packet_watch import early_trial, trial  # noqa: F401
from test_paired_watch import archive  # noqa: F401
from test_partial_watch import trial as partial_trial  # noqa: F401
from test_short_cuda_watch import _candidate
from test_short_cuda_watch import trial as cuda_trial  # noqa: F401
from test_wide_lead_evidence import native_trial  # noqa: F401

from ironmule import layout_policy, load_memory, wave_policy
from lab.portable_gpu import generation_build


def _observation(data):
    candidate = _panels(_candidate(data["rounds"][0]))
    candidate["quality"].update(prefill_pairs_by_wave=[6, 0], prefill_pairs=6, grouped=12,
                                short_triples=0, short_quads=0, long_triples=0,
                                short_mmq_calls_by_wave=[390, 80])
    return candidate


@pytest.mark.parametrize("change", [
    {"coalesced": True}, {"coalesced": 14.0}, {"coalesced": 13}, {"coalesced": 0},
    {"coalesced": -1}, {"coalesced": 15}, {"matched": 12}, {"gaps_us": [3]*14},
    {"gaps_us": [3, 3, 4, 4, 5, 5] + [26]*8}, {"stamp": 0},
])
def test_held_write_requires_exact_typed_fifo_counts_and_clock(trial, change):  # noqa: F811
    candidate = _observation(trial)
    load_memory._check_early(candidate, True, packet=True)
    with pytest.raises(ValueError):
        load_memory._check_early(candidate, True)
    for k in ("partial", "early"):
        candidate["quality"][k+"_events_by_wave"][0][0]["early"].update(change)
    with pytest.raises(ValueError):
        load_memory._check_early(candidate, True, packet=True)


@pytest.mark.parametrize("change", [
    {"prefill_pairs": 5}, {"prefill_pairs_by_wave": [5, 1]}, {"grouped": 10},
    {"short_triples": 1}, {"short_mmq_calls_by_wave": [389, 80]}, {"short_mmq_calls_by_wave": [400, 81]},
])
def test_incomplete_pairs_cannot_earn_search_credit(trial, change):  # noqa: F811
    candidate = _observation(trial)
    candidate["quality"].update(change)
    with pytest.raises(ValueError):
        load_memory._check_early(candidate, True, packet=True)


def test_packet_veto_must_survive_import_when_all_writes_are_separate(trial):  # noqa: F811
    candidate = _observation(trial)
    record = {"orders": [{"arrivals": {"B": deepcopy(candidate)}} for _ in range(2)],
              "reasons": [], "qualified": True}
    assert load_memory._early_status(record, True, packet=True)
    for order in record["orders"]:
        panel = order["arrivals"]["B"]
        panel["quality"]["early_sent"] -= 1
        for key in ("partial", "early"):
            marker = panel["quality"][key+"_events_by_wave"][0][0]["early"]
            marker.update(sent=13, matched=13, coalesced=0, gaps_us=marker["gaps_us"][:-1])
        load_memory._check_early(panel, True, packet=True)
    with pytest.raises(ValueError):
        load_memory._early_status(record, True, packet=True)
    record.update(reasons=["inactive full packet dispatch across both orders"], qualified=False)
    assert not load_memory._early_status(record, True, packet=True)
    with pytest.raises(ValueError):
        load_memory._early_status(record, True, packet=False)


def test_transport_override_is_bound_to_candidate_and_disabled_for_controls(trial, monkeypatch, tmp_path):  # noqa: F811
    scope = trial["scope"]
    plan = scope["strategy"]
    snapshot = {"native": layout_policy.native(scope["binary"])}

    @contextmanager
    def capture(*args, **kwargs):
        yield kwargs["overrides"]

    monkeypatch.setattr(generation_build, "_verified", lambda *_: tmp_path)
    monkeypatch.setattr(generation_build.trial_worker, "snapshot", lambda _: snapshot)
    monkeypatch.setattr(generation_build.trial_worker, "worker", capture)
    monkeypatch.setenv("IRONMULE_MOE_PACKET", "untrusted")
    assert "IRONMULE_MOE_PACKET" not in generation_build.trial_worker._environment(True)
    for candidate, strategy, assigned in (
            (False, plan, False), (True, plan, True), (True, dict(plan, burst=0), False),
            (True, dict(plan, gather=2, gather_map=[2] + [0] * 7), False)):
        if candidate:
            snapshot["strategy"] = strategy
        with generation_build.worker(tmp_path, dict(scope, strategy=strategy), None, tmp_path,
                                     candidate=candidate, timeout=1) as overrides:
            assert overrides.get("IRONMULE_MOE_PACKET") == (wave_policy.PACKET if assigned else None)
            assert "IRONMULE_MOE_ODD" not in overrides
