"""Synthetic, independent HTTP replay for a single cold 16-request command."""

from copy import deepcopy

import pytest
from test_early_watch import _rows, _write
from test_early_watch import trial as early_trial  # noqa: F401
from test_load_watch import load_trial  # noqa: F401
from test_odd_evidence import parity_trial  # noqa: F401
from test_odd_watch import LENGTHS
from test_odd_watch import trial as odd_trial  # noqa: F401
from test_paired_watch import archive  # noqa: F401
from test_partial_watch import _wide
from test_partial_watch import trial as partial_trial  # noqa: F401
from test_short_cuda_watch import _candidate
from test_short_cuda_watch import trial as cuda_trial  # noqa: F401
from test_wide_lead_evidence import _states, native_trial  # noqa: F401

from ironmule import wave_policy
from lab.portable_gpu import arrival_watch, paired_watch


def _pairs(arm, pairs, rows):
    states = _states(arm)
    prior = states[-3]["prefill"]
    for i, state in enumerate(states[-2:]):
        pf = state["prefill"]
        pf.update(calls=prior["calls"] + pairs, prompts=prior["prompts"] + 2 * pairs, rows=prior["rows"] + rows)
        if arm["name"] == "B":
            pf.update(moe_column_calls=pf["calls"],
                      short_mmq_calls=prior["short_mmq_calls"] + 39 * (16 - pairs + 2 * i))
    arm["after"] = deepcopy(states[-1])


@pytest.fixture
def trial(early_trial):  # noqa: F811
    for key in ("scope", "champion"):
        early_trial[key]["runtime"].update(
            packet_dispatch=wave_policy.PACKET,
            packet_advice={"source": "9" * 64, "attempts": 3, "failed": 12, "split": 7, "pairs": 2, "packets": 1})
    for i, period in enumerate(early_trial["rounds"]):
        lengths = LENGTHS if not i else [*LENGTHS[:-2], 31, 31]
        for arm in period["arms"]:
            for row, n in zip(arm["result"]["quality_waves"][0]["requests"], lengths, strict=True):
                row.update(prompt_tokens=n, total_tokens=n + row["completion_tokens"])
            _pairs(arm, 6, 456 + 2 * i)
        for row in _rows(_candidate(period)):
            if row["partial"]:
                # Held 2+6, another eight requests ready by the single write.
                gaps = [*row["partial"]["gaps_us"], *range(18, 26)]
                row["early"] = dict(_write(gaps, 32), coalesced=14)
            elif row["early"]:
                row["early"]["coalesced"] = 0
    return early_trial


@pytest.mark.parametrize("orders", [(), (0,), (1,), (0, 1)])
def test_only_new_complete_quality_commands_can_earn_activity(trial, orders):
    for i, period in enumerate(trial["rounds"]):
        if i not in orders:
            for row in _wide(_candidate(period)):
                # Last request joined later, even though all sixteen were served.
                row["early"] = dict(_write(row["early"]["gaps_us"][:-1], 32), coalesced=0)
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == ("passed" if orders else "veto"), verdict["reasons"]
    assert verdict["reasons"] == ([] if orders else ["inactive full packet dispatch across both orders"])
    assert not verdict["observation"]["performance_regression"]
    assert all("packet_active" not in row for row in verdict["observation"]["pairing"]["orders"])


def test_packet_veto_preserves_previous_activity_gates(trial):
    for period in trial["rounds"]:
        for row in _rows(_candidate(period)):
            if row["early"]:
                row.update(early=None, partial=None, first_us=25)
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == "veto", verdict["reasons"]
    assert verdict["reasons"] == [
        "inactive partial stream dispatch across both orders",
        "inactive early stream dispatch across both orders",
        "inactive full packet dispatch across both orders",
    ]


def test_standalone_fifo_advice_replay_cannot_credit_an_incomplete_command(trial):
    scope = trial["scope"]
    before, after = _states(_candidate(trial["rounds"][0]))[-3:-1]
    assert arrival_watch.wave(before, after, scope["strategy"], 16, 4, elapsed_s=.001, scope=scope) is None
    with pytest.raises(ValueError, match="full packet prefill"):
        arrival_watch.wave(before, after, scope["strategy"], 16, 6, elapsed_s=.001, scope=scope)


@pytest.mark.parametrize("fault", [
    "missing", "float", "zero", "wrong count", "handback", "late", "partial", "tampered", "bad frame",
    "copy", "bool copy", "legacy", "unknown", "odd", "control", "probe", "cache", "too few pairs",
    "extra opportunity", "moved bins", "diagnosis",
])
def test_packet_evidence_fails_closed_even_after_one_valid_order(trial, fault):
    period = trial["rounds"][1]
    arm = _candidate(period)
    requests = arm["result"]["quality_waves"][0]["requests"]
    if fault == "legacy":
        for key in ("scope", "champion"):
            del trial[key]["runtime"]["packet_dispatch"], trial[key]["runtime"]["packet_advice"]
    elif fault == "unknown":
        trial["scope"]["runtime"]["packet_dispatch"] = "unknown"
    elif fault == "odd":
        for key in ("scope", "champion"):
            trial[key]["runtime"]["odd_dispatch"] = wave_policy.ODD
    elif fault == "control":
        control = next(a for a in period["arms"] if a["name"] == "AA")
        for row in _wide(control):
            row["early"] = deepcopy(_wide(arm)[0]["early"])
    elif fault in ("copy", "bool copy"):
        for row in _rows(arm):
            if row["early"] and not row["partial"]:
                row["early"]["coalesced"] = 1 if fault == "copy" else False
    elif fault in ("probe", "cache"):
        requests[1]["hardware_probe" if fault == "probe" else "cached_tokens"] = 1
    elif fault == "too few pairs":
        # Five equal-length pairs are feasible in a split command only.
        _pairs(arm, 5, 396)
    elif fault == "extra opportunity":
        # Six calls and 458 rows remain feasible, but a seventh pair was missed.
        for a in period["arms"]:
            item = a["result"]["quality_waves"][0]["requests"][8]
            item.update(prompt_tokens=27, total_tokens=item["completion_tokens"] + 27)
    elif fault == "moved bins":
        plan = trial["scope"]["strategy"]
        plan["bins"] = 1
        mixed = trial["confirmation"]["mixed"]
        mixed["bin_moves"] = [1, 1]
        mixed["stagger"]["moves"] = 1
        for p in trial["rounds"]:
            candidate = _candidate(p)
            states = _states(candidate)
            for i, state in enumerate(states):
                state["strategy"] = plan
                state["prefill"]["moe_bin_moves"] = int(p is period and i >= len(states) - 2)
            candidate["after"] = deepcopy(states[-1])
    elif fault == "diagnosis":
        trial["confirmation"]["mixed"]["diagnosis"] = {}
    else:
        for row in _wide(arm):
            marker = row["early"]
            if fault == "missing":
                del marker["coalesced"]
            elif fault == "float":
                marker["coalesced"] = 14.0
            elif fault == "zero":
                marker["coalesced"] = 0
            elif fault == "wrong count":
                marker["coalesced"] = 16
            elif fault == "handback":
                marker["matched"] -= 1
            elif fault == "late":
                marker["gaps_us"][-1] += 1  # Earlier than at_us but after sent_us.
            elif fault == "partial":
                row["early"] = dict(_write(marker["gaps_us"][:-1], 32), coalesced=13)
            elif fault == "tampered":
                marker["at_us"] += 1
                break
            elif fault == "bad frame":
                row["dispatch"]["ready_us"] = marker["at_us"] - 1
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == "invalid", verdict["reasons"]
    assert "records" not in verdict


@pytest.mark.parametrize("enabled,present", [(False, True), (True, False), (True, True)])
def test_odd_holdout_receipt_requires_explicit_runtime_and_plan(odd_trial, enabled, present):  # noqa: F811
    # Device receipt contents are checked by the separate screen validator.
    if enabled:
        for key in ("scope", "champion"):
            odd_trial[key]["runtime"]["odd_diagnosis"] = wave_policy.ODD_DIAGNOSIS
    if present:
        odd_trial["confirmation"]["mixed"]["diagnosis"] = {}
    verdict = paired_watch.judge(odd_trial)
    assert verdict["status"] == ("passed" if enabled == present else "invalid"), verdict["reasons"]
