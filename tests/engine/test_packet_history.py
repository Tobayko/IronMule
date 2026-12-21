"""Synthetic HTTP controls and FIFO writes exercise an offline prerequisite only."""
import sys
from copy import deepcopy

import pytest
from test_early_watch import (
    _candidate,
    _wide,
    archive,  # noqa: F401
    cuda_trial,  # noqa: F401
    load_trial,  # noqa: F401
    native_trial,  # noqa: F401
    parity_trial,  # noqa: F401
    partial_trial,  # noqa: F401
)
from test_early_watch import trial as early_trial  # noqa: F401
from test_tail_history import _record

from ironmule._experience_store import encode, sha
from lab.portable_gpu import odd_feedback, packet_history


def _markers(period):
    event = deepcopy(_wide(_candidate(period))[0])
    return {"early_enabled": True, "partial_enabled": True, "early_count": 1, "partial_count": 1,
            "partial_held": event["partial"]["matched"], "early_sent": event["early"]["sent"],
            "early_events_by_wave": [[event], []], "partial_events_by_wave": [[event], []]}


@pytest.fixture
def evidence(early_trial):  # noqa: F811
    orders = []
    for index, period in enumerate(early_trial["rounds"]):
        if not index:
            # The last join arrived after the first command and before the
            # pre-reader poll. Count this as coverage at the latter only.
            for event in _wide(_candidate(period)):
                early = event["early"]
                early["gaps_us"] += [29] * 6
                early.update(sent=14, matched=14)
        arrivals = {"B": {"quality": _markers(period)}}
        for arm in period["arms"]:
            name, result = arm["name"], arm["result"]
            wide, small = result["quality_waves"]
            for row, n in zip(wide["requests"] + small["requests"], [30]*12 + [26, 27, 35, 55, 55, 26], strict=True):
                row.update(prompt_tokens=n, total_tokens=n + row["completion_tokens"])
            if name == "B":
                continue
            faster = (name == "A") != bool(index)
            calls = 6 if faster else 5
            wide["requests"][0]["ttft_ms"] = 65. if faster else 70.
            prev = result["copy_waves"][-1]["worker"]["prefill"]
            for wave in (wide, small):
                wave["worker"]["prefill"].update(calls=prev["calls"] + calls, prompts=prev["prompts"] + 2*calls,
                                                 rows=prev["rows"] + 60*calls)
            panel = {"grouped": calls*2, "prefill_pairs": calls, "prefill_pairs_by_wave": [calls, 0],
                     "short_triples": 0, "short_quads": 0, "long_triples": 0, "odd_triples_by_wave": [0, 0],
                     "odd_triple_enabled": False, "early_enabled": False, "partial_enabled": False}
            arrivals[name] = {"quality": panel}
        orders.append(dict(_record(period), arrivals=arrivals))
    return early_trial, {"orders": orders}


def test_full_early_write_is_distinct_from_eventual_coverage_and_controls_reverse(evidence):
    data, raw = evidence
    seen = set()
    assert packet_history._orders(data, raw, seen) == [
        ((6, 65.), (5, 70.), 0), ((5, 70.), (6, 65.), 0)]
    with pytest.raises(ValueError):
        packet_history._orders(data, raw, seen)


@pytest.mark.parametrize(("offset", "eligible"), [(-1, 1), (0, 0), (1, 0)])
def test_complete_suffix_must_precede_send_completion(evidence, offset, eligible):
    data, raw = evidence
    period = data["rounds"][0]
    for event in _wide(_candidate(period)):
        sent = event["dispatch"]["sent_us"]
        event["early"]["gaps_us"][-7:] = [sent + offset] * 7
    raw["orders"][0]["arrivals"]["B"]["quality"].update(_markers(period))
    assert packet_history._orders(data, raw, set())[0] == ((6, 65.), (5, 70.), eligible)


@pytest.mark.parametrize("fault", ["wrong summary", "bool", "rows", "small", "timing", "eligibility",
                                   "swapped", "missing", "duplicate", "changed answer"])
def test_control_summary_cannot_replace_the_actual_pair_or_tail(fault, evidence):
    data, raw = evidence
    summary = raw["orders"][0]["arrivals"]["A"]["quality"]
    result = data["rounds"][0]["arms"][0]["result"]
    wide, short = result["quality_waves"]
    if fault == "wrong summary":
        summary.update(prefill_pairs=5, grouped=10, prefill_pairs_by_wave=[5, 0])
    if fault == "bool":
        summary["prefill_pairs_by_wave"][1] = False
    if fault == "rows":
        for wave in (wide, short):
            wave["worker"]["prefill"]["rows"] -= 1
    if fault == "small":
        short["requests"][0]["ttft_ms"] = 72.
        raw["orders"][0]["per_load"]["A"]["quality"]["ttft_p95_ms"] = 72.
    if fault == "timing":
        raw["orders"][0]["per_load"]["A"]["quality"]["ttft_p95_ms"] += .001
    if fault == "eligibility":
        summary["early_enabled"] = True
    if fault == "swapped":
        data["rounds"][0]["arms"].reverse()
    if fault == "missing":
        raw["orders"].pop()
    if fault == "duplicate":
        wide["requests"][0] = deepcopy(wide["requests"][1])
    if fault == "changed answer":
        short["requests"][0]["answer"] += "?"
    with pytest.raises(ValueError):
        packet_history._orders(data, raw, set())


@pytest.mark.parametrize("fault", ["unknown", "count", "mismatch", "reordered", "late", "unmatched",
                                   "copy", "held", "phase", "incomplete"])
def test_unmatched_phantom_or_late_writes_never_count_as_a_full_packet(fault, evidence):
    data, raw = evidence
    period = data["rounds"][0]
    panel = raw["orders"][0]["arrivals"]["B"]["quality"]
    if fault == "count":
        panel["early_sent"] = True
    elif fault == "phase":
        panel["early_events_by_wave"].reverse()
    elif fault == "mismatch":
        panel["early_events_by_wave"][0][0]["early"]["at_us"] += 1
    else:
        # Rewriting both the trace and the summary must not make an invalid
        # hold, handback or copy wave eligible for this search.
        for event in _wide(_candidate(period)):
            write = event["early"]
            if fault == "unknown":
                write["coalesced"] = 1
            if fault == "reordered":
                write["gaps_us"][8] = 27
            if fault == "late":
                write["gaps_us"][-1] = write["at_us"] + 1
            if fault == "unmatched":
                write["matched"] -= 1
            if fault == "copy":
                write["max_tokens"] = 128
            if fault == "held":
                event["partial"]["matched"] -= 1
            if fault == "incomplete":
                event["streamed"] -= 1
        panel.update(_markers(period))
    with pytest.raises(ValueError):
        packet_history._orders(data, raw, set())


def test_only_count_differing_controls_across_distinct_successors_and_abstain_on_disagreement():
    same = ((5, 60.), (5, 81.), 0)
    one = ((5, 62.), (6, 57.), 0)
    other = ((6, 53.), (4, 68.), 0)
    full = ((5, 51.), (5, 61.), 1)
    fit = packet_history._fit
    assert fit([[one, same], [other, same], [full, same]]) == {"pairs": 2, "packets": 1}
    assert fit([[same, one], [other, full], [one, full]]) == {"pairs": 3, "packets": 2}
    assert fit([[one, other], [same, same], [full, same]]) is None
    assert fit([[one, same], [same, other], [same, same]]) is None
    for equal_or_worse in (62., 64.):
        contrary = ((5, 62.), (6, equal_or_worse), 1)
        assert fit([[one, other], [other, same], [contrary, full]]) is None
    with pytest.raises(ValueError):
        fit([[one, same], [full, other]])
    with pytest.raises(ValueError):
        fit([[one, same], [full, other], [same]])


def test_incomplete_or_changed_study_cannot_use_an_old_exclusion(tmp_path, monkeypatch, capsys):
    path = tmp_path / "measurement.json"
    payload = encode({"trials": [], "scope": {"runtime": {}}})
    path.write_bytes(payload)
    digest, store = sha(payload), tmp_path / "memory"
    monkeypatch.setattr(sys, "argv", ["packet_history", str(path), "--sha256", digest, "--store", str(store)])
    packet_history.main()
    assert capsys.readouterr().out == "null\n" and not store.exists()
    with pytest.raises(ValueError):
        packet_history.derive(path, "a"*64, store)
    prior = {"source": digest, "split": 7, "failed": 12, "attempts": 3}
    monkeypatch.setattr(odd_feedback, "derive", lambda *_: prior)
    path.write_bytes(payload + b"\n")
    with pytest.raises(ValueError, match="unbound"):
        packet_history.derive(path, digest, store)
    path.write_bytes(payload)
    prior["attempts"] = 3.
    with pytest.raises(ValueError, match="unbound"):
        packet_history.derive(path, digest, store)
