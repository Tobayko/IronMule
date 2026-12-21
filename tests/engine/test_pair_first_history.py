"""Eligibility is separate from serving. Earlier evidence must always be present."""
from copy import deepcopy
from itertools import product

import pytest

from ironmule import experience
from lab.portable_gpu import odd_feedback
from lab.portable_gpu import pair_first_history as history


def test_all_support_patterns_require_two_vetoes_both_orders_and_no_contradiction():
    # Exhaust all three outcomes in each of the three paired screens.
    for items in product((True, False, None), repeat=6):
        groups = [items[i:i+2] for i in range(0, 6, 2)]
        support = {(i//2, i % 2) for i, result in enumerate(items) if result is True}
        expected = False not in items and any(i != j and a != b for i, a in support for j, b in support)
        assert history._fit(groups) == expected
    for malformed in ([], [[True, True]] * 2, [[True]] * 3, [[1, True]] * 3):
        with pytest.raises(ValueError):
            history._fit(malformed)


@pytest.fixture
def order():
    lengths = [26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55]
    waves = [{"requests": [{"ttft_ms": 406., "prompt_tokens": n} for n in lengths]},
             {"requests": [{"ttft_ms": 40.}]}]
    event = {"partial": {"width": 11}, "early": {"sent": 14, "gaps_us": [23]},
             "dispatch": {"consumers": 2, "sent_us": 22}}
    panel = {"early_events_by_wave": [[event], []], "prefill_pairs_by_wave": [5, 0]}
    return ({"arms": [{"name": "B", "result": {"quality_waves": waves}}]},
            {"arrivals": {"B": {"quality": panel}},
             "per_load": {"B": {"quality": {"ttft_p95_ms": 406.}}}})


def test_neither_an_incomplete_nor_a_tied_join_can_supply_support(order):
    controls = ((6, 391.), (5, 430.))
    period, row = order
    assert history._support(period, row, controls)
    assert not history._support(period, row, ((6, 391.), (6, 406.)))
    assert not history._support(period, row, ((5, 388.), (5, 389.)))
    panel = row["arrivals"]["B"]["quality"]
    event = panel["early_events_by_wave"][0][0]
    for time in (20, 22):
        event["early"]["gaps_us"] = [time]
        assert history._support(period, row, controls) is False
    event["early"]["gaps_us"] = [23]
    event["partial"]["width"] = 6
    assert history._support(period, row, controls) is False
    event["early"]["sent"] -= 1
    assert history._support(period, row, controls) is None


def test_mixed_tail_must_belong_to_the_wide_wave(order):
    period, row = order
    wrong = deepcopy(row)
    wrong["per_load"]["B"]["quality"]["ttft_p95_ms"] = 405.
    with pytest.raises(ValueError):
        history._support(period, wrong, ((6, 391.), (5, 430.)))
    period["arms"][0]["result"]["quality_waves"][1]["requests"][0]["ttft_ms"] = 406.
    with pytest.raises(ValueError):
        history._support(period, row, ((6, 391.), (5, 430.)))


@pytest.mark.parametrize("accept", [True, False])
def test_memory_remembers_veto_too_and_never_replaces_a_replayed_parent(tmp_path, monkeypatch, accept):
    source = "5"*64
    scope = {"task": "1"*64, "source": source}
    advice = {"source": source, "failed": 12, "attempts": 3, "split": 7}
    journal = experience.Memory(tmp_path / "load-advice")
    upstream = journal.append(odd_feedback.KIND, scope, {"advice": advice, "serving_authorized": False})
    groups = [[True, None], [True, accept], [None, None]]
    monkeypatch.setattr(odd_feedback, "derive", lambda *_: advice)
    monkeypatch.setattr(history, "_review", lambda *_: groups)
    for _ in range(2):
        result = history.derive(tmp_path / "data", source, tmp_path)
        assert result["candidate"] == ("pair-first-v1" if accept else None)
        assert result["performance_evidence"] is result["serving_authorized"] is False
    record, = journal.entries(kind=history.KIND)
    assert record["dependencies"] == [upstream] and record["payload"] == result and not record["imported"]
    monkeypatch.setattr(odd_feedback, "derive", lambda *_: None)
    assert history.derive(tmp_path / "data", source, tmp_path) is None
    journal.verify()
