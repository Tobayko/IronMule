"""Use synthetic HTTP requests to test the offline reader, never to authorize deployment."""
import sys
from copy import deepcopy

import pytest
from test_early_history import PUBLIC
from test_load_memory import _rebind, study  # noqa: F401
from test_paired_watch import archive  # noqa: F401
from test_tail_history import _record

from ironmule._experience_store import encode, sha
from lab.portable_gpu import odd_history, paired_35b


def _tokens(row, count):
    row.update(prompt_tokens=count, total_tokens=count + row["completion_tokens"])


def _waves(period, name):
    result = next(arm["result"] for arm in period["arms"] if arm["name"] == name)
    return tuple(w["requests"] for w in result["quality_waves"])


def _summarize(attempt):
    _, periods, raw = attempt
    raw.update(qualified=False, orders=[_record(p) for p in periods])
    raw["reasons"] = [",".join(row["order"]) + ": quality ttft_p95_ms regressed" for row in raw["orders"]
                      if row["relative_gains"]["quality"]["ttft_p95_ms"] < 0]


@pytest.fixture
def attempts(archive):  # noqa: F811
    data = []
    for i, losses in enumerate(((True, False), (False, True), (True, True))):
        periods = deepcopy(archive["rounds"])
        for j, period in enumerate(periods):
            # Reverse which control is stronger. B always beats the weaker one.
            limits = {"A": 45. if not j else 48., "AA": 48. if not j else 45., "B": 46. if losses[j] else 44.}
            for name, peak in limits.items():
                wide, pair = _waves(period, name)
                for k, row in enumerate(wide + pair):
                    _tokens(row, 57 if k in (1, 4, 7, 10, 13, 16) else 26)
                    row["ttft_ms"] = 20. + k / 10
                # The last first token belongs to a different prompt length
                # for one loss. Report that observation instead of hiding it.
                index = 2 if name == "B" and i == j == 1 else 1
                wide[index]["ttft_ms"] = peak + i / 10
        data.append(({"trial": i}, periods, {}))
        _summarize(data[-1])
    return data


def test_counts_five_equal_lengths_without_claiming_every_tail_is_one_of_them(attempts):
    assert odd_history._fit(attempts) == {
        "adverse_attempts": 3, "adverse_equal_length_tails": 3, "adverse_orders": 4,
        "dispatch": "odd-triple-v1", "equal_length_tails": 5, "equal_prompts": 5, "orders": 6,
    }


@pytest.mark.parametrize("fault", ["wrong count", "different length", "outside", "equal pair", "pair last",
                                   "control last", "tie", "one attempt", "only first order"])
def test_insufficient_evidence_abstains_even_if_the_summary_matches(attempts, fault):
    period = attempts[-1][1][1]
    for name in ("A", "B", "AA"):
        wide, pair = _waves(period, name)
        if fault == "wrong count":
            _tokens(wide[4], 26)
        if fault == "different length":
            _tokens(wide[10], 56)
        if fault == "outside":
            for row in wide:
                if row["prompt_tokens"] == 57:
                    _tokens(row, 65)
        if fault == "equal pair":
            _tokens(pair[1], pair[0]["prompt_tokens"])
        if fault == "pair last" and name == "B" or fault == "control last" and name == "A":
            pair[0]["ttft_ms"] = 52.
        if fault == "tie" and name == "B":
            wide[2]["ttft_ms"] = wide[1]["ttft_ms"]
    for i, attempt in enumerate(attempts):
        for j, period in enumerate(attempt[1]):
            if fault == "one attempt" and i < 2 or fault == "only first order" and j:
                wide, _ = _waves(period, "B")
                for row in wide:
                    if row["ttft_ms"] > 45.:
                        row["ttft_ms"] = 43. + i / 10
        _summarize(attempt)
    assert odd_history._fit(attempts) is None


@pytest.mark.parametrize("fault", ["missing trial", "duplicate plan", "missing order", "duplicate order",
                                   "reused requests", "duplicate request", "missing request", "swapped pair",
                                   "control", "p95", "gain", "losing reason", "promoted", "boolean", "answer"])
def test_missing_reused_or_corrupted_evidence_cannot_drive_an_experiment(attempts, fault):
    plan, periods, raw = attempts[1]
    row = raw["orders"][0]
    wide, pair = _waves(periods[0], "B")
    if fault == "missing trial":
        attempts.pop()
    if fault == "duplicate plan":
        plan.update(attempts[0][0])
    if fault == "missing order":
        periods.pop()
        raw["orders"].pop()
    if fault == "duplicate order":
        periods[1] = deepcopy(periods[0])
        raw["orders"][1] = deepcopy(row)
    if fault == "reused requests":
        periods[0] = deepcopy(attempts[0][1][0])
        _summarize(attempts[1])
    if fault == "duplicate request":
        wide[5] = deepcopy(wide[2])
    if fault == "missing request":
        pair.pop()
    if fault == "swapped pair":
        pair.reverse()
    if fault == "control":
        row["per_load"]["AA"]["quality"]["ttft_p95_ms"] += 1
    if fault == "p95":
        wide[1]["ttft_ms"] += .001
    if fault == "gain":
        row["relative_gains"]["quality"]["ttft_p95_ms"] *= -1
    if fault == "losing reason":
        raw["reasons"].clear()
    if fault == "promoted":
        raw["qualified"] = True
    if fault == "boolean":
        _tokens(wide[2], True)
    if fault == "answer":
        pair[0]["answer"] += "?"
    with pytest.raises(ValueError):
        odd_history._fit(attempts)


def test_only_the_pinned_replayed_study_can_supply_the_advice(study, tmp_path, monkeypatch, capsys):  # noqa: F811
    with pytest.raises(ValueError):
        odd_history.derive(PUBLIC, sha(PUBLIC.read_bytes()))
    study["scope"]["workloads"] = [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]
    _rebind(study)
    path = tmp_path / "measurement.json"
    raw = encode(study)
    path.write_bytes(raw)
    monkeypatch.setattr(sys, "argv", ["odd_history", str(path), "--sha256", sha(raw)])
    odd_history.main()
    assert capsys.readouterr().out == "null\n"
    with pytest.raises(ValueError):
        odd_history.derive(path, "a" * 64)
    duplicate = b'{"scope":{},' + raw[1:]
    path.write_bytes(duplicate)
    with pytest.raises(ValueError):
        odd_history.derive(path, sha(duplicate))
