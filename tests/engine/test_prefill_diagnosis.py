"""Opt-in odd prefill checks expose only shape and a bounded failure enum."""

import pytest
from test_odd_engine import odd, streams  # noqa: F401


def test_reports_without_changing_the_default(odd):  # noqa: F811
    engine, _ = odd
    ids = list(range(1024))
    default = engine.check_prefill_batch(ids)
    assert default == {"matches": True, "calls": 7}
    assert engine.check_prefill_batch(ids, report=True) == {**default, "diagnosis": None}
    for bad in (1, "true", None):
        with pytest.raises(ValueError, match="explicit odd trial"):
            engine.check_prefill_batch(ids, report=bad)
    engine._moe_odd = False
    with pytest.raises(ValueError, match="explicit odd trial"):
        engine.check_prefill_batch(ids, report=True)


def test_missing_input_and_dispatch_are_distinct(odd):  # noqa: F811
    engine, _ = odd
    assert engine.check_prefill_batch(list(range(749)), report=True) == {
        "matches": False, "calls": 0, "diagnosis": {"reason": "missing_input", "length": 64, "width": 3},
    }
    with pytest.raises(ValueError, match="insufficient tokens"):
        engine.check_prefill_batch([])
    assert engine.check_prefill_batch([], report=True)["diagnosis"]["reason"] == "missing_input"
    engine.admission_ubatch = 191
    assert engine.check_prefill_batch(list(range(1024)), report=True)["diagnosis"] == {
        "reason": "dispatch", "length": 64, "width": 3,
    }


@pytest.mark.parametrize("reason", ["tokens", "stop"])
def test_failed_output_reports_only_enum_and_shape(odd, monkeypatch, reason):  # noqa: F811
    engine, _ = odd
    original = engine.run

    def broken(jobs):
        out = original(jobs)
        if engine.prefill_batch and len(jobs[0].ids) == 55:
            if reason == "tokens":
                jobs[0].tokens[0] += 1
            else:
                jobs[0].reason = "eos" if jobs[0].reason == "length" else "length"
        return out

    monkeypatch.setattr(engine, "run", broken)
    assert engine.check_prefill_batch(list(range(1024)), report=True)["diagnosis"] == {
        "reason": reason, "length": 55, "width": 3,
    }
