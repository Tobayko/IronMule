"""Regression cases for asynchronous command timing. No model or remote account."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from ironmule.join_timing import JoinTiming, next_question
from lab.portable_gpu import dream_pipe99_review as review


def _miss():
    return JoinTiming(1, 2, 7, 5, 21, 22, 23, 24, 4, 8, 10, 20)


def test_pipe_write_completion_is_neither_necessary_nor_sufficient_for_admission():
    d = replace(_miss(), send_end=30).diagnose()
    assert d["stage"] == "queued_by_claim" and d["write_at_entry"] == "in_progress"
    assert d["inbox_overlap_ns"] == 10 and d["entry_minus_admit_ns"] == -13
    assert next_question([d]) == "check_pending_queue_before_claim"
    b = replace(_miss(), inserted=12).diagnose()
    assert b["stage"] == "queued_during_decode" and b["write_at_entry"] == "returned"
    assert b["inbox_overlap_ns"] == 8 and not b["causal_proof"]
    assert next_question([b]) == "separate_reader_scheduling_from_packet_parse"
    assert next_question([b, d]) == "stratify_by_receiver_stage"
    assert next_question([]) == "insufficient_support"


def test_repeated_take_and_early_job_are_distinct():
    j = replace(
        _miss(),
        inserted=3,
        popped=4,
        rendered=5,
        admitted=6,
        first_poll_end=6,
        follower_claim=9,
    )
    first = j.diagnose()
    later = replace(j, first_poll_end=3).diagnose()
    assert (
        first["stage"] == "admitted_first_poll" and later["stage"] == "admitted_retry"
    )
    assert first["early"] and later["early"] and not first["inbox_overlap_ns"]
    assert next_question([first, later]) == "observe_downstream_after_admission"


@pytest.mark.parametrize(
    "changes",
    [
        {"release": True},
        {"send_start": 0},
        {"inserted": 1},
        {"native_end": 10},
        {"admitted": 21},
        {"first_poll_end": 10},
        {"popped": 18},
        {"follower_claim": 19},
        {"native_start": 25},
    ],
)
def test_impossible_causal_orders_are_rejected(changes):
    with pytest.raises(ValueError):
        replace(_miss(), **changes).diagnose()


@pytest.mark.parametrize(
    "arm,eligible,fresh,expected",
    [
        ("A", True, False, 1),
        ("X", True, False, 1),
        ("B", True, False, 2),
        ("C", True, False, 2),
        ("C", False, False, 1),
        ("C", True, True, 1),
    ],
)
def test_retry_limit_and_single_yield(monkeypatch, arm, eligible, fresh, expected):
    actions = []
    job = SimpleNamespace(
        emit=SimpleNamespace(__self__=SimpleNamespace(request_id="job"))
    )

    def take(room):
        assert room == 16
        actions.append("take")
        return [job] if fresh else []

    monkeypatch.setattr(
        review.cap.worker.time, "sleep", lambda delay: actions.append(delay)
    )
    log = {"polls": [], "yield": None}
    jobs = review.cap.worker.poll(take, 16, arm, eligible, log)
    assert bool(jobs) == fresh and len(log["polls"]) == expected
    assert actions == (
        ["take", 0, "take"] if arm == "C" and expected == 2 else ["take"] * expected
    )


def test_no_comparison_from_dormant_arms_or_a_lone_supported_action():
    rows = [
        {
            "case": "E",
            "methods": {"B": {"retry": False}, "C": {"retry": True, "paired": True}},
        }
    ]
    result = review.forecast({"prob": {"C": 0.8}, "pooled": 0.6}, rows)
    assert (
        result["matched"] == 0 and result["scores"] is None and result["eligible"] == 1
    )
    assert result["brier"]["method"] == pytest.approx(0.04)
    rows[0]["methods"]["C"]["retry"] = False
    assert review.forecast({}, rows)["brier"] is None
