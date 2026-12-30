"""Prove that a local cold restart cannot hide a prior refusal or invent runtime."""

from dataclasses import replace

import pytest

from ironmule import trial_resumption as local
from ironmule._experience_store import sha

ORDER = ("bad", "useful", "left", "right")
E = local.Completed
FIRST = E("bad", 1000, 1020, 19, sha(b"rejected"))
SECOND = E("useful", 1100, 1108, 8, sha(b"complete"))
REST = (E("left", 5, 15, 9, sha(b"one")), E("right", 20, 42, 19, sha(b"two")))
BASE = {
    "order": ORDER,
    "prefix": (FIRST, SECOND),
    "pending": "left",
    "started_ns": 1200,
    "source": sha(b"inputs"),
    "anchor": sha(b"prior"),
    "terminated": True,
}


def test_reboot_retains_a_rejection_and_excludes_unknown_time():
    """The new monotonic clock can be smaller and the missing cost stays unknown."""
    record = local.resume_local(**BASE)
    assert record.remaining == ORDER[2:] and record.elapsed_ns == 27
    proof = local.finish_local(record, REST, from_ns=1)
    assert proof["clock_domains"] == 2 and proof["known_elapsed_ns"] == 55
    assert proof["interrupted_elapsed_ns"] is None
    assert not any(
        proof[key] for key in ("adopt", "device", "complete_cost", "repeated_results")
    )
    for override in (
        {"source": sha(b"changed")},
        {"anchor": sha(b"later")},
        {"prefix": (replace(FIRST, receipt=sha(b"altered")), SECOND)},
    ):
        assert record.binding != local.resume_local(**(BASE | override)).binding


def test_missing_or_unproven_death_never_schedules_a_retry():
    """Fail closed on cancellation ambiguity and any prefix position drift."""
    for override in (
        {"terminated": False},
        {"terminated": 1},
        {"pending": "right"},
        {"started_ns": 1108},
        {"prefix": (SECOND,)},
        {"prefix": (FIRST, FIRST)},
        {"order": ORDER + ("bad",)},
        {"order": ORDER[:2]},
        {"source": ""},
        {"anchor": None},
        {"prefix": (FIRST, replace(SECOND, receipt=FIRST.receipt))},
    ):
        with pytest.raises(ValueError):
            local.resume_local(**(BASE | override))


def test_completed_prefix_and_suffix_must_be_contiguous():
    """Reject forged elapsed times, redundant or incomplete work after a reboot."""
    record = local.resume_local(**BASE)
    for bad in (
        {"start": 1020},
        {"elapsed": 9},
        {"end": True},
        {"receipt": sha(b"forged").upper()},
    ):
        with pytest.raises(ValueError):
            local.resume_local(**(BASE | {"prefix": (FIRST, replace(SECOND, **bad))}))
    for rows in (
        REST[:1],
        REST[::-1],
        REST + REST[:1],
        (SECOND, *REST),
        (REST[0], replace(REST[1], start=10)),
        (REST[0], replace(REST[1], receipt=REST[0].receipt)),
    ):
        with pytest.raises(ValueError):
            local.finish_local(record, rows, from_ns=1)
    with pytest.raises(ValueError):
        local.finish_local(record, REST, from_ns=5)
