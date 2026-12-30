"""Diagnose a single worker-side admission. No scheduling or deployment authority."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise


def _ordered(*times):
    if any(type(t) is not int or t <= 0 for t in times) or any(
        b <= a for a, b in pairwise(times)
    ):
        raise ValueError("invalid or incomparable monotonic clocks")


@dataclass(frozen=True)
class JoinTiming:
    """All measurements must use the same local monotonic clock.

    A write can return after the reader has consumed the packet. Its end
    cannot be used as a lower bound on queue insertion. The native entry
    is a call boundary, not a measured physical KV write.
    """

    release: int
    send_start: int
    send_end: int
    inserted: int
    popped: int
    rendered: int
    admitted: int
    follower_claim: int
    first_poll_end: int
    first_claim: int
    native_start: int
    native_end: int

    def diagnose(self):
        _ordered(self.release, self.send_start, self.send_end)
        _ordered(
            self.send_start,
            self.inserted,
            self.popped,
            self.rendered,
            self.admitted,
            self.follower_claim,
        )
        _ordered(
            self.first_poll_end, self.first_claim, self.native_start, self.native_end
        )
        if (
            self.follower_claim < self.first_claim
            or self.native_start <= self.follower_claim <= self.native_end
        ):
            raise ValueError("incoherent follower claim")
        early = self.admitted < self.first_claim
        if early != (self.follower_claim < self.native_start):
            raise ValueError("unaccounted claim between decisions")
        if not early and self.popped <= self.native_end:
            raise ValueError("worker cannot consume a join during a native call")
        if early:
            stage = (
                "admitted_first_poll"
                if self.admitted == self.first_poll_end
                else "admitted_retry"
            )
            if self.admitted < self.first_poll_end:
                raise ValueError("admission predates initial return")
        elif self.inserted < self.first_claim:
            stage = "queued_by_claim"
        elif self.inserted < self.native_start:
            stage = "queued_after_claim"
        elif self.inserted < self.native_end:
            stage = "queued_during_decode"
        else:
            stage = "queued_after_decode"
        if self.send_start >= self.native_start:
            writer = "not_started"
        elif self.send_end < self.native_start:
            writer = "returned"
        else:
            writer = "in_progress"
        return {
            "stage": stage,
            "write_at_entry": writer,
            "early": early,
            "dispatch_ns": self.send_start - self.release,
            "send_to_inbox_ns": self.inserted - self.send_start,
            "inbox_to_pop_ns": self.popped - self.inserted,
            "pop_to_admit_ns": self.admitted - self.popped,
            "entry_minus_insert_ns": self.native_start - self.inserted,
            "entry_minus_admit_ns": self.native_start - self.admitted,
            "inbox_overlap_ns": max(
                0,
                min(self.native_end, self.popped)
                - max(self.native_start, self.inserted),
            ),
            "causal_proof": False,
        }


def next_question(observations):
    """Suggest one diagnostic with a measurable prerequisite. Never suggest a blind sleep."""
    missed = [o for o in observations if not o["early"]]
    if not missed:
        return (
            "observe_downstream_after_admission"
            if observations
            else "insufficient_support"
        )
    if all(o["stage"] == "queued_by_claim" for o in missed):
        return "check_pending_queue_before_claim"
    if all(
        o["stage"] == "queued_during_decode" and o["write_at_entry"] == "returned"
        for o in missed
    ):
        return "separate_reader_scheduling_from_packet_parse"
    if all(o["write_at_entry"] == "not_started" for o in missed):
        return "trace_sender_before_dispatch"
    if all(o["stage"] == "queued_after_decode" for o in missed):
        return "check_service_release"
    return "stratify_by_receiver_stage"
