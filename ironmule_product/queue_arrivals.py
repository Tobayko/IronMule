"""Bounded scheduler diagnostics for isolated paired CUDA experiments."""
from __future__ import annotations

import os
import queue
import time
from collections import deque
from contextlib import contextmanager

from ironmule import arrival_policy, wave_policy


def wake_trial():
    """Only the isolated, no-gather successor has these native strategy flags."""
    env = os.environ
    return (env.get("IRONMULE_PROFILE_WAKE") == "fifo-wake-v1"
            and env.get("IRONMULE_PROFILE_SHORT") == "short-first-v1"
            and env.get("IRONMULE_MOE_ARRIVALS") == arrival_policy.DRAIN
            and env.get("IRONMULE_MOE_GATHER") == env.get("IRONMULE_MOE_ORDERED") == "0"
            and all(env.get(key) == "1" for key in ("IRONMULE_GGML_REDUCTION_TRIAL", "IRONMULE_ARGMAX",
                                                    "IRONMULE_TRIAL_GROUP_PREFILL")))


def recording():
    version = os.environ.get("IRONMULE_MOE_ARRIVALS")
    threshold = os.environ.get("IRONMULE_MOE_PARTIAL")
    early = os.environ.get("IRONMULE_MOE_EARLY")
    packet = os.environ.get("IRONMULE_MOE_PACKET")
    if packet is not None and (packet != wave_policy.PACKET or early is None or "IRONMULE_MOE_ODD" in os.environ):
        raise ValueError("invalid or unbound full packet trial")
    if early is not None and (early != wave_policy.EARLY or threshold is None):
        raise ValueError("invalid or unbound early stream trial")
    if (os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
            and version in (arrival_policy.VERSION, arrival_policy.QUEUED, arrival_policy.DRAIN)):
        log = ArrivalLog(version)
        log.wake_enabled = wake_trial()
        log.native_first = (log.dispatch_check and os.environ.get("IRONMULE_ARGMAX") == "1"
                            and os.environ.get("IRONMULE_MOE_DISPATCH") == arrival_policy.NATIVE_FIRST)
        log.dual = log.native_first and os.environ.get("IRONMULE_MOE_DUAL") == arrival_policy.DUAL
        if threshold is not None:
            if (not log.dual or os.environ.get("IRONMULE_MOE_PARITY") != arrival_policy.PARITY
                    or os.environ.get("IRONMULE_MOE_BURST") != "1" or os.environ.get("IRONMULE_MOE_GATHER") != "0"
                    or threshold not in {str(n) for n in range(4, 13)}):
                raise ValueError("invalid or unbound partial stream trial")
            log.partial_threshold = int(threshold)
            log.early_enabled = early is not None
            log.packet_enabled = packet is not None
        return log
    if threshold is not None:
        raise ValueError("partial stream trial requires FIFO measurements")
    return None


class TrialQueue(queue.Queue):
    """Timestamp under the queue mutex after insertion, before any consumer can take the item."""

    _notify_fd = None

    def _put(self, item):
        super()._put(item)
        item.enqueued_ns = time.monotonic_ns()
        if self._notify_fd is not None:
            try:
                os.write(self._notify_fd, b"\x01")
            except BlockingIOError:
                pass  # A full pipe already has a pending notification.

    @contextmanager
    def notifications(self):
        """One reader during the first frame. No thread, blocking producer or extra gather."""
        read, write = os.pipe()
        try:
            os.set_blocking(read, False)
            os.set_blocking(write, False)
            with self.mutex:
                if self._notify_fd is not None:
                    raise RuntimeError("concurrent FIFO reader")
                self._notify_fd = write
            yield read
        finally:
            # Serialize disarming with _put before either descriptor can be reused.
            with self.mutex:
                if self._notify_fd == write:
                    self._notify_fd = None
            os.close(write)
            os.close(read)


class ArrivalLog:
    """One writer on the scheduler thread. Publish completed groups under the service lock."""

    def __init__(self, version=arrival_policy.VERSION):
        if version not in (arrival_policy.VERSION, arrival_policy.QUEUED, arrival_policy.DRAIN):
            raise ValueError("unknown FIFO recording clock")
        self.version = version
        self.events = deque(maxlen=16)
        self.groups = self.covered = 0
        self.dispatch_check = version == arrival_policy.DRAIN
        self.native_first = self.dual = False
        self.wake_enabled = False
        self.partial_threshold = 0
        self.early_enabled = self.packet_enabled = False
        self.early_members = ()
        self.held = ()
        self.drain_checks = self.drained = 0
        self.armed = False

    def pending(self, capacity):
        fifo = queue.Queue if self.version == arrival_policy.VERSION else TrialQueue
        return fifo(maxsize=capacity)

    def begin(self, depth, capacity, now_ns):
        self.start = now_ns
        self._first_token_member = None
        self.dispatch = None
        self.wake = None
        self._wake_writes = []
        self.defer_consumers = False
        self.depth = depth
        self.capacity = capacity
        self.streamed = 0
        self.gap = None
        self.armed = False
        self.scan_us = self.drain_us = None
        self.drain_gaps = []
        self.partial = None
        self.held = ()
        self.early = None
        self.early_members = ()

    def _us(self):
        return (time.monotonic_ns() - self.start + 999)//1000

    def wake_sent(self):
        self.wake = {"sent_us": self._us(), "joins": []}

    def wake_joined(self, requests):
        # A write can be handed back unused. Retain identities until later().
        self._wake_writes.append((self._us(), tuple(map(id, requests))))

    def wake_frame(self):
        self.wake["frame_us"] = self._us()

    def batch(self):
        self.dispatch = {"batch_us": self._us()}

    def sent(self):
        if self.dispatch is None or "sent_us" in self.dispatch:
            raise RuntimeError("unexpected stream dispatch")
        self.dispatch["sent_us"] = self._us()

    def consumers_ready(self, count):
        self.dispatch.update(ready_us=self._us(), consumers=count)

    def first_frame(self, request_id=None, *, token=False):
        if "ready_us" not in self.dispatch:
            raise RuntimeError("frame before stream consumers were ready")
        if "frame_us" not in self.dispatch:
            self.dispatch["frame_us"] = self._us()
            if self.dual:
                self.dispatch["second_us"] = 0
        if self.dual and token and not self.dispatch["second_us"]:
            if self._first_token_member is None:
                self._first_token_member = request_id
            elif request_id != self._first_token_member:
                self.dispatch["second_us"] = self._us()
                self._first_token_member = None

    def arm(self, join_deadline):
        self.armed = True
        self.join_deadline = join_deadline

    def checked(self, scan_ns, decision_ns, extra):
        """Times relative to the original FIFO decision, separate from the paid wait."""
        self.armed = False
        self.scan_us = (scan_ns - self.start + 999)//1000
        self.drain_us = (decision_ns - self.start + 999)//1000
        self.drain_gaps = [self._gap(item) for item in extra]

    def hold(self, group):
        """Retain identities only until handback. Publish bounded counts and offsets."""
        self.held = tuple(group[self.depth:])
        self.partial = {"width": len(group), "gaps_us": [self._gap(item) for item in self.held],
                        "matched": 0, "max_tokens": max(item.request.max_tokens for item in group)}

    def early_written(self, live, joined, *, coalesced=0):
        """Only a successful join write before starting the initial readers counts."""
        at = self._us()
        if (not self.early_enabled or not joined or self.early is not None or not self.dispatch
                or "sent_us" not in self.dispatch or "ready_us" in self.dispatch):
            raise RuntimeError("unexpected early stream write")
        if (type(coalesced) is not int or coalesced < 0
                or coalesced and (not self.packet_enabled or self.partial is None
                                  or not 1 <= len(live) <= 3 or len(live) + len(joined) != 16
                                  or coalesced != len(joined))):
            raise RuntimeError("unexpected full packet write")
        self.early_members = tuple(joined)
        self.early = {"at_us": at, "sent": len(joined), "matched": 0,
                      "gaps_us": [self._gap(item) for item in joined],
                      "max_tokens": max(item.request.max_tokens for item in (*live, *joined))}

        if self.packet_enabled:
            self.early["coalesced"] = coalesced

    def later(self, joined):
        # Called only after the backend has handed back any unserved streams.
        self.streamed = len(joined)
        if self._wake_writes:
            served = {id(item.request) for item in joined}
            for at, sent in self._wake_writes:
                count = sum(key in served for key in sent)
                if count:
                    self.wake["joins"].append([at, count])
            self._wake_writes.clear()
        if joined:
            self.gap = self._gap(joined[0])
        for prefix, receipt in ((self.held, self.partial), (self.early_members, self.early)):
            for expected, actual in zip(prefix, joined, strict=False):
                if expected is not actual:
                    break
                receipt["matched"] += 1
        self.held = self.early_members = ()

    def _gap(self, session):
        stamp = session.submitted_ns if self.version == arrival_policy.VERSION else session.enqueued_ns
        if type(stamp) is not int or stamp < session.submitted_ns:
            raise ValueError("missing or inconsistent FIFO timestamp")
        return max(0, (stamp - self.start + 999)//1000)

    def finish(self, group, wait_ms, waited_ns):
        drained = len(self.drain_gaps)
        added = len(group) - self.depth - drained
        first = self._gap(group[self.depth]) if added == 1 or drained else self.gap
        row = {"depth": self.depth, "capacity": self.capacity, "limit_ms": wait_ms,
               "waited_us": (waited_ns+999)//1000, "joined": added,
               "streamed": self.streamed, "first_us": first}
        if self.dispatch_check:
            row.update(scan_us=self.scan_us, drain_us=self.drain_us, drained=drained, drain_gaps_us=self.drain_gaps)
            self.drain_checks += int(self.scan_us is not None)
            self.drained += drained
        if self.dispatch is not None:
            # Partial rows remain incomplete on errors. They cannot qualify.
            row["dispatch"] = dict(self.dispatch)
        if self.partial_threshold:
            row["partial"] = self.partial
        if self.early_enabled:
            row["early"] = self.early
        if self.wake_enabled:
            row["wake"] = self.wake
            self._wake_writes.clear()
        self.held = self.early_members = ()
        self._first_token_member = None
        self.events.append(row)
        self.groups += 1
        self.covered += len(group) + self.streamed

    def snapshot(self):
        counts = {"drain_checks": self.drain_checks, "drained": self.drained} if self.dispatch_check else {}
        return {"version": self.version, "groups": self.groups, **counts,
                "covered": self.covered, "events": list(self.events)}
