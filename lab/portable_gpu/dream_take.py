"""One bounded retry on an isolated worker's first empty admission.

No service registration. The wait budget controls the start of the retry.
Rendering a dequeued request may finish later. Always return such jobs.
"""

from __future__ import annotations

import queue
import time

from . import dream_parent

PLAN = dream_parent.counterexperiment()
BUDGET_NS = PLAN["retry_ceiling_us"] * 1000
DENY = {**dream_parent.NO_AUTH, "performance_evidence": False, "adopt": False}


def schedule():
    """Both prompt seeds cross both orders. Singletons never receive a join."""
    return [
        (seed, order, delay, arm)
        for seed in PLAN["cross_each_seed"]
        for order in PLAN["orders"]
        for delay in [*PLAN["skew_us"], None]
        for arm in order
    ]


class Inbox(queue.Queue):
    """Timestamp under the same queue mutex as the worker's put and get."""

    def __init__(self):
        super().__init__(maxsize=1)
        self.inserted = self.removed = None

    def _put(self, item):
        if self.inserted is not None:
            raise ValueError("unexpected second join command")
        self.inserted = time.monotonic_ns()
        super()._put(item)

    def _get(self):
        item = super()._get()
        self.removed = time.monotonic_ns()
        return item

    def ready(self, deadline):
        # A spurious wake-up does not grant another sleep. Never hold the
        # queue mutex across user cancellation checks, dequeue or rendering.
        with self.not_empty:
            remaining = deadline - time.monotonic_ns()
            if remaining > 0 and not self._qsize():
                self.not_empty.wait(remaining / 1e9)
            return self._qsize() > 0


class FirstTake:
    """No requested skew or future queue contents are available to this policy."""

    def __init__(self, *, enabled, inbox, stopped, on_empty, clock=time.monotonic_ns):
        self.enabled = enabled
        self.inbox = inbox
        self.stopped = stopped
        self.on_empty = on_empty
        self.clock = clock
        self.used = False
        self.events = {}

    def wrap(self, take):
        def poll(room):
            initial = not self.used
            self.used = True
            more = take(room)
            if initial and not more:
                start = self.clock()
                self.events["empty"] = start
                self.on_empty()
                if self.enabled and room > 1 and not self.stopped():
                    deadline = start + BUDGET_NS
                    notified = self.inbox.ready(deadline)
                    if notified and not self.stopped():
                        now = self.clock()
                        if now < deadline:
                            self.events["retry"] = now
                            more = take(room)
            if more:
                if "ready" in self.events:
                    raise ValueError("multiple arrivals in two-request experiment")
                self.events["ready"] = self.clock()
            if initial:
                self.events["returned"] = self.clock()
            return more

        return poll
