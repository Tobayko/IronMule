"""Bound the secondary take, including wakeup races and lost cancellations."""

import queue

import pytest

from lab.portable_gpu import dream_take as t


class Gate:
    def __init__(self, now=0, notified=True):
        self.now = now
        self.notified = notified
        self.calls = 0

    def ready(self, deadline):
        assert deadline == t.BUDGET_NS
        self.calls += 1
        self.now = self.wake
        return self.notified


@pytest.mark.parametrize(
    "enabled,room,cancel,wake,tries,wait",
    [
        (False, 16, None, 0, 1, 0),
        (True, 1, None, 0, 1, 0),
        (True, 16, 0, 0, 1, 0),
        (True, 16, 100, 100, 1, 1),
        (True, 16, None, t.BUDGET_NS, 1, 1),
        (True, 16, None, t.BUDGET_NS + 1, 1, 1),
        (True, 16, None, t.BUDGET_NS - 1, 2, 1),
    ],
)
def test_retry_limit_and_cancellation(enabled, room, cancel, wake, tries, wait):
    inbox = Gate()
    inbox.wake = wake
    calls = []
    policy = t.FirstTake(
        enabled=enabled,
        inbox=inbox,
        stopped=lambda: cancel is not None and inbox.now >= cancel,
        on_empty=lambda: None,
        clock=lambda: inbox.now,
    )

    def take(capacity):
        calls.append(capacity)
        if len(calls) == 2:
            inbox.now += t.BUDGET_NS
            return ["already dequeued"]
        return []

    poll = policy.wrap(take)
    rows = poll(room)
    assert len(calls) == tries
    # Rendering can overrun the deadline. The joined job may never disappear.
    assert rows + poll(room) == ["already dequeued"]
    for _ in range(3):
        assert poll(room) == []
    assert inbox.calls == wait
    assert ("retry" in policy.events) == (tries == 2)


def test_no_wait_on_ready_prefix_or_spurious_notification():
    inbox = Gate(notified=False)
    inbox.wake = 10
    p = t.FirstTake(
        enabled=True,
        inbox=inbox,
        stopped=lambda: False,
        on_empty=lambda: None,
        clock=lambda: inbox.now,
    )
    assert p.wrap(lambda room: ["present"])(2) == ["present"]
    assert inbox.calls == 0
    q = t.FirstTake(
        enabled=True,
        inbox=inbox,
        stopped=lambda: False,
        on_empty=lambda: None,
        clock=lambda: inbox.now,
    )
    poll = q.wrap(lambda room: [])
    assert poll(2) == poll(2) == [] and inbox.calls == 1 and "retry" not in q.events


def test_inbox_never_steals_or_duplicates_a_join():
    q = t.Inbox()
    q.put_nowait(1)
    assert q.ready(0) and q.removed is None
    assert q.get_nowait() == 1 and q.removed >= q.inserted
    with pytest.raises(queue.Empty):
        q.get_nowait()
    with pytest.raises(ValueError):
        q.put_nowait(2)


def test_single_sweep_contains_crossed_orders_and_real_singletons():
    order = t.schedule()
    assert (
        len(order)
        == len({(seed, tuple(o), delay, arm) for seed, o, delay, arm in order})
        == 60
    )
    assert sum(d is None for s, o, d, a in order) == 12
    assert all(
        [x[-1] for x in order[i : i + 3]] == order[i][1]
        for i in range(0, len(order), 3)
    )
    assert t.PLAN["max_sweeps"] == 1 and t.BUDGET_NS == 2000000
