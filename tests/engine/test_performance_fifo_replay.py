"""Model-free one-factor intervention. Preserve every unrelated queue guard."""

from test_dispatch_drain import SCOPE, _put, _run, _setup, _snapshot

from ironmule_product import service
from lab.portable_gpu import arrival_watch


def intervene(
    patch, width, depth, limit_ms, first_us, wait_us, scan_us, *, allow, arrival
):
    """Simulated availability is explicit. Never infer the missing enqueue times."""
    assert (
        depth % 2 == 1
        and depth + 1 < width <= 16
        and 0 < first_us <= wait_us < 1000 * limit_ms < scan_us
    )
    s = _setup(patch, limit=limit_ms)
    s.plan.pop("gather_map")
    start = s.clock
    before = _snapshot(s)
    names = [f"request-{i}" for i in range(width)]
    for name in names[:depth]:
        _put(s, name)
    get = s._pending.get
    paid = []

    def wait(block=False, timeout=None):
        if timeout is not None:
            paid.append(timeout)
            _put(s, names[depth], first_us)
            s.clock += (wait_us - first_us) * 1000
        return get(block=False)

    with patch.context() as tick:
        tick.setattr(s._pending, "get", wait)
        batch = s._group_for(s._pending.get_nowait())
    assert paid == [limit_ms / 1000] and s._gather_waited_ns == wait_us * 1000
    prefix = depth + 1
    assert [item.request.request_id for item in batch] == names[:prefix]
    assert s._arrival_log.armed
    s.clock = start + 1000 * scan_us
    suffix = names[prefix:]
    if arrival == "at_scan":
        for name in suffix:
            _put(s, name)
    else:
        assert arrival == "after_empty_poll"
        complete = s.backend.complete_batch

        def delayed(*args, joins, **kwargs):
            assert not joins()
            for name in suffix:
                _put(s, name, 7)
            return complete(*args, joins=joins, **kwargs)

        patch.setattr(s.backend, "complete_batch", delayed)

    drain = s._trial_drain

    def trial(*args):
        outcome = drain(*args)
        assert outcome is service._STREAM_AFTER_WAIT
        return outcome if allow else None

    patch.setattr(s, "_trial_drain", trial)
    after = _run(s, batch)
    (event,) = after["arrivals"]["events"]
    assert s.backend.batch_calls == [names[:prefix]] and len(batch) == prefix
    assert [
        event[k]
        for k in (
            "depth",
            "limit_ms",
            "first_us",
            "waited_us",
            "scan_us",
            "drain_us",
            "drained",
        )
    ] == [depth, limit_ms, first_us, wait_us, scan_us, scan_us, 0]
    assert event["streamed"] == (len(suffix) if allow else 0)
    assert s.backend.streams == (suffix if allow else [])
    count = width if allow else prefix
    assert s._completed == count and not s._active and not s._failed
    assert after["arrivals"]["covered"] == count
    arrival_watch.snapshot(after, SCOPE, s.plan, count)
    # Transport executes no grouped prefill. The FIFO audit must not credit
    # a single grouped prompt, especially at an odd active width.
    arrival_watch.wave(before, after, s.plan, count, count, elapsed_s=0.1)
    left = []
    for _ in range(width - count):
        left.append(s._next_session().request.request_id)
        s._pending.task_done()
    assert left == ([] if allow else suffix)
    assert not s._pending.unfinished_tasks and not s._carry and s._pending.empty()
    return event


def test_the_stream_poll_alone_changes_admission_across_unseen_loads(monkeypatch):
    for width, depth, limit in (
        (3, 1, 2),
        (5, 3, 4),
        (9, 5, 2),
        (13, 7, 4),
        (15, 11, 2),
    ):
        for arrival in ("at_scan", "after_empty_poll"):
            results = []
            for allow in (False, True):
                with monkeypatch.context() as patch:
                    results.append(
                        intervene(
                            patch,
                            width,
                            depth,
                            limit,
                            555,
                            910,
                            limit * 1000 + 17,
                            allow=allow,
                            arrival=arrival,
                        )
                    )
            a, b = results
            assert dict(a, streamed=width - depth - 1) == b
