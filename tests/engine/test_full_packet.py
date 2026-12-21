"""Model-free coverage of packet admission at the real service/client boundary."""

import pytest
from test_early_stream import _event, _wire
from test_partial_stream import _clean, _enqueue, _wave

from ironmule import wave_policy
from ironmule_product import queue_arrivals


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_full_held_suffix_is_written_as_one_owned_batch(monkeypatch, depth):
    monkeypatch.setenv("IRONMULE_MOE_PACKET", wave_policy.PACKET)
    service = _wire(monkeypatch)
    group, held = _wave(service, depth, 7)
    drain = service._trial_drain

    def after_drain(*args):
        result = drain(*args)
        for index in range(9):
            _enqueue(service, f"extra-{index}")
        return result

    monkeypatch.setattr(service, "_trial_drain", after_drain)
    row = _event(service, group)
    expected = [item.request.request_id for item in group + held] + [f"extra-{i}" for i in range(9)]
    assert service.writes == [("generate_batch", 0, expected)]
    early = row["early"]
    assert row["dispatch"]["consumers"] == depth
    assert row["dispatch"]["sent_us"] <= early["at_us"] <= row["dispatch"]["ready_us"]
    assert early["coalesced"] == early["sent"] == early["matched"] == 16 - depth
    assert row["streamed"] == 16 - depth
    _clean(service, 16)


def test_incomplete_packet_uses_two_writes_and_allows_handback(monkeypatch):
    monkeypatch.setenv("IRONMULE_MOE_PACKET", wave_policy.PACKET)
    service = _wire(monkeypatch, handback=("queued-4",))
    group, held = _wave(service, 2, 7)
    row = _event(service, group)
    assert service.writes[1] == ("join_batch", 0, [item.request.request_id for item in held])
    assert len(service.writes) == 2
    assert row["early"]["coalesced"] == 0
    assert row["early"]["sent"] == 5 and row["early"]["matched"] == 4
    assert service._carry[0] is held[-1]


def test_enabled_long_marker_stays_post_write_and_uncoalesced(monkeypatch):
    monkeypatch.setenv("IRONMULE_MOE_PACKET", wave_policy.PACKET)
    service = _wire(monkeypatch, after_command=lambda s: _enqueue(s, "partner", 65))
    group, _ = _wave(service, 1, 1, maximum=128)
    row = _event(service, group)
    assert [kind for kind, _, _ in service.writes] == ["generate_batch", "join_batch"]
    assert row["early"]["coalesced"] == 0
    assert row["early"]["sent"] == row["early"]["matched"] == 1
    _clean(service, 2)


def test_full_packet_rejects_worker_handback(monkeypatch):
    monkeypatch.setenv("IRONMULE_MOE_PACKET", wave_policy.PACKET)
    service = _wire(monkeypatch, handback=("extra-0",))
    group, _ = _wave(service, 3, 7)
    drain = service._trial_drain

    def after_drain(*args):
        result = drain(*args)
        for index in range(9):
            _enqueue(service, f"extra-{index}")
        return result

    monkeypatch.setattr(service, "_trial_drain", after_drain)
    row = _event(service, group)
    assert row["early"]["matched"] == 0
    assert service._failed and service._completed < 16
    assert not service.backend._stream_active
    assert not service._carry


def test_packet_requires_early_without_odd(monkeypatch):
    monkeypatch.setenv("IRONMULE_MOE_PACKET", wave_policy.PACKET)
    monkeypatch.delenv("IRONMULE_MOE_EARLY", raising=False)
    with pytest.raises(ValueError, match="full packet"):
        queue_arrivals.recording()
    monkeypatch.setenv("IRONMULE_MOE_EARLY", wave_policy.EARLY)
    monkeypatch.setenv("IRONMULE_MOE_ODD", "1")
    with pytest.raises(ValueError, match="full packet"):
        queue_arrivals.recording()


def test_failed_full_write_leaves_no_receipt_or_unretired_members(monkeypatch):
    monkeypatch.setenv("IRONMULE_MOE_PACKET", wave_policy.PACKET)
    service = _wire(monkeypatch, fail="generate_batch")
    group, _ = _wave(service, 2, 7)
    drain = service._trial_drain

    def after_drain(*args):
        result = drain(*args)
        for index in range(9):
            _enqueue(service, f"extra-{index}")
        return result

    monkeypatch.setattr(service, "_trial_drain", after_drain)
    row = _event(service, group)
    assert row["early"] is None and "sent_us" not in row["dispatch"]
    assert service._failed == 16 and not service._active
    assert not service._pending.unfinished_tasks and not service._carry


def test_staged_partial_cancellation_cannot_write_the_suffix(monkeypatch):
    monkeypatch.setenv("IRONMULE_MOE_PACKET", wave_policy.PACKET)
    service = _wire(monkeypatch, after_command=lambda _: held[-1].backend_cancel.set())
    group, held = _wave(service, 2, 7)
    row = _event(service, group)
    assert [kind for kind, _, _ in service.writes] == ["generate_batch"]
    assert row["early"] is None and not service._completed
    assert not service._pending.unfinished_tasks and not service._active


@pytest.mark.parametrize("event", ["cancel", "timeout", "shutdown"])
def test_full_group_invalidated_by_last_member_check_cannot_hit_the_wire(monkeypatch, event):
    monkeypatch.setenv("IRONMULE_MOE_PACKET", wave_policy.PACKET)
    service = _wire(monkeypatch)
    group, held = _wave(service, 1, 7)
    drain = service._trial_drain

    def after_drain(*args):
        result = drain(*args)
        for index in range(9):
            _enqueue(service, f"extra-{index}")
        return result

    seen = []
    check = service.backend.can_batch_requests

    def validate(requests):
        ok = check(requests)
        if len(requests) == 16:
            seen.append("validated")
        if len(requests) == 2 and requests[-1].request_id == "extra-8" and seen:
            seen.append("last")
            if event == "cancel":
                held[-1].backend_cancel.set()
            elif event == "timeout":
                held[-1].deadline = 0.
            else:
                service._closed.set()
        return ok

    monkeypatch.setattr(service, "_trial_drain", after_drain)
    monkeypatch.setattr(service.backend, "can_batch_requests", validate)
    row = _event(service, group)
    assert seen == ["validated", "last"]
    assert service.writes == [] and row["early"] is None
    assert not service._pending.unfinished_tasks and not service._active and not service._carry
