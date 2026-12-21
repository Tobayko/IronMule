"""Cancellation and receipt checks at the full-packet transport boundary."""
import json
import os
from types import SimpleNamespace

import pytest
from test_early_stream import _event, _wire
from test_packet_memory import (
    _observation,
    archive,  # noqa: F401
    cuda_trial,  # noqa: F401
    early_trial,  # noqa: F401
    load_trial,  # noqa: F401
    native_trial,  # noqa: F401
    parity_trial,  # noqa: F401
    partial_trial,  # noqa: F401
    trial,  # noqa: F401
)
from test_packet_watch import _candidate, _wide
from test_partial_stream import _enqueue, _wave

from ironmule import load_memory, wave_policy
from ironmule_product import backend
from ironmule_product.types import GenerationRequest
from lab.portable_gpu import paired_watch


@pytest.mark.parametrize("event", ["cancel", "expiry", "shutdown"])
def test_staged_suffix_lost_during_payload_construction_is_never_written(monkeypatch, event):
    monkeypatch.setenv("IRONMULE_MOE_PACKET", wave_policy.PACKET)
    service = _wire(monkeypatch)
    group, held = _wave(service, 2, 7)
    before = GenerationRequest.worker_payload
    calls = []

    def interrupted(request):
        value = before(request)
        if service.writes and request is held[-1].request:
            calls.append(request.request_id)
            # Pair validation serializes once. Interrupt the actual join command.
            if len(calls) == 2:
                if event == "cancel":
                    held[-1].backend_cancel.set()
                elif event == "expiry":
                    held[-1].deadline = 0.
                else:
                    service._closed.set()
        return value

    monkeypatch.setattr(GenerationRequest, "worker_payload", interrupted)
    row = _event(service, group)
    assert len(calls) == 2 and row["early"] is None
    assert [kind for kind, _, _ in service.writes] == ["generate_batch"]
    assert not service._completed and not service._pending.unfinished_tasks
    assert not service._active and not service._carry


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("cancelled", [False, True])
def test_pipe_gets_exactly_one_complete_command_unless_cancelled_at_encoding(monkeypatch, full, cancelled):
    monkeypatch.setenv("IRONMULE_MOE_PACKET", wave_policy.PACKET)
    service = _wire(monkeypatch)
    client = service.backend
    group, held = _wave(service, 2, 7)
    if full:
        drain = service._trial_drain

        def fill(*args):
            result = drain(*args)
            for i in range(9):
                _enqueue(service, f"extra-{i}")
            return result

        monkeypatch.setattr(service, "_trial_drain", fill)
    send, encode = client._send, backend._bounded_json_line
    encoded = []

    def serialize(command):
        line = encode(command)
        encoded.append(json.loads(line))
        if cancelled:
            held[-1].backend_cancel.set()
        return line

    def write(command, deadline):
        if command["type"] != ("generate_batch" if full else "join_batch"):
            return send(command, deadline)
        with monkeypatch.context() as patch:
            patch.setattr(client, "_process", SimpleNamespace(stdin=writer))
            patch.setattr(backend, "_bounded_json_line", serialize)
            backend.MLXWorkerClient._send(client, command, deadline)
        # A successful write can now supply the synthetic worker frames.
        return send(command, deadline)

    monkeypatch.setattr(client, "_send", write)
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as reader:
        with os.fdopen(write_fd, "wb") as writer:
            row = _event(service, group)
        assert len(encoded) == 1 and len(encoded[0]["requests"]) == (16 if full else 5)
        assert reader.read() == (b"" if cancelled else encode(encoded[0]))
    assert (row["early"] is None) is cancelled
    assert service._completed == (0 if cancelled else 16 if full else 7)
    assert not service._pending.unfinished_tasks and not service._active


def _staged(row, late):
    # The last joiner is not in the staged prefix. The other thirteen were
    # already captured before the first write, even in the two-write case.
    marker = row["early"]
    gaps = marker["gaps_us"][:-1]
    gaps[-1] = row["dispatch"]["sent_us"] + int(late)
    assert gaps[-1] <= marker["at_us"]
    marker.update(sent=13, matched=13, coalesced=0, gaps_us=gaps)


@pytest.mark.parametrize("late", [False, True])
def test_watcher_checks_staged_capture_even_when_another_order_fired(trial, late):  # noqa: F811
    for row in _wide(_candidate(trial["rounds"][1])):
        _staged(row, late)
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == ("invalid" if late else "passed"), verdict["reasons"]
    if late:
        assert "records" not in verdict


def test_rewriting_both_early_and_held_summaries_cannot_hide_a_late_capture(trial):  # noqa: F811
    candidate = _observation(trial)
    quality = candidate["quality"]
    quality["early_sent"] -= 1
    for key in ("partial", "early"):
        _staged(quality[key + "_events_by_wave"][0][0], True)
    load_memory._check_partial(candidate, 6)
    with pytest.raises(ValueError):
        load_memory._check_early(candidate, True, packet=True)


@pytest.mark.parametrize(("field", "value"), [("long_triples", None), ("short_triples", False), ("short_quads", 0.)])
def test_complete_packet_requires_typed_zero_wide_counters(trial, field, value):  # noqa: F811
    candidate = _observation(trial)
    candidate["quality"][field] = value
    with pytest.raises(ValueError):
        load_memory._check_early(candidate, True, packet=True)


def test_coalesced_command_cannot_also_move_a_late_bin(trial):  # noqa: F811
    candidate = _observation(trial)
    panel = candidate["quality"]
    panel.update(bin_enabled=True, bin_moves_by_wave=[1, 0], bin_moves=1,
                 bin_capacity_bound_by_wave=[1, 0], bin_capacity_bound=1)
    load_memory._placement(panel, enabled=True, mode="bin", action="moves")
    with pytest.raises(ValueError):
        load_memory._check_early(candidate, True, packet=True)


@pytest.mark.parametrize("groups", [2, 3])
def test_each_group_in_the_companion_wave_requires_an_initial_request(trial, groups):  # noqa: F811
    candidate = _observation(trial)
    panel = candidate["quality"]
    depth = panel["early_events_by_wave"][0][0]["depth"]
    panel.update(groups=groups, initial=depth + groups - 1, streamed=18 - (depth + groups - 1))
    load_memory._check_early(candidate, True, packet=True)
    panel["initial"] -= 1
    panel["streamed"] += 1
    load_memory._check_partial(candidate, 6)
    with pytest.raises(ValueError):
        load_memory._check_early(candidate, True, packet=True)
