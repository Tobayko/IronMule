"""Interleaved GGML streams through the scheduler, bridge and worker, with deterministic native results."""
import codecs
import hashlib
import queue
import random
import threading

import pytest

from ironmule_product import worker
from tests.engine.test_ggml_engine import _stub_engine
from tests.engine import test_ggml_streamed_results as streamed

bridge = streamed.bridge


def request(index, limit):
    return {"request_id": str(index), "model": "m", "messages": [{"role": "user", "content": chr(33 + index)}],
            "max_tokens": limit, "stream": True}


def run(monkeypatch, bridge, requests, send, pending, cancellations):
    monkeypatch.setattr(worker, "_DETOKENIZER_POOLS", {})
    monkeypatch.setattr(worker, "_BATCH_RENDER", {})
    monkeypatch.setattr(worker, "JOINS", queue.Queue())
    monkeypatch.setattr(worker, "_emit", send)
    monkeypatch.setattr(worker, "_memory_counters", lambda: {})
    command = {"type": "generate_batch", "batch_id": "batch", "variant": "current_engine",
               "trace_prompt_identity": True, "requests": requests}
    worker._run_engine_batch(command, "m", bridge._tokenizer, bridge, cancellations, pending, threading.Lock())
    assert not cancellations and not bridge._run_lock.locked()


@pytest.mark.parametrize("slots", [1, 3, 8, 32])
def test_interleaved_byte_streams_preserve_identity_across_joins_cancels_and_slot_reuse(monkeypatch, bridge, slots):
    """32 initial requests and two waves of 16 late arrivals. Only the native token choices are scripted."""
    engine, _, _ = _stub_engine(seqs=slots)
    bridge._engine = engine
    engine.settings = {"kv_unified": True}
    engine.summary = lambda: {"steps": engine.steps, "speculation": "off"}
    engine.eog = lambda token: token == 0
    scripts = {i: [*(chr(33 + i) + "ä漢𝄞" + str(i)).encode(), 0] for i in range(64)}
    owners = {}

    def decode(rows):
        choices = []
        for token, pos, seq, logits in rows:
            if pos == 0:
                owners[seq] = token - 33
            if logits:
                choices.append(scripts[owners[seq]][pos])
        return choices

    engine._decode = decode
    order = list(range(64))
    random.Random(731 + slots).shuffle(order)
    rejected = {order[12], order[35], order[54]}
    cancelled_before = {order[15], order[40], order[53]}
    limits = {i: 256 if i in rejected else (i % 9 + 1 if i % 2 else 32) for i in order}
    arrivals = [request(i, limits[i]) for i in order]
    # Rejected members may also have been cancelled before they reached the worker.
    pending = set(map(str, cancelled_before | rejected)) | {"unrelated"}
    cancellations = {}
    sent = []
    completed = 0

    def send(frame):
        nonlocal completed
        sent.append(frame)
        if frame["type"] == "token" and int(frame["request_id"]) % 4 == 0 and frame["completion_tokens"] == 2:
            # Abort after the first byte of a two-byte character.
            cancellations[frame["request_id"]].set()
        if frame["type"] == "done":
            completed += 1
            if completed in (2, 22):
                offset = 32 if completed == 2 else 48
                worker.JOINS.put({"batch_id": "batch", "requests": arrivals[offset:offset + 16]})

    run(monkeypatch, bridge, arrivals[:32], send, pending, cancellations)
    assert pending == {"unrelated"} and worker.JOINS.empty() and engine.free_slots() == slots
    assert sent[-1]["type"] == "batch_done" and sent[-1]["request_ids"] == list(map(str, order))
    assert {e["request_id"] for e in sent[:-1]} == set(map(str, order))
    for i in order:
        events = [e for e in sent[:-1] if e["request_id"] == str(i)]
        if i in rejected:
            assert len(events) == 1 and events[0]["reason"] == "engine_limit"
            continue
        if i in cancelled_before:
            ids, reason = [], "cancelled"
        elif i % 4 == 0:
            ids, reason = scripts[i][:2], "cancelled"
        else:
            ids = scripts[i][:limits[i]]
            reason = "stop" if ids[-1] == 0 else "length"
        *tokens, done = events
        assert [e["type"] for e in events] == ["token"] * len(ids) + ["done"]
        assert [e["token_id"] for e in tokens] == ids
        assert [e["completion_tokens"] for e in tokens] == list(range(1, len(ids) + 1))
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for index, event in enumerate(tokens):
            piece = bytes([ids[index]]) if ids[index] else b""
            final = index + 1 == len(ids) and reason != "cancelled"
            assert event["text"] == decoder.decode(piece, final=final)
        assert done["finish_reason"] == reason
        assert done["completion_tokens"] == done["engine"]["computed_tokens"] == len(ids)
        assert done["prompt_ids_sha256"] == hashlib.sha256(f"[{33 + i}]".encode()).hexdigest()


@pytest.mark.parametrize("tokens,reason,limit", [
    ([65, 0, 0], "eos", 5),          # a second EOS after a terminal
    ([65, 66, 0], "eos", 2),         # EOS after the length terminal
    ([65, 195], "eos", 5),           # an EOS claim without the EOS token
    ([65, 195], "length", 5),        # incomplete output with a false length stop
    ([65, True, 0], "eos", 5),       # bool and float convert to int in the detokenizer
    ([65, 66.0, 0], "eos", 5),
    ([65, -1, 0], "eos", 5),
    ([65, 256, 0], "eos", 5),        # outside this vocabulary
])
def test_invalid_callbacks_cannot_complete_a_group_or_emit_a_second_terminal(monkeypatch, bridge, tokens,
                                                                            reason, limit):
    sent = []
    bridge._tokenizer.n_vocab = 256

    def damaged(jobs, admit):
        job, = jobs
        for token in tokens:
            job.tokens.append(token)
            job.emit(token)
        job.reason = reason
        return jobs

    bridge._engine.run = damaged
    run(monkeypatch, bridge, [request(0, limit)], sent.append, set(), {})
    assert sent[-1]["type"] == "error" and sent[-1]["code"] == "generation_error"
    valid = tokens[:2] if type(tokens[1]) is int and 0 <= tokens[1] < 256 else tokens[:1]
    expected = ["token"] * len(valid)
    if valid[-1] == 0 or len(valid) == limit:
        expected.append("done")
    assert [e["type"] for e in sent] == expected + ["error"]
    assert [e["token_id"] for e in sent if e["type"] == "token"] == valid


@pytest.mark.parametrize("impostor", [True, 1.0])
def test_final_token_ids_are_type_checked_even_when_equal_in_python(monkeypatch, bridge, impostor):
    def damaged(jobs, admit):
        job, = jobs
        job.emit(1)
        job.emit(0)
        job.tokens = [impostor, 0]
        job.reason = "eos"
        return jobs

    bridge._engine.run = damaged
    sent = []
    run(monkeypatch, bridge, [request(0, 4)], sent.append, set(), {})
    assert [event["type"] for event in sent] == ["token", "token", "done", "error"]
    assert sent[-1]["code"] == "generation_error"
