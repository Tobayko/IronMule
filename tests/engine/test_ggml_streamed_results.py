"""A grouped GGML worker decodes each token once, preserving the direct bridge API and final checks."""
import queue
import threading

import pytest

from ironmule.gguf_tokenizer import GgufDetokenizer
from ironmule_product import worker
from ironmule_product.ggml_bridge import GgmlBridge


class Tokenizer:
    def __init__(self):
        self.decoded = []

    def apply_chat_template(self, messages, **kwargs):
        return [ord(messages[0]["content"])]

    @property
    def detokenizer(self):
        return GgufDetokenizer(self)

    def decode(self, tokens):
        self.decoded.append(tokens)
        return bytes(tokens).decode()

    def piece(self, token):
        return bytes([token])


class Engine:
    steps = 0
    summaries = 0
    seq_ctx = 128
    settings = {}
    corrupt = False

    def free_slots(self):
        return 8

    def run(self, jobs, admit=None):
        if admit is not None:
            jobs.extend(admit(8))
        for job in jobs:
            for token in [*job.ids, 0xc3, 0xa4, 0]:
                if job.cancelled and job.cancelled():
                    job.reason = "cancelled"
                    break
                job.tokens.append(token)
                if job.emit:
                    job.emit(token)
                if len(job.tokens) == job.limit:
                    job.reason = "length"
                    break
            else:
                job.reason = "eos"
        if self.corrupt:
            jobs[0].tokens[0] += 1
        return jobs

    def summary(self):
        self.summaries += 1
        return {"steps": self.steps, "speculation": "off"}


@pytest.fixture
def bridge():
    bridge = GgmlBridge.__new__(GgmlBridge)
    bridge._engine, bridge._tokenizer, bridge._eos = Engine(), Tokenizer(), (0,)
    bridge._gguf_sha256, bridge._speculate = "0" * 64, False
    bridge._run_lock, bridge._agent, bridge._gate = threading.Lock(), None, {}
    return bridge


def test_direct_ggml_bridge_still_decodes_even_when_observing_tokens(bridge):
    seen = []
    results = bridge.generate_many([[65], [66]], [4, 3], on_tokens=[seen.append, None])
    assert [r.text for r in results] == ["Aä", "Bä"]
    assert seen == [65, 195, 164, 0]
    assert len(bridge._tokenizer.decoded) == 2


@pytest.mark.parametrize("corrupt", [False, True])
def test_grouped_worker_streams_once_and_verifies_each_result(bridge, monkeypatch, corrupt):
    def request(name, limit):
        return {"request_id": name, "model": "m", "messages": [{"role": "user", "content": name}],
                "max_tokens": limit, "stream": True}

    sent, cancellations = [], {}

    def send(frame):
        sent.append(frame)
        if frame.get("request_id") == "C" and frame["type"] == "token":
            cancellations["C"].set()

    monkeypatch.setattr(worker, "_emit", send)
    monkeypatch.setattr(worker, "_DETOKENIZER_POOLS", {})
    monkeypatch.setattr(worker, "_BATCH_RENDER", {})
    monkeypatch.setattr(worker, "JOINS", queue.Queue())
    worker.JOINS.put({"batch_id": "batch", "requests": [request("C", 6)]})
    bridge._engine.corrupt = corrupt
    command = {"type": "generate_batch", "batch_id": "batch", "variant": "current_engine",
               "requests": [request("A", 6), request("B", 3)]}
    worker._run_engine_batch(command, "m", bridge._tokenizer, bridge, cancellations, set(), threading.Lock())
    assert not bridge._tokenizer.decoded
    if corrupt:
        assert sent[-1]["type"] == "error" and sent[-1]["code"] == "generation_error"
        return
    assert sent[-1]["type"] == "batch_done" and sent[-1]["request_ids"] == ["A", "B", "C"]
    assert bridge._engine.summaries == 2  # one step snapshot and one after observing the group's results
    assert [(e["request_id"], e["finish_reason"], e["completion_tokens"], e["engine"]["computed_tokens"])
            for e in sent if e["type"] == "done"] == [("A", "stop", 4, 4), ("B", "length", 3, 3), ("C", "cancelled", 1, 1)]
    assert "".join(e["text"] for e in sent if e["type"] == "token") == "AäBäC"
