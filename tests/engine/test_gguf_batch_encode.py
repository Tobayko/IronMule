"""A GGUF batch uses the same native encoder and request-local chat template as a single request."""
import os
import threading

import pytest

from ironmule import gguf_tokenizer as gguf, pilot
from ironmule_product import worker


def requests(count=8):
    return [{"model": "local/test", "request_id": str(i), "max_tokens": 1,
             "messages": [{"role": "user", "content": f"Grüße {i}"}]} for i in range(count)]


@pytest.fixture
def tokenizer(monkeypatch):
    t = gguf.GgufTokenizer.__new__(gguf.GgufTokenizer)
    t._batch_threads = {}
    t.bos_token, t.eos_token = "<s>", ""
    t.chat_template = "{{ bos_token }}{{ messages[0].content }}{% if not enable_thinking %}!{% endif %}"
    t.encode = lambda text, add_special_tokens=False: list(text.encode())
    monkeypatch.setattr(pilot, "usable_cores", lambda: 10)
    monkeypatch.setattr(worker, "THINKING", False)
    monkeypatch.setattr(worker, "_BATCH_RENDER", {})
    return t


def clock(monkeypatch, serial=10, parallel=4):
    ticks = iter([0, serial, serial, serial + parallel, 20, 25])
    monkeypatch.setattr(gguf, "perf_counter_ns", lambda: next(ticks) * 1_000_000)


def test_native_batch_preserves_order_thinking_and_rejections(tokenizer, monkeypatch):
    clock(monkeypatch)
    rejected = []
    monkeypatch.setattr(worker, "_emit", rejected.append)
    batch = requests()
    batch[3]["max_tokens"] = 48
    for _ in range(2):
        rows, order = worker._render_rows(batch, "local/test", tokenizer, "batch", allow_stream=True, limit=48)
        assert order == [str(i) for i in range(8)]
        assert rows == [(str(i), list(f"<s>Grüße {i}!".encode()), 1) for i in range(8) if i != 3]
        assert rejected.pop()["request_id"] == "3"
    assert list(tokenizer._batch_threads.values()) == [4]
    assert not any(t.name.startswith("gguf-encode") for t in threading.enumerate())


@pytest.mark.parametrize("reason", ["one-core", "short-time", "too-slow", "mismatch", "exception"])
def test_failed_or_unnecessary_probe_keeps_serial_results(tokenizer, monkeypatch, reason):
    clock(monkeypatch, serial=1 if reason == "short-time" else 10, parallel=9 if reason == "too-slow" else 4)
    if reason == "one-core":
        monkeypatch.setattr(pilot, "usable_cores", lambda: 1)
    original = tokenizer.encode
    calls = []

    def encode(text, add_special_tokens=False):
        if threading.current_thread() is not threading.main_thread():
            calls.append(1)
            if reason == "exception":
                raise RuntimeError("failed")
            if reason == "mismatch":
                return [0]
        return original(text)

    tokenizer.encode = encode
    batch = requests()
    assert worker._render_many(tokenizer, batch[:4]) is None
    assert not tokenizer._batch_threads
    expected = [original(f"<s>Grüße {i}!") for i in range(8)]
    assert worker._render_many(tokenizer, batch) == expected
    assert bool(calls) == (reason not in ("one-core", "short-time"))
    assert list(tokenizer._batch_threads.values()) == [1]
    calls.clear()
    assert worker._render_many(tokenizer, batch) == expected and not calls


def test_late_pool_failure_disables_parallel_encoding(tokenizer, monkeypatch):
    clock(monkeypatch)
    batch = requests()
    expected = worker._render_many(tokenizer, batch)
    assert list(tokenizer._batch_threads.values()) == [4]

    def unavailable(**_kwargs):
        raise RuntimeError("no threads")

    monkeypatch.setattr(gguf, "ThreadPoolExecutor", unavailable)
    assert worker._render_many(tokenizer, batch) == expected
    assert list(tokenizer._batch_threads.values()) == [1]


@pytest.mark.skipif(not os.environ.get("IRONMULE_TEST_GGUF_VOCAB"), reason="requires local GGUF vocabulary and llama.cpp")
def test_native_vocabulary_matches_single_chat_renderings():
    from ironmule_product.compare import performance_prompts

    tokenizer = gguf.GgufTokenizer(os.environ["IRONMULE_TEST_GGUF_VOCAB"])
    try:
        for n in (8, 32):
            for seed in range(3):
                batch = requests(n)
                for request, text in zip(batch, performance_prompts(20261119 + seed + n, n, n), strict=True):
                    request["messages"][0]["content"] = text
                expected = [worker._render(tokenizer, r["messages"]) for r in batch]
                assert worker._render_many(tokenizer, batch) == expected
    finally:
        tokenizer.close()
