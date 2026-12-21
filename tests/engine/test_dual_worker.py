"""A bound dual-layout worker avoids a redundant pre-token metadata read."""

import threading
from types import SimpleNamespace

import pytest

from ironmule.arrival_policy import NATIVE_FIRST
from ironmule_product import worker
from ironmule_product.ggml_bridge import GgmlBridge


class Tokenizer:
    eos_token_ids = frozenset({0})

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        return [1]

    @property
    def detokenizer(self):
        class Detokenizer:
            last_segment = ""

            def reset(self):
                self.last_segment = ""

            def add_token(self, token):
                self.last_segment = chr(token)

            def finalize(self):
                self.last_segment = ""

        return Detokenizer()


@pytest.mark.parametrize("disabled", [None, "dual", "dispatch", "short", "compact", "foreign", "legacy"])
def test_dual_batch_fast_path_preserves_stream_and_terminal_metadata(monkeypatch, disabled):
    for key, value in {"IRONMULE_MOE_DUAL": "paired-first-v1", "IRONMULE_MOE_DISPATCH": NATIVE_FIRST,
                       "IRONMULE_GGML_REDUCTION_TRIAL": "1", "IRONMULE_TRIAL_GROUP_PREFILL": "1",
                       "IRONMULE_ARGMAX": "1"}.items():
        monkeypatch.setenv(key, value)
    if disabled == "dual":
        monkeypatch.delenv("IRONMULE_MOE_DUAL")
    if disabled == "dispatch":
        monkeypatch.delenv("IRONMULE_MOE_DISPATCH")
    if disabled == "foreign":
        engine = SimpleNamespace(_batch_configuration=lambda: pytest.fail("unattested shortcut"))
    else:
        engine = object.__new__(GgmlBridge)
    engine._strategy = {"layout": {} if disabled == "short" else {"short_bits": [0, 1, 2], "dual": True}}
    if disabled == "legacy":
        del engine._strategy["layout"]["dual"]
    engine._short_counter = lambda: 0
    engine._engine = SimpleNamespace(steps=1, _argmax_only=None if disabled == "compact" else object())
    engine.eos_ids = lambda: (0,)
    engine.request_limit = lambda: 1024
    engine.free_slots = lambda: 16
    engine.counters = dict
    events, metadata_reads = [], []

    def metadata():
        metadata_reads.append([row["type"] for row in events])
        return {"configuration": "ggml", "ggml": {"trial_native": {"backend/CUDA": "a" * 64}}}

    def generate(_ids, _limits, *, on_tokens, **_kwargs):
        assert len(metadata_reads) == int(disabled is not None)
        for emit in on_tokens:
            emit(72)
            emit(0)
        return [SimpleNamespace(tokens=[72, 0], text="", finish_reason="stop", token_count=2, metadata={})
                for _ in on_tokens]

    engine.generate_many = engine.generate_streamed_batch = generate
    engine.metadata = metadata
    monkeypatch.setattr(worker, "_emit", events.append)
    monkeypatch.setattr(worker, "_DETOKENIZER_POOLS", {})
    command = {"type": "generate_batch", "batch_id": "batch-1", "variant": "current_engine",
               "requests": [{"request_id": "one", "model": "m", "messages": [{"role": "user", "content": "x"}],
                             "max_tokens": 8, "stream": True}]}
    worker._run_engine_batch(command, "m", Tokenizer(), engine, {}, set(), threading.Lock())
    assert [row["type"] for row in events] == ["token", "token", "done", "batch_done"]
    assert metadata_reads[-1] == ["token", "token"]
    assert events[2]["engine"]["ggml"]["trial_native"]["backend/CUDA"] == "a" * 64
