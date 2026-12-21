"""Check the first grouped admission boundary with a deterministic clock."""
import threading
from types import SimpleNamespace

import pytest

from ironmule_product import ggml_bridge as bridge


class Clock:
    ns = 0

    def monotonic_ns(self):
        return self.ns

    def monotonic(self):
        return self.ns / 1e9

    def sleep(self, seconds):
        self.ns += round(seconds * 1e9)


class FixtureEngine:
    recurrent = True
    gpu_layers = 999
    prefill_batch = True
    _argmax_only = object()

    def run(self, jobs, *, admit):
        if admit is not None:
            jobs += admit(15)
            jobs += admit(14)
        for job in jobs:
            job.reason = "length"
        return jobs

    def summary(self):
        return {"steps": 0, "speculation": None, "prefill_batch": {"calls": 0}}


def fixture(monkeypatch, *, clock=None):
    state = object.__new__(bridge.GgmlBridge)
    state._engine = FixtureEngine()
    state._pair_counts = dict.fromkeys(bridge._PAIR_FIELDS, 0)
    state._gguf_sha256 = bridge._PAIR_MODEL
    state._run_lock = threading.Lock()
    state._stop = threading.Event()
    state._agent = None
    state._eos = ()
    state._tokenizer = SimpleNamespace(decode=lambda _: "")
    state.metadata = dict
    clock = clock or Clock()
    monkeypatch.setattr(bridge, "time", clock)
    return state, clock


def test_opt_in_requires_every_flag(monkeypatch):
    flags = {"IRONMULE_TRIAL_GROUP_PREFILL": "1", "IRONMULE_ARGMAX": "1",
             "IRONMULE_GGML_REDUCTION_TRIAL": "1", "IRONMULE_MOE_PAIR": "first-long-v1"}
    for key, value in flags.items():
        monkeypatch.setenv(key, value)
    assert bridge._pair_opt_in()
    for key, value in flags.items():
        monkeypatch.delenv(key)
        assert not bridge._pair_opt_in()
        monkeypatch.setenv(key, value)


def test_one_rendezvous_catches_first_receipt_and_reports_counters(monkeypatch):
    state, clock = fixture(monkeypatch)
    seen = []

    def admit(free):
        seen.append((free, clock.ns))
        return [([2] * 100, 4, None)] if len(seen) == 3 else []

    assert state.counters()["prefill_batch"]["pair_checks"] == 0
    assert len(state.generate_streamed_batch([[1] * 100], 8, admit=admit)) == 2
    assert seen == [(15, 0), (15, 250_000), (15, 500_000), (14, 500_000)]
    assert state.counters()["prefill_batch"] == {
        "calls": 0, "pair_checks": 1, "pair_waits": 1, "pair_caught": 1, "pair_max_us": 500,
    }


@pytest.mark.parametrize("reason", ["short", "multiple", "noncompact", "not-trial-model", "cancelled", "probe", "nonstream"])
def test_other_batches_never_wait(monkeypatch, reason):
    state, clock = fixture(monkeypatch)
    prompts = [[1] * (64 if reason == "short" else 100)]
    if reason == "multiple":
        prompts *= 2
    if reason == "noncompact":
        state._engine._argmax_only = None
    if reason == "not-trial-model":
        state._gguf_sha256 = "foreign"
    seen = []

    def admit(free):
        seen.append(free)
        return []

    generate = state.generate_many if reason == "nonstream" else state.generate_streamed_batch
    generate(prompts, 8, admit=admit, cancelled=[lambda: True] if reason == "cancelled" else None,
             hardware_probes=[True] if reason == "probe" else None)
    assert seen == [15, 14] and not clock.ns
    assert not any(state._pair_counts.values())


def test_first_nonempty_and_subsequent_empty_are_never_retried(monkeypatch):
    state, clock = fixture(monkeypatch)
    rows = [[[2], 4, None]]
    state.generate_streamed_batch([[1] * 100], 8, admit=lambda _: [rows.pop()] if rows else [])
    assert not clock.ns
    assert state._pair_counts == {"pair_checks": 1, "pair_waits": 0, "pair_caught": 0, "pair_max_us": 0}


@pytest.mark.parametrize("cancel", [False, True])
def test_no_retry_after_deadline_or_cancellation(monkeypatch, cancel):
    class SchedulerDelay(Clock):
        def sleep(self, seconds):
            self.ns += 1_000_000 if cancel else 2_500_000

    state, clock = fixture(monkeypatch, clock=SchedulerDelay())
    seen = []

    def admit(free):
        seen.append((free, clock.ns))
        return []

    state.generate_streamed_batch([[1] * 100], 8, admit=admit,
                                  cancelled=[lambda: cancel and bool(clock.ns)])
    assert [free for free, _ in seen] == [15, 14]
    assert state._pair_counts == {"pair_checks": 1, "pair_waits": 1, "pair_caught": 0, "pair_max_us": 0}


def test_retry_limit(monkeypatch):
    state, clock = fixture(monkeypatch)
    seen = []

    def admit(free):
        seen.append((free, clock.ns))
        return []

    state.generate_streamed_batch([[1] * 100], 8, admit=admit)
    assert [ns for free, ns in seen if free == 15] == [i * 250_000 for i in range(8)]
    assert state._pair_counts["pair_max_us"] == 1750
