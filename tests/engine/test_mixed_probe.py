"""Check the real admission loop with CPU stand-ins for GGML and its compact argmax."""
from types import SimpleNamespace

import pytest

from ironmule import ggml_binary, ggml_engine, gguf_tokenizer, mixed_policy
from ironmule_product import ggml_bridge
from lab.portable_gpu import strategy_probe as probe
from tests.engine.test_ggml_engine import _stub_engine
from tests.engine.test_strategy_probe import Tokenizer


@pytest.fixture
def worker(monkeypatch):
    engine, _, _ = _stub_engine(16)
    engine.recurrent = engine.prefill_batch = True
    engine.gpu_layers = 40
    engine.prefix_reuse = False
    engine.settings = {"kv_unified": False, "flash_attn": True}
    engine.seq_ctx, engine.admission_ubatch = 1024, 512
    engine.batch = type(engine.batch)(engine.seq_ctx)
    engine._argmax_only = SimpleNamespace(decode=lambda fn, ctx, batch, _: fn(ctx, batch),
                                         token=lambda ctx, index: 7)
    engine.close = lambda: None
    tokenizer = Tokenizer()
    tokenizer.close = lambda: None
    monkeypatch.setattr(ggml_engine, "GgmlEngine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(gguf_tokenizer, "GgufTokenizer", lambda model: tokenizer)
    monkeypatch.setattr(ggml_bridge, "_layout_counter", lambda *args: None)
    monkeypatch.setattr(ggml_bridge, "_stripe_counter", lambda *args: None)
    monkeypatch.setattr(ggml_binary, "identity", lambda: {"sha256": {}})
    for key in ("GGML_PREFILL_BATCH", "ARGMAX", "GGML_PACK"):
        monkeypatch.setenv("IRONMULE_" + key, "0")
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    monkeypatch.setenv("IRONMULE_MOE_TRIPLE", "0")
    monkeypatch.setenv("IRONMULE_MOE_TRACE", "1")
    monkeypatch.setenv("IRONMULE_MOE_MIXED", mixed_policy.LEGACY)
    monkeypatch.delenv("IRONMULE_MOE_SHORT", raising=False)
    monkeypatch.delenv("IRONMULE_MOE_HEADER", raising=False)
    monkeypatch.delenv("IRONMULE_MOE_STRIPE_MAP", raising=False)
    return engine


@pytest.mark.parametrize("version", [mixed_policy.LEGACY, mixed_policy.VERSION])
def test_staggered_probes_do_not_pollute_regular_measurements(worker, monkeypatch, tmp_path, version):
    monkeypatch.setenv("IRONMULE_MOE_MIXED", version)
    joined = []
    run = worker.run

    def observe(jobs, admit=None):
        if not admit:
            return run(jobs)

        def watch(room):
            added = admit(room)
            if added:
                assert all(j.first_ns for j in jobs)
                assert not any(j.first_ns for j in added)
                joined.append((len(jobs), len(added), *(len(j.ids) for j in jobs[:2])))
            return added

        return run(jobs, watch)

    worker.run = observe
    digests = []
    for cap, counters in [(0, (42, 0, 0)), (3, (38, 4, 0)), (4, (34, 4, 2))]:
        if cap:
            monkeypatch.setenv("IRONMULE_MOE_SHORT", str(cap))
        worker._moe_short = cap
        sample = probe.probe(tmp_path)
        panel = sample["mixed"]
        assert joined == [(2, 14, 31, 55), (10, 6, 31, 55)]
        joined.clear()
        assert panel["greedy"] is True and panel["split"] == [2, 10]
        assert (sample["pairs"], panel["triples"], panel["quads"]) == counters
        assert sample["compact"] == 1104 and sample["fallback"] == sample["triples"] == 0
        assert len(sample["first_ms"]) == len(sample["elapsed"]) == 10
        for times, elapsed in zip(panel["first_ms"], panel["elapsed"], strict=True):
            assert len(times) == 16 and times == sorted(times) and 0 < times[0] < times[-1] <= elapsed
        digests.append((sample["digest"], panel["digest"]))
    assert len(set(digests)) == 1 and digests[0][0] != digests[0][1]
    assert worker.free_slots() == worker.seqs and worker._kept == {}


def test_greedy_mismatch_is_visible_even_with_complete_dispatch(worker, monkeypatch, tmp_path):
    monkeypatch.setenv("IRONMULE_MOE_SHORT", "4")
    worker._moe_short = 4
    worker.check_prefill_batch = lambda ids: {"matches": False}
    panel = probe.probe(tmp_path)["mixed"]
    assert panel["greedy"] is False and panel["quads"] == 2


@pytest.mark.parametrize("failure", ["no_room", "ignored_join", "missing_job", "fallback", "missing_compact"])
def test_reject_incomplete_or_fallback_staggered_wave(worker, failure):
    run = worker.run

    def broken(jobs, admit):
        if failure == "no_room":
            return run(jobs, lambda room: admit(room - 1))
        served = run(jobs, None if failure == "ignored_join" else admit)
        if failure == "fallback":
            worker.full_fallback_rows += 1
        if failure == "missing_compact":
            worker.compact_rows -= 1
        return served[:-1] if failure == "missing_job" else served

    worker.run = broken
    with pytest.raises(RuntimeError, match="staggered|unqualified"):
        probe._mixed_panel(worker, ggml_engine.Job, Tokenizer(), True, (0, 0))


@pytest.mark.parametrize("field,value", [("TRACE", "0"), ("TRIPLE", "1"), ("MIXED", "unknown"), ("SHORT", "3")])
def test_reject_unbound_short_dispatch(worker, monkeypatch, tmp_path, field, value):
    monkeypatch.setenv("IRONMULE_MOE_" + field, value)
    with pytest.raises(ValueError, match="mixed probe|short prefill"):
        probe.probe(tmp_path)


def test_frozen_long_triple_parent_keeps_its_own_dispatch_and_both_digests(worker, monkeypatch, tmp_path):
    monkeypatch.setenv("IRONMULE_MOE_MIXED", mixed_policy.VERSION)
    paired = probe.probe(tmp_path)
    monkeypatch.setenv("IRONMULE_MOE_TRIPLE", "1")
    worker._moe_triple = True
    parent = probe.probe(tmp_path)
    panel = parent["mixed"]
    assert (parent["pairs"], parent["triples"], panel["triples"], panel["quads"]) == (16, 16, 0, 0)
    assert parent["compact"] == paired["compact"] == 1104 and parent["fallback"] == 0
    assert parent["digest"] == paired["digest"] and mixed_policy.matches(parent, paired)
    assert parent["execution"]["header"] is parent["execution"]["calls"] is None
    assert worker.free_slots() == worker.seqs and worker._kept == {}
    with pytest.raises(ValueError, match="long-triple"):
        mixed_policy.check(parent, 2, version=mixed_policy.LEGACY)
    for cap in (3, 4):
        with pytest.raises(ValueError, match="long-triple"):
            mixed_policy.check(parent, cap)
    for change in (
        {"triples": 15}, {"pairs": 15}, {"pairs": 16.0},
        {"mixed": dict(panel, triples=1)}, {"mixed": dict(panel, quads=1)},
        {"execution": dict(parent["execution"], header="a"*64)},
        {"execution": dict(parent["execution"], calls=[0]*10)},
        {"execution": dict(parent["execution"], stripe_calls=[])},
    ):
        with pytest.raises(ValueError, match="long-triple|staggered"):
            mixed_policy.check(dict(parent, **change), 2)


@pytest.mark.parametrize("field,value", [
    ("MIXED", mixed_policy.LEGACY), ("TRACE", "0"), ("TRIPLE", "0"), ("TRIPLE", "2"),
    ("HEADER", "a"*64), ("STRIPE_MAP", "[0,8,32]"), ("SHORT", "3"), ("SHORT", "4"),
])
def test_mixed_long_parent_requires_v2_no_layout_and_no_short_cap(worker, monkeypatch, tmp_path, field, value):
    monkeypatch.setenv("IRONMULE_MOE_MIXED", mixed_policy.VERSION)
    monkeypatch.setenv("IRONMULE_MOE_TRIPLE", "1")
    monkeypatch.setenv("IRONMULE_MOE_" + field, value)
    worker._moe_triple = True
    if field == "SHORT":
        worker._moe_short = int(value)
    with pytest.raises(ValueError, match="mixed probe"):
        probe.probe(tmp_path)


def test_mixed_long_parent_requires_greedy_qualification(worker, monkeypatch, tmp_path):
    monkeypatch.setenv("IRONMULE_MOE_MIXED", mixed_policy.VERSION)
    monkeypatch.setenv("IRONMULE_MOE_TRIPLE", "1")
    worker._moe_triple = True
    worker.check_prefill_batch = lambda ids: {"matches": False}
    with pytest.raises(ValueError, match="triple prefill failed greedy"):
        probe.probe(tmp_path)


def test_lead_uses_one_early_admission_per_split_preserving_tokens(worker, monkeypatch, tmp_path):
    monkeypatch.setenv("IRONMULE_MOE_MIXED", mixed_policy.VERSION)
    ordinary = probe.probe(tmp_path)
    worker._moe_lead = True
    monkeypatch.setenv("IRONMULE_MOE_LEAD", "1")
    monkeypatch.setenv("IRONMULE_MOE_HEADER", "f" * 64)
    monkeypatch.setattr(ggml_bridge, "_layout_counter", lambda *args: lambda: worker.compact_rows)
    early = probe.probe(tmp_path)
    assert early["mixed"]["leads"] == [1, 1]
    assert early["digest"] == ordinary["digest"] and mixed_policy.matches(early, ordinary)
    assert early["compact"] == ordinary["compact"] == 1104 and early["fallback"] == 0
    assert worker.free_slots() == worker.seqs and worker._kept == {}
    monkeypatch.delenv("IRONMULE_MOE_LEAD")
    with pytest.raises(ValueError, match="dispatch mismatch"):
        probe.probe(tmp_path)


def test_deep_probe_binds_per_split_outputs_and_dispatch(worker, monkeypatch, tmp_path):
    monkeypatch.setenv("IRONMULE_MOE_MIXED", mixed_policy.VERSION)
    monkeypatch.setenv("IRONMULE_MOE_LEAD_PROTOCOL", mixed_policy.DEEP)
    reference = probe.probe(tmp_path)
    assert len(reference["mixed"]["split_digests"]) == 2
    monkeypatch.setenv("IRONMULE_MOE_HEADER", "f" * 64)
    monkeypatch.setattr(ggml_bridge, "_layout_counter", lambda *args: lambda: worker.compact_rows)
    for mode, counts in ((1, [1, 1]), (2, [0, 1])):
        worker._moe_lead = mode
        monkeypatch.setenv("IRONMULE_MOE_LEAD", str(mode))
        observed = probe.probe(tmp_path)
        assert observed["mixed"]["leads"] == counts
        assert mixed_policy.matches(observed, reference)
        assert observed["digest"] == reference["digest"]
        assert observed["mixed"]["split_digests"] == reference["mixed"]["split_digests"]
        observed["mixed"]["split_digests"][0] = "0" * 64
        assert not mixed_policy.matches(observed, reference)
    monkeypatch.setenv("IRONMULE_MOE_LEAD_PROTOCOL", mixed_policy.LEAD)
    with pytest.raises(ValueError, match="lead"):
        probe.probe(tmp_path)
