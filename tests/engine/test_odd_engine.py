"""Cold odd runs on the recurrent scheduler. The native peer is a CPU test double."""

from types import SimpleNamespace

import pytest

from ironmule import ggml_engine as ge
from ironmule import mixed_policy
from ironmule.ggml_batch import PromptBatch, _Layout
from lab.portable_gpu import strategy_probe as probe
from tests.engine.test_load_bins import _check_jobs, _clean, _jobs
from tests.engine.test_load_bins import trial as streams  # noqa: F401
from tests.engine.test_strategy_probe import Tokenizer


@pytest.fixture
def odd(streams, monkeypatch):  # noqa: F811
    engine, calls = streams
    monkeypatch.delenv("IRONMULE_MOE_BINS")
    monkeypatch.setenv("IRONMULE_MOE_ODD", "1")
    engine._moe_bins = ge._bin_trial()
    engine._moe_odd = ge._odd_trial()
    return engine, calls


def _fresh(lengths):
    return [(seq, job, 0) for seq, job in enumerate(_jobs(lengths))]


@pytest.mark.parametrize("size", [26, 33, 42, 43, 55, 64, 65, 149])
def test_only_first_three_in_eligible_odd_run(odd, size):
    engine, _ = odd
    for n in range(1, 17):
        jobs = _fresh([size] * n)
        groups = list(engine._prefill_groups(jobs))
        use = 43 <= size <= 64 and n >= 3 and n % 2
        left = n - (3 if use else 0)
        expected = ([3] if use else []) + [2] * (left // 2) + [1] * (left % 2)
        assert [len(group) for group in groups] == expected
        assert all(got is original for got, original in zip(
            (row for group in groups for row in group), jobs, strict=True))


def test_multiple_runs_and_launch_bounds_are_independent(odd):
    engine, _ = odd
    jobs = _fresh([43] * 5 + [55] * 4 + [64] * 7)
    for bound, shape in ((192, [3, 2, 2, 2, 3, 2, 2]), (191, [3, 2, 2, 2, 2, 2, 2, 1]),
                         (128, [2, 2, 1, 2, 2, 2, 2, 2, 1])):
        engine.admission_ubatch = bound
        assert [len(group) for group in engine._prefill_groups(jobs)] == shape
    engine.admission_ubatch, engine.seq_ctx = 512, 164
    assert [len(g) for g in engine._prefill_groups(_fresh([55] * 3))] == [2, 1]


@pytest.mark.parametrize("packed", [False, True])
def test_fixed_and_observed_splits_preserve_slot_and_result_identity(odd, packed):
    engine, calls = odd
    if packed:
        engine._moe_prompt_batch = PromptBatch.create(_Layout, engine.batch_cap)
    prompts = probe._prompts(Tokenizer(), 16, True, 4, modern=True)
    for split, pairs, triples, rows, short in ((0, 5, 1, 511, 8), (2, 5, 0, 394, 11),
                                               (5, 3, 1, 397, 10), (6, 4, 1, 459, 9),
                                               (7, 4, 1, 459, 9), (8, 4, 1, 459, 9), (10, 3, 1, 397, 10)):
        traces = []
        for enabled in (False, True):
            engine._moe_odd = enabled
            calls.clear()
            before = (engine.prefill_batch_calls, engine.prefill_batch_rows,
                      engine.moe_short_triples, engine.moe_column_calls)
            jobs = _jobs([len(prompts[i]) for i in (probe._INTERLEAVE if split else range(16))])
            if split:
                probe._stagger(engine, jobs, split)
            else:
                engine.run(jobs)
            _check_jobs(engine, jobs)
            prefills = [call for call in calls if call[0][1] == 0]
            assert engine.prefill_batch_calls - before[0] == pairs + triples
            assert engine.prefill_batch_rows - before[1] == rows - (0 if enabled else 55 * triples)
            assert engine.moe_short_triples - before[2] == (triples if enabled else 0)
            assert engine.moe_column_calls - before[3] == ((pairs + triples) if packed else 0)
            assert sum(17 <= len(call) <= 128 for call in prefills) == short + (0 if enabled else 2 * triples)
            assert sum(len(call) == 165 for call in prefills) == (triples if enabled else 0)
            assert not engine.moe_short_quads and not engine.moe_triples
            slots = {tok: seq for call in prefills for tok, pos, seq in call if pos == 0}
            assert sorted(slots.values()) == list(range(16))
            assert all(seq == slots[token // 100 * 100] for call in calls for token, _, seq in call)
            traces.append((slots, [(job.tokens, job.reason) for job in jobs]))
            info = engine.summary()["prefill_batch"]
            assert ("moe_short_triples" in info) is enabled and ("moe_short_quads" in info) is enabled
        assert traces[0] == traces[1]


@pytest.mark.parametrize("split", [5, 6, 7, 8])
def test_real_probe_measures_triples_on_all_three_delayed_waves(odd, split):
    engine, calls = odd
    tokenizer = Tokenizer()
    before = engine.moe_short_triples, engine.moe_short_quads
    pairs = 0
    for width, mixed in [(2, False), (4, False), (8, False), (16, False), (16, True)]:
        for repeat in range(2):
            prompts = probe._prompts(tokenizer, width, mixed, repeat, modern=True)
            pairs += probe._run(engine, ge.Job, prompts, modern=True)[3]
    assert pairs == 40 and engine.moe_short_triples == 2 and not engine.moe_short_quads

    def synthetic_counter():
        # Model only the qualifying rectangular shapes, without CUDA execution.
        return 39 * sum(17 <= len(call) <= 128 and call[0][1] == 0 for call in calls)

    panel = probe._mixed_panel(engine, ge.Job, tokenizer, True, before, split_hashes=True,
                               short_counter=synthetic_counter, stagger=split)
    assert panel["triples"] == 2 and panel["quads"] == 0 and panel["odd_triples"] == [0, 1]
    assert panel["short_calls"] == [39 * 11, 39 * 10]
    assert panel["stagger"]["odd_triples"] == 1
    assert panel["stagger"]["pairs"] == (3 if split == 5 else 4)
    assert panel["stagger"]["short_calls"] == 39 * (10 if split == 5 else 9)
    mixed_policy.check({"mixed": panel, "pairs": pairs, "triples": 0}, cap="odd")
    with pytest.raises(ValueError):
        mixed_policy.check({"mixed": panel, "pairs": pairs, "triples": 0}, cap=2)
    _clean(engine)


def test_repeated_admission_and_cancellation_recompute_parity_without_wait(odd, monkeypatch):
    engine, calls = odd
    monkeypatch.setattr(ge.time, "sleep", lambda _: pytest.fail("unexpected wait"))
    jobs = _jobs([55] * 6)
    late = jobs[3:]

    def admit(room):
        if not jobs[0].first_ns or not late:
            return []
        got = list(late)
        late.clear()
        return got

    served = engine.run(jobs[:3], admit=admit)
    assert all(a is b for a, b in zip(served, jobs, strict=True))
    assert [len(call) for call in calls if call[0][1] == 0] == [165, 165]
    _check_jobs(engine, jobs)
    calls.clear()
    jobs = _jobs([55] * 6)
    jobs[1].cancelled = lambda: True
    engine.run(jobs)
    assert jobs[1].reason == "cancelled" and not jobs[1].tokens
    assert [len(call) for call in calls if call[0][1] == 0] == [165, 110]
    assert engine.moe_short_triples == 3
    _check_jobs(engine, jobs[:1] + jobs[2:])


@pytest.mark.parametrize("fault", ["slot_gap", "held", "probe", "active", "kept", "shared", "hot", "other"])
def test_quarantine_ineligible_admissions(odd, fault):
    engine, _ = odd
    jobs = _fresh([55] * 3)
    if fault == "slot_gap":
        jobs[2] = (3, jobs[2][1], 0)
    elif fault == "held":
        jobs[2][1].ids.append(100)
        jobs[2] = (2, jobs[2][1], 1)
    elif fault == "probe":
        jobs[0][1].hardware_probe = True
    elif fault == "active":
        jobs[0][1].tokens.append(1)
    elif fault == "kept":
        engine._kept = {1: [1]}
    elif fault == "shared":
        engine.settings["kv_unified"] = True
    elif fault == "hot":
        engine.prefix_reuse = True
    else:
        engine._moe_join = True
    assert all(len(group) <= 2 for group in engine._prefill_groups(jobs))
    with pytest.raises(ValueError):
        engine._group_prefill(jobs)
    assert not engine.moe_short_triples


@pytest.mark.parametrize("size", [None, 33, 43, 55, 64])
def test_greedy_gate_retains_original_and_rejects_each_changed_continuation(odd, size, monkeypatch):
    engine, calls = odd
    original = engine._group_prefill

    def perturbed(group):
        outputs = original(group)
        if len(group[0][1].ids) == size:
            outputs[0] += 1
        return outputs

    monkeypatch.setattr(engine, "_group_prefill", perturbed)
    gate = engine.check_prefill_batch(list(range(1024)))
    assert gate["matches"] is (size is None)
    if size is None:
        assert gate["calls"] == 7 and engine.moe_short_triples == 3
        assert [len(call) for call in calls if len(call) > 64] == [66] * 4 + [129, 165, 192]
    assert engine.prefill_batch
    _clean(engine)


def test_no_active_kernel_or_insufficient_holdout_cannot_pass_greedy(odd):
    engine, _ = odd
    assert not engine.check_prefill_batch(list(range(749)))["matches"]
    engine.admission_ubatch = 191
    assert not engine.check_prefill_batch(list(range(1024)))["matches"]
    _clean(engine)


def test_complete_probe_excludes_greedy_and_warmup_and_binds_the_dual_header(odd, monkeypatch, tmp_path):
    from ironmule import ggml_binary, gguf_tokenizer, layout_codegen, layout_policy
    from ironmule_product import ggml_bridge

    engine, calls = odd
    engine.settings["flash_attn"] = True
    tokenizer = SimpleNamespace(encode=Tokenizer().encode, close=lambda: None)
    monkeypatch.setattr(ge, "GgmlEngine", lambda *a, **k: engine)
    monkeypatch.setattr(gguf_tokenizer, "GgufTokenizer", lambda model: tokenizer)
    monkeypatch.setattr(engine, "close", lambda: None)
    monkeypatch.setattr(ggml_binary, "identity", lambda: {"sha256": {}})
    # Synthetic shape counters test the receipt plumbing only.
    monkeypatch.setattr(ggml_bridge, "_layout_counter", lambda *args: lambda: 39 * sum(
        len(call) == 298 for call in calls))
    monkeypatch.setattr(ggml_bridge, "_short_counter", lambda *args: lambda: 39 * sum(
        17 <= len(call) <= 128 and call[0][1] == 0 for call in calls))
    monkeypatch.setattr(ggml_bridge, "_stripe_counter", lambda *args: None)
    bits = (0, 1, 2)
    header = layout_codegen.DUAL_DIGESTS[bits, bits]
    for key, value in {"TRACE": "1", "HEADER": header, "SHORT_BITS": "[0,1,2]", "TRIPLE": "0",
                       "MIXED": mixed_policy.VERSION, "LEAD_PROTOCOL": mixed_policy.SPLIT, "STAGGER": "7",
                       "STRIPE": "0", "ROWS": "2", "STRIPE_MAP": "[8,8,8]",
                       "STRIPE_2": "8", "STRIPE_4": "8", "STRIPE_8": "8"}.items():
        monkeypatch.setenv("IRONMULE_MOE_" + key, value)
    for name in ("SHORT", "LEAD"):
        monkeypatch.delenv("IRONMULE_MOE_" + name)
    result = probe.probe(tmp_path / "synthetic.gguf")
    assert result["mixed"]["greedy"] is True and result["pairs"] == 40
    assert result["execution"]["short_calls"] == [0] * 8 + [8 * 39] * 2
    assert result["execution"]["calls"] == [39, 39, 78, 78, 156, 156, 312, 312, 0, 0]
    layout_policy.short_execution(result, {"odd_triple": 1, "triple": 0, "stripe_map": [8, 8, 8],
                                           "layout": {"dual": True, "short_bits": list(bits), "sha256": header}})
    monkeypatch.setenv("IRONMULE_MOE_SHORT_BITS", "[false,1,2]")
    with pytest.raises(ValueError, match="odd triple layout"):
        probe.probe(tmp_path / "synthetic.gguf")
    _clean(engine)


@pytest.mark.parametrize("name,value", [("MOE_ODD", "0"), ("MOE_ODD", "01"), ("MOE_ODD", ""),
                                        ("MOE_LEAD", "1"), ("MOE_COHORT", "7"), ("MOE_BINS", "late-bins-v1"),
                                        ("MOE_SHORT", "3"), ("MOE_TRIPLE", "1"), ("MOE_JOIN", "1"),
                                        ("GGML_REDUCTION_TRIAL", "0"), ("GGML_PREFILL_BATCH", "0")])
def test_opt_in_and_conflicting_assignments_fail_closed(odd, monkeypatch, name, value):
    monkeypatch.delenv("IRONMULE_MOE_ODD")
    assert not ge._odd_trial()
    monkeypatch.setenv("IRONMULE_MOE_ODD", "1")
    monkeypatch.setenv("IRONMULE_" + name, value)
    with pytest.raises(ValueError):
        ge._odd_trial()
