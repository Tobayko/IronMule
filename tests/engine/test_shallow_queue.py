"""Exercise the new rule through CPU admission and independent HTTP replay."""

from types import SimpleNamespace

import pytest
from test_mixed_lead import _jobs
from test_mixed_lead import trial as admission  # noqa: F401
from test_mixed_probe import worker  # noqa: F401
from test_paired_watch import archive  # noqa: F401
from test_short_cuda_watch import _candidate
from test_short_cuda_watch import trial as watch_trial  # noqa: F401

from ironmule import ggml_engine, layout_codegen, mixed_policy, moe_codegen
from ironmule_product import ggml_bridge
from lab.portable_gpu import paired_watch, strategy_probe, wave_watch


@pytest.mark.parametrize("slots,count,active", [
    (16, 1, False), (16, 2, True), (16, 3, True), (16, 4, True), (16, 5, False), (16, 16, False),
    (8, 2, True), (8, 3, False), (13, 3, True), (13, 4, False), (20, 5, False),
])
def test_lead_covers_only_shallow_partial_queues_and_reserves_late_slots(admission, slots, count, active):  # noqa: F811
    engine, calls = admission
    engine._moe_lead = 3
    engine.seqs = slots
    engine._free = list(range(slots))
    jobs = _jobs([26] + [31] * (slots - 1))
    joined = []

    def admit(room):
        if joined or not jobs[0].first_ns:
            return []
        joined.append((room, sum(bool(job.first_ns) for job in jobs)))
        return jobs[count:]

    served = engine.run(jobs[:count], admit=admit)
    if count < slots:
        assert joined == [(slots - count, 1 if active else count)]
    assert engine.moe_leads == int(active)
    if active:
        assert len(calls[0]) == 26
    assert all(a is b and a.tokens == [7] * 3 and a.reason == "length"
               for a, b in zip(jobs, served, strict=True))
    assert engine.free_slots() == slots and not engine._kept


def test_shallow_rule_keeps_cold_prompt_and_budget_safeguards(admission, monkeypatch):  # noqa: F811
    engine, calls = admission
    engine._moe_lead = 3
    jobs = _jobs([26, 26, 31])
    assert engine._lead_width(jobs, 512) == 2
    assert engine._lead_width(jobs, 82) == 0
    for lengths in ([26, 26], [1, 26], [26, 65]):
        assert engine._lead_width(_jobs(lengths), 512) == 0
    for field, value in (("pilot", True), ("drafter", True), ("policy", True),
                         ("_moe_triple", True), ("_moe_short", 3), ("prefix_reuse", True),
                         ("_kept", {0: [1]}), ("pool", SimpleNamespace(slots=lambda: 16)),
                         ("admission_budgets", {"other": 1}), ("recurrent", False),
                         ("prefill_batch", False), ("admission_ubatch", 51)):
        with monkeypatch.context() as patch:
            patch.setattr(engine, field, value)
            assert engine._lead_width(jobs, 512) == 0
    with monkeypatch.context() as patch:
        patch.setattr(ggml_engine, "PROMPT_BUDGET", 512)
        assert engine._lead_width(jobs, 512) == 0
    assert engine._lead_width(_jobs([26, 31], limit=engine.seq_ctx), 512) == 0
    jobs[0].hardware_probe = True
    assert engine._lead_width(jobs, 512) == 0
    engine.run(_jobs([26, 31, 31]))
    assert engine.moe_leads == 0
    calls.clear()

    cancelled = _jobs([26, 31, 31])
    cancelled[0].cancelled = lambda: True
    engine.run(cancelled, admit=lambda _: [])
    assert cancelled[0].reason == "cancelled" and not cancelled[0].first_ns
    assert len(calls[0]) == 62 and engine.moe_leads == 0


def test_mode_three_has_a_distinct_gate_and_requires_split_protocol(monkeypatch, tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fixture")
    monkeypatch.setattr(ggml_engine, "machine_key", lambda: "fixture")
    monkeypatch.setenv("IRONMULE_GGML_PREFILL_BATCH", "1")
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    monkeypatch.setenv("IRONMULE_MOE_TRIPLE", "0")
    monkeypatch.setenv("IRONMULE_MOE_SHORT", "0")
    monkeypatch.delenv("IRONMULE_MOE_LEAD_PROTOCOL", raising=False)
    keys = set()
    for value in ("0", "1", "2", "3"):
        monkeypatch.setenv("IRONMULE_MOE_LEAD", value)
        if value == "3":
            with pytest.raises(ValueError, match="unbound shallow"):
                ggml_engine.gate_key(str(model), str(model))
            monkeypatch.setenv("IRONMULE_MOE_LEAD_PROTOCOL", mixed_policy.SPLIT)
        assert ggml_engine._lead_trial() == int(value)
        keys.add(ggml_engine.gate_key(str(model), str(model)))
    assert len(keys) == 4
    for field, value in (("SHORT", "3"), ("TRIPLE", "1"), ("LEAD_PROTOCOL", mixed_policy.DEEP)):
        with monkeypatch.context() as patch, pytest.raises(ValueError, match="lead trial"):
            patch.setenv("IRONMULE_MOE_" + field, value)
            ggml_engine._lead_trial()


def _probe_env(monkeypatch):
    bits = (0, 1, 2)
    header = layout_codegen.digest(bits, short_bits=bits)
    monkeypatch.setenv("IRONMULE_MOE_MIXED", mixed_policy.VERSION)
    monkeypatch.setenv("IRONMULE_MOE_LEAD_PROTOCOL", mixed_policy.SPLIT)
    monkeypatch.setenv("IRONMULE_MOE_HEADER", header)
    monkeypatch.setenv("IRONMULE_MOE_SHORT_BITS", "[0,1,2]")
    monkeypatch.setenv("IRONMULE_MOE_LEAD", "3")


def test_staggered_probe_measures_first_split_only_with_unchanged_tokens(worker, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv("IRONMULE_MOE_MIXED", mixed_policy.VERSION)
    monkeypatch.setenv("IRONMULE_MOE_LEAD_PROTOCOL", mixed_policy.SPLIT)
    reference = strategy_probe.probe(tmp_path)
    _probe_env(monkeypatch)
    worker._moe_lead = ggml_engine._lead_trial()
    decode = worker._decode
    short_batches = 0

    def observed(rows):
        nonlocal short_batches
        short_batches += int(17 <= len(rows) <= 128)
        return decode(rows)

    worker._decode = observed
    monkeypatch.setattr(ggml_bridge, "_layout_counter", lambda *args: lambda: worker.compact_rows)
    monkeypatch.setattr(ggml_bridge, "_short_counter", lambda *args: lambda: short_batches * 39)
    candidate = strategy_probe.probe(tmp_path)
    assert candidate["mixed"]["leads"] == [1, 0]
    assert candidate["mixed"]["short_calls"] == [11 * 39, 12 * 39]
    assert candidate["execution"]["short_calls"] == [0] * 8 + [10 * 39] * 2
    assert candidate["mixed"]["split_digests"] == reference["mixed"]["split_digests"]
    assert candidate["digest"] == reference["digest"] and mixed_policy.matches(candidate, reference)
    assert candidate["compact"] == reference["compact"] == 1104 and candidate["fallback"] == 0


@pytest.mark.parametrize("field,value", [
    ("LEAD_PROTOCOL", None), ("LEAD_PROTOCOL", mixed_policy.DEEP), ("SHORT_BITS", None),
    ("SHORT_BITS", "[0,1,3]"), ("SHORT_BITS", "[false,1,2]"), ("HEADER", "f" * 64),
])
def test_shallow_probe_rejects_unbound_mode_or_header(worker, monkeypatch, tmp_path, field, value):  # noqa: F811
    _probe_env(monkeypatch)
    worker._moe_lead = 3
    if value is None:
        monkeypatch.delenv("IRONMULE_MOE_" + field)
    else:
        monkeypatch.setenv("IRONMULE_MOE_" + field, value)
    with pytest.raises(ValueError, match="lead|short MMQ"):
        strategy_probe.probe(tmp_path)


@pytest.mark.parametrize("initial", [2, 4, 5])
def test_http_requires_shallow_fifo_group_and_v3_layout(watch_trial, initial):  # noqa: F811
    data = watch_trial
    for scope in (data["scope"], data["champion"]):
        scope["runtime"]["mixed_lead"] = mixed_policy.SPLIT
    plan = data["scope"]["strategy"]
    plan["lead"] = 3
    assert moe_codegen._plan(plan) == plan
    for period in data["rounds"]:
        arm = _candidate(period)
        result = arm["result"]
        for state in [arm["before"], arm["after"], *(w["worker"] for w in result["copy_waves"] + result["quality_waves"])]:
            state["strategy"] = plan
        first, second = [wave["worker"] for wave in result["quality_waves"]]
        for state, index in ((first, -1), (second, -2), (arm["after"], -2)):
            state["arrivals"]["events"][index].update(depth=initial, streamed=16 - initial)
    verdict = paired_watch.judge(data)
    assert verdict["status"] == ("passed" if initial <= 4 else "invalid"), verdict["reasons"]
    if initial == 5:
        assert verdict["reasons"] == ["impossible mixed lead dispatch"]
    with pytest.raises(ValueError, match="lead admission"):
        layout = {key: value for key, value in plan["layout"].items() if key != "short_bits"}
        layout["sha256"] = layout_codegen.digest(tuple(layout["bits"]))
        moe_codegen._plan(dict(plan, layout=layout))
    for runtime in ({"mixed_lead": mixed_policy.DEEP}, {"mixed_cuda": None}):
        scope = dict(data["scope"], runtime={**data["scope"]["runtime"], **runtime})
        with pytest.raises(ValueError, match="lead|short MMQ"):
            wave_watch.lead_enabled(scope, plan)


@pytest.mark.parametrize("event,eligible", [
    ({"depth": 1, "joined": 0, "streamed": 0}, False),
    ({"depth": 1, "joined": 0, "streamed": 1}, True),
    ({"depth": 3, "joined": 1, "streamed": 1}, True),
    ({"depth": 3, "joined": 1, "drained": 1, "streamed": 0}, False),
])
def test_http_shallow_capacity_counts_joined_and_drained_before_streamed(event, eligible):
    before = {"arrivals": {"groups": 0}}
    after = {"arrivals": {"groups": 1, "events": [event]}}
    lengths = [26, 31, 31, 31, 31][:sum(event.values())]
    if eligible:
        wave_watch._lead_capacity(before, after, lengths, 1, 0, max_initial=4)
    else:
        with pytest.raises(ValueError, match="impossible mixed lead dispatch"):
            wave_watch._lead_capacity(before, after, lengths, 1, 0, max_initial=4)
