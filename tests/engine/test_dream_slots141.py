"""Reject changes that kernel widths or repeatability alone cannot identify."""

from copy import deepcopy

import pytest

from ironmule import ggml_engine as gg
from ironmule._experience_store import encode
from lab.portable_gpu import dream_capture143 as capture
from lab.portable_gpu import dream_host142 as host
from lab.portable_gpu import dream_slots141 as slots


@pytest.fixture
def cold(monkeypatch):
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    e = host.engine()
    prompts, ref = host.fixture([19, 19], [12, 13], 2)
    jobs = [
        gg.Job(ids, r["tokens"])
        for ids, r in zip(prompts, ref["reference"], strict=True)
    ]
    return e, jobs, ref


def test_tail_and_full_prompt_identity(cold):
    e, jobs, ref = cold
    with slots.device.observe_inputs(e) as inputs:
        served, side = slots.observe_run(e, e.run, (jobs,), {}, ref, 2)
    assert jobs == served and [v[0] for v in side["calls"]] == inputs
    assert len(inputs) == 13 and len(slots.check.cov.trace.calls(ref)) == 9
    assert side["calls"][-1][1] == [(1, 30, 1)]
    assert set(side) == {"calls", "host_ns"}
    assert all(
        len(entry) == 2
        and len(entry[0]) == 64
        and all(len(group) == 3 for group in entry[1])
        for entry in side["calls"]
    )
    assert "run" not in vars(e)


@pytest.mark.parametrize(
    "change",
    [
        "swap_prompt",
        "shift_ids",
        "duplicate",
        "position",
        "multi",
        "logits",
        "feedback",
        "oversized",
    ],
)
def test_corrupt_rows_rejected_before_backend(cold, change):
    e, jobs, ref = cold
    if change == "swap_prompt":
        jobs[0].ids, jobs[1].ids = jobs[1].ids, jobs[0].ids
    original = e._decode_once

    def changed(rows, **kwargs):
        rows = [list(r) for r in rows]
        if len(rows) > 2:
            if change == "shift_ids":
                for r in rows:
                    r[2] += 1
            if change == "duplicate":
                rows[-1][2] = 0
            if change == "position":
                rows[-1][1] -= 1
            if change == "logits":
                rows[-1][3] = False
        elif change == "feedback":
            rows[0][0] += 1
        return original(rows, **kwargs)

    e._decode_once = changed

    def run():
        entry = e._decode_batch

        def damaged(b, outs, **kwargs):
            if change == "multi":
                b.n_seq_id[0] = 2
            if change == "oversized":
                b.n_tokens = 99999
            return entry(b, outs, **kwargs)

        with slots.install(e, "_decode_batch", damaged):
            return e.run(jobs)

    with pytest.raises(
        ValueError, match="changed|feedback mismatch|unexpected batch size"
    ):
        slots.observe_run(e, run, (), {}, ref, 2)
    assert "_decode_batch" not in vars(e)
    assert len(e.boundary) == {"swap_prompt": 13, "feedback": 1}.get(change, 0)


@pytest.mark.parametrize(
    "change", ["batch", "outputs", "count", "fallback", "token", "raise", "unclosed"]
)
def test_native_failures_restore_the_observer(cold, change):
    e, jobs, ref = cold
    real = e._decode_batch

    def fail(b, outputs, **kwargs):
        picks = real(b, outputs, **kwargs)
        if change == "batch":
            b.token[1] += 1
        if change == "outputs":
            outputs.reverse()
        if change == "count":
            e.compact_rows += 1
        if change == "fallback":
            e.full_fallback_rows += 1
        if change == "token":
            picks[0] += 1
        if change == "raise":
            raise RuntimeError("interrupted")
        return picks

    e._decode_batch = fail

    def run():
        served = e.run(jobs)
        if change == "unclosed":
            e._free.pop()
        return served

    with pytest.raises(
        (ValueError, RuntimeError),
        match="native input|logit rows|interrupted|output identity|idle cold",
    ):
        slots.observe_run(e, run, (), {}, ref, 2)
    assert e._decode_batch is fail


def test_ambiguous_retry_and_dirty_start_cannot_collect(cold):
    e, jobs, ref = cold
    for key, value in (
        ("pool", object()),
        ("_free", [0]),
        ("_kept", {0: [1]}),
        ("prefix_reuse", True),
    ):
        with slots.install(e, key, value), pytest.raises(ValueError, match="idle cold"):
            slots.observe_run(e, e.run, (jobs,), {}, ref, 2)
    assert not e.boundary


def test_all_host_rows_and_nesting_are_required(cold):
    e, jobs, ref = cold
    ticks = iter(range(100, 999, 10))
    _, proof = slots.observe_run(
        e, e.run, (jobs,), {}, ref, 2, clock=lambda: next(ticks)
    )
    proof["control_ns"] = [[i, i + 1] for i in range(1, 27, 2)]
    record = {
        "inputs": [r[0] for r in proof["calls"]],
        "wall": [["x", t + 1, t + 2, t + 3, t + 4] for t, _ in proof["host_ns"][:9]],
    }

    def check(side):
        capture.validate(ref, "44021-copy2", record, side)

    check(proof)
    for edit in (
        lambda s: s["calls"].pop(),
        lambda s: s["calls"][-1][1].clear(),
        lambda s: s["control_ns"].pop(),
        lambda s: s["host_ns"].reverse(),
        lambda s: s["host_ns"][0].__setitem__(0, 102),
        lambda s: s.update(extra="unbound"),
    ):
        bad = deepcopy(proof)
        edit(bad)
        with pytest.raises(ValueError):
            check(bad)


def test_seal_binds_side_and_requires_external_actor(monkeypatch):
    monkeypatch.setattr(capture.check, "receipt", lambda *a: "base")

    def pin(raw):
        return capture.receipt(None, None, 0, None, None, None, raw)

    assert pin(encode([1, 2])) != pin(encode([2, 1]))
    with pytest.raises(ValueError):
        pin(b"")
    with pytest.raises(ValueError, match="supervisor"):
        capture.Capture(None, None, None, None, None, None)


def test_interrupted_series_is_single_use(cold):
    e, _, ref = cold
    witness = capture.Capture.__new__(capture.Capture)
    witness.used = witness.failed = False
    witness.pending = witness.current = witness.control = None
    witness.slot_pins = []
    witness.label = "44021-copy2"

    def interrupt():
        raise RuntimeError("worker died")

    with pytest.raises(RuntimeError, match="worker died"):
        witness._once(e, interrupt, ref, None)
    assert witness.failed and "run" not in vars(e) and "_decode_batch" not in vars(e)
    with pytest.raises(ValueError, match="closed"):
        witness._once(e, interrupt, ref, None)


def test_prior_acknowledgement_does_not_seal_new_sidecar(monkeypatch, cold):
    # Exercise only the host supervisor adapter. The older collector is
    # tested separately on complete exports including the synthetic fault.
    e, jobs, ref = cold
    _, control = slots.observe_run(e, e.run, (jobs,), {}, ref, 2)
    ticks = iter(range(control["host_ns"][-1][1] + 1, 2**62, 10))
    prompts = [j.ids for j in jobs]
    later = [
        gg.Job(ids, r["tokens"])
        for ids, r in zip(prompts, ref["reference"], strict=True)
    ]
    _, current = slots.observe_run(
        e, e.run, (later,), {}, ref, 2, clock=lambda: next(ticks)
    )

    def boundary(self, scope, label, reference, catalog, report, retain):
        self.ref = ref
        self.adapter = retain

    monkeypatch.setattr(capture.check.Capture, "__init__", boundary)
    monkeypatch.setattr(capture.check, "receipt", lambda *a: "base")
    cap = capture.Capture({}, "44021-copy2", None, None, None, lambda *a: "base")
    cap.control, cap.current = control, current
    record = encode(
        {
            "inputs": [d for d, _ in current["calls"]],
            "wall": [
                ["x", t + 1, t + 2, t + 3, t + 4] for t, _ in current["host_ns"][:9]
            ],
        }
    )
    with pytest.raises(ValueError, match="unsealed host receipt"):
        cap.adapter(0, "A", b"data", record, b"")
    assert not cap.slot_pins
