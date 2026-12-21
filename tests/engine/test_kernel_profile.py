"""Offline checks for attribution and coverage of the direct GGML CUPTI probe."""
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from lab.portable_gpu import kernel_profile as profile
from lab.portable_gpu import paired_35b


def _span(index, start, duration=10):
    return {"cat": "user_annotation", "ph": "X", "name": profile.MARK + str(index), "ts": start, "dur": duration}


def _kernel(start, duration=1, *, grid=405, device=0):
    return {"cat": "kernel", "ph": "X", "name": "mul_mat_q", "ts": start, "dur": duration,
            "args": {"grid": [grid, 8, 1], "block": [32, 4, 1], "device": device,
                     "stream": 17, "correlation": 999}, "tid": 91}


def test_only_device_kernels_count_and_identical_symbols_retain_grid_and_launch_count():
    # The host launch, GPU annotation, memcpy and flow records can cover the same time as the kernel.
    extra = [dict(_kernel(12), cat=kind) for kind in ("cuda_runtime", "gpu_user_annotation", "gpu_memcpy", "cpu_op")]
    events = [*extra, dict(_kernel(12), ph="s"), _kernel(20, grid=16), _span(1, 20),
              _kernel(18, 2), _kernel(12.125, 1.25), _span(0, 10)]
    prefill = {"prompt": 298, "decode": 0, "logits": 2}
    decode = {"prompt": 0, "decode": 2, "logits": 2}
    assert profile.extract(events, [prefill, decode]) == {
        "outside": {"count": 0, "duration_ns": 0},
        "symbols": [("mul_mat_q", (405, 8, 1), (32, 4, 1)), ("mul_mat_q", (16, 8, 1), (32, 4, 1))],
        "batches": [dict(prefill, span_ns=10000, events=[[2125, 1250, 0], [8000, 2000, 0]]),
                    dict(decode, span_ns=10000, events=[[0, 1000, 1]])],
    }


def test_whole_events_outside_the_markers_are_accounted_separately():
    events = [_span(0, 10), _span(1, 25), _kernel(11), _kernel(27),
              _kernel(9, grid=1), _kernel(20, 5, grid=2), _kernel(35, 3, grid=3)]
    capture = profile.extract(events, [{}, {}])
    assert capture["outside"] == {"count": 3, "duration_ns": 9000}
    assert capture["symbols"] == [("mul_mat_q", (405, 8, 1), (32, 4, 1))]
    assert [b["events"] for b in capture["batches"]] == [[[1000, 1000, 0]], [[2000, 1000, 0]]]


@pytest.mark.parametrize(("events", "count", "reason"), [
    ([_kernel(12)], 1, "interval"),
    ([_span(1, 10), _kernel(12)], 1, "interval"),
    ([_span(0, 10), _span(0, 10), _kernel(12)], 1, "duplicate"),
    ([_span(0, 10), _span(1, 19), _kernel(12), _kernel(22)], 2, "overlapping"),
    ([_span(0, 10), _span(1, 20), _kernel(12)], 2, "missing CUPTI"),
    ([_span(0, 10), _kernel(12, device=1)], 1, "device"),
    ([_span(0, 10), _kernel(12, device=False)], 1, "device"),
    ([_span(0, 10), _kernel(19, 2)], 1, "outside"),
    ([_span(0, 10), _kernel(9, 2)], 1, "crosses"),
    ([_span(0, 10), _kernel(12, 0)], 1, "empty CUDA"),
    ([_span(0, 10), _kernel(12, float("nan"))], 1, "time"),
    ([_span(0, 10), _kernel(True)], 1, "time"),
])
def test_unattributable_trace_is_rejected(events, count, reason):
    with pytest.raises(ValueError, match=reason):
        profile.extract(events, [{} for _ in range(count)])


def _step(engine, decode, prompt, outputs):
    batch = SimpleNamespace(n_tokens=decode + prompt)
    assert engine._decode_batch(batch, range(outputs), evict=False) == outputs
    engine.observer(decode, prompt, 123, 0.003)


def test_native_observer_marks_mixed_rows_and_stops_once_but_tracks_full_output():
    timeline = []

    def native(batch, outputs, *, evict):
        assert not evict
        timeline.append("native")
        return len(outputs)

    @contextmanager
    def mark(name):
        timeline.append(name)
        yield
        timeline.append("end")

    def sync():
        timeline.append("sync")

    engine = SimpleNamespace(observer=None, _decode_batch=native)
    with profile.observe(engine, sync, mark, lambda: timeline.append("stop")) as (marked, full):
        _step(engine, 0, 298, 2)
        _step(engine, 2, 27, 3)
        for _ in range(10):
            _step(engine, 3, 0, 3)
    assert engine.observer is None and engine._decode_batch is native
    assert marked == [{"prompt": 298, "decode": 0, "logits": 2}, {"prompt": 27, "decode": 2, "logits": 3},
                      *[{"prompt": 0, "decode": 3, "logits": 3}] * 8]
    assert full == [*marked, marked[-1], marked[-1]]
    assert timeline == [*[v for i in range(10) for v in ("sync", profile.MARK + str(i), "native", "sync", "end")],
                        "stop", "native", "native"]


@pytest.mark.parametrize("failure", ["mismatch", "missing", "no_decode", "late_prompt", "native_error"])
def test_failed_capture_always_restores_native_method(failure):
    def native(batch, outputs, **_):
        if failure == "native_error":
            raise RuntimeError("native failure")
        return len(outputs)

    engine = SimpleNamespace(observer=None, _decode_batch=native)
    with pytest.raises(RuntimeError if failure == "native_error" else ValueError), profile.observe(
            engine, lambda: None, nullcontext, lambda: None):
        _step(engine, 0, 26, 1)
        if failure == "late_prompt":
            for _ in range(profile.DECODE_STEPS):
                _step(engine, 1, 0, 1)
            _step(engine, 0, 26, 1)
        elif failure in ("mismatch", "missing"):
            engine._decode_batch(SimpleNamespace(n_tokens=2), [0, 1])
            if failure == "mismatch":
                engine.observer(1, 0, 0, 0.01)
    assert engine.observer is None and engine._decode_batch is native


def test_observer_never_replaces_an_active_listener():
    engine = SimpleNamespace(observer=object(), _decode_batch=object())
    original = vars(engine).copy()
    with pytest.raises(ValueError, match="idle"), profile.observe(engine, None, None, None):
        pytest.fail("active engine accepted")
    assert vars(engine) == original


@pytest.mark.parametrize("seed", paired_35b.SEEDS)
def test_panel_keeps_the_same_real_tasks_and_order_across_staggered_arrivals(seed):
    copies, mixed = paired_35b._workload(seed)
    assert profile.panel(seed) == {
        "copy2": (copies[0], None), "copy4": (copies[2], None), "mixed16": (mixed[0], None),
        "2+14": (mixed[0], 2), "7+9": (mixed[0], 7), "tail2": (mixed[1], None),
    }
    with pytest.raises(ValueError, match="foreign"):
        profile.panel(seed + 1)
