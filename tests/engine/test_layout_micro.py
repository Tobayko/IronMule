"""Counter evidence for the instrumented SM86 MMQ worker."""
import struct

import pytest

from lab.portable_gpu import layout_lab as lab


def _readings():
    # New process, one direct launch, capture (no execution), eight warmups
    # and 41 timed replays. Counts are cumulative across all three cases.
    return [[0, 1, 1, 9, 50], [50, 51, 51, 59, 100], [100, 101, 101, 109, 150]]


def test_count_frame_retains_the_original_measurement_and_rejects_fallbacks():
    raw = b"measurement" + b"".join(struct.pack("<5q", *values) for values in _readings())
    assert lab._extract_counts(raw) == (b"measurement", _readings())
    for bad in (raw[-119:], raw[:-1], raw + b"extra"):
        with pytest.raises(ValueError):
            lab._extract_counts(bad)
    for case in range(3):
        for step in range(5):
            counts = _readings()
            counts[case][step] += 1
            with pytest.raises(ValueError, match="execution counters"):
                lab._check_counts({"layout_counts": counts}, True)
    counts = _readings()
    counts[0][1] = True
    with pytest.raises(ValueError, match="execution counters"):
        lab._check_counts({"layout_counts": counts}, True)


def test_replay_binds_counters_to_instrumented_device_arm_only():
    arm = {"layout_counts": _readings()}
    lab._check_counts(arm, True)
    lab._check_counts({}, False)
    with pytest.raises(ValueError, match="unexpected"):
        lab._check_counts(arm, False)
    with pytest.raises(ValueError, match="inconsistent"):
        lab._check_counts({}, True)


def test_counter_instrumentation_requires_exact_pinned_worker_and_preserves_event_scope():
    stock = lab.WORKER.read_bytes()
    with pytest.raises(ValueError, match="worker source"):
        lab._instrument(stock + b"\n")
    instrumented = lab._instrument(stock)
    assert instrumented.count(b"ironmule_layout_calls()") == 5
    for start, stop in ((b"cudaStreamBeginCapture(", b"cudaStreamEndCapture("),
                        (b"cudaEventRecord(start", b"cudaEventElapsedTime(")):
        original = stock[stock.index(start):stock.index(stop)]
        assert original == instrumented[instrumented.index(start):instrumented.index(stop)]
    assert lab.WORKER.read_bytes() == stock


def test_service_workers_share_graph_context_and_release_math(tmp_path, monkeypatch):
    workers = lab._service_workers()
    for worker in workers.values():
        assert b'#include "ggml-cuda/graph.cuh"' in worker
        assert b"struct ggml_cuda_stream_context {};" not in worker
    assert b"ironmule_layout_calls" not in workers["stock"]
    assert workers["candidate"].count(b"ironmule_layout_calls()") == 5
    commands = []

    def run(command, root, **kwargs):
        if "--version" in command:
            return b"release 12.8, V12.8.93"
        commands.append(command[1:-3])
        (root/command[-1]).write_bytes((root/lab.WORKER.name).read_bytes())

    monkeypatch.setattr(lab.shutil, "which", lambda _: "/compiler")
    monkeypatch.setattr(lab, "_run", run)
    lab._build(tmp_path, {lab.TARGET: b"stock"}, b"generated", workers, instrumented=True)
    assert commands == [list(lab.SERVICE_FLAGS)]*2
    assert set(commands[0]) >= {"-use_fast_math", "-DNDEBUG", "-extended-lambda", "-DGGML_CUDA_USE_GRAPHS"}
