"""Protect the distinction between overlapping worker scopes and CPU time."""

from itertools import combinations, product

import pytest

from lab.portable_gpu import dream_mapper159 as mapper
from lab.portable_gpu import dream_worker160 as worker


def test_wall_partition_matches_all_concurrent_disjoint_and_nested_microsteps():
    times = list(combinations(range(6), 2))
    names = ["neither", "only0", "only1", "both"]
    for a, b in product(times, repeat=2):
        expected = dict.fromkeys(names, 0)
        for t in range(min(*a, *b), max(*a, *b)):
            expected[names[int(t in range(*a)) + 2 * int(t in range(*b))]] += 1
        assert worker.partition(a, b) == expected
    with pytest.raises(ValueError):
        worker.partition([2, 2], [0, 1])


def test_simultaneous_wall_windows_cannot_establish_simultaneous_work():
    def read(cpu):
        return worker.decode(
            [0, 2, 1, 1, 1, 1, 1, -1], [99, cpu + 2, 100, 2, 3, 1, 1, -1]
        )

    assert read(20)["queued_ns"] is None
    assert worker.interval([read(40), read(45)])["cpu_overlap_if_exact_ns"] == [0, 40]
    assert worker.interval([read(99), read(90)])["cpu_overlap_if_exact_ns"] == [89, 90]
    assert worker.interval([read(101), read(30)])["cpu_overlap_if_exact_ns"] is None


def test_non_monotonic_worker_observations_are_refused():
    start = [1, 4, 3, 9, 7, 8, 2, 10]
    end = [8, 6, 9, 10, 7, 8, 2, 100]
    for k in range(8):
        changed = end.copy()
        changed[k] = start[k] - 1
        with pytest.raises(ValueError):
            worker.decode(start, changed)
    with pytest.raises(ValueError):
        worker.calibration(b"0 1")


def test_unknown_runnable_channel_never_counts_as_positive():
    def fixture(queued):
        rows = []
        for k in range(4):
            for i in range(2):
                start = k * 100000000
                cpu = 0 if k == 0 or (k, i) == (2, 1) else worker.TARGET
                stop = start + (1 if not k else (2 if k == 3 else 1) * worker.TARGET)
                row = [
                    k,
                    i,
                    i if k != 3 else 0,
                    0,
                    start,
                    0,
                    start,
                    0,
                    0,
                    0,
                    0,
                    0,
                    stop,
                    cpu,
                    stop,
                    1,
                    1,
                    0,
                    0,
                    queued if k == 3 else 0,
                ]
                rows.append(" ".join(map(str, row)))
        return "\n".join(rows).encode()

    for queued in (-1, 0, worker.TARGET // 4, worker.TARGET):
        data = fixture(queued)
        result = worker.calibration(data)
        assert result["runnable_channel_supported"] == (queued == worker.TARGET)
        assert result["both_compute_supported"] and result["sleep_detected"]
        assert result["performance_gain"] is result["service_transfer"] is None
        with pytest.raises(ValueError):
            worker.calibration(data.replace(b"3 1 0 ", b"3 1 1 "))


def test_compilation_is_closed_to_unbound_sources_and_schedules(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("worker started")

    monkeypatch.setattr(mapper.box, "run", forbidden)
    for src, schedule in ((b"", b""), (b"main", b"data")):
        with pytest.raises(ValueError, match="unaudited"):
            mapper._isolated(src, schedule)
    with pytest.raises(ValueError, match="unverified"):
        worker.recheck({"stock115.json": b""})
