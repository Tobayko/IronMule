"""Questions that could invalidate a device screen before the first billable step."""

import ctypes
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lab.portable_gpu import dream_chain248 as oracle
from lab.portable_gpu import dream_device284 as d
from lab.portable_gpu import dream_device284_vectors as v
from lab.portable_gpu import dream_device285 as driver
from lab.portable_gpu import dream_device285_work as work
from lab.portable_gpu import dream_device286 as review
from lab.portable_gpu import dream_mma234 as reference


def test_typed_launch_keeps_64_bit_pointers_and_12_byte_uint3_separate():
    ptrs = tuple((1 << 46) + i * 4096 for i in range(6))
    for n in range(2, 257):
        table = d.args("routed", n, ptrs)
        held, params = driver.pack_args(table)
        assert len(held) == len(params) == 29
        assert (
            tuple(ctypes.c_uint64.from_address(addr).value for addr in params[:6])
            == ptrs
        )
        assert table[13:18] == [(4, x) for x in (512, 8 * n, 8, 8 * n, 512)]
        assert [x for x, v in enumerate(held) if ctypes.sizeof(v) == 12] == [
            12,
            18,
            19,
            23,
            24,
            28,
        ]
        a, b, div = struct.unpack("<III", ctypes.string_at(params[28], 12))
        assert div == n + 256
        for num in (0, 1, 7, 8, div - 1, div, div + 1, 2048, 0xFFFFFFFF):
            assert (num + ((num * a) >> 32)) >> b == num // div
        assert all(
            d.args(arm, n, ptrs) == table[:6] + [(4, n * 8), (4, 2), (4, 0)]
            for arm in d.ARMS[1:]
        )
    for arg in ((4, 1 << 32), (8, -1), (8, True), (12, (1, 0)), (12, (1, 1, -1))):
        with pytest.raises(ValueError):
            driver.pack_args([arg])
    for addresses in ((64,) * 6, (*ptrs[:5], 33), (*ptrs[:5], 1 << 64)):
        with pytest.raises(ValueError):
            d.args("packed", 2, addresses)


def test_scatter_and_ds4_are_independent_of_upstream_implementation():
    # Compare every compact column, including answers consumed only by stock.
    for i in range(8, 16):
        data, summary, ids, table, dst = v.panel(i, None)
        _, (_, gold, positions, _) = reference.mapping(ids)
        assert table == gold and dst == positions
        assert summary["tiles"] == sum(hi > lo for _, lo, hi, _ in gold)
        raw = list(v.signed(i))
        values = np.frombuffer(b"".join(y for _, y in raw), "i1").reshape(-1, 32)
        scale = np.array([x for x, _ in raw], "<f4")
        q = oracle.quantize((values * scale[:, None]).reshape(-1, 2048))
        actual = q[2].transpose(1, 0, 2)[:, np.array(positions) // 8, :].tobytes()
        assert actual + bytes(8 * 144) == data[0]
        assert np.array(positions + [0] * 8, dtype="<i4").tobytes() == data[1]
        assert np.array(gold, dtype="<i4").tobytes() == data[2]
        with pytest.raises(ValueError):
            v.scatter(ids[:1] + ids[:1] + ids[2:])
    with pytest.raises(ValueError):
        v.ranks(8, [0] * 256)
    with pytest.raises(ValueError):
        v.ranks(1, [53] + [0] * 255)


def test_shape_holdouts_do_not_disappear_and_one_bad_extreme_vetoes():
    for i in range(len(d.LENGTHS)):
        blocks = list(d.blocks(i))
        assert len(blocks) == 110
        for r in range(11):
            assert {(arm, order) for rr, arm, order in blocks if rr == r} == {
                (arm, order) for arm in d.ARMS[1:] for order in d.ORDERS
            }
    assert review.TIMED == 5280 and review.LAUNCHES == 42368
    fast = [80] * 10 + [101]
    slow = [100] * 11
    a = review.comparison(fast, slow)
    assert (
        a["faster_pairs"] == 10
        and a["candidate_ns"] == [80, 101, 101]
        and not a["pass"]
    )
    assert review.comparison(fast[:-1] + [100], slow)["pass"]
    assert not review.comparison(slow, slow)["pass"]
    with pytest.raises(ValueError):
        review.comparison(fast[:-1], slow[:-1])
    with pytest.raises(ValueError):
        review.strict(b'{"windows":1,"windows":1}\n')


def test_poison_or_single_bit_flip_is_an_error_not_an_outlier():
    for buf in (
        struct.pack("<2f", 0, float("inf")),
        struct.pack("<If", 0x7FC0BEEF, 2),
        struct.pack("<2f", -0.0, 0.0),
    ):
        with pytest.raises(ValueError):
            work.finite(buf, 8)
    record = {}
    with pytest.raises(ValueError, match="bit mismatch"):
        work.compare(record, struct.pack("<2f", 1, -0.0), struct.pack("<2f", 1, 0.0))
    assert record["fault"]["words"] == 1 and record["fault"]["first"] == 1


@pytest.mark.skipif(
    sys.platform != "linux"
    or os.uname().machine != "x86_64"
    or os.getuid() == 0
    or os.getgroups(),
    reason="unprivileged Linux x86_64 worker only",
)
def test_worker_filter_rejects_file_socket_and_process_syscalls():
    # Run in a separate process. The second seccomp filter cannot be removed.
    root = Path(__file__).resolve().parents[2]
    command = """import sys
sys.path.insert(0,sys.argv[1])
from lab.portable_gpu import dream_device285_isolate as jail
print(jail.start()['start'],jail.seal(),flush=True)
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", command, str(root)],
        env={
            "PATH": "/usr/bin:/bin",
            "LC_ALL": "C.UTF-8",
            "CUDA_CACHE_DISABLE": "1",
            "CUDA_MODULE_LOADING": "EAGER",
        },
        capture_output=True,
        timeout=10,
        check=True,
    )
    assert (
        proc.stdout == (review.FIRST + " " + review.FINAL + "\n").encode()
        and not proc.stderr
    )
