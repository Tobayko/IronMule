"""Refuse incomplete SM86 paths and shared build-mode receipts."""

import pytest

from lab.portable_gpu import dream_ds233_memory as memory


def mock_ptx(fast):
    body = (
        b"shfl.sync.bfly.b32 " * 6
        + b"cvt.rn.f16.f32 " * 2
        + (b"div.approx.ftz.f32 " if fast else b"div.rn.f32 ") * 2
    )
    return b".target sm_86\n" + b"".join(
        b".visible .entry " + name.encode() + b"()\n" + body + b"\n"
        for name in memory.emitter.ENTRIES
    )


def test_different_modes_grant_no_transfer():
    a, b = mock_ptx(False), mock_ptx(True)
    result = memory.compare_builds(a, b)
    assert result["gpu_numerics"] is None and not result["transfer_allowed"]
    for first, second in ((a, a), (b, b), (b, a)):
        with pytest.raises(ValueError, match="contrast"):
            memory.compare_builds(first, second)


def test_one_missing_lane_exchange_or_entry_blocks_proof():
    a = mock_ptx(False)
    for token in (b"shfl.sync.bfly.b32", b"cvt.rn.f16.f32", b"im_indexed", b"sm_86"):
        with pytest.raises(ValueError):
            memory.mode(a.replace(token, b"x", 1))
