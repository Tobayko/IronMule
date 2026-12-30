"""The route is chosen before capture. Invalid transport must fail closed."""

import ctypes
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_witness250 as emitter
from lab.portable_gpu import dream_witness251 as cut
from lab.portable_gpu import dream_witness252 as audit

KEY = sha(b"independent recorder")
TARGET = cut.Route(1, 13, 2)


def test_same_shape_different_selection_must_never_share_a_nonce():
    scope = cut.old.frame.Scope(KEY, sha(b"device"), sha(b"build"), (0, 1, 7, 11, 7))
    stamps = {
        cut.bind(scope, r, n).challenge
        for r, n in (
            (TARGET, 110),
            (TARGET, 109),
            (replace(TARGET, layer=2), 110),
            (replace(TARGET, row=14), 110),
            (replace(TARGET, rank=3), 110),
        )
    }
    assert len(stamps) == 5 and KEY not in stamps
    for bad in (
        cut.Route(True, 0, 0),
        cut.Route(4, 0, 0),
        cut.Route(1, 110, 0),
        cut.Route(0, 0, 8),
    ):
        with pytest.raises(ValueError, match="route"):
            cut.bind(scope, bad, 110)
    with pytest.raises(ValueError, match="J8"):
        cut.extent(298, 16, 2)
    assert (
        cut.extent(110, 8, 2)
        == cut.old.geometry(110, 8, 2) + 78 * cut.old.dual.words(110, 8) * 4 + 1956864
    )


def test_reject_instrumentation_that_has_drifted_before_build():
    header = emitter.HEADER.read_bytes()
    assert sha(header) == emitter.PIN
    with pytest.raises(ValueError, match="changed witness"):
        emitter.generate(b"", b"", header + b" ")
    with pytest.raises(ValueError, match="changed producer"):
        emitter.generate(b"", b"", header)


def test_quantizer_must_check_sum_separately_from_byte_and_scale():
    x = np.arange(-256, 256, dtype="<f4").reshape(1, -1) / np.float32(32)
    ds = cut.oracle.quantize(x)[2][0]
    _, report = cut._quant(x, ds)
    assert len(set(report)) == 3
    for i, reason in ((0, "DS4 scale"), (14, "DS4 sum"), (143, "signed Q8")):
        bad = ds.copy()
        bad[-1, i] ^= 1
        with pytest.raises(ValueError, match=reason):
            cut._quant(x, bad)


def test_completion_is_checked_even_if_payload_is_all_sentinel_bytes():
    v = np.full(cut.WORDS[1], 0xFFFFFFFF, dtype="<u4")
    v[:16] = [
        0x494D00FA,
        1,
        3,
        110,
        1,
        13,
        2,
        205,
        627,
        512,
        2048,
        4,
        len(v),
        180224,
        8,
        106,
    ]
    v[16:24] = np.frombuffer(bytes.fromhex(KEY), "<u4")
    v[-4096:] = np.arange(4096, dtype="<u4") + 0x5A030000
    v[-127] = 0xFFFFFFFF
    with pytest.raises(ValueError, match="missing writer"):
        cut._read(v.tobytes(), KEY, TARGET, 110, True, 205, 627)
    v[-127] = 0x5A030000 + 4096 - 127
    with pytest.raises(ValueError, match="invalid endpoint"):
        cut._read(v.tobytes(), KEY, TARGET, 110, True, 205, 627)


def test_extended_buffer_is_wiped_on_failed_close_and_no_export():
    seen = []

    def begin(*args):
        seen.append(args)
        return 1

    def end(buf, length):
        assert length * 4 == ctypes.sizeof(buf)
        buf[-1] = b"x"
        seen.append(buf)
        return 0

    adapter = audit._Adapter(
        SimpleNamespace(ironmule250_begin=begin, ironmule250_end=end),
        (110, 8, 2),
        TARGET,
    )
    size = cut.extent(110, 8, 2) - cut.EXTRA
    assert adapter.ironmule206_begin(110, 8, 2, b"k" * 32) == 1
    assert seen[0][:6] == (110, 8, 2, 1, 13, 2)
    output = ctypes.create_string_buffer(size)
    with pytest.raises(ValueError, match="device close"):
        adapter.ironmule206_end(output, size // 4)
    assert not any(seen[-1].raw) and not any(output.raw) and not adapter.pages


def test_never_log_the_raw_payload_or_promote_a_truncated_pass():
    trace = cut.old.Capture("B", (1, 2, 3, 4), b"events", b"maps", b"private logits")
    item = audit.PrivatePass(trace, b"private operands")
    assert "private" not in repr(item)
    with pytest.raises(ValueError, match="incomplete witness"):
        cut.inspect(item.pages, 110, 8, 2, KEY, TARGET, b"")
    with pytest.raises(ValueError, match="unbound pages"):
        cut.private_pages(
            bytes(cut.EXTRA), KEY, TARGET, 110, bytes(range(8)) * 110, bytes(98304)
        )
