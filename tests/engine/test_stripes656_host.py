"""Only admit exact affine copies, including the inverse and opaque header."""

from dataclasses import replace

import numpy as np
import pytest

from ironmule import expert_stripe_program as program
from lab.portable_gpu import dream_stripes656_host as host


def choices():
    return program.panel(tuple(s for s in host.layout.candidates() if s.rows >= 8))


def test_infer_prove_and_falsify_each_affine_axis():
    shape = host.layout.Stripe(8, 4, True)
    _, moves, proof = program.program(shape)
    assert proof == program.validate(shape, moves)
    attempts = 0
    for part in range(2):
        for key in ("left", "right"):
            address = getattr(moves[part], key)
            for i in range(4):
                shape_copy = list(address.coefficients)
                shape_copy[i] += 16
                altered = replace(address, coefficients=tuple(shape_copy))
                operations = list(moves)
                operations[part] = replace(moves[part], **{key: altered})
                with pytest.raises(ValueError):
                    program.validate(shape, tuple(operations))
                attempts += 1
    assert attempts == 16
    with pytest.raises(ValueError):
        program.validate(host.layout.Stripe(8, 4, False), moves)
    with pytest.raises(ValueError):
        program.validate(shape, moves[::-1])


def test_opaque_bytes_never_change_number_or_plane():
    raw = host.synthetic()
    assert len(raw) == host.SIZE
    data = np.frombuffer(raw, "<u4").reshape(-1, 4)
    assert np.array_equal(data[:, 0], np.arange(len(data)))
    assert np.array_equal(~data[:, 0], data[:, 1])
    selected = choices()
    layouts = set()
    for shape in selected:
        wire = host.wrap(shape, True, raw)
        fields = host.FORMAT.unpack(wire[:128])
        assert fields == (
            host.MAGIC,
            1,
            12,
            512,
            8,
            9,
            16,
            shape.identity().encode("ascii"),
        )
        # Verify inverse by the destination offsets rather than reapplying a permutation.
        converted = host.independent(shape, raw)
        layouts.add(host.sha(converted))
        rows = np.frombuffer(converted, "V16").reshape(12, -1)
        ix = np.fromiter(map(shape.forward, range(36864)), dtype=int)
        assert rows[:, ix].tobytes() == raw
    assert len(layouts) == 8
    for invalid in (b"", raw[:-1], raw + b"\0", raw * 2):
        with pytest.raises(ValueError):
            host.wrap(selected[0], True, invalid)
    with pytest.raises(ValueError):
        program.render(selected[0], 1)
    with pytest.raises(ValueError):
        host.emit(selected[:-1] + selected[:1])
