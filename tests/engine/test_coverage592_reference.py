"""Verify rank, model-bank order and fused extent with exactly representable data."""

import numpy as np
import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_coverage592_reference as reference


def test_distinct_rows_ranks_layers_and_graphs():
    def planes(expert):
        q = np.empty((2, 512, 8, 36), dtype="<u4")
        q[:, :, :, 0] = 0x3C003C00
        q[:, :, :, 1:3] = 0x01010101
        q[:, :, :, 3] = 0x11111111
        # The two banks encode different multiples for every row stripe.
        values = np.arange(1024, dtype="<u4")[:, None]
        high = 2 + (values * 3 + expert + values // 512 * 4) % 14
        q[:, :, :, 4:] = (high * np.uint32(0x11111111)).reshape(2, 512, 1, 1)
        return tuple(v.tobytes() for v in q)

    truth = []
    batch = []
    for offset, values in enumerate(([127, -254], [254, 0, -127])):
        ids = bytearray()
        for row, v in enumerate(values):
            for rank in range(8):
                expert = (row + rank * 5 + offset) % 9
                ids.append(expert)
                truth.append(
                    [
                        2048 * v * (1 + (3 * j + expert + 4 * (j >= 512)) % 14)
                        for j in range(1024)
                    ]
                )
        batch.append(
            (
                bytes(ids),
                np.repeat(np.array(values, dtype="<f4")[:, None], 2048, axis=1),
            )
        )
    result, doc = reference.project(batch, planes)
    expected = np.array(truth, dtype="<f4")
    assert result.tobytes() == expected.tobytes()
    assert doc["direct"] == sha(expected.tobytes())
    assert doc["experts"] == 9 and doc["assignments"] == 40
    assert [r["output"] for r in doc["inputs"]] == [
        sha(expected[:16].tobytes()),
        sha(expected[16:].tobytes()),
    ]
    assert doc["split_fused_different"] == {"gate": 0, "up": 0}


def test_incomplete_or_unbound_operands_refused():
    x = np.zeros((2, 2048), dtype="<f4")
    routes = bytes(range(8)) * 2
    for ids, data in ((routes, x[:-1]), (bytes(16), x), (routes, x.astype("<f8"))):
        with pytest.raises(ValueError):
            reference.project(
                [(ids, data)], lambda _: pytest.fail("accepted invalid input")
            )
    with pytest.raises(ValueError, match="short expert"):
        reference.project([(routes, x)], lambda _: (bytes(reference.direct.SLAB), b""))
