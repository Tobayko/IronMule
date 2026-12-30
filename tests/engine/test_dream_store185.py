"""Reject plausible but incorrect writer ownership, including perfect coverage."""

import numpy as np
import pytest

from lab.portable_gpu import dream_store185 as code
from lab.portable_gpu import dream_store186 as plan
from lab.portable_gpu import dream_store187 as study
from lab.portable_gpu import dream_vectors182 as vectors


def test_wrong_mma_revision_cannot_be_built():
    assert code.sha(code.HEADER.read_bytes()) == code.PIN
    with pytest.raises(ValueError, match="changed writeback"):
        code.generate(
            dict.fromkeys(code.PINS, b"other"), code.HEADER.read_bytes(), host=True
        )


def test_partial_groups_and_empty_overflow_slots():
    picks = plan.extra()
    t, dst = vectors.arrays(picks, 16)
    owners, pair, short = plan.bind(picks, 16, t, dst)
    assert {0, 1, 7, 8, 9, 15, 16} <= set(t[:, 2] - t[:, 1])
    assert pair != short or t[pair, 2] - t[pair, 1] >= 2
    assert len(set(map(tuple, owners))) == len(picks)
    assert owners[:, 1].max() == 15


@pytest.mark.parametrize("kind", ["same_expert_swap", "overrun", "outside", "rank"])
def test_scatter_must_agree_with_original_occurrences(kind):
    picks = plan.extra()
    t, dst = vectors.arrays(picks, 16)
    _, pair, short = plan.bind(picks, 16, t, dst)
    lo = t[pair, 1]
    if kind == "same_expert_swap":
        assert picks[dst[lo]] == picks[dst[lo + 1]]
        dst[lo : lo + 2] = dst[lo : lo + 2][::-1]
    if kind == "overrun":
        t[short, 2] += 1
    if kind == "outside":
        dst[lo] = len(picks)
    if kind == "rank":
        picks = picks[:1] + picks[:1] + picks[2:]
    with pytest.raises(ValueError, match="wrong owner|invalid (span|layout)|bad ranks"):
        plan.bind(picks, 16, t, dst)


def forward(picks, width, down):
    """Scatter a synthetic register file in producer order for the reader tests."""
    table, ds = vectors.arrays(picks, width)
    rows = 128 if down else 64
    stride = 2048 if down else 512
    nt = len(table)
    y = np.zeros((len(picks), stride), dtype="<f4")
    # 8 warps per CTA, four lanes per group of two columns.
    it, warp, lane, k = np.indices((stride // rows, 8, 32, width // 2))
    col = (k // 4) * 8 + 2 * (lane % 4) + k % 2
    row = it * rows + warp * (rows // 8) + lane // 4 + ((k % 4) // 2) * 8
    for jt, (_, lo, hi, _) in enumerate(table):
        if hi == lo:
            continue
        valid = (col < hi - lo) & (down | (k % 4 < 2))
        tag = ((it * nt + jt) * 256 + warp * 32 + lane) * (width // 2) + k + 1
        y[ds[lo + col[valid]], row[valid]] = tag[valid]
    hits = np.ones(y.size + 1, dtype="<u4")
    hits[-1] = 0
    return y, hits


@pytest.mark.parametrize(("width", "down"), [(8, False), (16, True)])
def test_full_dense_readback_and_last_cell_fault(width, down):
    picks = plan.extra() if width == 16 else vectors.spare(110, 8)[0][0]
    values, counts = forward(picks, width, down)
    result = study.readback(picks, width, down, values.tobytes(), counts.tobytes())
    assert result["checked"] == values.size and not result["device_execution"]
    assert not result["measurement_qualified"]
    values[-1, -1] = values[-1, -2]
    with pytest.raises(ValueError, match="writer identity"):
        study.readback(picks, width, down, values.tobytes(), counts.tobytes())


@pytest.mark.parametrize(
    "fault", ["overflow", "hole_and_duplicate", "trim", "replay", "shape"]
)
def test_detector_refuses_invalid_or_unbound_buffers(fault):
    picks = vectors.spare(110, 8)[0][0]
    cells = bytes(4 * 512 * len(picks))
    counts = np.ones(512 * len(picks) + 1, dtype="<u4")
    counts[-1] = 0
    reason = "store count"
    if fault == "overflow":
        counts[-1] = 1
    if fault == "hole_and_duplicate":
        counts[0], counts[-2] = 2, 0
    if fault == "trim":
        cells = cells[:-1]
        reason = "incomplete buffer"
    if fault == "replay":
        y, _ = forward(picks, 8, False)
        cells = y.tobytes()
        picks = picks[8:] + picks[:8]
        reason = "writer identity"
    if fault == "shape":
        reason = "probe identity"
    with pytest.raises(ValueError, match=reason):
        study.readback(
            picks, 8, 0 if fault == "shape" else False, cells, counts.tobytes()
        )
