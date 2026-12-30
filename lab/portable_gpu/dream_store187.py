"""Audit every control separately, without treating any arm as a speed sample."""

from collections import Counter

from ironmule._experience_store import sha

from . import dream_store186 as design
from .dream_match import need


def inspect(data, actual):
    wire, expected = design.prepare(data)
    need(type(actual) is bytes and actual == expected, "writeback observation mismatch")
    counts = Counter()
    faults = Counter()
    for (
        case,
        down,
        arm,
        cells,
        writes,
        missing,
        extra,
        outside,
        wrong,
    ) in design.FRAME.iter_unpack(actual):
        need(
            writes == cells - missing + extra + outside and wrong <= cells - missing,
            "invalid counts",
        )
        counts["cells"] += cells
        counts["writes"] += writes
        counts["invalid"] += outside
        if not arm:
            need(not (missing or extra or outside or wrong), "clean failed")
            counts["clean"] += 1
            counts["clean_q5" if down else "clean_q4"] += cells
        else:
            need(missing or extra or outside or wrong, "invisible fault")
            counts["faults"] += 1
            faults[design.FAULTS[arm]] += 1
            counts["perfect_coverage_wrong"] += int(
                not (missing or extra or outside) and wrong > 0
            )
            counts["same_volume"] += int(writes == cells)
            counts["same_values_extra_write"] += int(
                not (missing or outside or wrong) and extra > 0
            )
        if case < 12 and arm == 1:
            need(wrong == 2 * (2048 if down else 512), "cross-request witness")
    need(
        counts["clean"] == 28
        and counts["faults"] == 144
        and counts["perfect_coverage_wrong"] == 60,
        "missing arm",
    )
    return {
        "stats": dict(counts),
        "faults": dict(faults),
        "input": sha(wire),
        "output": sha(actual),
        "cases": {"isolated_cpu_picks": 12, "spare": 1, "boundary": 1},
        "numerical_equivalence": False,
        "device_execution": False,
    }


def readback(picks, width, down, cells, counts):
    """Check a bare probe output. Raw buffers cannot attest execution or freshness."""
    import numpy as np

    need(type(down) is bool and type(width) is int, "probe identity")
    owners = design.inverse(picks, width)
    stride = 2048 if down else 512
    size = stride * len(owners)
    need(
        type(cells) is bytes
        and type(counts) is bytes
        and len(cells) == 4 * size
        and len(counts) == 4 * (size + 1),
        "incomplete buffer",
    )
    hits = np.frombuffer(counts, dtype="<u4")
    need(hits[-1] == 0 and np.all(hits[:-1] == 1), "store count")
    nt = 256 + (len(owners) + width - 1) // width
    tags = np.frombuffer(cells, dtype="<f4").reshape(-1, stride)
    # Derive positions from the output channel, never from a GPU-supplied map.
    channel = np.arange(stride, dtype=np.int64)
    group = channel // (128 if down else 64)
    warp = channel // (16 if down else 8) % 8
    half = 2 * ((channel // 8) % 2) if down else 0
    for start in range(0, len(owners), 32):
        tile, j = owners[start : start + 32].astype(np.int64).T[:, :, None]
        lane = 4 * (channel % 8) + j % 8 // 2
        reg = 4 * (j // 8) + half + j % 2
        expected = (
            1 + (((group * nt + tile) * 8 + warp) * 32 + lane) * (width // 2) + reg
        )
        need(np.array_equal(tags[start : start + 32], expected), "writer identity")
    return {
        "checked": size,
        "output": sha(cells),
        "counts": sha(counts),
        "device_execution": False,
        "measurement_qualified": False,
    }
