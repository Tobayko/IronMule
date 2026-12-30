"""Exact accounting, barriers and aligned head ownership in the GDN trace."""

import pytest

from lab.portable_gpu.dream_delta_check import profile


def _nodes(width=26, streams=1):
    nodes = []
    block = (1 << (2 * streams)) - 1
    full = (1 << (16 * streams)) - 1
    for layer in range(18):
        t = 100 + 100 * layer
        shape = [layer, 128, 16, width, streams, 1, 1]
        # All six dynamically claimed chunks can land on either thread.
        left = block if layer % 2 else full ^ (block << (2 * streams))
        nodes.append(
            [
                [0, *shape, t, t + 6, t + 30, 23, left, 1 if layer % 2 else 7],
                [
                    1,
                    *shape,
                    t + 2,
                    t + 8,
                    t + 39,
                    29,
                    full ^ left,
                    7 if layer % 2 else 1,
                ],
            ]
        )
        if layer % 2:
            a, b = nodes[-1]
            a[8:12], b[8:12] = b[8:12], a[8:12]
    return nodes


@pytest.mark.parametrize("width", [26, 55])
@pytest.mark.parametrize("streams", [1, 2])
def test_exact_decomposition_excludes_interlayer_gaps(width, streams):
    assert profile(_nodes(width, streams), width, streams, 100, 1839) == {
        "span_ns": 39 * 18,
        "busy_ns": 55 * 18,
        "sync_ns": 12 * 18,
        "cpu_ns": 52 * 18,
        "skew_ns": 9 * 18,
        "entry_ns": 2 * 18,
        "chunks": 144,
    }


def test_cpu_timer_tolerance_inclusive_per_thread():
    nodes = _nodes()
    nodes[0][0][11] = 5024
    assert profile(nodes, 26, 1, 100, 1839)["cpu_ns"] == 52 * 18 - 23 + 5024
    nodes[0][0][11] += 1
    with pytest.raises(ValueError, match="CPU"):
        profile(nodes, 26, 1, 100, 1839)


@pytest.mark.parametrize(
    "change",
    [
        lambda n: n.pop(),
        lambda n: n[2].reverse(),
        lambda n: n[0][0].pop(),
        lambda n: n[0][1].__setitem__(0, True),
        lambda n: n[2][1].__setitem__(1, 1),
        lambda n: n[0][1].__setitem__(4, 55),
        lambda n: n[0][1].__setitem__(7, 0),
        lambda n: n[0][0].__setitem__(8, 99),
        lambda n: n[0][0].__setitem__(9, 100),
        lambda n: n[0][1].__setitem__(8, 106),  # first thread already left barrier
        lambda n: n[1][0].__setitem__(8, 139),  # touches preceding layer's end
        lambda n: n[-1][1].__setitem__(10, 1840),
        lambda n: n[0][0].__setitem__(11, 0),
        lambda n: n[0][0].__setitem__(13, 6),
    ],
)
def test_reject_bad_record_or_timing(change):
    nodes = _nodes()
    change(nodes)
    with pytest.raises(ValueError):
        profile(nodes, 26, 1, 100, 1839)


@pytest.mark.parametrize(
    "a,b",
    [
        (0xFF93, 0x006C),  # disjoint and complete, split chunks
        (0xFFFC, 0x0003),  # initial chunks exchanged
        (0xFFF3, 0x003C),  # duplicated work
        (0x00F3, 0x000C),  # incomplete work
        (0x3FFF3, 0x000C),  # beyond last head
    ],
)
def test_masks_are_more_than_a_total_head_count(a, b):
    nodes = _nodes()
    for ith, mask in enumerate((a, b)):
        nodes[0][ith][12:] = [mask, mask.bit_count() // 2]
    with pytest.raises(ValueError):
        profile(nodes, 26, 1, 100, 1839)
