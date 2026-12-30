"""Model-free proofs of timing and refusal under graph, lane and bracket drift."""

from itertools import product

import pytest

from lab.portable_gpu import dream_ggml161 as hook
from lab.portable_gpu import dream_ggml161_build as build
from lab.portable_gpu import dream_ggml162 as trace
from lab.portable_gpu import dream_ggml163 as study


def test_reject_foreign_source_before_touching_toolchain():
    for adapter in (hook.instrument, hook.ablation):
        with pytest.raises(ValueError):
            adapter(b"")


def test_native_menu_binds_binary_and_order_and_excludes_failed_run():
    for name, key in build.MENU.items():
        menu = trace.schedule(name).encode()
        create = key == "stock"
        digest = build.IMAGES[key]
        assert build.admit(digest, menu, create) == name
        for bad in (
            (digest, menu, not create),
            (digest, menu + b"\n", create),
            ("wrong", menu, create),
        ):
            with pytest.raises(ValueError):
                build.admit(*bad)
    with pytest.raises(ValueError):
        build.admit(
            build.IMAGES["hook-profile"], trace.schedule("profile").encode(), False
        )


def test_legacy_observer_cannot_accept_a_replayed_ticket():
    def block(seed, width, ticket, t):
        return f"G {seed} {width} 0 0 0 2 3 0 1 {(6 * width + 4) * 8 * 512 * 4} {ticket} {t} {t + 1}\n".encode()

    records = [
        block(s, n, s * 1000 + 1, 2 * i + 1) for i, (s, n) in enumerate(trace.FIRST)
    ]
    raw = b"".join(records)
    assert len(trace.parse(raw, "stock")) == 3
    for bad in (
        raw[:-1],
        raw + records[-1],
        records[0] + records[0] + records[2],
        raw.replace(b" 2 3 ", b" 2 2 "),
        raw.replace(b" 2 3 ", b" 2  3 "),
        raw.replace(b" 3 4\n", b" 1 4\n"),
    ):
        with pytest.raises(ValueError):
            trace.parse(bad, "stock")


def fixture(i, j):
    t = 1000 + j * 1000
    n = 110 if j < 6 else 2
    legacy = [1, t + 50, t + 70, t + 160] if j < 6 else []
    stamps = [
        v
        for a in range(7 if j < 6 else 4)
        for v in (
            t + [1, 20, 30, 40, 60, 170, 180][a],
            j * 100 + 10 * a + 1,
            t + [3, 22, 32, 42, 62, 172, 182][a],
        )
    ]
    stamps.extend([0] * (21 - len(stamps)))
    return [
        i,
        j,
        *legacy,
        10,
        2,
        j,
        i,
        n,
        20 + i,
        i,
        n * (1 - i),
        8 * n * (1 - i),
        *stamps,
        *([0] * 12),
    ]


def test_graph_rejects_relabelled_sides_late_windows_and_missing_data():
    h = [1, 110, 3, 2, 2, 20, 21, 0, 1, 1, 10, 1, 10000]
    rows = [fixture(i, j) for i in range(2) for j in range(8)]
    assert len(trace.check_graph(h, rows)) == 2
    for k in (0, 1, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14):
        changed = [row[:] for row in rows]
        changed[0][k] += 1
        with pytest.raises(ValueError):
            trace.check_graph(h, changed)
    for k, v in ((3, 1063), (4, 1059), (5, 1171), (15, 0), (16, -1), (-1, 1)):
        changed = [row[:] for row in rows]
        changed[0][k] = v
        with pytest.raises(ValueError):
            trace.check_graph(h, changed)
    for a, b in ((0, 8), (3, 2), (4, 7)):
        changed = [row[:] for row in rows]
        changed[a][2:], changed[b][2:] = changed[b][2:], changed[a][2:]
        with pytest.raises(ValueError):
            trace.check_graph(h, changed)


def test_lane_stamps_can_be_individually_valid_but_violate_shared_barrier():
    h = [1, 110, 3, 2, 2, 20, 21, 0, 1, 1, 10, 1, 10000]
    rows = [fixture(i, j) for i in range(2) for j in range(8)]
    rows[8][30:33] = [1184, 51, 1186]
    rows[8][33:36] = [1194, 61, 1196]
    trace.lane(rows[8], h, 1, 0)
    with pytest.raises(ValueError, match="evaluation barrier"):
        trace.check_graph(h, rows)


def test_cpu_bounds_enclose_enumerated_schedules_and_exclude_bracket_overhead():
    for active, other in product(product((0, 1), repeat=5), repeat=2):

        def event(bits):
            return {
                "samples": [None] * 4 + [[1, 1, 2], [5, 1 + sum(bits), 6]],
                "start": 2,
                "stop": 5,
            }

        lo, hi = study.overlap([event(active), event(other)])
        actual = sum(a * b for a, b in zip(active[1:4], other[1:4], strict=True))
        assert lo <= actual <= hi <= 3


def test_impossible_cpu_rate_yields_unknown_and_reversal_is_an_error():
    one = {"samples": [None] * 4 + [[1, 100, 2], [5, 120, 6]], "start": 2, "stop": 5}
    assert study.overlap([one, one]) is None
    with pytest.raises(ValueError):
        trace.clock_valid([[1, 2, 3], [4, 1, 5]])


def test_faster_single_control_or_tie_prevents_promotion():
    group = [
        {"ticket": i, "seed": 1, "width": 110, "trial": i, "kind": k, "wall": v}
        for i, (k, v) in enumerate(
            zip((2, 3, 2, 3, 2, 2), (100, 90, 90, 80, 81, 79), strict=True)
        )
    ]
    x, y = study.contrast(group, 3, ["wall"])
    assert x["metrics"]["wall"]["delta"] == [-10, 0]
    assert y["metrics"]["wall"]["a_b_aa"] == [81, 80, 79]
    assert all(not c["metrics"]["wall"]["passes"] for c in (x, y))
    with pytest.raises(ValueError):
        study.contrast(group[::-1], 3, ["wall"])
