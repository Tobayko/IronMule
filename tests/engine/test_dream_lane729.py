"""An extra writer, false predicate or bad exchange would corrupt MMA inputs."""

from dataclasses import replace

import pytest

from ironmule import expert_lane_trade as search
from lab.portable_gpu import dream_lane729_routes as checker

gen = checker.writer


def test_only_first_packet_on_even_block_works_across_all_legal_warp_alignment_phases():
    assert search.choices() == ((0, 0),)
    for i, program in enumerate(gen.arms()):
        for kind, n in checker.WIDTH.items():
            work = checker.audit(program, kind)
            pair = kind == "pair"
            old = (53248, 31744) if pair else (45056, 23552)
            eligible = i >= 2 and (i < 6 or n <= 4)
            assert work["valid_phases"] == 16
            assert work["destinations"] == 65536
            assert work["replaced_packets"] == 4096 * eligible
            assert work["sectors_segments"] == [
                old[0] - 4096 * eligible,
                old[1] - 1024 * eligible,
            ]
        if i:
            action = program.route
            assert action.charge(0, 0)["new"] == [0, 0]
            for origin in range(16, 128, 32):
                with pytest.raises(ValueError):
                    action.charge(4, origin)
            for updates in [
                {"phase": 1},
                {"packet": 4},
                {"payload_lane": True},
                {"phase": False},
            ]:
                with pytest.raises(ValueError):
                    replace(action, **updates)


def test_paired_second_consumer_must_never_store_and_copy_must_leave_the_slot_unwritten():
    route = gen.Variant(2).route
    h, w = checker.issue("pair", 0, route)
    arg = ("pair", 0, route)
    checker.check(*arg, h, w)
    j = next(j for j, r in enumerate(w) if r[0] == -1)
    step, tid, b, packet, idx = w[j]
    assert (step, tid, b, packet, idx) == (-1, 1, 0, 1, 0)
    for bad in [
        (step, tid + 128, b, packet, idx),
        (step, tid, 1, packet, idx),
        (0, 0, b, packet, idx),
        (step, tid, b, packet + 1, idx),
        (step, tid, b, packet, 1),
        (step, True, b, packet, idx),
    ]:
        broken = w.copy()
        broken[j] = bad
        with pytest.raises(ValueError):
            checker.check(*arg, h, broken)
    for broken in (w[:-1], w + [(0, 0, b, packet, idx)], w + [w[j]]):
        with pytest.raises(ValueError):
            checker.check(*arg, h, broken)
    for bad in [(0, 1, 1), (0, 1, 2), (0, 0, 0), (1, 1, 0)]:
        with pytest.raises(ValueError):
            checker.check(*arg, [h[0], bad, *h[2:]], w)
    with pytest.raises(ValueError):
        checker.check("pair", 1, route, h, w)
    with pytest.raises(ValueError):
        checker.check("pair", 0, gen.Variant(1).route, h, w)
