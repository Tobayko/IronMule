"""Independent byte permutation, edge addresses, shape and IR faults."""

import pytest

from ironmule import expert_packet_reader as ir


def test_all_assignments_reach_same_original_packets_without_midpoint_crossing():
    arms = ir.panel()
    assert len(arms) == 8 and arms[0].layout == arms[1].layout == ir.periodic.ORIGINAL
    for i, program in enumerate(arms):
        # Build memory from the *named* 16B / 128B pieces only.
        logical = {
            "meta0": [0],
            "data0": list(range(1, 9)),
            "meta1": [9],
            "data1": list(range(10, 18)),
        }
        packed = [j for k in program.layout.order for j in logical[k]]
        for site in ir.SITES[:-1]:
            slots = set()
            for phase in (0, 1):
                meta = program.offsets("meta")[phase].position(phase, 0)
                data = [
                    program.offsets(site)[phase].position(phase, j) for j in range(8)
                ]
                if i >= 2:
                    assert data[0] % 32 == 0
                assert data == list(range(data[0], data[0] + 128, 16))
                assert [packed[b // 16] for b in (meta, *data)] == list(
                    range(9 * phase, 9 * (phase + 1))
                )
                slots.update((meta, *data))
            assert slots == set(range(0, 288, 16))
        assert program.verify()["coverage"] * 16 == 589824
    assert len({k.identity for k in arms}) == 8


def test_mixed_formats_invalid_phase_and_overshoot_preserve_reference():
    for code in ir.periodic.programs():
        if code != ir.periodic.ORIGINAL:
            with pytest.raises(ValueError):
                ir.Reader(code, "native")
        if code != ir.periodic.ORIGINAL and (
            not code.allowed(0)
            or code.destinations[10] != 10
            or code.destinations[1] not in (0, 1, 2)
        ):
            with pytest.raises(ValueError):
                ir.Reader(code, "byte")
    for args in [
        (1, 0, 0, False),
        (True, -16, 0, False),
        (True, 1, 0, False),
        (False, 0, 1.0, False),
    ]:
        with pytest.raises(ValueError):
            ir.Offset(*args)
    off = ir.Offset(False, 16, 16, False)
    with pytest.raises(ValueError):
        off.position(1, 7)
    for args in [(False, 0), (2, 0), (0, True), (1, 8)]:
        with pytest.raises(ValueError):
            off.position(*args)
