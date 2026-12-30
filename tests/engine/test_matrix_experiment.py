"""Independent indexing, interaction and allocation checks. No CUDA runtime."""

from collections import Counter
from itertools import permutations

import pytest

from ironmule import matrix_experiment as learner
from ironmule import matrix_layout as layout


def apply_bits(terms, n):
    result = 0
    for term in terms:
        a = n & term["mask"]
        d = term["shift"]
        part = a << d if d >= 0 else a >> -d
        assert result & part == 0
        result |= part
    return result


def test_learned_rhs_delivers_all_four_fragments_instead_of_one_scalar():
    m = layout.cooperative_rhs()
    assert m["tested"] == 120 and len(set(m["offsets"])) == 32
    for lane in range(32):
        assert apply_bits(m["terms"], lane) == m["offsets"][lane]
        for pair in range(4):
            for high in range(2):
                g = 2 * pair + high
                for l in range(2):
                    provider = lane // 4 + 8 * (2 * high + l)
                    v = m["offsets"][provider]
                    shared = (
                        288 * (pair // 2)
                        + 4
                        + 16 * (pair % 2)
                        + 36 * (v // 4)
                        + 4 * (v % 4)
                    )
                    assert shared % 4 == 0
                    scalar = (
                        288 * (g // 4)
                        + 4
                        + 8 * (g % 4)
                        + 36 * (lane // 4)
                        + 4 * l
                        + lane % 4
                    )
                    assert scalar == shared + lane % 4 and 0 <= scalar < 576


def test_solver_handles_unseen_axis_permutations_and_rejects_nonrepresentable():
    def columns(order):
        return [
            [4 * order[k * 8 + j // 4] + j % 4 for k in range(4)] for j in range(32)
        ]

    for bits in permutations(range(5)):
        order = [
            int("".join(f"{i:05b}"[4 - j] for j in reversed(bits)), 2)
            for i in range(32)
        ]
        plan = layout.providers(columns(order))
        assert plan["bits"] == list(bits)
    assert layout.providers(columns([1, 0, *range(2, 32)])) is None
    with pytest.raises(ValueError, match="aliased"):
        layout.providers(columns([0, 0, *range(2, 32)]))
    invalid = columns(range(32))
    invalid[1], invalid[0] = invalid[0], invalid[1]
    with pytest.raises(ValueError, match="vector"):
        layout.providers(invalid)


def test_checked_pitch_and_live_coefficient_vector_stores():
    assert layout.pitch(32, 16, limit=51) is None
    assert layout.pitch(32, 16, limit=52) == 52
    for pitch in range(48, 85, 4):
        search = learner.producers(pitch)
        assert len(search["tests"]) == 6
        for plan in search["tests"]:
            rows = [apply_bits(plan["terms"], i) for i in range(256)]
            assert set(rows) == set(range(128))
            assert all(
                rows[i] == rows[i ^ 1] and rows[i] // 8 == i // 16 for i in range(256)
            )
            waves = []
            writes = set()
            for base in range(0, 256, 8):
                for part in range(2):
                    words = [
                        pitch * rows[i] + 32 + 8 * (i % 2) + 4 * part + j
                        for i in range(base, base + 8)
                        for j in range(4)
                    ]
                    assert not writes.intersection(words)
                    writes.update(words)
                    waves.append(max(Counter(w % 32 for w in words).values()))
            assert len(writes) == 128 * 16
            assert plan["peak"] == max(waves)
            assert plan["extra_bank_rounds"] == sum(waves) - len(waves)
        assert (search["selected"] is None) == all(
            p["peak"] > 1 for p in search["tests"]
        )
    target = learner.producers(52)
    assert target["parent"]["extra_bank_rounds"] == 64
    assert (
        target["selected"]["bits"] == [0, 2, 1] and target["selected"]["changed"] == 8
    )
    for bad in (-48, 46, 49, 52.0, True, 260):
        with pytest.raises(ValueError):
            learner.producers(bad)


def test_resource_envelope_can_be_limited_by_either_resource():
    assert learner.sm86(82, 28960)["next_registers"] == 80
    assert learner.sm86(81, 28960)["modeled_block_limit"] == 2
    assert learner.sm86(80, 28960)["modeled_block_limit"] == 3
    assert learner.sm86(80, 28960)["next_registers"] is None
    assert learner.sm86(1, 101376)["next_min_blocks"] is None
    assert learner.sm86(1, 0)["modeled_block_limit"] == 6
    for x, y in [(0, 0), (256, 0), (8, 1), (55, 101392), (True, 0)]:
        with pytest.raises(ValueError):
            learner.sm86(x, y)


def test_conditional_reversal_has_a_signed_interaction():
    calls = {
        "prior": 10,
        "x": 7,
        "y": 8,
        "z": 15,
        "xy": 13,
        "xz": 9,
        "yz": 13,
        "xyz": 17,
    }
    rows = {k: {"calls": v, "bytes": v * 32} for k, v in calls.items()}
    contrast = learner.factorial(rows, "xyz", "prior")
    assert contrast["terms"]["x"]["calls"] == -3
    assert contrast["conditional"]["xy"]["x"]["calls"] == 5
    assert contrast["terms"]["xy"]["calls"] == 8
    assert contrast["terms"]["xyz"]["calls"] == 2
    for k, response in calls.items():
        assert (
            sum(
                v["bytes"]
                for j, v in contrast["terms"].items()
                if j == "prior" or k != "prior" and set(j) <= set(k)
            )
            == 32 * response
        )
    for invalid in [None, True, 12.0, "12"]:
        with pytest.raises(ValueError):
            learner.factorial(
                rows | {"z": {"calls": invalid, "bytes": 12}}, "xyz", "prior"
            )
    for damaged in [
        dict(list(rows.items())[:-1]),
        rows | {"yx": rows["xy"]},
        rows | {"xy": {"bytes": 1}},
    ]:
        with pytest.raises(ValueError):
            learner.factorial(damaged, "xyz", "prior")
