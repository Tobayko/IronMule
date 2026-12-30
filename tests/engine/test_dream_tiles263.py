"""Small independent controls for DS4 routing, metadata synthesis and measured contrasts."""

import hashlib
import zlib
from collections import Counter

import numpy as np
import pytest

from ironmule._experience_store import encode
from lab.portable_gpu import dream_bit267 as synthesis
from lab.portable_gpu import dream_bit268 as repeat
from lab.portable_gpu import dream_bit271 as replay
from lab.portable_gpu import dream_tiles263 as inputs
from lab.portable_gpu import dream_tiles264 as generate
from lab.portable_gpu import dream_tiles265 as first
from lab.portable_gpu import dream_tiles266 as analyze


def test_coefficient_program_recovers_carry_bits_across_all_three_source_words():
    derived = synthesis.derive()
    extra = hashlib.shake_256(b"independent/metadata").digest(12 * 2071)
    result = b"".join(
        synthesis.evaluate(derived["ops"], extra[i : i + 12])
        for i in range(0, len(extra), 12)
    )
    assert result == synthesis.target(extra)
    assert synthesis.evaluate(derived["ops"], b"\xff" * 12) == bytes([63]) * 16
    assert len(derived["ops"]) == 6 and derived["probes"] == 3329


def test_no_aliasing_in_basis_and_unsafe_instructions_are_rejected():
    basis = b"".join((1 << i).to_bytes(12, "little") for i in range(96))
    actual = synthesis.target(basis)
    with pytest.raises(ValueError, match="permutation"):
        synthesis.discover(actual[16:32] + actual[16:])
    with pytest.raises(ValueError, match="high coefficient"):
        synthesis.discover(b"\x40" + actual[1:])
    for shift in (-32, 64, True):
        with pytest.raises(ValueError):
            synthesis.evaluate([[0, 0, shift, 1]], bytes(12))
    with pytest.raises(ValueError, match="duplicated"):
        synthesis.evaluate([[0, 0, 0, 1], [0, 1, 0, 1]], bytes([1]) * 12)


def test_destination_oracle_uses_tokens_rather_than_the_sorted_column_index():
    rng = np.random.default_rng(76310)
    q = rng.integers(0, 16, size=(256, 32, 64, 32), dtype="u1")
    d = rng.random((256, 32, 64), dtype=np.float32)
    m = -rng.random((256, 32, 64), dtype=np.float32)
    ids = bytes([0, 2, 7, 12, 16, 31, 255, 190, 255, 7, 1, 2, 9, 10, 14, 177])
    y = inputs.activation("test-destination", 2)
    result = inputs.reference((q, d, m), y, ids)
    for position in (1, 6, 8, 11, 15):
        bank = tuple(v[ids[position]] for v in (q, d, m))
        start = position // 8
        selected = tuple(v[start : start + 1] for v in y)
        assert (
            inputs.oracle.project(bank, selected)[0, :, 0].tobytes()
            == result[position].tobytes()
        )
    assert result[1].tobytes() != result[11].tobytes()


def test_lane_synthesis_requires_complete_dots_and_keeps_float_additions_in_order():
    with pytest.raises(ValueError):
        generate.synthesize(4)
    for src in (generate.generate(), synthesis.generate()):
        assert src.count(b"_mm256_hadd_epi32(") == 6
        assert src.count(b"partials(x[") == 8
        assert b"INSERT_" not in src and b"fma(" not in src
        assert b"a0+=products[g]; a0+=bias[g];" in src
    assert synthesis.generate().count(b"_mm256_cvtps_ph(") == 2
    assert generate.lower()["max_saturating_pair"] < 32768


def test_new_schedules_hold_mappings_fixed_and_rotate_each_control():
    fixed = set(inputs.LENGTHS) | {110, 52}
    cases = list(repeat.unseen())
    assert len(cases) == len({r["tokens"] for r, *_ in cases}) == 12
    assert all(r["tokens"] not in fixed for r, *_ in cases)
    assert sum(r["pairs"] == 0 for r, *_ in cases) == 4
    for module, n, arms in ((first, 60, 3), (repeat, 72, 5)):
        with pytest.raises(ValueError):
            list(module.schedule(True))
        assert not any(row[2] >= 0 for row in module.schedule(0))
        for trial in module.ROUNDS:
            seen = Counter()
            for index, arm, order, step, role, variant in module.schedule(trial):
                if order < 0:
                    continue
                expected = (0, arm) if module is first else synthesis.ARMS[arm - 1]
                assert variant == expected[role == 1]
                assert role == ((0, 1, 2), (1, 0, 2))[order][step]
                seen[index, arm, order, role] += 1
            assert len(seen) == 6 * arms * n and set(seen.values()) == {1}


def test_one_faster_control_or_a_single_clock_veto_survives_aggregation():
    def run(j):
        data = {}
        for arm in (1, 2, 3):
            for order in range(2):
                for role, t in enumerate((220, 100, 200)):
                    wall = 222 if role == 1 and arm == 3 and order == 1 else t
                    cpu = t if role != 1 else (230 if arm == 2 and j == 3 else 100)
                    if role == 2 and arm == 1:
                        wall = 99
                    data[0, arm, order, role] = (wall, cpu)
        return data

    sample = {"set": "fit", "tag": "equal-00-0-0"}
    arms = analyze.panel(
        sample, analyze.comparisons({i: run(i) for i in first.ROUNDS}, 0)
    )["arms"]
    assert not arms["P"]["strict"]
    assert arms["K"]["strict"] and not arms["K"]["all_rounds"]
    assert arms["PK"]["any_loss"] and arms["PK"]["order_conflict"]
    assert arms["PK"]["worst_ppm"] == -110000


def test_record_larger_than_worker_cap_is_compared_to_exact_regenerated_bytes():
    contents = ["x" * 300000]
    data = zlib.compress(encode(contents))
    with pytest.raises(ValueError):
        first.unseal(data)
    for blob, allowed in (
        (data, True),
        (data + b"trailing", False),
        (data + data, False),
        (data[:-2], False),
    ):
        assert (
            replay.assessment_matches({"entry.z": blob}, "entry", contents) is allowed
        )
    assert not replay.assessment_matches({"entry.z": data}, "entry", [])
