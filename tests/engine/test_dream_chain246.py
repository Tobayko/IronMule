"""Specific failure modes in the offline, packed MoE chain."""

import hashlib
from struct import pack

import numpy as np
import pytest

from lab.portable_gpu import dream_chain246 as source
from lab.portable_gpu import dream_chain247 as host
from lab.portable_gpu import dream_chain248 as oracle
from lab.portable_gpu import dream_chain249 as check


def test_extreme_unsigned_weights_signed_input_do_not_saturate_pairs():
    # Bound for the unsigned/signed products in vpmaddubsw.
    for q in (15, 31):
        for y in (-127, 127):
            assert -32768 < q * y * 2 < 32767
            bank = (
                np.full((1, 1, 32), q, dtype="u1"),
                np.ones((1, 1), "<f4"),
                np.zeros((1, 1), "<f4"),
            )
            meta = np.array([[[1, 32 * y]]], dtype="<f2")
            actual = oracle.project(bank, (np.full((1, 1, 32), y, "i1"), meta, None))
            assert actual.tolist() == [[[q * y * 32, q * y * 32]]]


def test_half_scale_minimum_and_q5_high_plane_are_in_the_dot_path():
    bank = bytearray(720896)
    bank[:4] = pack("<ee", 1, 2)
    bank[4], bank[8], bank[16], bank[48] = 2, 3, 1, 7
    decoded = oracle.decode(bytes(bank), 5)
    x = np.zeros((1, 512), dtype="<f4")
    x[0, 0] = 127
    projected = oracle.project(decoded, oracle.quantize(x))
    assert np.count_nonzero(projected) == 2
    assert projected[0, 0].tolist() == [float(127 * (2 * 23 - 6))] * 2
    with pytest.raises(ValueError):
        oracle.decode(bytes(bank[:-1]), 5)


def test_weighted_merge_preserves_separate_token_ranks_and_fp32_order():
    values = np.zeros((8, 16, 2048), dtype="<f4")
    probs = np.full((2, 8), 1 / 8, dtype="<f4")
    values[:, 0, 0] = 2**28
    values[:, 1, 0] = 8
    values[:, 2, 0] = -(2**28)
    values[1, 8, 1] = 16
    result = oracle.merge(values, probs)
    assert result["changes"] == [0, 1, 0, 0, 0, 0, 0, 0]
    assert result["sha"][0] == hashlib.sha256(bytes(4096 * 4)).hexdigest()
    y = np.zeros((2, 2048), dtype="<f4")
    y[1, 1] = 2
    assert result["sha"][1] == hashlib.sha256(y.tobytes()).hexdigest()


def test_stale_stage_and_aa_must_both_be_detected():
    r = {"tag": ["mixed", 1, 1, 0, 2], "expert": 117, "slots": [8, 14]}
    stages = [hashlib.sha256(bytes([i])).hexdigest() for i in range(14)]
    raw = bytes.fromhex("".join(stages))
    payload = (
        pack("<8i", 0, 2, 117, 2, 1, 14, 1, 1) + hashlib.sha256(raw).digest() * 3 + raw
    )
    host.check_record(payload, 0, r, 1, {"stages": stages})
    for pos in (4, 8, 12, 16, 20, 24, 28, 32, 64, 96, 128, 575):
        bad = bytearray(payload)
        bad[pos] ^= 1
        with pytest.raises(ValueError):
            host.check_record(bytes(bad), 0, r, 1, {"stages": stages})


def test_down_only_intervention_cannot_change_earlier_fields():
    same = hashlib.sha256(b"same").hexdigest()
    zero = dict.fromkeys(("activation", "q8", "scale", "sum", "down"), 0)
    record = {
        "gate": 0,
        "up": 0,
        "arms": {str(i): dict(zero) for i in range(8)},
        "stages": [same] * 14,
    }
    assert check.check_counts(record, 1)["0"] == zero
    for field in ("activation", "q8", "scale", "sum", "down"):
        record["arms"]["3"][field] = 1
        with pytest.raises(ValueError):
            check.check_counts(record, 1)
        record["arms"]["3"][field] = 0
    record["stages"][7] = "00" * 32
    with pytest.raises(ValueError):
        check.check_counts(record, 1)


def test_changed_sum_cannot_be_hidden_by_equal_codes():
    x = np.ones((1, 512), dtype="<f4")
    q, meta, packed = oracle.quantize(x)
    altered = meta.copy()
    altered.view("<u2")[0, 0, 1] ^= 1
    down = np.zeros((1, 2048, 2), dtype="<f4")
    measured = oracle.compare(
        [(x, (q, meta, packed), down), (x, (q, altered, packed), down)]
    )
    assert measured["2"]["sum"] == 1 and measured["2"]["q8"] == 0


def test_unknown_private_inputs_and_partial_answers_rejected(tmp_path):
    with pytest.raises(ValueError, match="wrong GGUF"):
        source.layout(bytes(46256))
    with pytest.raises(ValueError, match="private frame"):
        source.private_frame(tmp_path, {}, 44021, 0)
    with pytest.raises(ValueError, match="chain framing"):
        host.audit(b"IMv247.\n" + bytes(host.EXTENT - 17) + b"DONE247\n", [], {})


def test_fixture_uses_same_input_per_token_across_expert_slots():
    x = source.synthetic(("equal", 1, 1, 0, 0), [0, 7, 8])
    assert np.array_equal(x[0], x[1]) and not np.array_equal(x[0], x[2])
    assert not np.array_equal(x, source.synthetic(("mixed", 1, 1, 0, 0), [0, 7, 8]))
