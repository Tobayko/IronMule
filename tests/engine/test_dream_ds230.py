"""Directed failures for the DS4 diagnostic. No native program is loaded here."""

from hashlib import sha256

import numpy as np
import pytest

from lab.portable_gpu import dream_ds230 as evidence
from lab.portable_gpu import dream_ds231 as emitter
from lab.portable_gpu import dream_ds232 as reader


def test_reciprocal_overflow_has_a_sharp_boundary():
    low = reader.LIMIT
    high = np.nextafter(low, np.float32(1))
    peak = np.array([0, 2**-149, low, high], np.float32)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        old = np.float32(127) / peak
        invalid = np.zeros_like(old) * old
    assert np.isnan(invalid).tolist() == [True, True, True, False]
    x = np.zeros((4, 32), np.float32)
    x[:, 0] = peak
    x[:, -1] = -peak
    q, ds, hist = reader.quantize(x)
    assert hist == {"zero": 1, "tiny": 2, "regular": 1}
    assert not ds.view("u2").any() and not q[0].any()
    assert q[:, [0, -1]].tolist() == [[0, 0]] + [[127, -127]] * 3


def test_one_hot_at_each_exponent_and_lane():
    x = np.zeros((159, 32), np.float32)
    i = np.arange(len(x))
    x[i, i % 32] = np.ldexp(np.ones(len(i), np.float32), i - 149)
    q, ds, _ = reader.quantize(x)
    assert np.all(q[i, i % 32] == 127) and np.count_nonzero(q) == len(x)
    assert np.isfinite(ds).all()


def test_halfway_is_away_from_zero_and_scale_rounds_last():
    x = np.zeros((2, 32), np.float32)
    x[0, :5] = [127, 0.5, -0.5, 1.5, -1.5]
    x[1] = 0.125
    q, ds, _ = reader.quantize(x)
    assert q[0, :5].tolist() == [127, 1, -1, 2, -2]
    assert ds.tolist() == [[1.0, 127.0], [float(np.float16(0.125 / 127)), 4.0]]


def test_bad_inputs_block_the_probe():
    for v in (np.inf, -np.inf, np.nan, 1025.0):
        with pytest.raises(ValueError, match="input contract"):
            reader.quantize(np.full((1, 32), v, np.float32))
    with pytest.raises(ValueError, match="row map"):
        reader.regular(np.zeros(8, np.int32), np.ones((1, 128), np.float32), 128, True)


def test_scatter_and_indexed_read_use_opposite_maps_and_clean_padding():
    ids = np.arange(16, dtype=np.int32).reshape(2, 8).T.ravel()
    x = np.repeat(np.array([[0.25], [-0.25]], np.float32), 128, axis=1)

    def expected(order):
        def digest(s):
            d = np.array([0.25 / 127, s * 8], dtype="<f2").tobytes() * 4
            return sha256(d + bytes([(127 * s) % 256]) * 128).digest()

        return (
            b"".join(digest(int(s)) for s in order) + sha256(bytes(144)).digest() * 16
        )

    packed, _ = reader.regular(ids, x, 256, True)
    assert packed == expected(np.where(np.argsort(ids) < 8, 1, -1))
    packed, _ = reader.regular(ids, np.repeat(x, 8, axis=0), 256, False)
    assert packed == expected(np.where(ids < 8, 1, -1))


def test_few_format_exact_final_vector_and_its_scale():
    x = np.zeros((8, 256), np.float32)
    x[7, -1] = 127
    packed, _ = reader.interleave(x)
    assert len(packed) == 2304
    expected = bytearray(2304)
    expected[2047] = 127
    expected[-4:] = np.array([1.0, 127.0], "<f2").tobytes()
    assert packed == bytes(expected)


def test_corrupt_response_is_retained_as_a_failure():
    image = "32" * 32
    sections = [reader.regular(*args)[0] for args in reader.inputs(image)]
    tail = reader.interleave(reader.stimuli(image, 2048))[0]
    wire = bytearray(b"DS4v231\n" + b"".join(sections) + tail + b"DONE231\n")
    wire[8] ^= 1
    wire[-9] ^= 1
    summary = reader.audit(bytes(wire), image)
    assert summary["different_blocks"] == summary["few_different_bytes"] == 1
    assert not summary["qualifies"] and not summary["gpu_executed"]
    with pytest.raises(ValueError, match="envelope"):
        reader.audit(bytes(wire[:-1]), image)


def test_disjoint_markers_required_and_no_few_mapping_as_indexed():
    r = {
        "label": "pair",
        "index": 1,
        "gap_ns": 0,
        "other_ns": 0,
        "suffix": [1, 1, 1],
        "roles": {k: [[1, 1, 1]] * 39 for k in evidence.observed.ROLES},
        "span_ns": 471,
    }
    assert evidence.partition([r])["ns"]["q4_ds4"] == 39
    with pytest.raises(ValueError, match="duplicate"):
        evidence.partition([r, r])
    with pytest.raises(ValueError, match="overlap"):
        evidence.partition([dict(r, span_ns=470)])
    assert (
        evidence.classify("void quantize_mmq_few_id_q8_1<(mmq_q8_1_ds_layout)1>(")
        == "few_id"
    )
    with pytest.raises(ValueError, match="unknown"):
        evidence.classify("void quantize_mmq_other_q8_1<(mmq_q8_1_ds_layout)1>(")


def test_reject_foreign_source_before_synthesis():
    with pytest.raises(ValueError, match="unbound"):
        emitter.generate(dict.fromkeys(emitter.PINS, b"not the linked source"))
    with pytest.raises(ValueError, match="boundary"):
        emitter.guarded("const float d_inv = 1;")
