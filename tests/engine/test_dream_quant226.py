"""Independent checks for quantization, numerical identity and routing evidence."""

from hashlib import sha256
from io import BytesIO
from struct import pack

import numpy as np
import pytest

from lab.portable_gpu import dream_exact223 as fixture
from lab.portable_gpu import dream_exact224 as scalar
from lab.portable_gpu import dream_quant226 as plan
from lab.portable_gpu import dream_quant227 as oracle
from lab.portable_gpu import dream_quant228 as judge


def test_double_rounding_can_mask_a_one_bit_change():
    term = np.array([[3, -3]], np.int32)
    scale = np.full(term.shape, 0.5000000596046448, np.float32)
    acc = np.array([[-(2**-60), 2**-60]], np.float32)
    naive = (term.astype(np.float64) * scale + acc).astype(np.float32)
    exact = oracle.fused(term, scale, acc)
    assert np.all(naive != exact)
    assert exact.tolist() == [[1.5000001192092896, -1.5000001192092896]]
    with pytest.raises(ValueError, match="range"):
        oracle.fused(term, scale * 0, np.full_like(scale, 2**-139))


def test_unpacked_dot_product_matches_scalar_fractions():
    case = fixture.blind("c7" * 32, 19)

    def field(name, dtype=np.float32):
        return np.array([[getattr(b, name) for b in w] for w in case.weights], dtype)

    def unsigned(name):
        return np.array(
            [[list(getattr(b, name)) for b in w] for w in case.weights], np.uint8
        )

    weights = (
        None,
        field("d"),
        field("dmin"),
        unsigned("scale"),
        unsigned("minimum"),
        unsigned("q").reshape(-1, 8, 8, 32),
    )
    y = (
        np.array([[b.d for b in r] for r in case.rows], np.float32),
        np.array([[b.q for b in r] for r in case.rows], np.int8).reshape(-1, 8, 8, 32),
        0,
    )
    expected = "".join(scalar.oracle(w, r) for r in case.rows for w in case.weights)
    assert oracle.basis(weights, y).astype(">f4").tobytes().hex() == expected


def test_q4_high_bits_packing_and_corrupt_expert():
    rows = np.zeros((512, 8), oracle.Q4)
    rows["d"] = 1
    rows["minimum"] = 0.125
    rows["scales"][:, :, [0, 4, 8]] = [0x81, 0xC3, 0xAB]
    rows["qs"][:, :, 0:2] = np.arange(512, dtype="<u2").view("u1").reshape(-1, 1, 2)
    raw = oracle.decode_weights(rows.tobytes())
    assert raw[3][0, 0, ::4].tolist() == [1, 43]
    assert raw[4][0, 0, ::4].tolist() == [3, 58]
    assert raw[5][255, 0, :2, 0].tolist() == [15, 15]
    moved = oracle.interleave(raw, 73)
    assert moved[128:192:8] == bytes(range(73, 81))
    with pytest.raises(ValueError, match="different GGML packing"):
        oracle.verify_banks(raw, sha256(moved).digest() * 256)


def test_zero_blocks_require_clean_metadata_even_with_zero_scale():
    source = bytes([128]) * (plan.WIDTH * plan.ROWS)
    data = np.zeros((plan.ROWS, 8), oracle.Q8)
    assert oracle.decode_activations(data.tobytes(), source)[2] == data.size
    data["sums"][-1, -1, 15] = 1
    with pytest.raises(ValueError, match="stale"):
        oracle.decode_activations(data.tobytes(), source)
    data["qs"][-1, -1, 255] = 1
    with pytest.raises(ValueError, match="Q8"):
        oracle.decode_activations(data.tobytes(), source)


def test_stable_routing_covers_all_remainders():
    ids = (
        bytes(range(8)) * 4
        + bytes(range(2, 10))
        + bytes(range(4, 12))
        + bytes(range(6, 14))
    )
    trace, counts, sizes = judge.route(ids)
    assert counts == [4, 4, 4, 8]
    assert sizes[-8:] == bytes([3, 3, 3, 3, 2, 2, 1, 1])
    assert trace[:8] == pack("<4H", *(12288 + i for i in (0, 8, 16, 24)))
    with pytest.raises(ValueError, match="duplicate"):
        judge.route(ids[:-1] + ids[-2:-1])


def test_reject_swapped_positions_order_and_fake_perfect_results():
    ids = bytes(range(8)) * 52
    case = (60, 52, 0, ids)
    values = np.arange(plan.ROWS * 512, dtype="<f4").reshape(-1, 512)
    words = np.stack(
        [np.roll(row, -73 * e) for row in values[110:162] for e in range(8)]
    )
    ref = sha256(words.tobytes()).digest()
    changed = sha256(words[::-1].tobytes()).digest()
    trace = judge.route(ids)[0]

    def run(*, order=0, scatter=trace, a=ref, b=ref, aa=ref, errors=0):
        payload = (
            pack("<8I", 60, 52, 0, order, 104, words.size, errors, 0)
            + scatter
            + a
            + b
            + aa
        )
        return judge.verify_case(BytesIO(payload).read, case, 0, values)[0]

    assert run()["logical"] == ref.hex()
    assert run(b=changed, errors=words.size)["errors"] == words.size
    for changes, reason in (
        ({"order": 1}, "order"),
        ({"scatter": trace[2:] + trace[:2]}, "scatter"),
        ({"a": changed, "b": changed, "aa": changed}, "reference"),
        ({"aa": changed}, "reference"),
        ({"b": changed}, "counter"),
        ({"errors": 1}, "counter"),
    ):
        with pytest.raises(ValueError, match=reason):
            run(**changes)


def test_kernel_and_wire_envelope_are_bound():
    with pytest.raises(ValueError, match="foreign kernel"):
        plan.generate(b"static int repair(){}")
    with pytest.raises(ValueError, match="damaged envelope"):
        judge.audit(b"IM226v1\0" + bytes(plan.EXTENT - 16) + b"DONE225\0", "", b"", b"")
