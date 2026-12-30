"""Contract checks for the packed Q4/Q5 diagnostic, without GPU or compiler."""

from hashlib import sha256
from struct import pack

import numpy as np
import pytest

from lab.portable_gpu import dream_full238 as plan
from lab.portable_gpu import dream_full239 as emit
from lab.portable_gpu import dream_full240 as oracle
from lab.portable_gpu import dream_mma235 as old


def test_q5_high_plane_and_six_bit_upper_fields():
    # One bit per 32-wide group in high-plane byte 7. The upper fields
    # must depend on their corresponding *low* group's two most significant bits.
    w = bytearray(256 * 16 * 2 * 176)
    w[:4] = pack("<ee", 1, 2)
    w[4:16] = bytes([0, 64, 128, 255, 255, 128, 64, 0, 0xF1, 0x82, 0x43, 0x04])
    w[16 + 7] = 0b10100110
    for i in range(4):
        w[48 + 32 * i + 7] = 0x21
    q, s, m, _, _ = oracle.unpack(5, (bytes(w), bytes(880 * 576)))
    assert q[0, 0, :8, 7].tolist() == [1, 18, 17, 2, 1, 18, 1, 18]
    assert np.count_nonzero(q) == 8
    assert s[0, 0, :8].tolist() == [0, 0, 0, 63, 1, 18, 35, 52]
    assert m[0, 0, :8].tolist() == [-126, 0, 0, 0, -126, -80, -40, 0]


def test_gate_up_row_order_and_shared_q4_source_across_ranks():
    # Gate input rows precede Up rows in the ABI. Distinct responses at both
    # ends of the K axis catch reversed rows, prematurely stopped reductions,
    # and confusing one DS4 per token with one per routed destination.
    w = bytearray(256 * 16 * 8 * 144)
    for expert in range(8):
        for row in range(16):
            p = (expert * 16 + row) * 1152
            w[p : p + 4] = pack("<ee", 1, 1)
            w[p + 4] = row + 1
            w[p + 16] = expert + 1
            p += 7 * 144
            w[p : p + 4] = pack("<ee", 1, 1)
            w[p + 15] = 0x11
            w[p + 143] = 0x20
    y = bytearray(110 * 2304)
    for token in range(52):
        p = token * 2304
        y[p : p + 4] = pack("<ee", 1, token)
        y[p + 16] = token
        y[p + 2172 : p + 2176] = pack("<ee", 1, -1)
        y[p + 2303] = 255
    ids = bytes(range(8)) * 52
    expected = [
        (row + 1) * (expert + 1) * token - 1
        for token in range(52)
        for expert in range(8)
        for row in range(16)
    ]
    target = sha256(np.repeat(np.array(expected, dtype="<f4"), 2).tobytes()).digest()
    ref, effects = oracle.expected(oracle.unpack(4, (bytes(w), bytes(y))), ids, 4)
    assert ref == target
    assert effects["swapped"] == 51 * 8 * 16 and effects["no_min"] == len(expected)


def test_down_uses_destination_and_preserves_a_known_fma_boundary():
    # C = -17 in group 0, C = +17 in group 8. Half scales are 1+2^-10.
    # An intermediate RN32 near 17 removes 2^-20 of the exact result.
    w = bytearray(256 * 16 * 2 * 176)
    for block, d in enumerate((1, 1 + 2**-10)):
        start = 176 * block
        w[start : start + 4] = pack("<ee", d, 0)
        w[start + 4] = 1
        w[start + 16] = 1
        w[start + 48] = 1
    y = bytearray(880 * 576)
    for group, d, sign in ((0, 1, -1), (8, 1 + 2**-10, 1)):
        start = 3 * 576 + group // 4 * 144
        y[start : start + 4] = pack("<ee", d, sign * d)
        y[start + 16] = sign % 256
    result = np.zeros((416, 16, 2), dtype="<f4")
    result[3, 0] = [34 / 1024 + 17 / 2**20, 34 / 1024 + 16 / 2**20]
    ids = bytes([1, 2, 3, 0, 4, 5, 6, 7]) * 52
    ref, effects = oracle.expected(oracle.unpack(5, (bytes(w), bytes(y))), ids, 5)
    assert ref == sha256(result.tobytes()).digest()
    assert effects["fma_vs_split"] == 1


def test_corrupt_ds4_and_truncated_banks_are_rejected():
    w, y = plan.bank("12" * 32, 5)
    for other in (
        y[:-1],
        pack("<e", float("nan")) + y[2:],
        y[:16] + bytes([128]) + y[17:],
    ):
        with pytest.raises(ValueError):
            oracle.unpack(5, (w, other))


def test_wrong_mma_target_and_missing_arithmetic_paths():
    op = (
        old.OP + " {%r1,%r2,%r3,%r4}, {%r5,%r6,%r7,%r8}, {%r9,%r10}, {%r1,%r2,%r3,%r4};"
    )
    sample = (
        ".target sm_86\n.entry im_full(\n"
        + op
        + "\n"
        + op
        + "\nfma.rn.f32 mul.rn.f32 add.rn.f32 cvt.rn.f16.f32"
    ).encode()
    assert not emit.inspect_ptx(sample)["device_execution"]
    for a, b in [
        (b"sm_86", b"sm_80"),
        (b"fma.rn.", b"fma.ftz."),
        (b"add.rn.", b"add."),
        (b"mma.sync", b"drop"),
    ]:
        with pytest.raises(ValueError):
            emit.inspect_ptx(sample.replace(a, b, 1))


def test_no_cross_build_or_unframed_results():
    with pytest.raises(ValueError, match="response framing"):
        oracle.audit(
            b"J8v239.\n" + bytes(oracle.EXTENT - 16) + b"DONE235\n",
            None,
            None,
            None,
            None,
        )
    with pytest.raises(ValueError, match="panel contract"):
        plan.bank("ab" * 31, 4)
    with pytest.raises(ValueError, match="stock contract"):
        emit.generate({})


def test_symmetric_error_cannot_hide_behind_output_permutation():
    from lab.portable_gpu import dream_full241_memory as evidence

    upstream = {
        "mmq.cuh": [
            "GGML_CUDA_MMQ_FUSION_ROWS = 8; (i / R) % 2 == 0 ? x : x_gate",
            "gate = sum[sum_index + tile_C::ne/2] glu_op, gate, up,",
            "",
        ]
    }
    assert evidence.row_contract(emit.SHARED, upstream).startswith("source_only")
    for old_text, new_text in (
        ("row^8", "row^0"),
        ("lane/4+8*(l%2)", "lane/4+8*(l/2)"),
        ("lane/4+8*(l/2)", "lane/4+8*(l%2)"),
    ):
        with pytest.raises(ValueError):
            evidence.row_contract(emit.SHARED.replace(old_text, new_text), upstream)
