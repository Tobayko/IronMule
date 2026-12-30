"""Adversarial addressing tests, independent of a CUDA runtime and compiler."""

from types import SimpleNamespace

import numpy as np
import pytest

from lab.portable_gpu import dream_warp436_delivery as path


def test_overflow_in_index_shift_and_low_address_add_are_distinct():
    for index in (0, 1, (1 << 30) - 1, 1 << 30, (1 << 30) + 19, 1 << 31, (1 << 32) - 1):
        for low in (0, 1, 16, 0xF0000000, 0xFFFFFF90, 0xFFFFFFFF):
            a, c = path.shifted_low(index, low)
            assert c in (0, 1)
            assert ((index >> 30) + c) * (1 << 32) + a == 4 * index + low
    # The upper two bits already enter LEA.HI.X. A second carry is impossible.
    assert path.shifted_low(0x40000001, 0xFFFFFFFF) == (3, 1)


def _problem():
    trial = path.Output(
        SimpleNamespace(code=[]), {"y": False}, {}, [12, 14, 26, 28], {}, bounded=True
    )
    mask = 2 * (trial.lane % 4) < trial.live
    col = 2 * (trial.lane % 4)
    ptr = trial.roots[5] + 4 * (
        512 * (trial.n - 1 - trial.low - col) + 64 * trial.y + trial.lane // 4
    )
    trial.tags = {"R8": trial.full(14), "R9": trial.full(15)}
    trial.put("R10", ptr & path.M, mask)
    trial.put("R11", ptr >> 32, mask)
    trial.put("R6", 4 * col, mask)
    return trial, mask


def test_store_must_consume_live_id_once_and_match_computed_column():
    x, mask = _problem()
    write = ["[R10.64]", "R8"]
    with pytest.raises(ValueError, match="unread"):
        x.store(write, mask)
    x.load_id(["R4", "[R6]"], mask)
    with pytest.raises(ValueError, match="repeated"):
        x.load_id(["R4", "[R6]"], mask)
    with pytest.raises(ValueError, match="mask"):
        x.store([write[0], "R9"], mask)
    x.store(write, mask)
    with pytest.raises(ValueError, match="duplicate"):
        x.store(write, mask)


def test_one_missing_lane_or_wrong_word_of_pointer_cannot_hide_in_full_batch():
    x, mask = _problem()
    x.load_id(["R4", "[R6]"], mask)
    site = np.flatnonzero(mask)[-1]
    wrong = mask.copy()
    wrong[site] = False
    with pytest.raises(ValueError, match="mask"):
        x.store(["[R10.64]", "R8"], wrong)
    for register in ("R10", "R11"):
        x.variables[register][site] ^= 4
        with pytest.raises(ValueError, match="pointer"):
            x.store(["[R10.64]", "R8"], mask)
        x.variables[register][site] ^= 4
    x.store(["[R10.64]", "R8"], mask)


def test_gate_sign_order_and_single_wrong_product_must_block_publication():
    x, mask = _problem()
    x.tags.update({"R0": x.full(0), "R1": x.full(1), "R2": x.full(2), "R3": x.full(3)})
    with pytest.raises(ValueError):
        x.symbolic("FMUL.FTZ", ["R6", "R2", path.LOG2E[1:]], mask)
    with pytest.raises(ValueError):
        x.symbolic("FMUL.FTZ", ["R6", "R0", path.LOG2E], mask)
    x.symbolic("FMUL.FTZ", ["R6", "R2", path.LOG2E], mask)
    x.symbolic("MUFU.EX2", ["R6", "R6"], mask)
    x.symbolic("FADD.FTZ", ["R6", "R6", "1"], mask)
    x.symbolic("MUFU.RCP", ["R6", "R6"], mask)
    with pytest.raises(ValueError):
        x.symbolic("FMUL.FTZ", ["R6", "R6", "R3"], mask)
    x.symbolic("FMUL.FTZ", ["R6", "R6", "R2"], mask)
    with pytest.raises(ValueError, match="pair"):
        x.symbolic("FMUL.FTZ", ["R6", "R6", "R1"], mask)
    x.symbolic("FMUL.FTZ", ["R6", "R6", "R0"], mask)
    assert x.tag("R6", mask) == 14
    x.tags["R6"][np.flatnonzero(mask)[0]] = 15
    with pytest.raises(ValueError, match="lineage"):
        x.tag("R6", mask)


def test_all_lookup_tables_and_each_bit_combination_have_vendor_operand_order():
    # The canonical three source bytes enumerate every three-input row once.
    # The output must reproduce the immediate, including 0xf8 (a | b&c).
    inputs = (0xF0F0F0F0, 0xCCCCCCCC, 0xAAAAAAAA)
    worker, _ = _problem()
    for i, word in enumerate(inputs):
        worker.put(f"R{i}", worker.full(word), worker.active)
    for code in range(256):
        expected = code * 0x01010101
        assert path.links._table(*inputs, code) == expected
        worker.operation(
            "LOP3.LUT", ["R12", "R0", "R1", "R2", hex(code), "!PT"], worker.active
        )
        assert np.all(worker.word("R12") == expected)
        worker.operation(
            "LOP3.LUT", ["P1", "RZ", "R0", "R1", "R2", hex(code), "!PT"], worker.active
        )
        assert np.all(worker.word("P1") == int(code != 0))
    assert path.links._table(1, 0, 0, 0xF8) == 1
    assert path.links._table(0, 0, 1, 0xF8) == 0


def test_only_the_pair_read_from_the_zero_register_initializes_the_counter():
    worker, _ = _problem()
    worker.v.start = 1
    worker.v.code = [("", "CS2R", ["R12", "SRZ"])]
    worker.visit(0, 0)
    assert np.all(worker.word("R12") == 0) and np.all(worker.word("R13") == 0)
    for p, r, s in (("@P0", "R12", "SRZ"), ("", "R13", "SRZ"), ("", "R12", "SR_TID.X")):
        worker.v.code[0] = (p, "CS2R", [r, s])
        with pytest.raises(ValueError):
            worker.visit(0, 0)


def test_retirement_can_precede_register_arithmetic_but_never_a_real_load():
    # A latch consists of a conditional call and an unconditional loop back.
    barrier = ("", path.machine.BAR, ["0x0"])
    read = ("", path.machine.LD, ["R4", "[R8]"])
    local = ("", path.machine.FUSED, ["R2", "R3", "R4", "R5"])
    pre = ("", "DEPBAR.LE", ["SB0", "0x0"])
    code = [
        ("", "CS2R", ["R2", "SRZ"]),
        pre,
        barrier,
        read,
        barrier,
        local,
        ("@!P0", "CALL.REL.NOINC", ["0x80"]),
        ("", "BRA", ["0x10"]),
        ("", "EXIT", [""]),
    ]
    assert path.links.boundaries(code) == (1, 2, 4, 7)
    for at, value in (
        (5, read),
        (5, ("@P1", *local[1:])),
        (5, ("", "STG.E", ["[R2.64]", "R3"])),
        (1, read),
        (4, local),
    ):
        bad = code.copy()
        bad[at] = value
        with pytest.raises(ValueError):
            path.links.boundaries(bad)
