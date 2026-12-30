"""Synthetic dataflow slices must prove byte identity before awarding a shorter path."""

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_scale666_rank as grade


def block(mask):
    rows = []

    def add(op, *args):
        rows.append(("", op, list(args)))

    for i in range(2):
        add("LDG.E.128", "R4", "[R8.64]")
        if not mask & 4:
            add("SHF.R.U32.HI", "R12", "RZ", "0x10", "R4")
            add("PRMT", "R13", "R4", "0x5410", "R12")
        add("HMUL2", "R14", "R4" if mask & 4 else "R13", "-1", "1")
        for r in ("R5", "R6"):
            add("LOP3.LUT", "R15", r, "0x3f3f3f3f", "RZ", "0xc0", "!PT")
            for x in range(4):
                if x in (1, 2) and mask & (1 << (x - 1)):
                    add("PRMT", "R17", "R15", hex(0x4440 + x), "RZ")
                else:
                    if x:
                        add("SHF.R.U32.HI", "R17", "RZ", hex(8 * x), "R15")
                    if x != 3:
                        add(
                            "LOP3.LUT",
                            "R17",
                            "R17" if x else "R15",
                            "0xff",
                            "RZ",
                            "0xc0",
                            "!PT",
                        )
                add("I2F.F16", "R18", "R17")
    return rows


def test_transport_counts_the_correct_slice_and_refuses_other_ablation_labels():
    for mask in range(8):
        rows = block(mask)
        proof = grade.extract.trace(rows, mask)
        assert proof["count"] == 28 - 4 * mask.bit_count()
        assert len(proof["codes"]) == 16 and len(proof["pairs"]) == 2
        for other in range(8):
            if mask != other:
                with pytest.raises(ValueError):
                    grade.extract.trace(rows, other)
        for pc in proof["sites"]:
            revised = rows[:]
            revised[pc] = ("", "NOP", [""])
            with pytest.raises(ValueError):
                grade.extract.trace(revised, mask)


def test_damaged_word_or_wrong_byte_cannot_borrow_a_matching_site_count():
    rows = block(7)
    n = len(rows)
    desc = {"start": 0, "end": n - 1, "sites": n, "body": sha(encode(rows))}
    report = {
        "physical_words": desc["body"],
        "inherited": dict.fromkeys(grade.prior.MODES, desc),
    }
    proof, reasons = grade.observe(rows, report, 7)
    assert not reasons and len(proof) == 3
    bad = rows[:]
    i = next(i for i, t in enumerate(rows) if t[1] == "PRMT")
    bad[i] = ("", "PRMT", ["R17", "R15", "0x4442", "RZ"])
    with pytest.raises(ValueError):
        grade.observe(bad, report, 7)
    with pytest.raises(ValueError):
        grade.extract.trace(bad, 7)
    bad = rows[:]
    bad[1] = ("", "HMUL2", ["R14", "R5", "-1", "1"])
    with pytest.raises(ValueError):
        grade.extract.trace(bad, 7)
    with pytest.raises(ValueError):
        grade.summary({}, {}, {}, [], tuple("73561204"))
