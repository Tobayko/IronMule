"""A matched instruction histogram must not conceal a broken value chain."""

import pytest

from ironmule import expert_swiglu_path as checks


def example():
    return [
        ("", "FMUL.FTZ", ["R0", "R25", checks.COEFFICIENT]),
        ("", "MUFU.EX2", ["R0", "R0"]),
        ("", "FADD.FTZ", ["R1", "R0", "1"]),
        ("", "MUFU.RCP", ["R1", "R1"]),
        ("", "FMUL.FTZ", ["R25", "R25", "R1"]),
        ("", "FMUL.FTZ", ["R25", "R26", "R25"]),
        ("", "STG.E", ["[R2.64]", "R25"]),
    ]


def test_ordered_operands_and_overwrites():
    stream = example()
    witness = checks.trace(stream, 1)
    assert witness == (checks.Product("store", "R25", "R26", tuple(range(7))),)
    for i, (_, _, args) in enumerate(stream):
        for j in range(1, len(args)):
            altered = example()
            altered[i][2][j] = "R71"
            with pytest.raises(ValueError):
                sinks = checks.trace(altered, 1)
                checks.producers(
                    [("", "FFMA.FTZ", [r, "R1", "R3", "R4"]) for r in ("R25", "R26")],
                    sinks,
                )
    for index, name in (
        (1, "R0"),
        (2, "R0"),
        (3, "R1"),
        (4, "R25"),
        (5, "R26"),
        (6, "R25"),
    ):
        wrong = example()
        wrong.insert(index, ("@!P6", "IMAD", [name, "R3", "R1", "R5"]))
        with pytest.raises(ValueError):
            checks.trace(wrong, 1)
    for i in range(len(stream)):
        wrong = example()
        _, op, args = wrong[i]
        wrong[i] = ("@P1", op, args)
        with pytest.raises(ValueError):
            checks.trace(wrong, 1)


def test_second_half_wide_overwrite_and_late_shuffle_change_the_source():
    sinks = checks.trace(example(), 1)
    loop = [("", "FFMA.FTZ", [r, "R1", "R3", "R4"]) for r in ("R25", "R26")]
    assert checks.producers(loop, sinks) == ((0, 1),)
    for clobber in (
        ("", "IMAD.WIDE.U32", ["R24", "R0", "R9", "R2"]),
        ("", "SHFL.IDX", ["PT", "R25", "R3", "RZ", "0x1c1f"]),
        ("", "LDSM.16.M88.4", ["R24", "[R0]"]),
        ("", "LDG.E.128", ["R24", "[R0.64]"]),
        ("@P1", "FFMA.FTZ", ["R26", "R1", "R3", "R4"]),
    ):
        with pytest.raises(ValueError):
            checks.producers(loop + [clobber], sinks)
    with pytest.raises(ValueError):
        checks.trace(example() + example(), 2)
