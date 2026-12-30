"""An equal count of files cannot disguise an interrupted earlier group."""

import itertools
from dataclasses import FrozenInstanceError

import pytest

from ironmule.trial_prefix import ReceiptSequence


def test_all_partial_inventories_with_a_gap_are_rejected():
    seq = ReceiptSequence(
        (("start-a", "return-a"), ("start-b", "return-b", "monitor-b"), ("seal",))
    )
    names = sum(seq.groups, ())
    expected = {(): 0, names[:2]: 1, names[:5]: 2, names: 3}
    for size in range(len(names) + 1):
        for subset in itertools.combinations(names, size):
            if subset in expected:
                assert seq.prefix(set(subset)) == expected[subset]
            else:
                with pytest.raises(ValueError):
                    seq.prefix(set(subset))
    for other in (
        {"new", "return-a"},
        set(names) | {"unexpected"},
        names[:2],
        frozenset({"start-a", "return-a"}),
    ):
        with pytest.raises(ValueError):
            seq.prefix(other)


def test_bad_identity_aliases_paths_and_unbounded_inventories_cannot_be_sealed():
    for source in (
        (),
        ("x",),
        ((),),
        (("x", "x"),),
        (("x",), ("x",)),
        ([1],),
        ((True,),),
        (("../part",),),
        (("x/y",),),
        (("x\n",),),
        (("x" * 89,),),
        (tuple(str(i) for i in range(257)),),
        tuple((str(i),) for i in range(4097)),
    ):
        with pytest.raises(ValueError):
            ReceiptSequence(source)
    seq = ReceiptSequence((("a",),))
    with pytest.raises(FrozenInstanceError):
        seq.groups = (("b",),)
