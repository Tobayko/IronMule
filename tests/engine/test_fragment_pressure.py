"""Small independent path oracles for the register-pressure adviser."""

from itertools import product
from types import SimpleNamespace

import pytest

from ironmule import register_flow as flow
from lab.portable_gpu import dream_fragments468_flow as frag


def test_each_read_has_an_unclobbered_path_even_across_a_back_edge():
    # One register, every read/write combination, a two-way split and a backedge.
    # Bounded forward paths suffice. A repeated node on a surviving path
    # to the first read can always be removed.
    for flags in product(range(6), repeat=4):
        ops = tuple(
            flow.Effect("op", v & 1, int(v >= 2), v >= 4, edges)
            for v, edges in zip(flags, ((1, 2), (3,), (0, 3), ()), strict=True)
        )

        def witness(i, visited, ops=ops):
            if i in visited:
                return False
            op = ops[i]
            return bool(
                op.reads
                or (
                    (op.conditional or not op.writes)
                    and any(witness(k, visited | {i}) for k in op.edges)
                )
            )

        expected = tuple(int(witness(i, set())) for i in range(len(ops)))
        assert flow.live_in(ops, 1) == expected == flow.witness(ops, 1)


def test_branch_never_combines_the_labels_of_incompatible_producers():
    ops = (
        flow.Effect("split", 0, 0, True, (1, 2)),
        flow.Effect("a", 0, 3, False, (3,)),
        flow.Effect("b", 0, 3, False, (3,)),
        flow.Effect("sink", 3, 0, False, ()),
        flow.Effect("dead", 15, 0, False, ()),
    )
    s = flow.profile(ops, 4, begin=0, end=5)
    assert s["reachable"] == 4 and s["peak_sites"] == [3]
    assert s["first_peak_producers"] == {"incoming_or_join": 2}
    assert s["header_live"] == 0 and s["machine_peak"] == 2
    assert s["entry_words"] == 0 and s["live_word_sites"] == 2
    with pytest.raises(ValueError):
        flow.profile(ops, 4, begin=4, end=5)


def test_predicate_correlations_are_proved_only_until_a_flag_is_overwritten():
    def case(writer, between, reader):
        code = [(writer, "", []), ("", "", []), (reader, "", [])]
        rows = (
            flow.Effect("Add", 0, 1, True, (1,)),
            flow.Effect(between, 0, 0, False, (2,)),
            flow.Effect("Scale", 1, 0, True, ()),
        )
        return frag.prove_entry(
            code, SimpleNamespace(row=lambda i: (0, 0, 0, 0, 320)), rows, 1
        )

    assert case("@!P0", "Add", "@!P0") == 1
    assert case("@P1", "NeAnd", "@P1") == 1
    for cause in (
        ("@!P0", "NeAnd", "@!P0"),
        ("@P0", "Add", "@!P0"),
        ("@P0", "Add", "@P6"),
    ):
        with pytest.raises(ValueError, match="uninitialized"):
            case(*cause)


def test_every_predicate_assignment_and_changed_flag_propagates():
    for k, i in product(range(7), range(128)):
        p = frag._enabled(f"@P{k}")
        assert p & frag._enabled(f"@!P{k}") == 0
        assert p | frag._enabled(f"@!P{k}") == frag.ALL
        assert bool(p & 1 << i) == bool(i & 1 << k)
        assert frag._unknown(1 << i, [k]) == 1 << i | 1 << (i ^ (1 << k))


def test_matrix_words_and_address_pairs_cannot_be_charged_as_scalars():
    for move in [
        (
            "Dot",
            (8, 12, 16),
            ("IMMA.16832.S8.S8", ["R8", "R12.ROW", "R16.COL", "RZ"]),
            15 << 12 | 3 << 16,
            15 << 8,
        ),
        (
            "Copy",
            (4, 8),
            ("LDGSTS.E.BYPASS.128", ["[R4]", "[R8.64]"]),
            1 << 4 | 3 << 8,
            0,
        ),
        (
            "Wide",
            (12, 3, 7, 10),
            ("IMAD.WIDE", ["R12", "R3", "R7", "R10"]),
            1 << 3 | 1 << 7 | 3 << 10,
            3 << 12,
        ),
        ("Matrix", (12, 6), ("LDSM.16.M88.4", ["R12", "[R6]"]), 1 << 6, 15 << 12),
    ]:
        kind, args, ins, reads, writes = move
        assert (
            frag._typed(kind, args, 32)
            == frag._lexical(("", *ins), 32)
            == (reads, writes)
        )
        with pytest.raises(ValueError):
            frag._typed(kind, args[:-1], 32)
    for begin, width, end in (
        (4, 4, 7),
        (3, 2, 8),
        (True, 1, 4),
        (0, 3, 9),
        (0, 4, 256),
    ):
        with pytest.raises(ValueError):
            flow.mask(begin, width, end)
    for edges in ((-1,), (True,), (4,), (0, 0)):
        with pytest.raises(ValueError):
            flow.live_in((flow.Effect("jump", 0, 0, False, edges),), 32)
    with pytest.raises(ValueError):
        frag._typed("unknown", (0, 1), 2)


def test_extended_words_do_not_silently_disappear_from_counts():
    pair = flow.mask(252, 2, 255)
    ops = (
        flow.Effect("write", 0, pair, False, (1,)),
        flow.Effect("matrix", pair | ((1 << 129) - 1), 0, False, ()),
    )
    info = flow.profile(ops, 255, begin=0, end=2)
    assert (
        info["entry_words"] == 129
        and info["region_peak"] == 131
        and info["above_128"] == 2
    )
    assert info["first_peak_producers"] == {"incoming_or_join": 129, "write": 2}
