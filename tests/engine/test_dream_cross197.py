"""Crossed synthetic route assignments and negative scheduling controls."""

from collections import Counter
from itertools import product

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_cross197 as d
from lab.portable_gpu import dream_cross198 as native
from lab.portable_gpu import dream_cross199 as lab


@pytest.mark.parametrize(("n", "j"), [(26, 8), (110, 8), (58, 16), (298, 16)])
def test_two_factors_change_exactly_two_rows_and_preserve_both_projections(n, j):
    groups, stats = d.design(n, j)
    entries = []
    for group, record in zip(groups, stats, strict=True):
        paired = []
        for picks in group:
            assert all(len(set(picks[i : i + 8])) == 8 for i in range(0, len(picks), 8))
            counts = Counter(picks)
            paired.append(
                (
                    sum((c + j - 1) // j for c in counts.values()),
                    sum(c * (c - 1) // 2 for c in counts.values()),
                )
            )
            entries.append((picks, picks))
        tiles, pairs = paired[0]
        assert paired == [
            (tiles + t, pairs + 2 * j * c) for t, c in product(range(2), repeat=2)
        ]
        assert all(
            len(p) == 2 and p[0] // 8 < n // 2 <= p[1] // 8 for p in record["changes"]
        )
    # The independent 39-layer decoder checks both Q4 and Q5 directions.
    key = sha(b"diagnostic")
    packet = d.vectors.packet((entries * 4)[:39], n, j, key)[1]
    result, identity = d.cohort.route_rows(packet, n, j, key)
    assert identity and [r["cost"] for r in result[:12]] == [
        s for g in stats for s in g["cells"]
    ]


def test_one_pick_cannot_change_active_tiles_at_constant_pairs():
    # A transfer a,b -> a-1,b+1 changes pair count by b-a+1.
    for a, b in product(range(1, 111), range(110)):
        delta = (
            (a - 1) * (a - 2) // 2
            + (b + 1) * b // 2
            - a * (a - 1) // 2
            - b * (b - 1) // 2
        )
        if not delta:
            assert (a - 1, b + 1) == (b, a)


def test_same_histogram_does_not_authorize_replacing_one_layout():
    a, b, _ = [d.quartet(110, 8, m) for m in d.MODES]
    assert Counter(a[2]) == Counter(b[2])
    with pytest.raises(ValueError, match="changed controls"):
        d.validate((a[0], a[1], b[2], a[3]), 110, 8)
    with pytest.raises(ValueError, match="lost active slot"):
        d.validate((a[0], a[2], a[1], a[3]), 110, 8)


def test_conditional_work_rejects_pair_count_as_tile_count():
    _, s = d.design(110, 8)
    designs = [{"n": 110, "width": 8, "extra": False, "arms": s}]
    a, b, c, e = lab.logical(designs)
    assert (a["active"], a["pairs"]) == (163, 4296)
    assert a["pairs"] + 16 == b["pairs"]
    for role, ctas, blocks in (("q4", 8, 8192), ("q5", 16, 4096)):
        assert a[role] == b[role] and c[role] == e[role]
        assert c[role]["ctas"] - a[role]["ctas"] == ctas
        assert c[role]["block_visits"] - a[role]["block_visits"] == blocks


def test_reject_byte_corruption_in_every_native_output_section():
    _, s = d.design(110, 8)
    designs = [{"n": 110, "width": 8, "extra": False, "arms": s}]
    payload, records = native.expected(designs)
    assert records[0]["writes"][:4] == [0, 6, 7, 13]
    for index in (0, 366 * 16, 366 * 16 + 880 * 4, len(payload) - 1):
        changed = bytearray(payload)
        changed[index] ^= 1
        with pytest.raises(ValueError, match="native mapper"):
            native.check_maps(bytes(changed), designs)


def test_predecessor_and_position_have_to_be_balanced_jointly():
    a, b = lab.sequences(False), lab.sequences(True)
    assert [lab.inventory(row) for row in (a, b)] == [16, 64]
    assert [sum(map(len, row)) for row in (a, b)] == [80, 80]
    assert lab.nuisance(a)["diagonal"] == 12
    assert lab.nuisance(b) == lab.contrasts([0] * 4)
    with pytest.raises(ValueError, match="joint coverage"):
        lab.collect(a, lab.synthetic(a, [0] * 4))


@pytest.mark.parametrize(
    "defect",
    [
        "removed_primer",
        "duplicate",
        "reordered_control",
        "nan",
        "boolean",
        "wrong_phase",
    ],
)
def test_crossover_requires_all_controls_and_primers(defect):
    rows = lab.sequences(True)
    events = lab.synthetic(rows, [0, -3, 5, -4])
    if defect == "removed_primer":
        events.pop(0)
    if defect == "duplicate":
        events[3] = events[2].copy()
    if defect == "reordered_control":
        events[80:160], events[240:320] = events[240:320], events[80:160]
    if defect == "nan":
        events[109][-1] = float("nan")
    if defect == "boolean":
        events[0][0] = False
    if defect == "wrong_phase":
        events[-1][3] = 0
    with pytest.raises(ValueError):
        lab.collect(rows, events)


def test_interaction_kept_even_when_treatment_effect_reverses():
    rows = lab.sequences(True)
    summary = lab.collect(rows, lab.synthetic(rows, [0, -3, 5, -4]))
    assert len(summary["comparisons"]) == 4
    for result in summary["comparisons"]:
        assert result["effects"] == {
            "T": [80, -16],
            "C": [-48, -144],
            "interaction": -96,
            "diagonal": -64,
        }
    assert not summary["qualified"] and summary["training_labels"] == 0


def test_exact_writes_reject_duplicate_even_if_count_and_end_state_match():
    import struct

    _, arms = d.design(110, 8)
    fixtures = [{"n": 110, "width": 8, "extra": False, "arms": arms}]
    raw, _ = native.expected(fixtures)
    mutations = bytearray(raw)
    offset = 4 * (366 * 16 + 880 * 8)
    no_op, writes, first, second = struct.unpack_from("<4i", raw, offset)
    assert (no_op, writes) == (0, 6) and first != second
    struct.pack_into("<i", mutations, offset + 12, first)
    with pytest.raises(ValueError, match="native mapper"):
        native.check_maps(bytes(mutations), fixtures)


def test_pure_nuisance_is_cancelled_in_both_orders():
    rows = lab.sequences(True)
    report = lab.collect(rows, lab.synthetic(rows, [0] * 4))
    assert [(r["trial"], r["control"]) for r in report["comparisons"]] == [
        (1, 0),
        (1, 2),
        (3, 4),
        (3, 5),
    ]
    assert all(r["effects"] == lab.contrasts([0] * 4) for r in report["comparisons"])
