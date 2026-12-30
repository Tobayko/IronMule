"""Refuse cache aliases, stale recurrent copies and false archive attribution."""

import struct
from copy import deepcopy

import pytest

from lab.portable_gpu import dream_cache145 as cache
from lab.portable_gpu import dream_history146 as history
from lab.portable_gpu import dream_restore146 as restore
from lab.portable_gpu import dream_state147 as costs


def words(*items):
    return struct.pack(f"<{len(items)}H", *items)


def sample():
    # A two-row decode in which state destinations are swapped. K/V stay
    # on the request streams. A third, unrelated stream must not move.
    tails = [1, 2, 0, 3] + [0] * 12
    before = (1, 0, -1, 2) + (-1,) * 12
    rows = [[0, 55, 1], [1, 26, 1]]
    data = [2, 2, 256, 0, 2, 0, 55, 55, 1050, 1050, 1, 0, *tails]
    return data, rows, before


def test_recurrent_sources_follow_owners_after_swap():
    data, rows, before = sample()
    tails, proof = cache.transition(cache.Reader(words(*data)), rows, before)
    assert proof["moves"] == 2
    assert tails[:4] == (0, 1, -1, 2)


@pytest.mark.parametrize(
    ("i", "bad", "error"),
    [
        (1, 1, "extent"),
        (2, 512, "attention"),
        (3, 14, "destination"),
        (4, 3, "extent"),
        (5, 1, "source"),
        (6, 56, "K/V"),
        (9, 26, "K/V"),
        (10, 0, "source"),
        (12, 2, "ambiguous"),
        (14, 4, "unrelated"),
        (15, 0, "unrelated"),
    ],
)
def test_one_corrupt_field_cannot_pass(i, bad, error):
    raw, rows, before = sample()
    raw[i] = bad
    with pytest.raises(ValueError, match=error):
        cache.transition(cache.Reader(words(*raw)), rows, before)


def test_matching_k_and_v_are_insufficient():
    raw, rows, before = sample()
    raw[6] = raw[7] = 56
    with pytest.raises(ValueError, match="K/V"):
        cache.transition(cache.Reader(words(*raw)), rows, before)


def test_cold_prompt_must_not_borrow_occupied_state():
    # Start request 1, but use an already active zero source.
    data = [2, 1, 256, 1, 1, 1, 1024, 1024, 1025, 1025, 0, 1, 2] + [0] * 14
    with pytest.raises(ValueError, match="existing state"):
        cache.transition(
            cache.Reader(words(*data)), [[1, 0, 0], [1, 1, 1]], (0,) + (-1,) * 15
        )


def test_truncation_detected_at_every_boundary():
    data, rows, before = sample()
    raw = words(*data)
    for stop in range(len(raw)):
        with pytest.raises(ValueError, match="metadata"):
            cache.transition(cache.Reader(raw[:stop]), rows, before)


def test_mismatched_release_order_changes_live_position_map():
    raw = words(0xC146, 0, 0, 2, 2, 3, 3, 4, 0, 5, 1, 4, 5, 6)
    with pytest.raises(ValueError, match="reuse"):
        history.removals(cache.Reader(raw))


def contrasts():
    original = []
    repaired = []
    for order in (0, 1):
        for slot in (0, 1, 7, 12):
            for length in (55, 255):
                for delta in (-1, 0, 1, 2, 3):
                    cell = length + delta if slot and delta in (1, 2) else length
                    row = {
                        "order": order,
                        "id": slot,
                        "length": length,
                        "delta": delta,
                        "control": [length, 256],
                        "reset": [length, 256],
                        "test": [cell, 512 if cell >= 256 else 256],
                    }
                    original.append(row)
                    repaired.append(dict(row, test=[length, 256]))
    return original, repaired


def test_repair_requires_concordant_controls_and_unchanged_unaffected_cases():
    original, fixed = contrasts()
    score = history.compare(original, fixed)
    assert score["moved"] == 24 and score["wider"] == 12
    for i, name in [(0, "reset"), (23, "test"), (79, "control"), (41, "id")]:
        broken = deepcopy(fixed)
        broken[i][name] = None
        with pytest.raises(ValueError, match="residual"):
            history.compare(original, broken)
    with pytest.raises(ValueError, match="missing"):
        history.compare(original[:-1], fixed[:-1])
    with pytest.raises(ValueError, match="residual"):
        history.compare(original, original)


def test_no_patch_for_other_checkout_or_second_application():
    with pytest.raises(ValueError, match="upstream"):
        restore.patch(b"head = it->v_heads_old[s];")
    with pytest.raises(ValueError, match="upstream"):
        restore.patch(b"head = it->v_heads_old[sinfo.strm[s]];")
    with pytest.raises(ValueError, match="harness"):
        restore.harness(b"arbitrary", b"extension")


@pytest.mark.parametrize("width", [2, 5, 6, 7, 16])
def test_gather_vector_boundary_and_unambiguous_time(width):
    # 122 row kernels. Two copy kernels overlap each other for two units.
    # A Q4 kernel competes for two of those units. Count them only once.
    names = [
        (costs.GATHER, [width, 8, 1], [256, 1, 1]),
        (costs.GATHER, [width, 512, 1], [256, 1, 1]),
        (costs.GATHER, [width, 96 if width < 6 else 24, 1], [256, 1, 1]),
        (costs.STORE, [], []),
        (costs.COPY, [], []),
        ("mul_mat_q<(ggml_type)12,", [], []),
    ]
    ids = [0] * 2 + [1] * 30 + [2] * 30 + [3] * 20 + [4] * 38
    events = [[i, 1, idx] for i, idx in enumerate(ids)]
    events.extend([[120, 4, 4], [122, 4, 4], [122, 2, 5]])
    batch = {"events": events, "span_ns": 130}
    actual = costs.split(batch, names, [width])
    assert sum(actual.values()) == 130
    assert {
        "gather": 62,
        "store": 20,
        "copy": 42,
        "q4": 0,
        "mixed": 2,
        "uncovered": 4,
    } == {k: actual[k] for k in ("gather", "store", "copy", "q4", "mixed", "uncovered")}
    names[2][1][1] = 24 if width < 6 else 96
    with pytest.raises(ValueError, match="row operations"):
        costs.split(batch, names, [width])
