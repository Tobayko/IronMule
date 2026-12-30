"""Independent algebra, clock and exclusion checks. No executable is loaded."""

import copy

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_slab_ir as ir
from lab.portable_gpu import dream_slab_learn as learn
from lab.portable_gpu import dream_slab_study as study
from lab.portable_gpu import dream_slab_verify as audit
from lab.portable_gpu import dream_slab_worker as worker


def test_each_lane_reaches_the_last_segment_once_across_the_padding_and_cache_boundaries():
    assert len(set(ir.universe())) == 8
    for i, plan in enumerate(ir.universe()):
        text = ir.emit(plan)
        assert f"cost.signature={audit.TAGS[i]}LL" in text
        assert text.count("++cost.carry") == int(plan.continued)
        assert text.count("_mm512_fmadd_ps") == 12
        if plan.continued:
            for depth in (64, 128):
                assert plan.footprint(depth)["sum_bytes"] <= 16384
                b = plan.shape.columns
                a = plan.pairs
                width = plan.window_tiles * b
                for n in (2, b, b + 1, width - 1, width, width + 1, 319, 320):
                    outputs = []
                    for start in range(0, n, width):
                        partial = {}
                        for base in range(0, depth, 16):
                            for j in range(start, min(n, start + width), b):
                                for c in range(b):
                                    for r in range(a):
                                        key = (j + c - start) * a + r
                                        assert 0 <= key < width * a
                                        assert partial.get(key, 0) == base
                                        if base + 16 != depth:
                                            partial[key] = base + 16
                                        elif j + c < n:
                                            outputs.append((j + c, r))
                    assert outputs == [(j, r) for j in range(n) for r in range(a)]
    with pytest.raises(ValueError):
        ir.emit("arbitrary")
    for args in ((1, True, False), (2, 0, False), (2, True, 1)):
        with pytest.raises(ValueError):
            ir.Plan(*args)


def test_same_arm_predecessors_and_positions_in_each_independent_panel():
    assert worker.CHUNKS == audit.SPLIT and audit.WIDTHS == worker.WIDTHS
    assert worker.LAYERS == audit.SHAPES and worker.STRESS == audit.EDGES
    for kind, (_, _, count) in enumerate(audit.SHAPES):
        for j in range(count):
            for first in (0, 8):
                schedules = []
                for i in range(first, first + 8):
                    seq = worker.schedule("timed", i, kind, j)
                    assert seq == audit.schedule("timed", i, kind, j)
                    assert all(
                        seq[p : p + 6] == [0, seq[p + 1], 0, seq[p + 1], 0, 0]
                        for p in range(0, 48, 6)
                    )
                    schedules.append(seq[1::6])
                audit.balanced(schedules)
                with pytest.raises(ValueError):
                    audit.balanced(schedules[:-1] + [schedules[0]])


def test_missing_carry_or_foreign_program_cannot_be_counted_as_a_real_execution():
    tiles = 256 * 10
    x = [
        100,
        102,
        104,
        121,
        5,
        21,
        2,
        1024,
        tiles,
        0,
        55 * 1024,
        0,
        0,
        audit.TAGS[1],
        tiles * 7,
    ]
    y = [101, 103, 105, 120, 8, 22, *x[6:]]
    assert audit.workers([x, y], 99, 122, 55, 2, 0) == [2, 21, 30, 17, 2, tiles * 14]
    for index, value in (
        (0, 104),
        (1, 100),
        (3, 123),
        (4, 22),
        (6, 3),
        (7, 2048),
        (8, tiles - 1),
        (9, 1),
        (10, 0),
        (11, 1),
        (12, 1),
        (13, audit.TAGS[2]),
        (14, tiles * 7 - 1),
    ):
        changed = y.copy()
        changed[index] = value
        with pytest.raises(ValueError):
            audit.workers([x, changed], 99, 122, 55, 2, 0)
    with pytest.raises(ValueError):
        audit.workers([x, y], 99, 122, 55, 2, 1)


def fake_measurements(ids, late_loss=None):
    """Make the validation winner differ deliberately from the frozen nominee."""
    values = {}
    for i in ids:
        blocks = []
        for kind, (_, _, count) in enumerate(audit.SHAPES):
            layers = []
            for j in range(count):
                seq = []
                for arm in audit.schedule("timed", i, kind, j):
                    cost = 1000 if not arm else 600 + 10 * arm
                    if arm == 1 and i == late_loss and j == count - 1 and kind == 0:
                        cost = 1200
                    carry = 1 if arm and audit.PROGRAMS[arm - 1]["continued"] else 0
                    seq.append(
                        [arm, cost, cost + 1, cost - 3, 2, carry, cost + 9, cost + 12]
                    )
                layers.append(seq)
            blocks.append(layers)
        values[i] = blocks
    return values


def test_nested_replay_buys_all_controls_and_never_renominates_on_the_evaluation_set():
    training, _ = study.screen(fake_measurements(learn.TRAIN), forward=False)
    held, _ = study.screen(fake_measurements(learn.VALID, 15), forward=True)
    hardware, design = sha(b"CPU"), sha(b"schedule")
    frozen, state = learn.freeze(training, hardware, design)
    assert frozen["nominated"] == [1, 1]
    result, paths = learn.replay(training, held, frozen, state)
    assert result["separate_engine_screen"] == [None, 1]
    assert result["vetoed_cases"] == [[15], []]
    assert result["decision"] == "reject_and_pause"
    assert (
        not result["training_from_holdout"] and not result["g2"] and not result["adopt"]
    )
    assert all(len(t["methods"]["random"]) == 336 for t in paths)
    values = study.response(held)
    assert (
        sum(v.elapsed for v in values.values())
        == held["acquisition_ns"]
        > held["measured_ns"]
    )
    assert not values[15, 0, 1].success and values[15, 0, 1].saving > 0
    poisoned = copy.deepcopy(state)
    poisoned["bank"]["hardware"] = sha(b"second")
    with pytest.raises(ValueError):
        learn.replay(training, held, frozen, poisoned)
    with pytest.raises(ValueError):
        learn.seed(values, hardware, design)
    with pytest.raises(ValueError):
        learn.freeze(held, hardware, design)
