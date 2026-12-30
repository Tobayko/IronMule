"""Exercise the schedule and signed contraction independently of native code."""

from hashlib import sha256
from itertools import product

import pytest

from lab.portable_gpu import dream_colpair_cpu as cpu
from lab.portable_gpu import dream_colpair_ir as ir


def test_all_widths_cover_each_output_exactly_once_and_minimize_declared_cost():
    seen = set()
    for p in ir.universe():
        schedule = ir.codebook(p)
        seen.add(tuple(schedule))
        best = [0]
        for extent in range(1, 161):
            # Independent forward relaxation: accumulate the best possible cost
            # per occupied width, without relying on the emitter's reconstruction.
            best.append(
                min(
                    p.price(t) + best[extent - t.pairs]
                    for t in ir.TILES
                    if t.pairs <= extent
                )
            )
        for n in range(2, 321):
            rem = (n + 1) // 2
            cursor = 0
            tiles = []
            output = set()
            while rem:
                rows, pairs = divmod(schedule[rem], 8)
                assert rows in (2, 4) and 1 <= pairs <= min(7, rem)
                tile = ir.Tile(rows, pairs)
                assert tile.registers <= 32
                tiles.append(tile)
                positions = set(
                    product(range(4), range(cursor, min(cursor + 2 * pairs, n)))
                )
                assert output.isdisjoint(positions)
                output.update(positions)
                rem -= pairs
                cursor += 2 * pairs
            assert output == set(product(range(4), range(n)))
            assert tuple(tiles) == ir.route(p, n)
            assert sum(p.price(t) for t in tiles) == best[(n + 1) // 2]
            assert cursor - n == n % 2
    assert len(seen) >= 2


def test_correction_is_exact_for_every_nonwrapping_signed_pair():
    for weight, x in product(range(-128, 128), range(-127, 128)):
        answer = weight * x
        assert answer == (weight + 128) * x - 128 * x
        assert answer == weight * (x + 128) - 128 * weight
        assert abs(4 * answer) < 2**31
    for p in ir.universe():
        body = cpu.emit(p)
        assert f"cost.signature={ir.signature(p)}LL;" in body
        assert body.count("cost.prepared=mono();") == 1
        assert ("y.offset[i]=bias512(q);" in body) == p.unsigned_weight
        assert ("x.offset[i]=bias512(q);" in body) != p.unsigned_weight
        assert ("alternate(raw)" in body) == p.alternate
        assert "if(column+1<n)" in body
    for k in range(2):
        module, _ = cpu.module(k, ir.universe())
        assert "dpbusd" in module and "stripe_" not in module
        assert "if(arm==0 || !supported(b,n))" in module
        assert module.count("cost.signature=") == 8


def test_no_free_source_and_no_uncovered_dispatch():
    policies = ir.universe()
    signatures = [ir.signature(k) for k in policies]
    assert len(set(signatures)) == 8 and min(signatures) > 0
    assert (
        sha256(cpu.emit(policies[1]).encode()).digest()
        != sha256(cpu.emit(policies[2]).encode()).digest()
    )
    for invalid in (False, 0, 1, 1.0, 321):
        with pytest.raises(ValueError):
            ir.route(policies[0], invalid)
    for invalid in (ir.Program, 1, "", None):
        with pytest.raises(ValueError):
            cpu.emit(invalid)
    with pytest.raises(ValueError):
        ir.Program(1, True, False)
    with pytest.raises(ValueError):
        ir.Tile(4, 4)
    with pytest.raises(ValueError):
        cpu.generate(b"changed unit", policies)
    with pytest.raises(ValueError):
        cpu.module(0, policies[::-1])


def test_independent_reader_detects_a_missing_group_or_wrong_terminal_pair():
    from lab.portable_gpu import dream_colpair_verify as check
    from lab.portable_gpu import dream_colpair_worker as runner

    assert runner.CHUNKS == check.SPLIT and runner.WIDTHS == check.WIDTHS
    assert runner.STRESS == check.EDGES and runner.LAYERS == check.SHAPES
    assert ir.SHAPES == check.SHAPES
    assert all(sum(check.sizes(i)) == n for i, n in enumerate(check.WIDTHS))
    for arm, p in enumerate(ir.universe(), 1):
        assert ir.signature(p) == check.TAGS[arm - 1]
        assert [x[0] if x else 0 for x in check.covers(arm)] == ir.codebook(p)
        for n in range(2, 321):
            route = ir.route(p, n)
            assert tuple(t.opcode for t in route) == check.covers(arm)[(n + 1) // 2]
            for k, (_, m, _) in enumerate(ir.SHAPES):
                count = sum(t.calls for t in route) * m // 8
                charge = ir.fingerprint(p, n) * m // 8
                assert (count, charge) == check.accounting(n, arm, m)
                if n in (319, 110, 55, 26, 2):
                    row = [
                        1,
                        3,
                        4,
                        8,
                        2,
                        7,
                        arm,
                        m // 2,
                        count,
                        0,
                        n * m // 2,
                        0,
                        0,
                        ir.signature(p),
                        charge,
                    ]
                    assert check.workers([row, row], 1, 9, n, arm, k) == [
                        arm,
                        7,
                        10,
                        5,
                        0,
                        2 * charge,
                    ]
                    for slot in (8, 13, 14):
                        changed = row.copy()
                        changed[slot] -= 1
                        with pytest.raises(ValueError):
                            check.workers([changed, row], 1, 9, n, arm, k)


def _panel(indices, *, fail_at=None, supported=True):
    """Fabricate intervals to exercise acquisition accounting, never native timing."""
    from lab.portable_gpu import dream_colpair_verify as audit

    batch = {}
    for i in indices:
        layers = []
        for k, (_, m, count) in enumerate(audit.SHAPES):
            group = []
            for j in range(count):
                seq = []
                for a in audit.schedule("timed", i, k, j):
                    cost, work = 1000, 0
                    if a:
                        cost = 750 + 10 * a if supported else 1100
                        work = 2 * audit.accounting(audit.WIDTHS[i], a, m)[1]
                    if (i, k, j, a) == fail_at:
                        cost = 1001
                    seq.append(
                        [a, cost, cost + 1, cost - 3, 2, work, cost + 9, cost + 12]
                    )
                group.append(seq)
            layers.append(group)
        batch[i] = layers
    return batch


def test_forecast_does_not_replace_a_frozen_arm_that_misses_one_held_out_layer():
    from lab.portable_gpu import dream_colpair_learn as contest
    from lab.portable_gpu import dream_colpair_study as study

    training, _ = study.screen(_panel(contest.TRAIN), forward=False)
    frozen, state = contest.freeze(
        training, sha256(b"cpu").hexdigest(), sha256(b"panel").hexdigest()
    )
    assert frozen["nominated"] == [1, 1]
    # The final 301-wide case would otherwise be an apparent success.
    forward, _ = study.screen(
        _panel(contest.VALID, fail_at=(15, 1, 2, 1)), forward=True
    )
    table = study.response(forward)
    assert (
        sum(x.elapsed for x in table.values())
        == forward["acquisition_ns"]
        > forward["measured_ns"]
    )
    assert table[15, 1, 1].saving > 0.04 and not table[15, 1, 1].success
    assert table[15, 1, 2].success
    result, traces = contest.replay(training, forward, frozen, state)
    assert result["separate_engine_screen"] == [1, None]
    assert result["vetoed_cases"] == [[], [15]]
    assert not any(
        result[k]
        for k in ("adopt", "g2", "training_from_holdout", "replicate_coverage")
    )
    assert all(len(p["methods"]["random"]) == 336 for p in traces)
    with pytest.raises(ValueError):
        contest.seed(table, frozen["hardware"], frozen["design"])
    with pytest.raises(ValueError):
        study.screen(_panel(contest.TRAIN), forward=True)


def test_no_support_pauses_search_and_does_not_claim_a_win_from_ties():
    from lab.portable_gpu import dream_colpair_learn as contest
    from lab.portable_gpu import dream_colpair_study as study

    training, _ = study.screen(_panel(contest.TRAIN, supported=False), forward=False)
    frozen, state = contest.freeze(
        training, sha256(b"cpu").hexdigest(), sha256(b"panel").hexdigest()
    )
    assert frozen["nominated"] == [None, None]
    assert all(x["first"]["coverage"] is None for x in frozen["initial"])
    held, _ = study.screen(_panel(contest.VALID, supported=False), forward=True)
    result, paths = contest.replay(training, held, frozen, state)
    assert result["decision"] == "reject_and_pause"
    assert not result["replicate_coverage"]
    assert result["separate_engine_screen"] == [None, None]
    for task in paths:
        [row] = task["methods"]["coverage"]
        assert row["stop_reason"] == "no_supported_improvement"
        assert not row["spent"] and not row["actions"] and row["first"] is None
