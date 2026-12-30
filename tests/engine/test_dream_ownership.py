"""Check claims, counterfeits, readbacks and the intervention's boundary."""

from copy import deepcopy
from dataclasses import asdict

import pytest

from lab.portable_gpu import dream_ownership_cpu as cpp
from lab.portable_gpu import dream_ownership_ir as ir
from lab.portable_gpu import dream_ownership_verify as audit
from lab.portable_gpu import dream_ownership_worker as runner


def test_counter_totals_match_every_legal_shape_and_both_tile_solvers():
    assert runner.CHUNKS == audit.SPLIT and runner.STRESS == audit.EDGES
    assert runner.WIDTHS == audit.WIDTHS and runner.LAYERS == ir.SHAPES == audit.SHAPES
    assert len(set(audit.WIDTHS)) == 16
    assert all(sum(audit.sizes(i)) == n for i, n in enumerate(audit.WIDTHS))
    assert tuple(map(asdict, ir.universe())) == audit.PROGRAMS
    assert tuple(map(ir.signature, ir.universe())) == audit.TAGS
    for a, p in enumerate(ir.universe(), 1):
        for n in range(2, 321):
            route = ir.paired.route(p.numerical, n)
            assert tuple(t.opcode for t in route) == audit.covers(a)[(n + 1) // 2]
            for _, m, _ in audit.SHAPES:
                assert audit.accounting(n, a, m) == (
                    sum(t.calls for t in route) * (m // 8),
                    ir.paired.fingerprint(p.numerical, n) * (m // 8),
                )


def _receipt(a, kind, n=71):
    policy = ir.universe()[a - 1]
    m = ir.SHAPES[kind][1]
    chunks = policy.count(m)
    route = ir.paired.route(policy.numerical, n)
    # Force high imbalance for dynamic work, including chunk 255 for M=4096.
    owners = (
        [0, 1] + [1] * (chunks - 2) if policy.pull else [i % 2 for i in range(chunks)]
    )
    pair = []
    for t in (0, 1):
        mask = [0] * 8
        for j, h in enumerate(owners):
            if h == t:
                mask[j // 32] += 2 ** (j % 32)
        rows = policy.rows * owners.count(t)
        pair.append(
            [
                10 + t,
                12 + t,
                14 + t,
                30 + t,
                5,
                21,
                a,
                rows,
                sum(x.calls for x in route) * rows // 4,
                0,
                n * m // 2,
                0,
                0,
                ir.signature(policy),
                ir.paired.fingerprint(policy.numerical, n) * rows // 4,
                *mask,
            ]
        )
    return pair


def test_dynamic_imbalance_and_static_interleaving_have_complete_receipts():
    for k, (_, m, _) in enumerate(audit.SHAPES):
        for a in range(1, 9):

            def check(pair, a=a, k=k):
                return audit.workers(pair, 8, 35, 71, a, k)

            pair = _receipt(a, k)
            assert check(pair) == [a, 21, 32, 17, 2, 2 * audit.accounting(71, a, m)[1]]
            for tag in (6, 7, 8, 9, 10, 11, 12, 13, 14, *range(15, 23)):
                bad = deepcopy(pair)
                bad[0][tag] += 1
                with pytest.raises(ValueError):
                    check(bad)
            for x in (True, 2**32, -1, 0.0):
                bad = deepcopy(pair)
                bad[1][-1] = x
                with pytest.raises(ValueError):
                    check(bad)
            # Forged ownership with the same union and the same number of rows.
            bad = deepcopy(pair)
            for v in bad:
                v[15] ^= 3
            with pytest.raises(ValueError):
                check(bad)
            if a % 2:
                bad = deepcopy(pair)
                for v in bad:
                    v[15] ^= 12
                with pytest.raises(ValueError):
                    check(bad)


def test_control_or_signed_fallback_cannot_claim_any_computed_row():
    pair = _receipt(2, 0)
    for v in pair:
        v[7:] = [0, 0, 1, 71 * 1024, 0, 0, 0, 0, *([0] * 8)]
    assert audit.workers(pair, 8, 35, 71, 2, 0, wrap=1)[-1] == 0
    pair[1][-1] = 1
    with pytest.raises(ValueError):
        audit.workers(pair, 8, 35, 71, 2, 0, wrap=1)
    with pytest.raises(ValueError):
        audit.workers(pair, 8, 35, 71, 2, 0)


def test_both_entry_points_reset_the_cursor_before_first_barrier_and_share_math():
    programs = ir.universe()
    for k in (0, 1):
        source, hook = cpp.module(k, programs)
        assert source.index("start_claims(t);") < source.index("#pragma omp barrier")
        assert hook.index("start_claims(t);") < hook.index("ggml_barrier(")
        assert source.count("fetch_add(") == 4
        for p in programs:
            arithmetic, driver = cpp.lower(p)
            assert source.count(arithmetic) == 1 and source.count(driver) == 1
            assert ("fetch_add(" in driver) == p.pull
            assert "cost.done[" in driver
    for bad in ((), programs[:7], programs[::-1]):
        with pytest.raises(ValueError):
            cpp.module(1, bad)
    with pytest.raises(ValueError):
        ir.Program(1, True, True)
    with pytest.raises(ValueError):
        cpp.generate(b"foreign", programs)
