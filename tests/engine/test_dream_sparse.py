"""Prevent invalid sparse arithmetic, second-hand labels and accidental promotions."""

import copy
from dataclasses import asdict

import pytest

from lab.portable_gpu import dream_sparse_cpu as build
from lab.portable_gpu import dream_sparse_ir as ir
from lab.portable_gpu import dream_sparse_study as study
from lab.portable_gpu import dream_sparse_verify as check
from lab.portable_gpu import dream_sparse_worker as worker


def test_program_space_has_only_typed_arithmetic_and_no_unbounded_tail():
    programs = ir.universe()
    assert len(set(programs)) == len({p.symbol for p in programs}) == 28
    assert len({ir.emit(p) for p in programs if p.registers <= 32}) == 24
    for p in programs:
        for i in range(1, 8):
            assert sum(p.parts(i)) == i and all(0 < j <= p.reuse for j in p.parts(i))
    for k in (0, -1, 8, 2.0, True):
        with pytest.raises(ValueError):
            ir.Plan(k, ir.TYPES[0], ir.HIGH[0])
        with pytest.raises(ValueError):
            programs[0].parts(k)
    with pytest.raises(ValueError):
        ir.emit(programs[-1])
    with pytest.raises(ValueError):
        ir.Plan(1, "signed_pairs }", "#include")
    with pytest.raises(ValueError):
        build.generate(b"foreign", b"unknown", programs[:2])
    with pytest.raises(ValueError):
        ir.propose({"adopt": True}, ir.ISA)


def test_signed_extremes_fifth_bit_and_fold_order():
    bounds = ir.bounds()
    assert bounds["signed_pair"] == 7936 and bounds["lane_total"] == 7999488
    assert bounds["lane_total"] < 2**23 and bounds["offset_total"] == 2064384
    # Cover all byte-pairs to catch bleed between adjacent 8-bit values
    # under the new 16-bit variable shift, including bit 7 and -128.
    for bit in range(8):
        mask = (1 << bit) * 257
        for word in range(65536):
            shift = ((word >> bit) & 257) << 4
            predicate = ((word & mask) >> bit) << 4
            assert (
                shift
                == predicate
                == sum((16 if (word >> j) & (1 << bit) else 0) << j for j in (0, 8))
            )
    # Each candidate lane must fold the identical four-byte signed dot
    # from both halves of all four slabs before conversion to FP32.
    for lane in range(8):
        scalar = [32 * group + 4 * lane + j for group in range(8) for j in range(4)]
        vector = [
            64 * k + 4 * idx + j
            for idx in (lane, lane + 8)
            for k in range(4)
            for j in range(4)
        ]
        assert sorted(vector) == scalar and len(set(vector)) == 32
        assert sum(31 * 128 * 63 for _ in scalar) == bounds["lane_total"]


def test_expert_ledger_keeps_oversized_experts_in_the_original_path():
    counts = [1, 2, 3, 4, 5, 6, 7, 8, 12] + [0] * 247
    source = {
        "assignments": counts,
        **{
            k: c * 64
            for k, c in zip(("x", "y", "output", "routing"), "1234", strict=True)
        },
    }
    # The counts describe 48 assignments but include fan-in 12, impossible for six rows.
    with pytest.raises(ValueError, match="expert count"):
        check.distribution(source, 6)
    record = study.charges(counts)
    assert record["histogram"] == [1] * 7 and record["activations"] == 28
    assert record["tiled"] == 20 and record["weight_decodes_shared"] == 10 * 4096
    counts[9:17] = [6] * 8
    assert check.distribution(source, 12) == [12, 15, 76, 20]
    for v in (6.0, True, -1, 13):
        with pytest.raises(ValueError):
            check.distribution(
                source | {"assignments": counts[:9] + [v] + counts[10:]}, 12
            )
    with pytest.raises(ValueError):
        check.distribution(source | {"routing": source["x"]}, 12)
    with pytest.raises(ValueError):
        check.distribution(source, 12, synthetic=True)


def test_workers_require_both_halves_and_unique_coverage():
    shape = [1, 8, 8, 0]
    a = [100, 110, 160, 20, 71, 3, *shape, 8192, 8192, 0, 0]
    b = [105, 116, 152, 42, 80, 3, *shape, 8192, 8192, 0, 0]
    assert check.workers([a, b], 99, 175, 3, shape) == [3, 60, 89, 36, 14]
    for idx, value in (
        (0, 111),
        (1, 104),
        (2, 180),
        (3, 71),
        (5, 0),
        (6, 2),
        (7, 7),
        (8, True),
        (9, 2),
        (10, 8191),
        (11, 8193),
        (12, 1),
        (13, 1),
    ):
        wrong = a.copy()
        wrong[idx] = value
        with pytest.raises(ValueError):
            check.workers([wrong, b], 99, 175, 3, shape)
    with pytest.raises(ValueError):
        check.replay([[99, 175, 40, 130, a, b]], [3], shape, 100)
    with pytest.raises(ValueError):
        check.replay([[99, 175, 40, 128, a, b]], [3], shape, 0)


def test_domain_loses_advisory_access_on_one_tie_drift_or_insufficient_gain():
    def item(n):
        return {"n": n, "passed": n, "saved": {"minimum": 0.05, "median": 0.1}}

    for domain, n in study.DOMAINS.items():
        by_arm = {
            str(i): {
                "overall": item(n)
                | {"drift": {"median": 0.02}, "each_order": [{"median": 0.05}] * 2},
                "cases": [item(n // 6) for _ in range(6)],
            }
            for i in range(1, 9)
        }
        assert study.decide(by_arm, domain)["research_arm"] == 1
        tampered = copy.deepcopy(by_arm)
        tampered["1"]["overall"]["passed"] -= 1
        with pytest.raises(ValueError):
            study.decide(tampered, domain)
        for i, record in enumerate(by_arm.values()):
            if i % 3 == 0:
                record["overall"]["passed"] -= 1
                record["cases"][0]["passed"] -= 1
                record["cases"][0]["saved"]["minimum"] = 0.0
            elif i % 3 == 1:
                record["cases"][-1]["saved"] = {"minimum": 0.03, "median": 0.039}
            else:
                record["overall"]["drift"]["median"] = 0.05
        decision = study.decide(by_arm, domain)
        assert decision["research_arm"] == 0 and all(
            r["failures"] for r in decision["reasons"].values()
        )


def test_complete_interventions_and_constrained_neighbor_schedule():
    programs = [asdict(v) for v in ir.universe() if v.reuse in (1, 4)]
    assert len(study.combinations_table(programs)) == 8
    with pytest.raises(ValueError):
        study.combinations_table(programs + [programs[-1]])
    with pytest.raises(ValueError):
        study.combinations_table(programs[:-1])
    assert worker.CASES == check.CASES and worker.SPLIT == check.SPLIT
    table = []
    for i in range(6):
        for j in range(4):
            seq = worker.crossover.schedule("timed", i, j, 8)
            assert seq == check.dense.order(i, j, 8, 342)
            table.append(seq[1::6])
    assert check.dense.balanced(table, 342) == [[3] * 8 for _ in range(8)]
