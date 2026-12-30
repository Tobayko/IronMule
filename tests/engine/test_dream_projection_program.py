"""Cross-column Q4 projection checks with no model, compiler, GPU or admission."""

from __future__ import annotations

import json
import random
import struct
from dataclasses import replace
from pathlib import Path

import pytest

from lab.portable_gpu import dream_projection_check as check
from lab.portable_gpu import dream_projection_program as synth
from lab.portable_gpu import dream_projection_worker as worker


def test_synthesized_trees_match_independent_signed_products_and_boundaries():
    # Flattening or moving an addition past FP32 rounding would change results.
    # These are strictly integer trees. Also check the signed peak explicitly.
    rng = random.Random(780)
    cases = [([15] * 32, [sign * 127] * 32) for sign in (-1, 1)]
    cases.extend(
        (
            [rng.randrange(16) for _ in range(32)],
            [rng.randrange(-127, 128) for _ in range(32)],
        )
        for _ in range(40)
    )
    graphs = set()
    for limit in range(1, 5):
        plan = synth.program(limit)
        assert plan.live <= limit
        graphs.add(plan.operations)
        for q, x in cases:
            values = []
            for op, *args in plan.operations:
                if op == -1:
                    result = sum(values[i] for i in args)
                else:
                    result = values[args[0]] if args[0] != -1 else 0
                    result += sum(q[i] * x[i] for i in range(4 * op, 4 * op + 4))
                assert abs(result) <= 32 * 15 * 127
                values.append(result)
            assert values[-1] == sum(a * b for a, b in zip(q, x, strict=True))
    assert synth.grammar.report()["trees"] == 8558
    assert synth._plan(synth.grammar.programs()[0].code) == synth.program(1)
    assert synth.program(3).adds > max(
        r.cost.sites - 8 for r in synth.grammar.programs()
    )
    assert len(graphs) >= 3
    assert synth.program().depth < synth.program(1).depth
    assert synth.source(1) != synth.source()


def test_generator_rejects_reuse_dead_code_forward_read_and_text():
    base = synth.program(1)
    for plan in (
        replace(base, live=True),
        replace(base, depth=1),
        replace(base, adds=2),
    ):
        with pytest.raises(ValueError):
            synth.validate(plan)
    for wrong in (True, 0, 5, "2", "3;"):
        with pytest.raises(ValueError):
            synth.source(wrong)
    for change in (
        ((2, -1), *base.operations[1:]),
        ((0, 0), *base.operations[1:]),
        ((True, -1), *base.operations[1:]),
        ((2, -1), (0, -1), *((j, j) for j in range(1, 8))),
        (*base.operations, (-1, 7, 7)),
    ):
        with pytest.raises(ValueError):
            synth.validate(replace(base, operations=change))


def test_witness_is_checked_by_bits_and_with_the_unfused_counterfactual():
    one_slot = bytes(4096)
    flip = struct.pack("<I", 1 << 31) + bytes(4092)
    panel = {"challenge": check.stock.digest(one_slot), "split_changes": 1}
    assert check.witnesses(one_slot, flip, panel, one_slot, (0,)) == 1
    for direct, split in [(one_slot, one_slot), (flip, one_slot)]:
        with pytest.raises(ValueError):
            check.witnesses(direct, split, panel, one_slot, (0,))


def test_supervision_rejects_wrong_child_truncated_status_and_bad_exits():
    start = {k + "-namespace": i + 30 for i, k in enumerate(worker.NS)}
    start["child-pid"] = 42

    def status(code):
        return (
            json.dumps(start) + "\n" + json.dumps({"exit-code": code}) + "\n"
        ).encode()

    assert worker.validate(status(0), 0, []) == start
    assert worker.validate(status(41), 41, [], True) == start
    bad = (
        (status(41), 41, [], False),
        (status(0), 0, [], True),
        (status(0), 41, [], True),
        (status(0), 0, [0], False),
        (status(0)[:-1], 0, [], False),
        (
            status(0).replace(b'{"exit-code"', b'{"exit-code":0, "exit-code"'),
            0,
            [],
            False,
        ),
        (status(0), False, [], False),
    )
    for args in bad:
        with pytest.raises(ValueError):
            worker.validate(*args)


def test_public_evidence_binds_each_panel_two_builds_and_non_admission():
    record = (
        Path(check.__file__).parent / "results/q4k-host-projection-20261230.json"
    ).read_bytes()
    assert (
        check.stock.digest(record)
        == "4615ffee9f41376b3def4b2ded5c7cf743976378b33072b395d4ba052cd683c4"
    )
    proof = json.loads(record)
    assert proof["schema"] == "ironmule.column-projection/1"
    assert proof["manifest"] == check.binding.MANIFEST
    assert proof["lengths"] == list(check.stock.LENGTHS)
    assert proof["witness_pairs"] == 64512 and sum(proof["split_changes"]) == 852
    assert len(proof["split_changes"]) == len(set(proof["panels"])) == 16
    assert min(proof["split_changes"]) > 0
    assert proof["values_per_policy"] == sum(proof["lengths"]) * 8 * 512 * 2 == 10731520
    assert proof["policies"] == list(check.POLICIES)
    assert set(proof["streams"]) == {"direct", *proof["policies"]}
    assert proof["host_rejections"] == ["tag", "destination", "duplicate", "hole"]
    assert all(proof[k] is True for k in ("synthetic_routes", "synthetic_inputs"))
    assert all(proof[k] is False for k in ("gpu", "timing", "service", "g2"))
    assert set(proof["builds"]) == {"checked", "optimized"}
    binaries = set()
    for name, row in proof["builds"].items():
        assert row["source"] == check.stock.digest(synth.source())
        assert row["flags"] == list(
            check.FLAGS + (check.CHECKED if name == "checked" else ())
        )
        binaries.update([row["direct"], row["lanes"]])
    assert len(binaries) == 4
