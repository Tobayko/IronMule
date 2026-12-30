"""The offline planner cannot trade response correctness for more reuse."""

from dataclasses import asdict, replace
from itertools import pairwise

import pytest

from ironmule._experience_store import encode, sha
from ironmule.row_rewrite import Schedule
from lab.portable_gpu import dream_equal425_ir as gen
from lab.portable_gpu import dream_equal426_verify as probe


def _profile(share):
    return {
        "adopt": False,
        "g2": False,
        "training_labels": 0,
        "accuracy": "four_block_logits_tokens_events",
        "cases": [
            {
                "case": i,
                "samples": [
                    {"layers": [{"tile_scenario_ns": value} for value in share]}
                    for _ in range(4)
                ],
            }
            for i in range(12)
        ],
    }


def test_only_measured_repeated_work_can_propose_an_isolated_program():
    isa = gen.dense.REQUIRES
    for share in ([0] * 4, [0, 3, 0, 0], [1, 1, 1, 1]):
        p = _profile(share)
        assert gen.propose(p, sha(encode(p) + b"\n"), isa)["action"] == "pause"
    p = _profile([3, 0, 0, 0])
    frozen = sha(encode(p) + b"\n")
    assert gen.propose(p, frozen, set())["action"] == "pause"
    programs = gen.propose(p, frozen, isa)
    assert programs["action"] == "isolate_first_projection"
    assert not programs["adopt"] and not programs["cross_request"]
    assert programs["programs"] == [asdict(p) for p in gen.search()[0]]
    p["cases"][9]["samples"][3]["layers"][0]["tile_scenario_ns"] = 0
    with pytest.raises(ValueError):
        gen.propose(p, frozen, isa)
    assert gen.propose(p, sha(encode(p) + b"\n"), isa)["action"] == "pause"


def test_rewrite_requires_exact_bytes_and_valid_direction_for_all_eight_arms():
    plans, _ = gen.search()
    assert len({sha(gen.emit(p).encode()) for p in plans}) == 8
    for p in plans:
        text = gen.emit(p)
        assert "K*sizeof(block_q8_0))==0" in text
        assert "start+size" in text and "programs[2]" in text
        assert ("int i=total-1" in text) == p.schedule.compact
        with pytest.raises(ValueError):
            replace(p, schedule=Schedule(True, False))
        with pytest.raises(ValueError):
            replace(p, bucket="true")


def test_a_collision_is_a_comparison_and_never_permission_to_copy():
    source = [0, 0, 2, 3, 3, 5, 6, 6, 8, 9, 9, 11, 12, 12, 14, 15, 15, 17, 18, 18]
    n = len(source)
    raw = {
        "buckets": [0] * n,
        "rows": {"operand": source, "result": source, "verified": n * 8192},
        "witness": [sha(bytes([i])) for i in range(3)],
        "wrap": False,
    }
    program = probe.mapping(raw, (10, 10))
    assert program.source[10] == 10
    for j in range(1, 9):
        metadata, tiles = probe.expected(program, raw, j)
        assert metadata[3] == 1 and tiles == 3 and metadata[5] > 0
        sham, total = probe.expected(program, raw, j + 8)
        assert sham[3] == 3 and sham[5] == metadata[5] and total == 4 and not sham[6]
    with pytest.raises(ValueError):
        probe.mapping(raw | {"buckets": list(range(n))}, (10, 10))


def test_every_position_and_transition_occurs_in_each_williams_square():
    for repeat in range(3):
        positions = set()
        links = set()
        for case in range(8):
            row = probe.order(case, repeat)
            order = row[1::6]
            assert set(order) == set(range(1, 9)) and row == [
                v for i in order for v in (0, i, 0, i, 0, 0)
            ]
            positions.update(enumerate(order))
            links.update(pairwise(order))
        assert len(positions) == 64 and len(links) == 56
