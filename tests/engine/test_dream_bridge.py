"""Vetoes for the mixed-expert counterexperiment and hidden-label replay."""

from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_bridge_memory as bridge

cases, search = bridge.cases, bridge.search
frozen = search.frozen


@pytest.fixture(scope="module")
def expected():
    _, waves = cases.views()
    return waves


@pytest.mark.parametrize(
    "mode,pin",
    tuple(
        enumerate(
            (
                "9890c6b0f50635a3466f2fed1714104b81d9b4f2c0e1a572a007db9913d16e13",
                "ea4525cc16e72213d06600351760cfd710aba8205f02c08ac91b3dc79d5dec04",
                "33bb5d3c7dff3b084bb55fc9fd241b5c69976d31820c4910312ac22d9c5c6430",
                "5b9a4345766e5030db4c7caf8c5b90a0401296691865fc474396183c602f224a",
            )
        )
    ),
)
def test_oracle_matches_every_original_host_digest(expected, mode, pin):
    data = b"".join(v for _, _, v in cases.frames(expected, mode))
    assert sha(data) == pin
    assert cases.verify(data, expected, mode)["visits_by_wave"][-1] == [
        851968 if mode & 1 else 1048576,
        851968 if mode & 2 else 1048576,
    ]
    with pytest.raises(ValueError, match="visits"):
        cases.verify(data, expected, mode ^ 1)


@pytest.mark.parametrize(
    "label,pos,message",
    [
        ("ids", 8, "ids"),
        ("swiglu", 3, "swiglu"),
        ("q8", 0, "q8 scale"),
        ("q8", 2, "q8 sum"),
        ("q8", 35, "q8 code"),
        ("down", 130000, "down"),
        ("merge", 75, "merge"),
        ("q8 prefix", 2200, "q8 prefix"),
        ("merge suffix", 255, "merge suffix"),
        ("visits", 400, "visits"),
    ],
)
def test_localizes_one_bit_at_first_divergent_stage(expected, label, pos, message):
    broken = bytearray()
    for name, key, data in cases.frames(expected, 3):
        start = len(broken)
        broken.extend(data)
        if name == "cross" and key == label:
            broken[start + pos] ^= 1
    with pytest.raises(ValueError, match="cross " + message + " mismatch"):
        cases.verify(bytes(broken), expected, 3)


def test_ties_away_zero_blocks_and_out_of_rank_peers():
    a = np.zeros((2, 32), dtype="<f4")
    a[0, :5] = [127, 0.5, -0.5, 1.5, -1.5]
    _, q, d = cases.quantize(a)
    assert (
        d.tolist() == [1, 0]
        and q[0, :5].tolist() == [127, 1, -1, 2, -2]
        and not q[1].any()
    )
    row = cases.roster()[3]
    assert cases.visits(3, row)[:, 0, 0, 8].tolist() == [32768] * 2
    row[1, 0] = row[1, 1]
    with pytest.raises(ValueError, match="duplicate"):
        cases.visits(3, row)


def test_drifted_down_grid_missing_adjacency_and_duplicate_build_marker():
    chain = list(frozen.CHAIN)
    assert frozen.chains(chain) == 1
    for bad in (
        chain[:-1],
        chain[:3] + chain[4:],
        chain[:4] + [(frozen.Q5, [1024, 7, 1], [32, 2, 1])] + chain[5:],
    ):
        with pytest.raises(ValueError):
            frozen.chains(bad)
    row = b"Function properties for im_pair4\n    16 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\nptxas info : Used 48 registers,\n"
    pair = row + row.replace(b"pair4", b"pair5")
    assert bridge.collect.build.resources(pair)["im_pair4"]["stack"] == 16
    with pytest.raises(ValueError, match="duplicate"):
        bridge.collect.build.resources(pair + row)


def test_exact_random_search_matches_enumeration_with_negative_deltas_and_ties():
    y = [-9, -3, -3, -3, -5, -7, -13]
    for k in range(1, 5):
        losses = [max(y) - max(a) for a in combinations(y, k)]
        assert search.random_gap(y, k) == (
            Fraction(sum(losses), len(losses)),
            Fraction(losses.count(0), len(losses)),
        )


def test_local_search_buys_each_position_once_without_outcome_peeking():
    for start in range(40):
        calls = []
        path = search.local(
            start, lambda j, calls=calls: calls.append(j) or -abs(j - 11)
        )
        assert path == calls and len(set(path)) == 4
        assert set(path[:3]) == {start, (start - 1) % 40, (start + 1) % 40}
    with pytest.raises(ValueError, match="budget drift"):
        search.score([0] * 40, [[0] * 4], 4)


def test_positive_slope_reproduces_raw_ranking_and_forces_retirement():
    y = list(range(40))
    row = {"q5": y, "q4": y, "select": y}
    plans = search.propose([row, row], y, y)["plans"]
    assert plans["meta"] == plans["paired"] == plans["q4"] == [39, 38, 37, 36]
    obs = {
        "group": "tail",
        "observation": "new",
        "plans": plans,
        "q5_delta_ns": y[::-1],
    }
    results = bridge.critique(
        {"decisions": [obs], "groups": {"tail": {"failed_against": []}}}
    )
    assert (
        results["retired"]
        and results["redundant"]
        and results["misses"][0]["miss_ns"] == 36
    )
    assert not results["allow_posthoc_refit"]


def test_source_folds_can_veto_pairing_without_receiving_target_q5():
    y = list(range(40))
    a = {"q5": y, "q4": y, "select": y}
    b = {**a, "q4": y[::-1]}
    decision = search.propose([a, b], y[::-1], y)
    assert decision["selection"] == "ordinal"
    assert decision["plans"]["meta"] == [39, 38, 37, 36]
    with pytest.raises(ValueError, match="features"):
        search.propose([a, b], y[:-1], y)
