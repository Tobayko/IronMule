"""Small exhaustive clock oracle and adversarial blind prediction contracts."""

from copy import deepcopy
from itertools import product

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_charge165 as charge
from lab.portable_gpu import dream_place166 as zone
from lab.portable_gpu import dream_place166_build as build
from lab.portable_gpu import dream_place167 as report


def synthetic(mid, end):
    middle = [[4 + i, mid + i, 5 + i] for i in range(7)]
    return [
        {"samples": [[1, 1, 1]] * 4 + [[1, 1, 2]] + middle[:2], "start": 2, "stop": 4},
        {
            "samples": middle[2:] + [[13, end + 6, 14], [14, end + 6, 14]],
            "start": 11,
            "stop": 13,
        },
    ]


def test_charge_with_brackets_matches_every_discrete_cpu_history():
    observed = {}
    for bits in product(range(2), repeat=13):
        clock = [1 + sum(bits[:i]) for i in range(14)]
        for mid in set(clock[3:5]):
            if all(mid + i in clock[3 + i : 5 + i] for i in range(7)):
                key = (mid, clock[13] - 6)
                observed.setdefault(key, set()).add(
                    (clock[3] - clock[1], clock[12] - clock[10])
                )
    assert (4, 7) in observed
    for key, allowed in observed.items():
        data = charge.constraints(synthetic(*key))
        assert data["cpu"] == [
            [min(col), max(col)] for col in zip(*allowed, strict=True)
        ]
        assert {
            xs for xs in product(range(3), repeat=2) if charge.compatible(data, xs)
        } == allowed
        for other, values in observed.items():
            assert charge.common([data, charge.constraints(synthetic(*other))]) == bool(
                allowed & values
            )


def test_joint_clock_rejects_individually_possible_but_incompatible_minima():
    data = charge.constraints(synthetic(4, 7))
    assert data["cpu"] == [[1, 2], [1, 2]]
    assert not charge.compatible(data, [1, 1])
    assert charge.compatible(data, [1, 2])
    with pytest.raises(ValueError):
        charge.compatible(data, [1])
    with pytest.raises(ValueError):
        charge.constraints(synthetic(6, 7))


def test_changing_last_worker_does_not_get_counted_twice():
    def lane(v):
        return {
            "lo": [0] * 4,
            "hi": [8] * 4,
            "cpu": [[x, x] for x in v],
            "pairs": [(0, 1, 5), (2, 6, 10)],
        }

    result = charge.envelope([lane((3, 1)), lane((1, 4))], False)
    assert result["path"] == [7, 7]
    assert [s["unexplained"] for s in result["nodes"]] == [[1, 1], [0, 0]]


def test_balanced_fixed_leads_and_unseen_cases():
    assert len(set(zone.PAIRS[1::2])) == 4
    for a, b in zip(zone.PAIRS[::2], zone.PAIRS[1::2], strict=True):
        assert a[0] == b[0] and a[1] // 2 != b[1] // 2 and a[0] // 2 == a[1] // 2
    for idx, (_, _, _, _, seq) in enumerate(zone.plan("run")):
        assert len(seq) == 48 and seq[::2] == seq[1::2]
        arms = list(zone.blocks(idx))
        assert {a[0:2] for a in arms} == set(product(range(4), zone.ORDERS))
        for lead, order, letters in arms:
            pair = [zone.PAIRS[ord(c) - 65] for c in letters]
            assert all(p[0] == lead for p in pair)
            assert pair[0] != pair[1] and pair[2] == pair[int(order.startswith("B"))]
    assert {n for _, n, _ in zone.CASES[:2]}.isdisjoint(
        {n for _, n, _ in zone.CASES[2:]}
    )


def test_shutdown_and_source_binding_before_execution(tmp_path):
    assert sha(zone.source(False)) == build.BASE_SOURCE
    assert sha(zone.source()) == build.SOURCE
    assert build.EXCLUDED not in build.IMAGES.values()
    assert "check" not in build.MENU
    spoof = tmp_path / "f.cpp"
    spoof.write_bytes(zone.source(False))
    with pytest.raises(ValueError, match="changed driver"):
        build.compile_driver(spoof, tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert b"omp_pause_resource_all" in zone.source()


def examples():
    return [
        {
            "seed": seed,
            "lead": lead,
            "order": order,
            "primary": {"delta": {"wall": [-2, -3]}},
        }
        for i, (seed, _, _) in enumerate(zone.CASES)
        for lead, order, _ in zone.blocks(i)
    ]


def test_holdout_cannot_train_advice_or_hide_cost():
    trial = examples()
    x = report.forecast(trial)
    assert x["per_lead"]["correct"] == 32
    for t in trial[16:]:
        t["primary"]["delta"]["wall"] = [1, 4]
    y = report.forecast(trial)
    for k in x:
        assert x[k]["prediction"] == y[k]["prediction"]
        assert y[k]["correct"] == 0 and y[k]["paired_regret_ns"] == 80
    with pytest.raises(ValueError):
        report.fit(trial[16:])
    with pytest.raises(ValueError):
        report.forecast(trial[:-1] + trial[:1])


def test_conflicting_controls_or_ties_require_abstention():
    trial = examples()
    for t in trial[:16]:
        t["primary"]["delta"]["wall"] = [-3, 0 if t["lead"] % 2 else 1]
    result = report.forecast(trial)["per_lead"]
    assert result["abstentions"] == 32 and result["covered"] == 0
    assert result["paired_regret_ns"] is None


def test_contrast_keeps_the_worse_control_and_checks_partition():
    def graph(k, helper):
        return {
            "ticket": k,
            "cores": [0, helper],
            "wall": k,
            "aligned": None,
            "prepare": 1,
            "sync": 1,
            "evaluate": k - 4,
            "post": 1,
            "other": 1,
            "bind_ns": 2,
        }

    a, b, c = graph(12, 1), graph(9, 2), graph(10, 1)
    summary = report.compare((a, b, c))
    assert summary["both"] and not summary["beyond_spread"]
    assert summary["delta"]["aligned"] == [None, None]
    other = deepcopy(b)
    other["evaluate"] += 1
    with pytest.raises(ValueError, match="overlap"):
        report.compare((a, other, c))
    with pytest.raises(ValueError, match="placement"):
        report.compare((a, c, b))
