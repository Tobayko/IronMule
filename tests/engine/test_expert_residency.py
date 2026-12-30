"""Exercise ownership, capacity accounting and separation of discovery from checks."""

import copy
from fractions import Fraction

import pytest

from ironmule import expert_profile, expert_table
from ironmule import expert_residency as trial
from ironmule._experience_store import encode, sha


def layer(n, index):
    counts = [0] * 256
    for i in range(7):
        counts[i] = n
    counts[index] = n
    return counts


def panel(offset=0):
    observations = []
    for i in range(15):
        k = 9 + i + (offset if i >= 3 else 0)
        observations.append(
            {
                "split": "discovery" if i < 3 else "check",
                "input": sha(encode(k)),
                "repeat": 0,
                "lengths": [8],
                "width": 8,
                "layers": [layer(8, k)],
            }
        )
    return {
        "schema": expert_profile.SCHEMA,
        "source": sha(b"training collection"),
        "observations": observations,
    }


def replay(doc, k):
    raw = encode(doc) + b"\n"
    return trial.report(raw, sha(raw), k)


def test_paired_owners_reconstruct_all_widths():
    # Count the actual first slots, including every tail polarity in a seam.
    for n in range(2, 257):
        a, b = divmod(n * 6, 8)
        row = tuple([n, n - 1, 1] + [a] * 8 + [1] * b + [0] * (245 - b))
        actual = [[0, 0] for _ in row]
        for expert, _, _, tag in expert_table.reference(row):
            if 0 <= tag <= 8:
                actual[expert][0] += 45056 if tag == 0 else 53248
                actual[expert][1] += 36864 if tag == 0 else 40960
        assert [list(trial.charge(c)) for c in row] == actual


def test_forecast_does_not_depend_on_test_routes_or_source_label():
    a, b = panel(), panel(77)
    b["source"] = sha(b"different unseen collection")
    for item in b["observations"][3:]:
        item["layers"][0].reverse()
    good, bad = (replay(x, 7) for x in (a, b))
    assert good["plan"] == bad["plan"]
    assert good["plan_sha256"] == bad["plan_sha256"] == sha(encode(good["plan"]))
    assert good["check_order"] != bad["check_order"]
    assert good["capacity_bytes"] == 7 * 1179648
    for result, profit, cross in [(good, 7 * 3 * 8192, 10), (bad, -7 * 73728, None)]:
        sector = result["methods"]["sector"]
        assert sector["cold_net_regions"] == [profit, 1]
        assert sector["first_positive_balance_graph"] == cross
        random = result["methods"]["uniform_mean"]
        assert Fraction(*random["warm_regions"]) == Fraction(7, 256) * 12 * 8 * 8192
        assert random["first_positive_balance_graph"] is None
        assert (
            sum(
                Fraction(*random[k + "_pairs"])
                for k in ("negative", "zero", "positive")
            )
            == 7
        )
        assert result["next"] == "pause"  # tie with simpler frequency or worse
        assert not any(
            result[k]
            for k in (
                "device_execution",
                "launch_authorized",
                "service_qualification",
                "adopt",
                "g2",
            )
        )
        assert result["inferred_time"] is None
    assert good["methods"]["sector"]["loss_to_hindsight"] == [0, 1]
    full = replay(a, 256)
    assert len({tuple(x["cold_net_regions"]) for x in full["methods"].values()}) == 1


def test_broken_roles_counts_and_costs_fail_closed():
    original = panel()
    for k in (0, -1, 257, False, 4.0):
        with pytest.raises(ValueError):
            replay(original, k)
    for mutate in (
        lambda r: r[4].update(layers=r[2]["layers"]),
        lambda r: r[4].update(layers=r[5]["layers"]),
        lambda r: r[4].update(width=16),
        lambda r: r[5].update(split="discovery"),
        lambda r: r[1].update(split="check"),
        lambda r: r[-1]["layers"].append(layer(8, 121)),
        lambda r: r[3].update(input=r[2]["input"]),
        lambda r: r[4].update(repeat=1, input=r[3]["input"]),
        lambda r: r[1].update(lengths=[7]),
        lambda r: r[1]["layers"][0].__setitem__(0, True),
        lambda r: r.pop(0) and r.pop(0),
        lambda r: r.__delitem__(slice(3, None)),
    ):
        doc = copy.deepcopy(original)
        mutate(doc["observations"])
        with pytest.raises(ValueError):
            replay(doc, 7)
    body = encode(original) + b"\n"
    with pytest.raises(ValueError):
        trial.report(body, sha(body[:-1]), 7)
    for bad in (-1, 257, False, 1.0):
        with pytest.raises(ValueError):
            trial.charge(bad)
