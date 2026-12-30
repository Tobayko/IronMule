"""Mechanism and fail-closed tests. Synthetic clocks are never evidence."""

from copy import deepcopy
from itertools import combinations
from statistics import fmean

import pytest

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory
from lab.portable_gpu import dream_wave_collect as collector
from lab.portable_gpu import dream_wave_study as study

g = study.grade
plan = study.plan
meta = study.meta
forecast = study.forecast


def test_claim_spent_even_when_interrupted(monkeypatch, tmp_path):
    db = Memory(tmp_path / "journal")
    anchor = db.append("test.parent", {}, {})
    monkeypatch.setattr(plan, "parent", lambda db: (anchor, {"one": 1}))

    def abort(_):
        raise TimeoutError

    with pytest.raises(TimeoutError):
        collector.execute(db, abort)
    with pytest.raises(ValueError, match="spent"):
        collector.execute(db, abort)
    assert db.verify()["entries"] == 2
    with pytest.raises(ValueError, match="changed claim"):
        study.save(db, "claim", plan.scope(), {"one": 0}, [anchor], {})


def test_block_order_and_no_missing_arms():
    schedule = list(plan.schedule())
    assert len(schedule) == 28 and sum(len(r[-1]) for r in schedule) == 152
    for s in plan.SEEDS:
        for name in plan.LOADS:
            orders = {i: a for seed, n, i, a in schedule if (seed, n) == (s, name)}
            assert orders[0] == orders[1][::-1]
            assert orders[0][0] + orders[0][-1] == "AX"
            assert set(orders[0]) == set("APFDX" + ("RSU" if name == "all_16" else ""))
    assert not any(v for k, v in plan.DENY.items())


def test_uneven_clusters_split_last_pair_only():
    inputs = [[0] * n for n in (31, 55, 26, 31, 31, 26, 31, 31, 55)]
    order, groups, counts = g.layout(inputs, (31, 26))
    assert order == [2, 5, 0, 3, 4, 6, 7, 1, 8]
    assert groups == [[2, 3], [7, 8], [1], [4], [5], [6], [0]]
    assert counts == {"calls": 2, "prompts": 4, "rows": 172}


def sample():
    inputs = [[8, 4], [9, 7]]
    jobs = [[[6, 0], "eos", 20, [21, 41], 42], [[2, 8, 0], "eos", 22, [23, 43, 61], 62]]
    first = [[8, 0, 0, False], [4, 1, 0, True], [9, 0, 1, False], [7, 1, 1, True]]
    second = [[6, 2, 0, True], [2, 2, 1, True]]
    last = [[8, 3, 1, True]]
    calls = [
        ["P", 3, 19, sha(encode(first)), [0, 1], [6, 2]],
        ["D", 25, 40, sha(encode(second)), [0, 1], [0, 8]],
        ["D", 50, 60, sha(encode(last)), [1], [0]],
    ]
    return inputs, {
        "jobs": jobs,
        "calls": calls,
        "cuts": [],
        "counts": {"prompts": 2, "calls": 1, "rows": 4},
        "arm": "F",
        "ns": 65,
    }


def test_shared_call_counts_once_and_drained_slot_stays_out():
    inputs, r = sample()
    times, steps = g.trace(r, inputs)
    assert times == {"calls": {"P": 1, "D": 2}, "ns": {"P": 16, "D": 25}}
    assert steps == [(25, 40), (50, 60)]
    for k in "APD":
        run = deepcopy(r)
        run["arm"] = k
        run["calls"] = [c for c in r["calls"] if c[0] == k]
        g.trace(run, inputs)


@pytest.mark.parametrize(
    "damage",
    [
        lambda r: r["calls"].pop(),
        lambda r: r["calls"].append(r["calls"][0]),
        lambda r: r["calls"][0][4].reverse(),
        lambda r: r["calls"][1].__setitem__(1, 22),
        lambda r: r["calls"][1].__setitem__(3, "a" * 64),
        lambda r: r["jobs"][1][0].__setitem__(1, 7),
        lambda r: r["counts"].update(rows=6),
        lambda r: r.update(arm="X"),
    ],
)
def test_bad_delivery_or_miscount_fails_closed(damage):
    inputs, r = sample()
    damage(r)
    with pytest.raises(ValueError):
        g.trace(r, inputs)


def test_stopping_and_answer_checks_are_independent():
    class Tokenizer:
        n_vocab = 11
        eos_token_ids = (0,)

        def decode(self, ids):
            return "".join(map(str, ids))

    task = plan.trace.prompts.Task
    tasks = [task("A", "", "6", 32), task("B", "", "29", 32)]
    _, r = sample()
    assert g.answers(Tokenizer(), tasks, r) == [True, False]
    r["jobs"][1][0][1] = 0
    with pytest.raises(ValueError, match="bad tokens"):
        g.answers(Tokenizer(), tasks, r)


def test_budget_regret_exact_and_null_transfer():
    train = dict(zip("FRSU", [1.4, 1.2, 1.1, 1.3], strict=True))
    frozen = meta.train(train)
    assert frozen["pairs"]["transfer"] == "SU"
    assert frozen["pairs"]["saturated"] == "SR"
    assert all(len(set(p)) == len(p) == 2 for p in frozen["pairs"].values())
    flip = dict(zip("FRSU", [1.0, 1.4, 1.5, 1.2], strict=True))
    scores = meta.score(frozen, {"0": flip, "1": flip})
    assert scores["comparable"] and scores["regret"]["grid"] == 0
    assert scores["regret"]["transfer"] == pytest.approx(0.2)
    draws = [min(v) - 1 for v in combinations(flip.values(), 2)]
    assert scores["regret"]["random"] == pytest.approx(fmean(draws))
    flip["F"] = flip["U"] = None
    invalid = meta.score(frozen, {"0": flip, "1": train})
    assert not invalid["comparable"] and invalid["regret"]["random"] is None
    assert meta.train(flip)["abstain"]


def test_no_target_leak_and_no_duplicate_direction():
    def block(seed, direction, shift):
        return {
            "seed": seed,
            "load": "all_16",
            "direction": direction,
            "arms": {
                a: {**dict.fromkeys(meta.METRICS, 100 + i * shift), "same_tokens": True}
                for i, a in enumerate("AXFRSUPD")
            },
        }

    data = [block(s, d, 1) for s in plan.SEEDS for d in (0, 1)]
    first = meta.replay(data)
    other = data[:2] + [block(plan.SEEDS[1], d, -1) for d in (0, 1)]
    second = meta.replay(other)
    assert first["frozen"] == second["frozen"]
    assert first["evaluation"] != second["evaluation"] and second["sign_flips"]
    assert first["target_slots"] == 4 and not first["rank_change"]
    with pytest.raises(ValueError, match="two orders"):
        meta.replay(data[:3] + [data[2]])


def test_held_card_must_be_unknown_and_repeated_study_cannot_dominate():
    one = [("order", 0, 1)]
    data = {"x": one, "y": [("order", 0, 0)]}
    with pytest.raises(ValueError, match="overlap"):
        forecast.fit(data, {"x"})
    fit = forecast.fit({**data, "x": one * 100}, {"test"})
    assert fit["pooled"] == fit["depth"][0] == fit["depth"][1] == 0.5


def test_device_validation_on_archive():
    out = forecast.review(study.archive.load(), study.archive.noise.history())
    assert not out["rank_change"] and not out["further_research"]
    for k, row in out["targets"].items():
        assert row["leave_device_out"]["waves"] == 208
        assert row["external"]["waves"] == 16
        assert row["external"]["events"] == (7 if k == "31" else 0)
        assert not row["robust_omissions"]
    v = out["targets"]["31"]["external"]["score"]
    assert v["depth"] > v["pooled"]


def test_untouched_requests_can_still_block_both_controls():
    history = study.archive.noise.history()
    report = study.limits.review(history)
    assert not report["sufficient"] and not any(report[k] for k in plan.DENY)
    for name in ("main", "separate"):
        r = report[name]
        assert (
            r["attempts"]
            == r["only_55_insufficient_overall"]
            == sum(r["required_gate_group_count"].values())
        )
        assert not r["tail_itself"]
    main = report["main"]
    assert main["need_all_five_55_in_one_order"] == 41
    assert main["need_copy_and_first16"] == 47
    assert main["only_55_insufficient_mixed"] == 29
    assert main["first16_only_insufficient"] == 50


def test_individual_bound_includes_fixed_tail_throughput(monkeypatch):
    # First-wave times and elapsed are synthetic. Test exact equality as
    # well as a faster throughput control without changing the historical gate.
    monkeypatch.setattr(
        study.limits.http.veto, "classify", lambda row: {"copy_loss": []}
    )
    r = {
        "mixed_tps_gated": True,
        "mixed_requests": [
            [],
            [[55, 1, 1, 3, True]] * 15
            + [[31, 1, 1, 4, True], [55, 1, 1, 2, True], [26, 1, 1, 2, True]],
            [],
        ],
        "values": {
            "mixed.output_tps": [3000, 3000, 3000],
            "mixed.ttft_p95_ms": [1, 1, 1],
            "mixed.latency_p95_ms": [4, 4, 4],
        },
    }
    assert not study.limits.required(r)["must_move"]
    r["values"]["mixed.output_tps"][2] += 1
    assert study.limits.required(r)["must_move"] == [(15, 31)]
    r["mixed_tps_gated"] = False
    assert not study.limits.required(r)["must_move"]
    r["values"]["mixed.ttft_p95_ms"][0] = 0.9
    assert study.limits.required(r)["tail_infeasible"]


def test_wrong_arithmetic_is_not_a_fact_error_and_bad_copy_is_retained():
    cases = plan.tasks(73036, "all_16")
    copy = plan.tasks(73036, "copy_2")
    tasks = [cases[0], cases[2], *copy]
    tok = type("Tokenizer", (), {"decode": lambda _, ids: "A = 1"})()
    jobs = [([8, 0], "eos")] * 3 + [([8] * 32, "length")]
    assert g.failures(tok, tasks, jobs, [False] * 4) == {
        "arithmetic": 1,
        "facts": 1,
        "format": 1,
        "truncated": 1,
    }
