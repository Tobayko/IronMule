"""Falsify hindsight, duplicate-label credit and incorrect structural budgets."""

import pytest

from ironmule import warp_replay as policy
from ironmule._experience_store import sha


def row(program, *, drop=1):
    return policy.Result(
        program,
        sha(program.key.encode()),
        (50,) * (1 + program.paired),
        (50 - drop,) * (1 + program.paired),
        900,
        90,
        () if drop > 0 else ("more",),
    )


def test_unseen_programs_cannot_reorder_prior_advice():
    training = [row(p) for p in policy.menu(False)]
    seen = []

    def buy(p):
        seen.append(p.key)
        return row(p)

    def prefix(f):
        for name, path, _ in policy.paths(training, True, f):
            if name == "adaptive_31":
                return [q.program.key for q in path]
        raise AssertionError

    baseline = prefix(buy)
    assert len(seen) == 6 * 8 + 1 and len(baseline) == len(set(baseline)) == 8
    changed = prefix(lambda p: row(p, drop=1 if p.key in baseline[:-1] else -7))
    assert changed == baseline


def test_repeated_body_does_not_create_new_training_data_or_new_slots():
    agent = policy.Planner(True)
    p = agent.choose()
    first = row(p)
    with pytest.raises(ValueError):
        agent.choose()
    with pytest.raises(ValueError):
        agent.observe(row(policy.menu(False)[0]))
    agent.observe(first)
    next_ = agent.choose()
    clone = policy.Result(
        next_,
        first.code,
        first.base,
        first.sites,
        first.extent,
        first.registers,
        first.veto,
    )
    agent.observe(clone)
    assert len(agent.model.state()["samples"]) == 1
    assert policy.summarize([first, clone], first, 29)["4"]["charged_ns"] == 58
    for _ in range(6):
        agent.observe(row(agent.choose()))
    with pytest.raises(ValueError):
        agent.choose()
    with pytest.raises(ValueError):
        agent.train([first] * 8)


def test_same_ceiling_for_every_strategy_and_no_advantage_with_all_vetoed():
    examples = [row(p, drop=-1) for side in [True, False] for p in policy.menu(side)]
    check = policy.compare(examples, reserve_ns=37)
    assert not check["policy_promoted"] and check["time_to_qualified_ns"] is None
    for info in check["sides"].values():
        assert info["oracle"] == 0 and info["case"] is None
        for key, panel in info["attempts"].items():
            for n, row_ in panel["scores"].items():
                assert row_["ceiling_ns"] == 37 * int(n)
                assert row_["charged_ns"] == (37 if key == "fixed" else 37 * int(n))
                assert (
                    row_["best"] is row_["useful_at"] is None and row_["benefit"] == 0
                )
        assert info["random"]["8"]["hits"] == 0 and info["random"]["8"]["runs"] == 128
    with pytest.raises(ValueError):
        policy.compare(examples[:-1] + [examples[0]], reserve_ns=37)
    with pytest.raises(ValueError):
        policy.compare(examples, reserve_ns=False)


def test_ignore_an_apparent_win_if_only_one_branch_shortens():
    proposal = policy.menu(True)[0]
    with pytest.raises(ValueError):
        policy.Result(proposal, "f" * 64, (100, 110), (75, 111), 80, 20, ())
    reject = policy.Result(
        proposal, "f" * 64, (100, 110), (75, 111), 80, 20, ("branch_loss",)
    )
    assert reject.utility == 0 and reject.reward > 0 and reject.benefit == -1
