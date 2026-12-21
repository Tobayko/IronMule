"""Small exact CPU fixtures for the retrospective search-budget comparison."""
import math
from copy import deepcopy

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import heldout_search as replay
from lab.portable_gpu import training_history as history
from tests.engine.test_kernel_prior import _study

A, B, C = replay.ARMS[:3]
W = replay.WIDTHS
P = replay.PARENT


def _grid(a=8, b=14, c=7):
    return {(*s, w): cost for s, cost in ((P, 10), (A, a), (B, b), (C, c)) for w in W}


def test_ranker_never_reads_an_unpaid_arm_or_uses_a_later_grid_for_selection():
    class Access(dict):
        def __getitem__(self, key):
            assert key[:2] in {A, P}
            return super().__getitem__(key)

    supported = {A: [8], B: W, C: W}
    chosen = replay._choose(Access(_grid()), (A,), supported)
    assert chosen == (P, P, P, A, P)
    assert replay._score(chosen, [_grid()] * 3)["strict_gain"]
    later = [_grid(a=1), _grid(a=1), _grid(a=10.01)]
    scores = replay._score(chosen, later)
    assert scores["log_ratio"] < 0 and scores["regressed"] and not scores["strict_gain"]
    assert scores["worst_ratio"] == pytest.approx(1.001)


def test_historical_and_local_filters_are_not_interchangeable():
    supported = {A: [1], B: [2], C: ()}
    selected = replay._choose(_grid(a=10 / 1.02, b=9, c=1), (A, B, C), supported)
    assert selected == (P, B, P, P, P)
    selected = replay._choose(_grid(a=7, b=7), (B, A), {A: W, B: W})
    assert selected == (A,) * 5


def test_uniform_weights_are_per_subset_including_repeated_routes_and_comparison_costs():
    # A always wins when available, B is second and C is filtered out.
    # AB and AC pick A, BC picks B. B regresses during confirmation.
    grids = [_grid(a=6, b=7), _grid(), _grid(), _grid()]
    result = replay._pair(grids, (A, B, C), 2, {A: W, B: W, C: ()})
    uniform = result["random"]
    assert uniform["subsets"] == 3 and uniform["strict_gains"] == 2 and uniform["regressions"] == 1
    assert uniform["unchanged"] == 0 and uniform["tied_with_ranked"] == 2
    assert uniform["mean_log_ratio"] == pytest.approx((2 * math.log(.8) + math.log(1.4)) / 3)
    assert result["ranked"]["median_proxy_us"] == 21 * 5 * (4 * 10 + 6 + 3 * 8 + 7 + 3 * 14)
    assert uniform["median_proxy_us"] == pytest.approx(21 * 5 * (4 * 10 + 2 * (30 + 49 + 28) / 3))


def _plan():
    return {"offers": [{"shape": list(s), "widths": [4] if s in (A, C) else []} for s in replay.ARMS]}


def test_budget_curves_share_the_same_pool_and_pay_for_rejections_and_repeats(monkeypatch):
    monkeypatch.setattr(replay, "BUDGETS", (1, 2, 17))
    panel = _study(21, fast=A, four=C)
    result = replay._replay(_plan(), [panel])
    first, second, full = result["curve"]
    assert result["performance_evidence"] is result["serving_authorized"] is result["equal_gpu_time_verified"] is False
    assert result["new_gpu_runs"] == 0 and result["primary_alternatives"] == 1
    assert first["cells_per_host"] == first["warmups_per_host"] == 40
    assert first["timed_samples_per_host"] == 840
    assert first["oracle_rows_per_host"] == 320 and first["oracle_fallback_batches_per_host"] == 24
    assert first["all"]["hosts"][0]["random"]["subsets"] == 17
    assert first["eligible"]["hosts"][0]["random"]["subsets"] == 2
    assert second["all"]["hosts"][0]["ranked"]["unchanged"]
    eligible = second["eligible"]["hosts"][0]
    assert eligible["ranked"]["strict_gain"] and eligible["random"]["subsets"] == 1
    assert eligible["random"]["mean_log_ratio"] == eligible["ranked"]["log_ratio"]
    assert full["timed_samples_per_host"] == 4 * 90 * 21 and "eligible" not in full
    assert full["all"]["overall"]["ranked"]["ratio"] == full["all"]["overall"]["random"]["ratio"]
    assert full["all"]["hosts"][0]["random"]["tied_with_ranked"] == 1


def test_archive_replay_freezes_the_generator_before_opening_any_test_grid(tmp_path, monkeypatch):
    names = history.TRAIN + history.TEST
    rows = {name: [i, list(range(4 * i + 1, 4 * i + 5)), _study(10 * i + 1, fast=A, four=A),
                   [1] * 3 if name in history.DIRECT else []] for i, name in enumerate(names)}
    index = tmp_path / "index.json"
    data = encode({name: sha(name.encode()) for name in names})
    index.write_bytes(data)
    sequence = []
    freeze = replay._freeze

    def read(path, digest, *, direct):
        name = path.parent.name.removeprefix("mixed-")
        assert direct == (name in history.DIRECT) and sha(name.encode()) == digest
        sequence.append(name)
        return rows[name]

    def record(values):
        sequence.append("freeze")
        return freeze(values)

    monkeypatch.setattr(history, "_read_study", read)
    monkeypatch.setattr(replay, "_freeze", record)
    monkeypatch.setattr(replay, "BUDGETS", (1,))
    first = replay.run(tmp_path, index, sha(data))
    assert sequence == [*history.TRAIN, "freeze", *history.TEST]
    assert first["training_cells"] == 2880
    assert first["frozen"]["original_offer"] == first["frozen"]["offers"][0] == {"shape": list(A), "widths": list(W)}
    rows[names[-1]][2][1:] = _study(300, fast=P, four=P)[1:]
    second = replay.run(tmp_path, index, sha(data))
    assert second["frozen_sha256"] == first["frozen_sha256"]
    assert first["curve"][0]["all"]["overall"]["ranked"]["regressions"] == 0
    assert second["curve"][0]["all"]["overall"]["ranked"]["regressions"] == 1
    assert second["curve"][0]["all"]["hosts"][-1]["selected"] == first["curve"][0]["all"]["hosts"][-1]["selected"]
    rows[names[-1]][0] = 0
    with pytest.raises(ValueError, match="host overlap"):
        replay.run(tmp_path, index, sha(data))
    rows[names[-1]][0] = 10
    rows[names[-1]][2][1] = deepcopy(rows[names[0]][2][0][::-1])
    with pytest.raises(ValueError, match="duplicate CUDA"):
        replay.run(tmp_path, index, sha(data))
    with pytest.raises(ValueError, match="untrusted"):
        replay.run(tmp_path, index, "0" * 64)


def test_incomplete_measurements_or_repeated_ranked_offers_are_rejected():
    with pytest.raises(ValueError, match="four complete"):
        replay._replay(_plan(), [_study(11)[:-1]])
    with pytest.raises(ValueError, match="invalid proposal"):
        plan = _plan()
        plan["offers"][-1] = plan["offers"][0]
        replay._replay(plan, [_study(11)])


def test_historical_ablation_uses_no_local_first_grid_and_detects_cancellation():
    training = [_study(10, fast=A, four=A), _study(20, fast=A, four=A)]
    original = replay._historical_order(training)
    for i, host in enumerate(training):
        host[0] = _study(41 + 10 * i, fast=B, four=B)[0]
    plan = replay._freeze(training)
    assert original == replay._historical_order(training)
    assert original == [offer["shape"] for offer in plan["offers"]]
    assert original[0] == list(A)
    assert plan["original_offer"] == {"shape": list(A), "widths": list(W)}
