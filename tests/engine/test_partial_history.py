"""Synthetic qualification receipts. No test fixture measures or promotes a GPU worker."""
import sys
from copy import deepcopy

import pytest
import test_stagger_feedback as fixtures
from test_dual_policy import _start
from test_join_search import OBSERVED
from test_load_memory import study  # noqa: F401
from test_load_search import _measurement, _scope
from test_paired_watch import _result
from test_stagger_memory import _period
from test_stagger_retry import ADVICE, FAILURES
from test_wave_policy import BINARY, PARENT

from ironmule import evolution, load_memory, wave_policy
from ironmule._experience_store import encode, sha
from lab.portable_gpu import paired_35b, paired_watch, partial_history, stagger_outcomes


def _rows(prefixes=(12, 7, 16, 5, 7, 6)):
    tokens = {name: [60, 9] for name in ("A", "B", "AA")}
    rows = []
    for i, n in enumerate(prefixes):
        ends = {"A": [120., 80.], "AA": [100., 95.], "B": [90. if i in (2, 3) else 105., 94.]}
        row = stagger_outcomes._compare([[n, 16-n]], ends, tokens)
        rows.append(dict(row, attempt=i//2+1, order=i%2+1))
    return rows


def test_threshold_depends_on_all_partial_observations_and_the_prior_split():
    fit = partial_history._threshold
    assert fit(_rows(), 7) == 6
    assert fit(_rows((9, 8, 16, 3, 8, 4)), 8) == 4
    assert fit(_rows((12, 7, 16, 5, 7, 7)), 7) == 7
    assert fit(_rows(), 6) is None
    with pytest.raises(ValueError):
        fit(_rows()[:-1], 7)
    with pytest.raises(ValueError):
        fit([_rows()[1], *_rows()[1:]], 7)


@pytest.mark.parametrize("prefixes", [
    (12, 7, 16, 6, 7, 6),  # same prefix both wins and loses
    (12, 7, 16, 8, 7, 6),  # no monotone boundary
    (12, 7, 16, 16, 7, 6), (12, 7, 4, 5, 7, 6),  # missing contrasting control
    (12, 7, 16, 5, 9, 7), (7, 7, 16, 5, 9, 6),  # one order or one search
    (12, 7, 16, 2, 7, 3), (16, 7, 16, 5, 7, 6),  # unsupported boundary or full loss
])
def test_no_advice_for_one_sided_or_conflicting_patterns(prefixes):
    assert partial_history._threshold(_rows(prefixes), 7) is None


@pytest.mark.parametrize("bad", [
    {"pooled_output_gain": 0.}, {"pooled_output_gain": .01}, {"wave_delta_ms": [-.01, 0.]},
    {"groups": [[6, 2], [3, 5]], "dispatch": "multiple"},
])
def test_pooled_gain_cannot_replace_verified_wave_evidence(bad):
    rows = _rows()
    rows[-1].update(bad)
    assert partial_history._threshold(rows, 7) is None


@pytest.fixture(scope="module")
def panels():
    scope, history = _scope()
    scope.update(model=paired_watch.MODEL, gguf_sha256=paired_watch.MODEL_SHA256,
                 workloads=[paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS])
    scope["hardware"]["device_sha256"] = "c"*64
    scope["runtime"].update(load_advice=ADVICE, stagger_dispatch=wave_policy.STAGGER_RETRY,
                            stagger_prefix=7, stagger_feedback=FAILURES, join_dispatch=wave_policy.JOIN,
                            join_advice=OBSERVED)
    history[0].update(arrival_orders=[[], []], fifo_controls=[{"A": [], "AA": []}]*2)
    tried, runs = [], []
    for i in range(3):
        screen = _start(scope, history)
        screen["tried"] = list(tried)
        while (plan := evolution.next_plan(screen)) is not None:
            rows = screen["rows"]
            assert len(rows) < 30
            binary = scope["binary"] if plan == screen["baseline"] else BINARY
            sample = _measurement(plan, binary, None, False)
            point = {"digest": "3"*64, "split": 7, "first_ms": [90.]*16,
                     "elapsed": 220. + i + len(rows)/100, "pairs": 5, "short_calls": 429 if "layout" in plan else 0}
            if "bins" in plan:
                point.update(moves=1, first_ms=[190.]*16)
            if "join" in plan:
                point.update(joined=1, digest="9"*64)
                sample["mixed"]["join_steps"] = [0, 1]
            sample["mixed"]["stagger"] = point
            rows.append({"plan": plan, "sample": sample})
        plan = evolution.winner(screen)
        confirmation = next(row["sample"] for row in rows if row["plan"] == plan)
        runs.append({"scope": dict(scope, strategy=plan), "champion": scope, "screen": screen,
                     "watch_history": list(history), "confirmation": deepcopy(confirmation)})
        history.append({"status": "veto", "active": PARENT, "champion": PARENT, "strategy": sha(encode(plan))})
        tried.append(plan)
    return runs


@pytest.mark.parametrize("fault", ["fixed2", "fixed10", "regular", "match", "unstable", "inactive"])
def test_one_contradiction_out_of_four_blocks_the_mismatch_rule(panels, fault):
    run = deepcopy(panels[0])
    rows = run["screen"]["rows"]
    sample = next(r["sample"] for r in rows if "join" in r["plan"])
    point = sample["mixed"]["stagger"]
    if fault.startswith("fixed"):
        sample["mixed"]["split_digests"][int(fault == "fixed10")] = "7"*64
    elif fault == "regular":
        sample["digest"] = "6"*64
    elif fault == "inactive":
        point["joined"] = 0
    else:
        point["digest"] = ("3" if fault == "match" else "8")*64
    assert partial_history._screen(run, PARENT, [], 7, set()) is None


def test_direct_observations_cannot_be_replayed_twice(panels):
    seen = set()
    assert partial_history._screen(panels[0], PARENT, [], 7, seen) is not None
    assert len(seen) == 4
    with pytest.raises(ValueError):
        partial_history._screen(panels[0], PARENT, [], 7, seen)


def _round(scope, order, index, n, loss):
    receipt = _period(scope, index, n)
    for arm in receipt["arms"]:
        name = arm["name"]
        timing = {"A": 110., "AA": 100., "B": 105. if loss else 95.}
        result = _result(receipt["seed"], timing[name])
        if name == "B":
            result["quality_waves"] = _result(receipt["seed"], 90. if n in (16, 5) else 105.)["quality_waves"]
            for field, i in (("copy_waves", -1), ("quality_waves", 0)):
                result[field][i]["worker"] = arm["result"][field][i]["worker"]
            if n == 16:
                trace = result["quality_waves"][0]["worker"]["arrivals"]
                trace["drain_checks"] = 0
                trace["events"][0].update(scan_us=None, drain_us=None, first_us=None)
        mixed = paired_35b._metrics(result["quality_waves"])
        for key, metrics in (("2", dict(result["metrics"]["2"])), ("quality", mixed)):
            metrics.pop("accuracy")
            order["per_load"][name][key] = metrics
        arm["result"] = result
    for load in ("2", "quality"):
        for k, val in order["per_load"]["B"][load].items():
            ref = order["per_load"]["AA"][load][k]
            order["relative_gains"][load][k] = (val-ref if k in load_memory.CAPACITY else ref-val)/ref
    by_load = order["arrivals"]["B"]
    for field in ("join_steps", "join_early", "join_late", "join_capacity_bound"):
        for panel in by_load.values():
            panel[field] = 0
        by_load["quality"][field+"_by_wave"] = [0, 0]
    by_load["quality"].update(join_enabled=False, streamed=16-n)
    return receipt


def test_regular_width_two_uses_both_recomputed_controls_and_checks_the_reverse_order(study, panels):  # noqa: F811
    order = study["raw_recalculation"][1]["orders"][1]
    period = _round(panels[0]["champion"], order, 1, 7, True)
    check = partial_history._regular_loss
    # B beats A but loses to AA. Swapping the controls must not change the result.
    assert check(period, order)
    for arm in period["arms"]:
        arm["name"] = {"A": "AA", "B": "B", "AA": "A"}[arm["name"]]
    loads = order["per_load"]
    loads["A"], loads["AA"] = loads["AA"], loads["A"]
    assert check(period, order)
    loads["A"]["2"]["output_tps"] *= .9
    with pytest.raises(ValueError):
        check(period, order)


def _sealed(root, data, panels, monkeypatch, *, last_loss=True):
    """Reuse the cumulative fixture writer. Only test inputs change, never the reader."""
    runs, waves = deepcopy(panels), []
    for i, (run, widths) in enumerate(zip(runs, ((12, 7), (16, 5), (7, 6)), strict=True), 1):
        run["rounds"] = []
        for j, n in enumerate(widths):
            order = data["raw_recalculation"][i]["orders"][j]
            run["rounds"].append(_round(run["champion"], order, j, n, j == 0 and (i != 3 or last_loss)))
            waves.append({"attempt": i, "order": j+1, "width": 16,
                          "groups": [{"initial_sent": n, "consumers": n, "streamed": 16-n}]})

    def add_parent(obj):
        if set(obj) == {"scope"}:
            rounds = [{"seed": o["seed"], "arms": [{"name": k, "result": _result(o["seed"], 100.)}
                                                    for k in o["order"]]}
                      for o in data["raw_recalculation"][0]["orders"]]
            obj = dict(obj, rounds=rounds)
        elif set(obj) == {"trials", "restart"}:
            obj = dict(obj, original_unchanged=True)
        return encode(obj)

    with monkeypatch.context() as patch:
        patch.setattr(fixtures, "encode", add_parent)
        path, _ = fixtures._write(root, data, runs)
    for run, attempt in zip(runs, data["attempts"], strict=True):
        screen = run["screen"]
        direct = {"confirmation": run["confirmation"]["mixed"]["stagger"]}
        for key, plan in (("controls", screen["baseline"]), ("nominated", attempt["strategy"])):
            direct[key] = [r["sample"]["mixed"]["stagger"] for r in screen["rows"] if r["plan"] == plan]
        attempt["direct_stagger"] = direct
    (root / "timelines.json").write_bytes(encode({"observed_only": True, "serving_authorized": False, "waves": waves}))
    path.write_bytes(encode(data))
    return path, sha(path.read_bytes())


def test_replay_exports_only_advice_and_rechecks_raw_zip(tmp_path, study, panels, monkeypatch, capsys):  # noqa: F811
    path, pin = _sealed(tmp_path, study, panels, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["partial_history", str(path), "--sha256", pin])
    partial_history.main()
    expected = {"source": pin, "mismatches": 12, "split": 7, "threshold": 6}
    assert capsys.readouterr().out == encode(expected).decode() + "\n"
    with pytest.raises(ValueError):
        partial_history.derive(path, "a"*64)
    (tmp_path / "retry.zip").write_bytes(b"damaged")
    with pytest.raises(ValueError):
        partial_history.derive(path, pin)


def test_two_regular_losses_are_insufficient_even_with_mixed_support(tmp_path, study, panels, monkeypatch):  # noqa: F811
    assert partial_history.derive(*_sealed(tmp_path, study, panels, monkeypatch, last_loss=False)) is None
