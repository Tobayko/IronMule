"""Synthetic sealed panels exercise advisory eligibility, not GPU speed."""
import json
import sys

import pytest
import test_stagger_memory as fixtures
from test_load_memory import adaptive, study  # noqa: F401
from test_paired_watch import _result

from ironmule import load_memory, wave_policy
from ironmule._experience_store import encode, sha
from lab.portable_gpu import join_history, paired_35b, stagger_outcomes


def _rows(prefixes=(7, 14, 16, 4, 6, 16)):
    tokens = {name: [60, 9] for name in ("A", "B", "AA")}
    rows = []
    for i, n in enumerate(prefixes):
        ends = {"A": [110., 90.], "AA": [100., 95.], "B": [90. if n == 16 else 105., 94.]}
        row = stagger_outcomes._compare([[n, 16-n]], ends, tokens)
        rows.append(dict(row, attempt=i//2+1, order=i%2+1))
    return rows


def test_target_is_observed_and_both_patterns_span_searches_and_orders():
    fit = join_history._fit
    assert fit(_rows((5, 16, 16, 3)), 5, 2) == {"delayed": 2, "full": 2, "split": 5}
    assert fit(_rows(), 5, 3) is None
    assert fit(_rows((7, 16, 4, 16)), 7, 2) is None
    assert fit(_rows((7, 14, 16, 16)), 7, 2) is None
    assert fit(_rows((7, 14, 4, 11)), 7, 2) is None
    with pytest.raises(ValueError):
        fit(_rows()[:-1], 7, 3)
    with pytest.raises(ValueError):
        fit([_rows()[1], *_rows()[1:]], 7, 3)


@pytest.mark.parametrize(("i", "bad"), [
    (0, {"wave_delta_ms": [0., 1.]}), (0, {"pooled_output_gain": .01}),
    (2, {"wave_delta_ms": [1., -15.]}), (2, {"pooled_output_gain": 0.}),
    (5, {"dispatch": "multiple", "groups": [[7, 0], [9, 0]]}),
])
def test_no_cherry_picking_contradictory_evidence(i, bad):
    rows = _rows()
    rows[i].update(bad)
    assert join_history._fit(rows, 7, 3) is None


def _study(tmp_path, data, monkeypatch, *, wrong=False):
    """Generate full request receipts and direct controls without mocking any reader."""
    runtime = data["scope"]["runtime"]
    feedback = {"source": runtime["load_advice"]["source"], "mismatches": 12, "split": 7}
    runtime.update(stagger_dispatch=wave_policy.STAGGER_RETRY, stagger_prefix=7, stagger_feedback=feedback)
    for i, trial in enumerate(data["trials"][1:]):
        trial["strategy"]["stripe_map"] = [8 << i, 0, 8]
    orders = [o for trial in data["raw_recalculation"][1:] for o in trial["orders"]]
    prefixes = (7, 14, 16, 4, 6, 16)
    calls = iter(zip(prefixes, orders, strict=True))
    original = fixtures._period
    point = {"split": 7, "digest": "9"*64}

    def period(scope, index, _):
        n, order = next(calls)
        by_load = order["arrivals"]["B"]
        for panel in by_load.values():
            panel.update(cohort_deferrals=0, cohort_capacity_bound=0)
        by_load["quality"].update(cohort_enabled=False, cohort_deferrals_by_wave=[0, 0],
                                  cohort_capacity_bound_by_wave=[0, 0])
        receipt = original(scope, index, n)
        for arm in receipt["arms"]:
            name = arm["name"]
            times = {"A": 110., "AA": 100., "B": 90. if n == 16 else 105.}
            result = _result(receipt["seed"], times[name])
            if name == "B":
                for key, i in (("copy_waves", -1), ("quality_waves", 0)):
                    result[key][i]["worker"] = arm["result"][key][i]["worker"]
                if n == 16:
                    trace = result["quality_waves"][0]["worker"]["arrivals"]
                    trace["drain_checks"] = 0
                    trace["events"][0].update(scan_us=None, drain_us=None, first_us=None)
            metrics = paired_35b._metrics(result["quality_waves"])
            metrics.pop("accuracy")
            order["per_load"][name]["quality"] = metrics
            if wrong == "control" and name == "AA" and n == 6:
                row = result["quality_waves"][0]["requests"][0]
                row.update(answer="incorrect", answer_sha256=paired_35b._digest("incorrect"))
            arm["result"] = result
        for k, val in order["per_load"]["B"]["quality"].items():
            ref = order["per_load"]["AA"]["quality"][k]
            order["relative_gains"]["quality"][k] = (val-ref if k in load_memory.CAPACITY else ref-val)/ref
        return receipt

    def include_panels(obj):
        if set(obj) == {"scope"}:
            rounds = [{"seed": o["seed"], "arms": [{"name": k, "result": _result(o["seed"], 100.)}
                                                    for k in o["order"]]}
                      for o in data["raw_recalculation"][0]["orders"]]
            if wrong == "parent":
                rounds[0]["arms"][1]["result"]["copy_waves"][0]["requests"][0]["finish_reason"] = "length"
            obj = dict(obj, rounds=rounds)
        elif "rounds" in obj:
            sample = {"mixed": {"stagger": point}}
            rows = [{"plan": plan, "sample": sample} for plan in ({}, obj["scope"]["strategy"])]
            obj = dict(obj, screen={"baseline": {}, "rows": rows*2}, confirmation=sample)
        return encode(obj)

    with monkeypatch.context() as patch:
        patch.setattr(fixtures, "_period", period)
        patch.setattr(fixtures, "encode", include_panels)
        path, _ = fixtures._fixture(tmp_path, data)
    summary = path.with_name("timelines.json")
    timeline = json.loads(summary.read_bytes())
    for n, wave in zip(prefixes, timeline["waves"], strict=True):
        wave["groups"][0].update(initial_sent=n, streamed=16-n, consumers=n)
    summary.write_bytes(encode(timeline))
    for attempt in data["attempts"]:
        attempt["direct_stagger"] = {"controls": [point]*2, "nominated": [point]*2, "confirmation": point}
    restart = {key: data["trials"][-1][key] for key in ("active", "event")}
    audit = encode({"trials": 4, "restart": restart, "original_unchanged": True})
    path.with_name("audit.json").write_bytes(audit)
    data["transfers"]["audit.json"] = sha(audit)
    path.write_bytes(encode(data))
    return path, sha(path.read_bytes())


def test_only_compact_advice_and_recheck_after_restart(tmp_path, adaptive, monkeypatch, capsys):  # noqa: F811
    path, pin = _study(tmp_path, adaptive, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["join_history", str(path), "--sha256", pin])
    join_history.main()
    assert capsys.readouterr().out == encode({"source": pin, "full": 2, "delayed": 4, "split": 7}).decode()+"\n"
    with pytest.raises(ValueError):
        join_history.derive(path, "a"*64)
    bundle = tmp_path / "g2.zip"
    bundle.write_bytes(bundle.read_bytes()+b"x")
    with pytest.raises(ValueError):
        join_history.derive(path, pin)


@pytest.mark.parametrize("arm", ["control", "parent"])
def test_wrong_output_despite_matching_receipt_hash(tmp_path, adaptive, monkeypatch, arm):  # noqa: F811
    path, pin = _study(tmp_path, adaptive, monkeypatch, wrong=arm)
    with pytest.raises(ValueError, match="failed answer verification"):
        join_history.derive(path, pin)


def test_resealed_summary_cannot_change_direct_confirmation(tmp_path, adaptive, monkeypatch):  # noqa: F811
    path, _ = _study(tmp_path, adaptive, monkeypatch)
    row = adaptive["attempts"][0]["direct_stagger"]
    row["confirmation"] = dict(row["confirmation"], digest="8"*64)
    path.write_bytes(encode(adaptive))
    with pytest.raises(ValueError):
        join_history.derive(path, sha(path.read_bytes()))
