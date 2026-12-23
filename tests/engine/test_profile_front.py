"""Archived 35B measurements and synthetic probes. No device or lease."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest
import test_profile_prefix_lineage as lineage
from test_mmvq_check import _libs
from test_paired_35b import loopback  # noqa: F401
from test_profile_prefix_trial import _activate
from test_profile_prefix_watch import _cases, archive, split, study  # noqa: F401
from test_profile_trial import panel  # noqa: F401
from test_short_wave_watch import _candidate

from ironmule import moe_codegen, ttft_policy
from ironmule._experience_store import encode, sha
from lab.portable_gpu import mmvq_check, mmvq_oracle, paired_watch, profile_watch
from lab.portable_gpu import profile_front as f


def test_recompute_with_one_control_for_the_entire_mixed_period():
    report = f.analyze()
    assert report["serving_authorized"] is report["g2"] is False
    rows = report["comparisons"]
    summary = report["summary"]
    assert (
        summary["losses"] == 11
        and summary["front_dominant"] == 9
        and summary["tail_max_losses"] == 12
    )
    assert summary["first16_ms"] == pytest.approx(163.19042048417)
    assert summary["last2_ms"] == pytest.approx(16.69791759923)
    assert summary["net_ms"] == pytest.approx(179.8883380834)
    assert all(
        r["mixed_ms"] == pytest.approx(r["first16_ms"] + r["last2_ms"]) for r in rows
    )
    recent = [r for r in rows if r["study"] == "before" and r["mixed_ms"] > 0]
    assert [r["control"] for r in recent] == ["AA", "A"]
    assert all(r["last_first_token_ms"] < 0 and r["last2_ms"] < 0 for r in recent)
    assert [r["after_last_first_token_ms"] for r in recent] == pytest.approx(
        [19.590, 30.683], abs=0.001
    )
    assert f.nomination() == {
        "report": sha(encode(report)),
        "proposal": {"stripe": 8, "packed": 1, "rows": [1, 4]},
    }


@pytest.mark.parametrize("kind", ["35b", "waves"])
def test_changed_last_byte_and_crossed_sources_are_ineligible(monkeypatch, kind):
    read = f.generation_bundle._read

    def changed(path, limit):
        data = read(path, limit)
        return data + b" " if f"before-{kind}" in path.name else data

    monkeypatch.setattr(f.generation_bundle, "_read", changed)
    with pytest.raises(ValueError, match="history digest"):
        f.analyze()


def test_no_nomination_on_an_unconfirmed_or_ambiguous_first_wave():
    rows = f.analyze()["comparisons"]
    nominated = [r for r in rows if r["study"] == "before" and r["trial"] == 2]
    assert len(nominated) == 2 and all(r["tail_max_regressed"] for r in nominated)
    assert f._decision(rows[:-3])["proposal"] is None
    nominated[0]["first16_strict"] = False
    assert f._decision(rows)["proposal"] is None
    nominated[0]["first16_strict"] = True
    for row in rows[-2:]:
        row.update(first16_strict=True, mixed_ms=-1)
    assert f._decision(rows)["proposal"] is None


@pytest.mark.parametrize("error", ["B", "A", "AA", "tokens", "total", "nan"])
def test_each_wave_reconciles_with_the_individual_order(error):
    def read(name):
        return json.loads(
            (
                f.profile_overlap.RESULTS / f"rtx-a6000-before-{name}-20261222.json"
            ).read_bytes()
        )["trials"][2]

    waves = read("waves")[1]
    result = read("35b")["measurements"][1]
    if error in f.ARMS:
        waves[error][-2][8] += 1
    elif error == "tokens":
        result["last2"]["output_tps"][0] += 1
    elif error == "total":
        result["mixed"]["output_tps"][2] *= 1.01
    else:
        waves["B"][-1][7] = float("nan")
    with pytest.raises(ValueError):
        f._period(result, waves)


def _search(data, preferred):
    # Synthetic direct samples make each new alternative win in turn.
    # The HTTP watcher receives the full existing prefix-v1 trace.
    advice = f.nomination()
    for key in ("scope", "champion"):
        data[key]["runtime"]["mixed_decode"] = deepcopy(advice)
        data[key]["runtime"]["mmvq_oracle"] = mmvq_check.VERSION
    history = data["watch_history"]
    screen = ttft_policy.start(
        data["champion"],
        [],
        protocol=ttft_policy.POOLED,
        active=history[0]["active"],
        history=history,
    )
    old = data["screen"]
    chosen = None
    while (plan := ttft_policy.next_plan(screen)) is not None:
        assert len(screen["rows"]) < 10
        assert moe_codegen._plan(plan) == plan
        base = plan == screen["baseline"]
        assert plan["burst"] == int(not base)
        assert not any(
            plan[k] for k in ("gather", "ordered", "graph", "tile", "triple")
        )
        sample = deepcopy(
            next(
                r["sample"]
                for r in old["rows"]
                if (r["plan"] == old["baseline"]) == base
            )
        )
        if not base:
            if plan["rows"] == preferred:
                chosen = plan
                sample["short_wave"] = [[26, 9, 90], [55, 17, 95]]
                data["confirmation"] = deepcopy(sample)
            else:
                sample["short_wave"] = [[26, 31, 96], [55, 41, 98]]
        screen["rows"].append({"plan": plan, "sample": sample})
    assert chosen == ttft_policy.winner(screen)
    assert len(screen["rows"]) == 10
    assert sum(r["plan"] == chosen for r in screen["rows"]) == 2
    assert sum(r["plan"] == screen["baseline"] for r in screen["rows"]) == 2
    assert all(
        r["plan"]["rows"] == 2
        or (r["plan"]["stripe"] == 8 and r["plan"]["packed"] == 1)
        for r in screen["rows"]
    )
    data["screen"] = screen
    data["scope"]["strategy"] = chosen
    for index in range(2):
        arm = _candidate(data, index)
        for state in [
            arm["before"],
            arm["after"],
            *(
                w["worker"]
                for w in arm["result"]["copy_waves"] + arm["result"]["quality_waves"]
            ),
        ]:
            state["strategy"] = chosen
            state["prefill"]["moe_column_calls"] = state["prefill"]["calls"]
            state["prefill"]["scalar_mmvq"] = {
                "rows": preferred,
                "stripe": 8,
                "calls": [0] * 9,
            }
        front, tail = arm["result"]["quality_waves"]
        front["worker"]["prefill"]["scalar_mmvq"]["calls"][4] = 39
        for state in (tail["worker"], arm["after"]):
            state["prefill"]["scalar_mmvq"]["calls"][4] = 39
            state["prefill"]["scalar_mmvq"]["calls"][2] = 78
    return data


@pytest.mark.parametrize("width", [1, 4])
def test_both_new_candidates_replay_with_all_existing_mandatory_controls(split, width):  # noqa: F811
    data = _search(split[0], width)
    assert profile_watch.assigned(data["scope"])
    result = paired_watch.judge(data)
    assert result["status"] == "passed", result
    for i in range(2):
        for fault in ("control", "j8", "column", "answer", "first"):
            bad = deepcopy(data)
            arm = _candidate(bad, i)
            tail = arm["result"]["quality_waves"][-1]
            if fault == "control":
                bad["rounds"][i]["arms"].pop()
            elif fault == "j8":
                tail["worker"]["prefill"]["profile_mmq_calls"] -= 39
            elif fault == "column":
                tail["worker"]["prefill"]["moe_column_calls"] -= 1
            elif fault == "answer":
                tail["requests"][0]["answer"] = "incorrect"
            else:
                tail["requests"][0]["ttft_ms"] += 12
            assert paired_watch.judge(bad)["status"] != "passed"


@pytest.mark.parametrize(
    "error", ["source", "advice", "parent", "shape", "confirmation", "missing"]
)
def test_invalid_or_unrepeatable_discoveries_fail_closed(split, error):  # noqa: F811
    data = _search(split[0], 4)
    screen = data["screen"]
    if error == "source":
        data["champion"]["runtime"]["mixed_decode"]["report"] = "a" * 64
    elif error == "advice":
        screen["feedback"]["mixed_decode"]["proposal"]["rows"][0] = True
    elif error == "parent":
        del data["champion"]["runtime"]["mixed_decode"]
    elif error == "shape":
        first = next(r for r in screen["rows"] if r["plan"]["rows"] == 1)
        first["plan"]["rows"] = 2
    elif error == "confirmation":
        data["confirmation"]["prefix_dispatch"]["j8"] = 39
    else:
        screen["rows"].pop(-1)
    assert paired_watch.judge(data)["status"] == "invalid"


def _receipt(scope, champion, origin, *, device=True):
    # Synthetic reference values and idealized grid. Never accepted as field evidence.
    build = {"nvcc": "12.8.93", "binary": "a" * 64}
    return mmvq_check._report(
        scope, champion, origin, build, device, b"".join(mmvq_oracle.expected())
    )


@pytest.mark.parametrize("width", [1, 4])
def test_three_image_guard_binds_real_shape_origin_and_every_grid(split, width):  # noqa: F811
    data = _search(split[0], width)
    scope, champion, origin = data["scope"], data["champion"], _libs("c")
    receipt = data["mixed_decode_test"] = _receipt(scope, champion, origin)
    f.verify(data, origin)
    assert paired_watch.judge(data)["passed"]
    assert receipt["arms"][-1]["frames"][0][4:7] == [8, 8, 64 // width]
    assert len(encode(data)) < f.generation_bundle._MAX_FILE
    for fault in (
        "missing",
        "hardware",
        "advice",
        "host",
        "shape",
        "build",
        "origin",
        "grid",
        "values",
        "type",
        "image",
        "probe",
        "profile",
        "short",
    ):
        bad = deepcopy(data)
        proof = bad["mixed_decode_test"]
        if fault == "missing":
            del bad["mixed_decode_test"]
        elif fault == "hardware":
            bad["scope"]["hardware"]["device_sha256"] = "b" * 64
        elif fault == "advice":
            bad["scope"]["runtime"]["mixed_decode"]["report"] = "a" * 64
        elif fault == "host":
            bad["mixed_decode_test"] = _receipt(scope, champion, origin, device=False)
        elif fault == "shape":
            bad["scope"]["strategy"]["rows"] = 2
        elif fault == "build":
            proof["build"]["binary"] = "invalid"
        elif fault == "origin":
            proof["inputs"]["original"] = _libs("9")
        elif fault == "grid":
            proof["arms"][2]["frames"][-1][6] += 1
        elif fault == "values":
            proof["values"] = "AAAA" + proof["values"][4:]
            if proof["values"] == receipt["values"]:
                proof["values"] = "////" + proof["values"][4:]
        elif fault == "type":
            proof["device"] = 1
        elif fault == "image":
            bad["scope"]["binary"] = _libs("6")
        elif fault == "probe":
            row = next(
                row
                for row in bad["screen"]["rows"]
                if row["plan"]["rows"] == 4 // width
            )
            row.pop("sample")
            row["error"] = "not run"
        elif fault == "profile":
            bad["scope"]["runtime"]["profile_mmq"]["header"] = "a" * 64
        else:
            proof["values"] = proof["values"][:-1]
        with pytest.raises(ValueError):
            f.verify(bad, origin)
    with pytest.raises(ValueError):
        f.verify(data, _libs("7"))


def test_a_calibration_or_legacy_record_cannot_claim_extra_coverage(split):  # noqa: F811
    data = split[0]
    f.verify(data, None)
    with pytest.raises(ValueError):
        f.verify(dict(data, mixed_decode_test={}), None)
    g1 = {"scope": _search(data, 1)["champion"], "champion": None}
    f.check_receipt(g1, None)
    with pytest.raises(ValueError):
        f.verify(dict(g1, mixed_decode_test={}), None)


@pytest.mark.skipif(
    lineage.dream._lib() is None, reason="Rust Dream library unavailable"
)
def test_synthetic_rollout_restarts_and_returns_to_g1(
    split,  # noqa: F811
    loopback,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    data = _search(split[0], 4)
    seen = []

    def execute(tree, state, scope, champion, origin, *, device=False):
        assert device is True
        assert scope["strategy"] == data["scope"]["strategy"]
        seen.append(scope["strategy"]["rows"])
        return _receipt(scope, champion, origin)

    original_simulation = lineage._simulate_device
    builds = []

    def simulate(*args):
        origin = original_simulation(*args)
        original_build = lineage.strategy_search.build

        def build(*pos, **kwargs):
            if "plan" in kwargs:
                builds.append(kwargs)
            else:
                assert "scalar" not in kwargs
            return original_build(*pos, **kwargs)

        monkeypatch.setattr(lineage.strategy_search, "build", build)
        return origin

    monkeypatch.setattr(lineage, "_simulate_device", simulate)
    readings = lineage._readings
    setup = lineage._setup

    def startup(arm):
        states = readings(arm)
        if arm["name"] == "B":
            for i, state in enumerate(states[1:]):
                state["prefill"]["scalar_mmvq"]["calls"][2] = 78 * i
        return states

    def monitor(endpoint, patch, workers):
        if len(workers[0]) == 6:
            # Preserve the existing prefix high-water mark. Reset only the new
            # device counter to trigger the actual managed withdrawal.
            healthy, reset = workers[0][-2:]
            reset["prefill"]["profile_pair_prefix"] = healthy["prefill"][
                "profile_pair_prefix"
            ]
            healthy["prefill"]["scalar_mmvq"]["calls"][2] += 78
            assert healthy["prefill"]["scalar_mmvq"] != reset["prefill"]["scalar_mmvq"]
        return setup(endpoint, patch, workers)

    monkeypatch.setattr(lineage, "_readings", startup)
    monkeypatch.setattr(lineage, "_setup", monitor)
    monkeypatch.setattr(mmvq_check, "experiment", execute)
    lineage.test_recover_prefix_commit_and_reject_swapped_or_incomplete_evidence(
        split, loopback, tmp_path, monkeypatch
    )
    assert seen == [4]
    assert builds == [
        {"profile": True, "plan": data["scope"]["strategy"], "scalar": True}
    ]


def test_bind_new_search_only_after_both_current_panels(panel, monkeypatch):  # noqa: F811
    from lab.portable_gpu import (
        generations,
        profile_panel,
        profile_repeat,
        profile_trial,
    )

    args, base, digest, proof = panel
    args.action = "learn"
    _activate(monkeypatch)
    monkeypatch.setenv("IRONMULE_PROFILE_MMQ", digest)
    monkeypatch.setenv("IRONMULE_PROFILE_FRONT", ttft_policy.MIXED_DECODE)
    monkeypatch.setattr(profile_trial, "prefix_sources", list)
    monkeypatch.setattr(profile_trial, "PREFIX_BUILD", proof["build"])
    monkeypatch.setattr(profile_panel, "LENGTHS", profile_trial.HISTORICAL_ROWS + (29,))
    monkeypatch.setattr(profile_repeat, "CELLS", 198)
    monkeypatch.setattr(
        profile_trial.time, "time_ns", lambda: profile_trial.PREFIX_AFTER_NS
    )
    base["runtime"]["group_equal_prompts"] = True
    monkeypatch.setattr(generations.cuda_dream, "_scope", lambda _: deepcopy(base))
    proof["summary"][profile_trial.MODE]["wins"] = 194
    with pytest.raises(ValueError):
        generations.binding(args)
    proof["summary"][profile_trial.MODE]["wins"] = 198
    proof["copy"]["summary"]["fixed-pair"]["wins"] = 17
    with pytest.raises(ValueError):
        generations.binding(args)
    proof["copy"]["summary"]["fixed-pair"]["wins"] = 18
    bound = generations.binding(args)["runtime"]
    assert bound["mixed_decode"] == f.nomination()
    monkeypatch.setenv("IRONMULE_PROFILE_FRONT", "stale")
    with pytest.raises(ValueError, match="requires fresh prefix"):
        generations.binding(args)
    monkeypatch.delenv("IRONMULE_PROFILE_FRONT")
    legacy = generations.binding(args)["runtime"]
    assert "mixed_decode" not in legacy
    assert legacy["generation_code"] != bound["generation_code"]
