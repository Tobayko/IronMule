"""Model-free checks of Dream's live screening decisions and retrospective replay."""

import importlib
import json
import math
from types import SimpleNamespace

import pytest

from ironmule import dream
from ironmule.runtime import BASELINE, Engine

pytestmark = pytest.mark.skipif(dream._lib() is None, reason="native planner unavailable")


def _result(prefill, decode):
    return {"total_ns": prefill + decode, "prefill_ns": prefill, "decode_ns": decode,
            "logical_tokens": [1, 2], "deterministic": True}


def _screen(tmp_path, monkeypatch, samples):
    """Run explore with the real planner and a synthetic measurement boundary."""
    tune = importlib.import_module("ironmule.tune")
    monkeypatch.setattr(dream, "STORE", tmp_path)
    checkpoint = tmp_path / "pending.json"
    monkeypatch.setenv(dream.CHECKPOINT_ENV, str(checkpoint))
    model = SimpleNamespace(identity=SimpleNamespace(identity_sha256="0" * 64))
    monkeypatch.setattr(tune, "resolve_local_model", lambda _: model)
    monkeypatch.setattr(tune, "load_engine", lambda *a, **kw: (SimpleNamespace(), None))
    monkeypatch.setattr(Engine, "needs_reload", staticmethod(lambda *_: False))
    monkeypatch.setattr(tune, "prompt_ids", lambda *_: [5, 6])
    monkeypatch.setattr(tune, "_eos_ids", lambda _: ())
    monkeypatch.setattr(tune, "_close_engine", lambda _: None)
    monkeypatch.setattr(tune, "_release_device_memory", lambda: None)
    monkeypatch.setattr(tune, "probe_too_slow", lambda *_: None)
    pending = []
    choose = dream.Planner.choose

    def bounded(self, *args):
        return choose(self, *args) if len(pending) < len(samples) else (-1, 0)

    def measure(*args, **kwargs):
        if not checkpoint.exists():
            return _result(40, 60)
        node = json.loads(checkpoint.read_text())["pending"]
        assert "forecast" in node and "status" not in node and "feedback" not in node
        pending.append(node)
        sample = samples[len(pending) - 1]
        if isinstance(sample, Exception):
            raise sample
        return sample

    monkeypatch.setattr(dream.Planner, "choose", bounded)
    monkeypatch.setattr(tune, "measure", measure)
    screen = dream.explore("m", "p", 8, 3, None, {"class": "cpu"}, 10)
    tree = json.loads((dream.tree_dir() / (screen["tree"] + ".json")).read_text())
    state = json.loads(dream.state_path("cpu").read_text())
    return screen, pending, tree["nodes"], state


def test_live_forecast_is_frozen_before_update_and_one_corner_is_measured(tmp_path, monkeypatch):
    screen, pending, nodes, state = _screen(tmp_path, monkeypatch, [
        _result(10, 60), _result(50, 70), _result(35, 60),
    ])
    first, joint, corner = (nodes[dream._key(n["knobs"])] for n in pending)
    assert first["feedback"]["classification"] == "faster_than_expected"
    assert joint["parent"] == dream._key(first["knobs"])
    assert joint["feedback"]["classification"] == "slower_than_expected"
    assert joint["feedback"]["actual_log_effect"] == pytest.approx(math.log(120 / 70))
    assert joint["feedback"]["stage_delta_ns"] == {"prefill_ns": 40, "decode_ns": 10}
    assert joint["feedback"]["largest_slowdown"] == ["prefill"]
    assert corner["parent"] == first["parent"] and corner["change"] == joint["change"]
    assert corner["ablation_of"] == dream._key(joint["knobs"])
    assert corner["forecast"]["observations"] == 1
    expected = state["log"][1]["posterior_mean"][1]
    assert corner["forecast"]["expected_log_effect"] == expected > 0
    assert corner["feedback"]["error_log_effect"] == pytest.approx(math.log(0.95) - expected)
    assert corner["feedback"]["screen_log_interaction"] == pytest.approx(math.log(120 / 70 / 0.95))
    assert screen["best"] == first["knobs"]
    for before, log in zip(pending, state["log"], strict=True):
        node = nodes[log["node"]]
        assert node["forecast"] == log["forecast"] == before["forecast"]
        assert node["feedback"] == log["feedback"]
        assert log["forecast"]["posterior_sd"] == log["posterior_sd"][0]


def test_missing_corner_never_overrides_stop_or_a_failed_arm(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        _, pending, nodes, _ = _screen(tmp_path, patch, [_result(10, 60), _result(60, 60)])
    assert len(pending) == 2  # _screen stopped the planner exactly at the opportunity
    _, trial = dream._missing_corner(nodes)
    _, knob, value, corner = trial
    planner = dream.Planner(dream.DEFAULT_CONFIG)
    try:
        planner.fail(f"{knob}={value}", 1.0)
        decision = {}
        assert dream.pick(planner, nodes, decision=decision)[3] != corner
        assert not decision
    finally:
        planner.close()
    latest = nodes[dream._key(pending[-1]["knobs"])]
    latest["ratio"] = 0.6
    assert dream._missing_corner(nodes) is None  # an improvement
    latest.update(status="differs", ratio=None)
    assert dream._missing_corner(nodes) is None


@pytest.mark.parametrize(("sample", "failure"), [
    (ValueError("unsupported cache"), "unsupported"),
    ({**_result(1, 2), "logical_tokens": [999]}, "differs"),
    ({**_result(1, 2), "deterministic": False}, "nondeterministic"),
])
def test_failed_screen_updates_only_failure_and_cost(tmp_path, monkeypatch, sample, failure):
    screen, _, nodes, state = _screen(tmp_path, monkeypatch, [sample])
    log, = state["log"]
    node = nodes[log["node"]]
    assert node["feedback"] == log["feedback"] == {"classification": "failure", "reason": failure}
    assert node["ratio"] is None and "result" not in node and log["log_effect"] is None
    assert state["learned"][log["arm"]]["failures"] == 1
    assert state["learned"][log["arm"]]["observations"] == 0
    assert screen["best"] == BASELINE.as_dict()


@pytest.mark.parametrize("legacy", [False, True])
def test_interrupted_screen_does_not_invent_a_prediction_or_speed(tmp_path, monkeypatch, legacy):
    with pytest.raises(RuntimeError, match="worker died"):
        _screen(tmp_path, monkeypatch, [_result(20, 40), RuntimeError("worker died")])
    checkpoint = json.loads((tmp_path / "pending.json").read_text())
    if legacy:
        del checkpoint["pending"]["forecast"]
    screen = dream.record_crash(checkpoint, "simulated worker exit")
    assert screen["best_result"]["total_ns"] == 60
    tree = json.loads((dream.tree_dir() / (screen["tree"] + ".json")).read_text())
    state = json.loads(dream.state_path("cpu").read_text())
    log = state["log"][-1]
    node = tree["nodes"][log["node"]]
    assert node["feedback"] == log["feedback"] == {"classification": "failure", "reason": "crashed"}
    assert node.get("forecast") == log.get("forecast") == checkpoint["pending"].get("forecast")
    assert log["log_effect"] is None and state["learned"][log["arm"]]["observations"] == 0
    assert state["learned"][log["arm"]]["failures"] == 1


def test_replay_reconstructs_its_own_chain_and_never_uses_a_second_override(monkeypatch):
    root = BASELINE.as_dict()
    a = {**root, "compiled_fixed_cache": True}
    b = {**root, "fused_argmax": True}
    c = {**root, "head_skip_prefill": True}
    ab = {**a, "fused_argmax": True}
    ac = {**a, "head_skip_prefill": True}
    ad = {**a, "prefill_into_fixed": True}
    # False recording metadata would erase the first corner and give the wrong parent.
    nodes = {
        dream._key(knobs): {"knobs": knobs, "status": "ok", "seconds": 1.0, "ratio": ratio,
                            "parent": "elsewhere", "order": 99, "ablation_of": "elsewhere"}
        for knobs, ratio in [(ad, 0.7), (ab, 1.5), (b, 0.95), (ac, 1.7), (c, 0.98), (a, 0.75)]
    }
    nodes[dream._key(root)] = {"knobs": root, "status": "ok", "seconds": 0, "ratio": 1.0, "parent": None}
    seen = []
    learn = dream._learn_from

    def trace(*args):
        seen.append(args[-1])
        return learn(*args)

    monkeypatch.setattr(dream, "_learn_from", trace)
    replay = dream.replay({"nodes": nodes}, "planner", budget_s=5)
    assert replay["seconds"] == 5 and replay["opened"] == 5
    assert [n["knobs"] for n in seen] == [a, ab, b, ac, ad]
    assert [n["order"] for n in seen] == [1, 2, 3, 4, 5]
    assert [n["ablation_of"] for n in seen if "ablation_of" in n] == [dream._key(ab)]
    assert seen[2]["parent"] == dream._key(root)
    assert nodes[dream._key(b)]["parent"] == "elsewhere"

    seen.clear()
    del nodes[dream._key(b)]
    dream.replay({"nodes": nodes}, "planner", budget_s=3)
    assert [n["knobs"] for n in seen] == [a, ab, ac]  # missing corner outside replay support


def test_legacy_replay_can_identify_stock_without_reading_a_hidden_parent():
    root = BASELINE.as_dict()
    del root["k3840_matvec"]
    child = {**root, "fused_argmax": True}
    nodes = {
        dream._key(child): {"seconds": 2.0},  # no parent, order or outcome available
        dream._key(root): {"parent": None, "knobs": root, "status": "ok", "ratio": 1.0},
    }
    replay = dream.replay({"nodes": nodes}, "planner", budget_s=1)
    assert replay["interrupted"] and replay["opened"] == 0
