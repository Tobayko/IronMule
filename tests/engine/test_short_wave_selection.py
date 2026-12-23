"""Pin the observed tail, verify its direct replay and protect both timings."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ironmule import evolution, ttft_policy
from ironmule._experience_store import encode, sha
from ironmule_product import ggml_bridge
from lab.portable_gpu import kernel_profile, profile_trial, profile_watch
from test_profile_latency import PARENT, _waves
from test_profile_trial import panel  # noqa: F401
from test_ttft_policy import _per_request


def _parent():
    parent = deepcopy(PARENT)
    parent["runtime"]["short_wave"] = ttft_policy.SHORT_WAVE
    parent["runtime"]["profile_mmq"]["version"] = ttft_policy.SHORT_VERSION
    return parent


def _screen(prefer, previous=()):
    screen = ttft_policy.start(_parent(), previous, protocol=ttft_policy.POOLED)
    while (plan := evolution.next_plan(screen)) is not None:
        assert plan["ordered"] == plan["gather"] == 0
        sample = _per_request(plan)
        sample["staggered"] = _waves()
        if plan == screen["baseline"]:
            measurements = [[26, 55, 80], [55, 35, 85]]
        elif plan["packed"] == prefer:
            measurements = [[26, 20, 75], [55, 54, 80]]
        else:
            measurements = [[26, 10, 78], [55, 86, 90]]
        sample["short_wave"] = measurements
        screen["rows"].append(dict(plan=plan, sample=sample))
    return screen


def test_repeated_short_losses_nominate_a_change_but_a_missing_control_or_invalid_history_does_not(monkeypatch):
    raw = profile_trial.SHORT_HISTORY.read_bytes()
    history = json.loads(raw)
    assert profile_trial.short_advice(raw) == ttft_policy.SHORT_WAVE == profile_watch.SHORT_WAVE
    for study, key in zip(history["history"], ("j8", "dual"), strict=True):
        prior = (profile_trial.SHORT_HISTORY.parent / f"rtx-a6000-{key}-35b-20261222.json").read_bytes()
        assert sha(prior) == study["record_sha256"] and json.loads(prior)["artifact"] == study["archive_sha256"]
    with pytest.raises(ValueError):
        profile_trial.short_advice(raw + b" ")
    arms = history["history"][1]["measurements"][5]["timings"]
    arms["B"].reverse()
    monkeypatch.setattr(profile_trial, "SHORT_SHA", sha(encode(history)))
    assert profile_trial.short_advice(encode(history)) is None
    history["history"][0]["measurements"].pop()
    monkeypatch.setattr(profile_trial, "SHORT_SHA", sha(encode(history)))
    with pytest.raises(ValueError):
        profile_trial.short_advice(encode(history))


def test_short_wave_binds_local_images_and_protocol(panel, monkeypatch):  # noqa: F811
    args, base, digest, _ = panel
    monkeypatch.setenv("IRONMULE_PROFILE_SHORT", "unknown")
    with pytest.raises(ValueError):
        profile_trial.bind(args, base, digest)
    assert not base["runtime"]
    monkeypatch.setenv("IRONMULE_PROFILE_SHORT", ttft_policy.SHORT_WAVE)
    profile_trial.bind(args, base, digest)
    assert base["runtime"]["short_wave"] == profile_watch.SHORT_WAVE
    entry = base["runtime"]["profile_mmq"]
    assert entry["version"] == profile_watch.SHORT_VERSION == ttft_policy.SHORT_VERSION
    for stale in profile_trial.PREVIOUS_DUAL:
        with pytest.raises(ValueError):
            profile_trial.validate(dict(entry, panel=stale), base["hardware"], short=True)


def test_worst_short_request_affects_choice_and_earlier_rejections_cannot_repeat():
    for prefer in (0, 1):
        previous = []
        for i in range(3):
            s = _screen(prefer, previous)
            winner = evolution.winner(s)
            if not i:
                assert winner["packed"] == prefer
            assert winner not in [r["strategy"] for r in previous]
            assert sum(r["plan"] == winner for r in s["rows"]) == 2
            assert sum(r["plan"] == s["baseline"] for r in s["rows"]) == 2
            evolution.validate_screen(json.loads(encode(s)), winner, _parent())
            previous.append({"strategy": winner})


@pytest.mark.parametrize("kind", ["dropped", "edited", "reversed", "bool", "nan", "end", "order", "version"])
def test_short_wave_protocol_cannot_be_downgraded_or_invalidated(kind):
    s = _screen(0)
    winner = evolution.winner(s)
    sample = s["rows"][1]["sample"]
    times = sample["short_wave"]
    if kind == "dropped":
        sample.pop("short_wave")
    elif kind == "edited":
        times[0][0] = 27
    elif kind == "reversed":
        times.reverse()
    elif kind == "bool":
        times[0][1] = True
    elif kind == "nan":
        times[0][1] = float("nan")
    elif kind == "end":
        times[1][2] = 1
    elif kind == "order":
        times[0][1] = times[1][1]
    else:
        s.pop("short_wave")
    with pytest.raises(ValueError):
        evolution.validate_screen(s, winner, _parent())


@pytest.mark.parametrize("fault", [None, "misgrade", "fallback", "no_action", "reorder", "clock", "reuse"])
def test_native_probe_preserves_request_identity_and_excludes_timings_from_answers(monkeypatch, fault):
    tasks = [SimpleNamespace(prompt=n, limit=9, key=str(n),
                             grade=lambda text, count=n: text == [count] and fault != "misgrade") for n in (55, 26)]
    tokenizer = SimpleNamespace(apply_chat_template=lambda msg, **kw: [0] * msg[0]["content"], decode=list)
    monkeypatch.setattr(kernel_profile, "panel", lambda _: {"tail2": (tasks, None)})

    class Engine:
        _argmax_only = object()
        full_fallback_rows = compact_rows = profile_short_steps = 0

        def _clear(self):
            pass

        def eog(self, token):
            return False

        def run(self, jobs):
            for j in jobs:
                j.first_ns = 100 + len(j.ids)
                j.finished_ns = 160
                j.reason = "eos"
                j.tokens = [len(j.ids)]
                j.reused = int(fault == "reuse")
                self.compact_rows += 1
            self.full_fallback_rows += int(fault == "fallback")
            self.profile_short_steps += int(fault != "no_action")
            return list(reversed(jobs)) if fault == "reorder" else jobs

    def run(start, target):
        return profile_trial._short_probe(Engine(), tokenizer, "candidate", target,
                                          clock=iter((start, 159 if fault == "clock" else 161)).__next__)

    if fault:
        with pytest.raises(ValueError):
            run(100, [])
    else:
        first, second = [], []
        assert run(100, first) == run(90, second)
        assert first == [[26, 26, 60], [55, 55, 60]] and second != first


def test_bridge_binds_both_counters_to_the_verified_candidate(monkeypatch):
    engine = SimpleNamespace(_argmax_only=object(), profile_short_steps=0, profile_regroups=0)
    enabled = []
    engine.enable_profile_short = lambda: enabled.append("short")
    engine.enable_profile_regroup = lambda: enabled.append("regroup")
    image = SimpleNamespace(ironmule_profile_mmq_sha256=lambda: profile_trial.HEADER.encode(),
                            ironmule_profile_mmq_calls=lambda: 0, ironmule_profile_pair_calls=lambda: 0)
    monkeypatch.setattr(ggml_bridge, "_cuda_image", lambda _: (image, True))
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    monkeypatch.setenv("IRONMULE_PROFILE_SHORT", ttft_policy.SHORT_WAVE)
    monkeypatch.setenv("IRONMULE_PROFILE_PAIR", "a" * 64)
    monkeypatch.setenv("IRONMULE_PROFILE_MMQ", "b" * 64)
    plan = dict(ttft_policy.DEFAULT, burst=1)
    read = ggml_bridge._profile_mmq_counter(engine, plan)
    assert enabled == ["short", "regroup"]
    engine.profile_short_steps = 1
    assert read()[profile_watch.SHORT_FIELD] == 1
    engine.profile_short_steps = 0
    with pytest.raises(ValueError):
        read()
    with pytest.raises(ValueError):
        ggml_bridge._profile_mmq_counter(engine, dict(plan, ordered=1))
