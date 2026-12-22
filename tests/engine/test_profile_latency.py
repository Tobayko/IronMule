"""Release-relative TTFT for the two graded waves in the dual MMQ search."""
import json
from copy import deepcopy
from functools import partial
from types import SimpleNamespace

import pytest

from ironmule import evolution, ttft_policy
from ironmule._experience_store import encode, sha
from lab.portable_gpu import kernel_profile, strategy_probe
from test_ttft_policy import _per_request


PARENT = {"shape": [256, 64], "binary": "g1",
          "runtime": {"profile_mmq": {"panel": "d" * 64},
                      "profile_pair": {"panel": "b" * 64, "build": "a" * 64}}}


def _waves():
    return [dict(split=k, release_ns=15, elapsed_ns=115,
                 first_ns=[10] * k + [20] * (16-k), finish_ns=[100] * 16)
            for k in (2, 7)]


def _screen(*, prefer=None, trials=(), parent=PARENT):
    screen = ttft_policy.start(parent, trials, protocol=ttft_policy.POOLED)
    while (plan := evolution.next_plan(screen)) is not None:
        sample = _per_request(plan)
        if "profile_pair" in screen:
            sample["staggered"] = _waves()
            if prefer is not None and plan["stripe"] and plan["packed"] != prefer:
                # The only extra delay is one of the late 7+9 requests.
                sample["staggered"][1]["first_ns"][-1] = 90
        screen["rows"].append({"plan": plan, "sample": sample})
    return screen


@pytest.mark.parametrize("split", [2, 7])
def test_probe_starts_joining_clocks_at_admission_and_keeps_digest_clean(monkeypatch, split):
    class Engine:
        compact_rows = full_fallback_rows = 0
        _argmax_only = object()

        def run(self, first, *, admit):
            assert admit(16) == []
            for job in first:
                job.first_ns = 1010
            late = admit(16 - split)
            assert len(late) == 16 - split and not admit(16)
            for job in late:
                job.first_ns = 1050
            for job in first + late:
                job.tokens = [3]
                job.reason = "eos"
                job.finished_ns = 1100
                self.compact_rows += 1
            return first + late

        def eog(self, token):
            return False

    tokenizer = SimpleNamespace(decode=lambda ids: "yes")
    tasks = [SimpleNamespace(limit=5, grade=lambda text: text == "yes")] * 16
    observed, digests = [], []
    original = strategy_probe._stagger
    for release in (1015, 1030):
        monkeypatch.setattr(strategy_probe, "_stagger", partial(original, clock=iter((1000, release)).__next__))
        rows = kernel_profile._run(Engine(), tokenizer, tasks, split, [[5]] * 16, staggered=observed)
        digests.append(sha(encode(rows)))
        record = observed[-1]
        assert record == dict(split=split, release_ns=release-1000, elapsed_ns=100,
                              first_ns=[10]*split + [1050-release]*(16-split),
                              finish_ns=[100]*split + [1100-release]*(16-split))
    assert digests[0] == digests[1] and observed[0] != observed[1]


def test_both_controls_and_repeats_keep_a_single_late_request_visible_to_ranking():
    first = evolution.winner(_screen(prefer=0))
    second = evolution.winner(_screen(prefer=1))
    assert first["packed"] == 0 and second["packed"] == 1
    assert {first["stripe"], second["stripe"]} == {8}
    for previous in ([], [{"strategy": first}], [{"strategy": first}, {"strategy": second}]):
        screen = _screen(trials=previous)
        assert all(r["plan"]["tile"] == r["plan"]["triple"] == r["plan"]["gather"] == 0 for r in screen["rows"])
        winner = evolution.winner(screen)
        assert not any(t["strategy"] == winner for t in previous)
        assert sum(row["plan"] == winner for row in screen["rows"]) == 2
        assert sum(row["plan"] == screen["baseline"] for row in screen["rows"]) == 2
        restored = json.loads(encode(screen))
        evolution.validate_screen(restored, winner, PARENT)
        assert evolution.winner(restored) == winner


def test_new_timing_cannot_be_ignored_or_injected_in_the_older_protocol():
    screen = _screen(prefer=0)
    winner = evolution.winner(screen)
    # This is still valid per-request timing. Its replay now ranks another finalist.
    screen["rows"][-2]["sample"]["staggered"][1]["first_ns"][-1] = 90
    assert evolution.winner(screen) != winner
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, winner, PARENT)
    old = {"runtime": {"profile_mmq": PARENT["runtime"]["profile_mmq"]}}
    previous = _screen(parent=old)
    plan = evolution.winner(previous)
    evolution.validate_screen(previous, plan, old)
    assert all("staggered" not in r["sample"] for r in previous["rows"])
    previous["rows"][0]["sample"]["staggered"] = _waves()
    with pytest.raises(ValueError):
        evolution.validate_screen(previous, plan, old)


@pytest.mark.parametrize("fault", ["omit", "extra", "release", "late", "duration", "swap", "nan", "bool", "negative",
                                   "truncated", "late_finish", "overlap", "pair", "mismatch"])
def test_invalid_or_downgraded_staggered_measurements_are_not_ranked(fault):
    screen = _screen()
    winner = evolution.winner(screen)
    sample = screen["rows"][0]["sample"]
    waves = sample["staggered"]
    if fault == "omit":
        del sample["staggered"]
    elif fault == "extra":
        waves.append(deepcopy(waves[0]))
    elif fault == "release":
        waves[0]["release_ns"] = 9
    elif fault == "late":
        waves[1]["first_ns"][-1] = 101
    elif fault == "duration":
        waves[1]["elapsed_ns"] -= 1
    elif fault == "swap":
        waves.reverse()
    elif fault == "nan":
        waves[0]["first_ns"][7] = float("nan")
    elif fault == "bool":
        waves[0]["finish_ns"][0] = True
    elif fault == "negative":
        waves[1]["first_ns"][-1] = -1
    elif fault == "truncated":
        waves[1]["finish_ns"].pop()
    elif fault == "late_finish":
        waves[1]["finish_ns"][-1] += 1
    elif fault == "overlap":
        waves[0]["finish_ns"][:2] = [14, 14]
    elif fault == "pair":
        screen["profile_pair"] = dict(screen["profile_pair"], panel="c" * 64)
    else:
        confirmation = deepcopy(sample)
        confirmation.pop("staggered")
        with pytest.raises(ValueError, match="staggered timing protocols"):
            evolution.check_sample(confirmation, sample)
        return
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, winner, PARENT)


@pytest.mark.integration
def test_native_cpu_release_clocks_preserve_completed_tokens(monkeypatch):
    """Exercise Job's real monotonic timestamps and both late admissions."""
    import os
    from contextlib import closing

    from ironmule import ggml_engine as ge

    fixture = os.getenv("IRONMULE_STRESS_GGUF")
    if not fixture:
        pytest.skip("set IRONMULE_STRESS_GGUF to the fixture from python -m lab.sv.tiny_gguf")
    monkeypatch.setattr(ge, "GPU_LAYERS", "0")
    monkeypatch.setenv("IRONMULE_GGML_GPU_LAYERS", "0")
    staggered = []
    with closing(ge.GgmlEngine(fixture, seq_ctx=1024, seqs=16, threads=1, speculate=False)) as engine:
        assert engine.gpu_layers == 0
        for split in (2, 7):
            results = []
            for capture in (None, staggered):
                engine._clear()
                jobs = [ge.Job(engine.tokenize("a" * (30 + i) + f"{i:02}"), 6) for i in range(16)]
                strategy_probe._stagger(engine, jobs, split, staggered=capture)
                assert all(len(j.tokens) == 6 and j.reason == "length" and not j.reused for j in jobs)
                results.append([j.tokens for j in jobs])
            assert results[0] == results[1]
            row = staggered[-1]
            start = jobs[0].first_ns - row["first_ns"][0]
            for i, job in enumerate(jobs):
                origin = start if i < split else start + row["release_ns"]
                assert row["first_ns"][i] == job.first_ns - origin
                assert row["finish_ns"][i] == job.finished_ns - origin
    assert len(ttft_policy._staggered_metrics({"staggered": staggered})) == 4
