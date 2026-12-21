"""Drive the whole Dream loop with controlled measurements, a real journal and a real watcher."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from test_generation_history import _comparison
from test_paired_watch import archive  # noqa: F401

from ironmule import dream, reduce_codegen, reduction_policy
from ironmule._experience_store import sha
from ironmule.experience import Memory
from lab.portable_gpu import (
    cuda_dream,
    generation_audit,
    generation_build,
    generation_recovery,
    generations,
    paired_watch,
    reduction_build,
    verify_generations,
)
from lab.portable_gpu import (
    generation_history as journal,
)


@pytest.mark.skipif(dream._lib() is None, reason="Rust Dream library unavailable")
@pytest.mark.parametrize("fail_canary", [False, True])
def test_learning_loop_reloads_winner_and_stops_before_another_build(
        archive, tmp_path, monkeypatch, fail_canary):  # noqa: F811
    base = {k: v for k, v in archive["scope"].items() if k not in ("binary", "generated_sha256")}
    base["runtime"].update(group_equal_prompts=True, prefill_pair_limit=2, trial_proof=generation_recovery.VERSION)
    args = SimpleNamespace(action="learn", state=tmp_path, bindings=tmp_path, build=tmp_path, seed_evidence=None,
                           continuous=False, rounds=10, exercise_worker=True)
    memory = Memory(tmp_path / "experience")
    monkeypatch.delenv("IRONMULE_EXPERIENCE_DIR", raising=False)
    images, after, seen = {}, {}, []
    monkeypatch.setattr(generations, "binding", lambda _: base)
    monkeypatch.setattr(cuda_dream, "_binary", lambda _: dict(images))
    monkeypatch.setattr(generation_build, "freeze", lambda *a: None)

    def build(tree, build, shape, jobs, log):
        code = reduce_codegen.generate([shape], default=shape) if shape else reduce_codegen.generate()
        images.update(dict.fromkeys(paired_watch.NATIVE.values(), sha(code)))
        return code

    args.jobs = 1
    timings = [{"threads": t, "parts": p, "rows": width, "us": float(width)}
               for t, p in reduction_policy.ARMS for width in reduction_policy.WIDTHS]
    monkeypatch.setattr(reduction_build, "build", build)
    monkeypatch.setattr(reduction_build, "probe", lambda *a: {"timings": timings, "oracle": journal.ORACLE})

    def measure(args, folder, scope, identity, *, comparison):
        assert identity() == scope
        i = len(seen)
        seen.append((scope["shape"], comparison["champion"]))
        control, candidate = [(100, 90), (90, 80), (80, 85), (80, 88), (80, 82)][i]
        h = journal.load(memory, base)
        data, _, canary = _comparison(archive, base, h, scope["shape"], scope["binary"],
                                      control, candidate, comparison.get("origin_binary"))
        for i, period in enumerate(data["rounds"]):
            for arm in period["arms"]:
                cuda_dream._write(folder / f"{i}-{arm['name']}.json", arm)
        after[tuple(scope["shape"])] = canary
        assert all(data[k] == v for k, v in comparison.items())
        return data

    @contextmanager
    def checked(args, memory, base, expected, scope, compact):
        if fail_canary and len(seen) == 2:
            raise RuntimeError("controlled startup failure")
        yield "loopback", after[tuple(scope["shape"])]

    monkeypatch.setattr(cuda_dream, "_measure", measure)
    monkeypatch.setattr(generations, "_checked", checked)
    if fail_canary:
        with pytest.raises(RuntimeError, match="controlled startup"):
            generations.run(args)
        h = journal.load(memory, base)
        assert h.state.generation == 1 and h.champion["shape"] == seen[0][0]
        assert [o["status"] for o in h.watch] == ["passed", "error"]
        assert h.progress()["distinct_vetoes"] == 0
        return
    assert generations.run(args) == 0
    assert len({tuple(shape) for shape, _ in seen}) == len(seen) == 5
    assert seen[0][1] is None
    assert [c["shape"] for _, c in seen[1:]] == [seen[0][0]] + [seen[1][0]] * 3
    h = journal.load(memory, base)
    assert h.state.generation == 2 and h.state.revision == 5
    assert h.progress()["state"] == "cooldown"
    proposals = [r["payload"] for r in memory.entries(kind=journal.PROPOSAL)]
    assert [p["training_rows"] for p in proposals] == [90, 180, 270, 360, 450]
    assert proposals[-1]["watcher"]["minimum_gain"] > proposals[0]["watcher"]["minimum_gain"]
    assert generations.run(args) == 0 and len(seen) == 5
    cuda_dream._write(tmp_path / "status.json", generations._status(h))
    result = verify_generations.verify(tmp_path)
    assert result["promotions"] == 2 and result["answers"] == 5 * 636
    assert result["reported_winner"] == h.state.active and not result["import_authorized"]
    latest = max(p for p in tmp_path.iterdir() if p.name.isdigit())
    (latest / "0-A.json").write_text("{}")
    with pytest.raises(ValueError, match="raw trial file mismatch"):
        verify_generations.verify(tmp_path)
    audit = generation_audit.audit(args)
    assert audit["worker"]["after"]["generation"] == 1
    assert audit["worker"]["stale_restore"] == "blocked"
    assert audit["original_unchanged"] is True
    assert journal.load(memory, base) == h


@pytest.mark.skipif(dream._lib() is None, reason="Rust Dream library unavailable")
def test_evolution_same_reduction_reloads_new_strategy_and_rejects_bad_screen(archive, tmp_path):  # noqa: F811
    import copy

    from test_evolution import trace

    from ironmule import evolution
    from ironmule._experience_store import encode
    from lab.portable_gpu import reduction_session

    base = {k: v for k, v in archive["scope"].items() if k not in ("shape", "binary", "generated_sha256")}
    base["runtime"].update(group_equal_prompts=True, prefill_pair_limit=2)
    origin = dict.fromkeys(paired_watch.NATIVE.values(), "a" * 64)
    timings = [{"threads": t, "parts": p, "rows": width, "us": float(width)}
               for t, p in reduction_policy.ARMS for width in reduction_policy.WIDTHS]
    history = None
    for i, digit in enumerate("bcd"):
        memory = Memory(tmp_path / "experience")
        h = journal.load(memory, base)
        assert h.state.generation == i
        calibration = memory.append(journal.CALIBRATION, base, dict(timings=timings, binary=origin, at_ns=i))
        screen = trace(h.champion, h.trials, fastest_tile=64 if i == 2 else 32) if i else None
        proposal, model = journal.propose(memory, base, h, calibration, timings, screen=screen)
        binary = {**origin, "libggml-cuda.so": digit * 64}
        data, source, canary = _comparison(archive, base, h, model["shape"], binary, 100, 88, origin)
        if i:
            assert h.state == history and model["shape"] == h.champion["shape"]
            strategy = model["strategy"]
            data["scope"]["strategy"] = canary["strategy"] = strategy
            data.update(screen=screen, confirmation=screen["rows"][0]["sample"])
            for period in data["rounds"]:
                for arm in period["arms"]:
                    variant = strategy if arm["name"] == "B" else h.champion.get("strategy")
                    if variant:
                        for phase in ("before", "after"):
                            arm[phase]["strategy"] = variant
            corrupt = copy.deepcopy(data)
            corrupt["confirmation"]["digest"] = "0" * 64
            assert paired_watch.judge(corrupt)["status"] == "invalid"
            corrupt = copy.deepcopy(data)
            corrupt["scope"]["strategy"]["ordered"] ^= 1
            assert paired_watch.judge(corrupt)["status"] == "invalid"
            if i == 2:
                assert screen["baseline"] == h.champion["strategy"] != strategy
                assert screen["tried"] == evolution.tried(h.trials)
                assert h.watch[-1]["strategy"] == sha(encode(h.champion["strategy"]))
        verdict = reduction_session.watch(data)
        assert verdict["passed"], verdict["reasons"]
        history = journal.decide(memory, base, h, proposal, data, source, journal.ORACLE, verdict, canary, .1)
    final = journal.load(memory, base)
    assert final.state.generation == 3
    journal.withdraw(memory, base, final, "operator")
    assert journal.load(memory, base).champion == h.champion
