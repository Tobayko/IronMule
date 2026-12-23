"""Private 55/26 lineage. Synthetic CUDA, HTTP benchmark and calibration. No device credit."""
import json
from copy import deepcopy
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from test_generation_recovery import _process
from test_profile_prefix_restart import (  # noqa: F401
    _candidate,
    _cases,
    _readings,
    _setup,
    archive,
    loopback,
    split,
    study,
)

from ironmule import dream, reduce_codegen, reduction_policy, ttft_policy
from ironmule._experience_store import encode, sha
from ironmule.experience import Memory
from lab.portable_gpu import (
    champion_store,
    cuda_dream,
    generation_build,
    generation_bundle,
    generations,
    managed_worker,
    paired_35b,
    paired_watch,
    reduction_build,
    reduction_session,
    strategy_search,
)
from lab.portable_gpu import generation_history as journal
from lab.portable_gpu import generation_recovery as recovery

pytestmark = pytest.mark.skipif(dream._lib() is None, reason="Rust Dream library unavailable")


def _first_round(period, origin):
    """Use one unprofiled G1 trace as the basis for three synthetic arms."""
    control = deepcopy(next(a for a in period["arms"] if a["name"] == "A"))
    for arm in period["arms"]:
        name = arm["name"]
        arm.update(deepcopy(control), name=name)
        if name == "B":
            continue
        factor = 1.21 if name == "A" else 1.23
        result = arm["result"]
        waves = result["copy_waves"] + result["quality_waves"]
        for wave in waves:
            for row in wave["requests"]:
                row["latency_ms"] *= factor
                row["ttft_ms"] *= factor
            wave["elapsed_s"] = max(r["latency_ms"] for r in wave["requests"]) / 1000
        result["metrics"] = paired_35b._summarize(result["copy_waves"])
        for row in (arm["before"], *(w["worker"] for w in waves), arm["after"]):
            row.update(argmax_on_device=False, compact=0,
                       native={k: origin[v] for k, v in paired_watch.NATIVE.items()})
            row["prefill"].update(enabled=False, mode="off", calls=0, rows=0, prompts=0)


def _simulate_device(data, base, monkeypatch):
    """Leave Dream, the controller, all journal checks and the subprocess watcher in place."""
    origin = dict.fromkeys(paired_watch.NATIVE.values(), "c"*64)
    images = {}
    grid = [{"threads": t, "parts": p, "rows": width, "us": float(width)}
            for t, p in reduction_policy.ARMS for width in reduction_policy.WIDTHS]

    def build(tree, build, shape, jobs, log, **options):
        if not shape:
            images.update(origin)
            return
        profile = options.get("profile", False)
        if profile:
            assert options["plan"] == data["scope"]["strategy"]
        images.update(data["scope" if profile else "champion"]["binary"])
        return reduce_codegen.generate([shape], default=shape)

    def probe(library, shape=None):
        if shape is None:
            oracle = {k: v*len(reduction_policy.ARMS) for k, v in journal.ORACLE.items()}
            return {"oracle": oracle, "timings": grid}
        return {"oracle": journal.ORACLE, "timings": [r for r in grid if [r["threads"], r["parts"]] == shape]}

    def search(args, folder, h):
        screen = ttft_policy.start(h.champion, h.trials, protocol=ttft_policy.POOLED,
                                   active=h.state.active, history=h.watch)
        for row in data["screen"]["rows"]:
            assert ttft_policy.next_plan(screen) == row["plan"]
            screen["rows"].append(row)
        assert ttft_policy.next_plan(screen) is None
        cuda_dream._write(folder / "screen.json", screen)
        return screen

    def confirm(args, folder, strategy, screen, *, scope):
        assert strategy == ttft_policy.winner(screen) == scope["strategy"]
        cuda_dream._write(folder / "confirmation.json", data["confirmation"])
        return data["confirmation"]

    def measure(args, folder, scope, identity, *, comparison):
        assert identity() == scope
        periods = deepcopy(data["rounds"])
        for i, period in enumerate(periods):
            if comparison["champion"] is None:
                _first_round(period, origin)
            for arm in period["arms"]:
                cuda_dream._write(folder / f"{i}-{arm['name']}.json", arm)
        return dict(comparison, rounds=periods, scope=scope)

    monkeypatch.setattr(generations, "binding", lambda _: base)
    monkeypatch.setattr(generation_build, "freeze", lambda *args: None)
    monkeypatch.setattr(cuda_dream, "_binary", lambda _: dict(images))
    monkeypatch.setattr(cuda_dream, "_measure", measure)
    monkeypatch.setattr(reduction_build, "probe", probe)
    monkeypatch.setattr(strategy_search, "build", build)
    monkeypatch.setattr(strategy_search, "search", search)
    monkeypatch.setattr(strategy_search, "confirm", confirm)
    return origin


def test_recover_prefix_commit_and_reject_swapped_or_incomplete_evidence(
        split, loopback, tmp_path, monkeypatch):  # noqa: F811
    data, _ = split
    base = {k: deepcopy(v) for k, v in data["champion"].items() if k not in ("shape", "binary", "generated_sha256")}
    base["runtime"].update(trial_proof=recovery.VERSION, training=journal.TRAINING)
    origin = _simulate_device(data, base, monkeypatch)
    g1 = _readings(next(a for a in data["rounds"][0]["arms"] if a["name"] == "A"))
    child = _readings(_candidate(data, 0))
    current = generations._current
    pending, opened = _setup(loopback, monkeypatch, [g1, child])
    monkeypatch.setattr(generations, "_current", current)
    args = SimpleNamespace(state=tmp_path, jobs=1, build=tmp_path, bindings=tmp_path,
                           model=None, timeout=10, seed_evidence=None, evolve=True)
    memory = Memory(tmp_path / "experience")
    h = journal.load(memory, base)

    def step(number, history):
        folder = recovery.begin(tmp_path, memory, base, number, generations._status(history))
        assert generations.step(args, memory, base, history, folder, checked_routes=None) == "passed"
        return folder, journal.load(Memory(memory.root), base)

    first, parent = step("1", h)
    assert parent.state.generation == 1 and parent.origin == origin
    recovery.finish(first, memory, base, parent)
    folder, promoted = step("2", parent)
    assert not pending and opened == [parent.champion, promoted.champion]
    assert promoted.state.generation == 2 and promoted.origin == origin
    assert promoted.decisions[promoted.state.active]["parent"] == parent.state.active
    assert promoted.champion["shape"] == parent.champion["shape"]
    assert promoted.champion["strategy"] == data["scope"]["strategy"]
    assert [len(t["canary"].get("prefix_canary", [])) for t in promoted.trials] == [0, 3]
    assert [json.loads((d/"model.json").read_bytes())["training_rows"]
            for d in (tmp_path/"1", folder)] == [90, 180]

    # Interrupt after the journal commit. Swapping the G1 receipt or dropping
    # the final 55/26 wave must not permit recovery or change the pointer.
    receipt = folder/"canary.json"
    original = receipt.read_bytes()
    incomplete = json.loads(original)
    incomplete["prefix_canary"].pop()
    for damaged in ((tmp_path/"1/canary.json").read_bytes(), encode(incomplete)):
        receipt.write_bytes(damaged)
        with pytest.raises(ValueError, match="files changed"):
            recovery.resume(tmp_path, memory, base)
        assert not (tmp_path/"2").exists() and not (folder/"after.json").exists()
        assert champion_store.load(memory, base) == promoted.state
    receipt.write_bytes(original)
    path = tmp_path/"synthetic.zip"
    report = json.loads(_process(tmp_path, destination=path).stdout)
    assert report["result"] == "recovered" and report["active"] == promoted.state.active
    replay = generation_bundle.unpack(path, tmp_path/"replay", report["bundle_sha256"])
    assert replay["answers"] == 2*636 and replay["import_authorized"] is False
    assert replay["trials"][1]["parent"] == replay["trials"][0]["active"] == parent.state.active
    assert (tmp_path/"replay/2/canary.json").read_bytes() == original

    # Recompute the outer hash to exercise the internal evidence binding.
    damaged = tmp_path/"damaged.zip"
    with ZipFile(path) as src, ZipFile(damaged, "x") as dst:
        for entry in src.infolist():
            dst.writestr(entry, encode(incomplete) if entry.filename == "2/canary.json" else src.read(entry))
    with pytest.raises(ValueError, match="raw trial file mismatch"):
        generation_bundle.unpack(damaged, tmp_path/"rejected", sha(damaged.read_bytes()))
    assert not (tmp_path/"rejected").exists()
    assert journal.load(memory, base).state == promoted.state

    # A legitimate post-start increase establishes a new high-water mark.
    # Returning to the original canary count now means the worker lost state.
    backup = memory.backup(tmp_path/"before-reset.zip")
    healthy = deepcopy(child[-1])
    healthy["requests"]["completed"] += 2
    healthy["compact"] += 4
    healthy["prefill"].update(profile_pair_prefix=3, profile_pair_short=3)
    healthy["prefill"]["profile_mmq_calls"] += 78
    reset = deepcopy(healthy)
    reset["prefill"]["profile_pair_prefix"] = 2
    pending, opened = _setup(loopback, monkeypatch, [[*child, healthy, reset], g1])
    monkeypatch.setattr(generations, "_current", current)

    def poll(_):
        if len(opened) == 2:
            assert not pending
            raise KeyboardInterrupt

    monkeypatch.setattr(managed_worker, "time", SimpleNamespace(sleep=poll))
    args.resume_parent = True
    with pytest.raises(KeyboardInterrupt):
        managed_worker.run(args, memory, base)
    assert opened == [promoted.champion, parent.champion]
    restored = journal.load(Memory(memory.root), base)
    assert restored.state.generation == 1 and restored.state.active == parent.state.active
    assert restored.origin == origin and restored.champion == parent.champion
    assert restored.decisions[restored.state.event]["reason"] == "managed_session"
    assert reduction_session.withdrawn(memory, base, promoted.state.active)
    assert [row["status"] for row in restored.watch] == ["passed", "passed", "revoked"]
    other = deepcopy(base)
    other["hardware"]["device_sha256"] = other["runtime"]["profile_mmq"]["device"] = "b"*64
    assert journal.load(memory, other).state == champion_store.State()
    after = memory.backup(tmp_path/"after-reset.zip")
    memory.restore(backup)
    with pytest.raises(ValueError):
        journal.load(memory, base)
    memory.restore(after)
    assert journal.load(memory, base).state == restored.state
