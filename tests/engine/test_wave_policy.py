"""Synthetic timing and counters. No fixture grants serving rights on a real device."""
import copy
import sqlite3
from types import SimpleNamespace

import pytest
from test_generation_history import _comparison
from test_layout_generation import _dispatch, _isolated, original, routes  # noqa: F401
from test_paired_watch import _generation, archive  # noqa: F401
from test_ttft_policy import _per_request

from ironmule import (
    dream,
    evolution,
    layout_codegen,
    layout_policy,
    moe_codegen,
    reduction_policy,
    ttft_feedback,
    ttft_policy,
    wave_policy,
)
from ironmule.experience import Memory
from lab.portable_gpu import generation_history as journal
from lab.portable_gpu import (
    mmvq_check,
    mmvq_oracle,
    paired_watch,
    reduction_session,
    trial_worker,
    wave_watch,
)

RUNTIME = {"group_equal_prompts": True, "prefill_pair_limit": 2,
               "ttft_feedback": ttft_feedback.VERSION, "wave_policy": wave_policy.VERSION,
               "mmvq_oracle": mmvq_check.VERSION}
PARENT = "a"*64
BINARY = dict.fromkeys(paired_watch.NATIVE.values(), "f"*64)
WINNER = {"status": "passed", "champion": "origin", "active": PARENT,
          "pairing": {"gather": 0, "orders": [{"missed": 2, "unmatched_waits": 0}]*2}}


def mock_numerics(scope, parent, origin):
    # No actual GPU. Feed the independent integer reference through receipt replay.
    return mmvq_check._report(scope, parent, origin, {"nvcc": "12.8.93", "binary": "f"*64},
                              True, b"".join(mmvq_oracle.expected()))


def device_sample(plan, binary):
    sample = _per_request(plan)
    sample["execution"] = _dispatch(plan, binary)
    if "stripe_map" in plan:
        calls = []
        for width in (2, 2, 4, 4, 8, 8, 16, 16, 16, 16):
            row = [0]*9
            if width in (4, 8):
                row[width] = 39
            calls.append(row)
        sample["execution"]["stripe_calls"] = calls
        sample["decode"] = [9.]*10
    else:
        sample["decode"] = {0: [10.]*10, 8: [10.2]*2+[9.6]*2+[9.9]*6,
                            32: [10.3]*2+[9.9]*2+[9.5]*6}[plan["stripe"]]
    return sample


def _start(champion, parent, rows):
    return ttft_policy.start(champion, [], protocol=layout_policy.PROTOCOL, routes=routes(), parent=parent,
                             screen_binary=BINARY, active=parent, history=rows)


def _complete(screen, champion):
    while (plan := evolution.next_plan(screen)) is not None:
        assert len(screen["rows"]) < 20
        binary = champion["binary"] if plan == screen["baseline"] else BINARY
        screen["rows"].append({"plan": plan, "sample": device_sample(plan, binary)})
    return evolution.winner(screen)


def test_launch_map_is_learned_repeated_and_reconstructed_from_the_real_parent():
    champion = {"runtime": RUNTIME, "hardware": {"cc": "8.6"}, "binary": dict.fromkeys(BINARY, "d"*64)}
    history = [WINNER]
    screen = _start(champion, PARENT, history)
    selected = _complete(screen, champion)
    assert selected["stripe_map"] == [0, 8, 32] and selected["gather"] == 2
    assert len(screen["rows"]) == 17
    assert all(r["plan"] == selected for r in screen["rows"][-2:])
    evolution.validate_screen(screen, selected, champion, history=history)
    short = dict(screen, rows=screen["rows"][:-1])
    assert evolution.winner(short) is None and evolution.next_plan(short) == selected
    with pytest.raises(ValueError, match="incomplete"):
        evolution.validate_screen(short, selected, champion, history=history)
    changed = copy.deepcopy(screen)
    changed["rows"][-1]["sample"]["decode"] = [18.]*10
    assert "stripe_map" not in evolution.winner(changed)
    changed["rows"][-1]["sample"]["execution"]["stripe_calls"][3][4] = 0
    with pytest.raises(ValueError, match="inactive direct"):
        evolution.validate_screen(changed, selected, champion, history=history)
    with pytest.raises(ValueError, match="wave policy"):
        evolution.validate_screen(dict(screen, wave=dict(screen["wave"], gather=4)), selected, champion,
                                  history=history)
    for mapping in ([0, 8], [0, 8, True], [0, 0, 0], [0, 128, 32], "0,8,32"):
        with pytest.raises(ValueError):
            moe_codegen._plan(dict(selected, stripe_map=mapping))
    # Only the emitted machine code determines duplication across parent changes.
    assert ttft_policy._key(selected) == ttft_policy._key(
        dict(selected, layout=dict(selected["layout"], parent="9"*64)))
    assert ttft_policy._key(selected) != ttft_policy._key(dict(selected, stripe_map=[0, 32, 8]))


def test_next_generation_refines_one_width_preserving_two_winning_choices():
    layout = layout_policy.select(routes(), PARENT)
    baseline = dict(ttft_policy.DEFAULT, layout=layout, stripe_map=[0, 8, 32])
    controls = [{"plan": baseline, "sample": dict(_per_request(baseline), decode=[10.]*10)} for _ in range(2)]
    anchor = dict(ttft_policy.DEFAULT, layout=layout, stripe=32)
    observations = [{"plan": anchor, "sample": dict(_per_request(anchor), decode=[10.]*2+[9.5]*2+[10.1]*6)}]
    improved = wave_policy.synthesize(observations, anchor, controls)
    assert improved["stripe_map"] == [0, 32, 32]
    observations.append({"plan": anchor, "sample": dict(_per_request(anchor), decode=[10.]*10)})
    assert wave_policy.synthesize(observations, anchor, controls)["stripe_map"] == [0, 8, 32]
    fixed = [dict(item, plan=dict(anchor, stripe=8)) for item in controls]
    assert wave_policy.synthesize(observations[:1], anchor, fixed)["stripe_map"] == [8, 32, 8]


def test_admission_learns_only_from_repeated_misses_in_local_orders():
    def limit(*rows):
        return wave_policy.admission(list(rows), PARENT, ttft_policy.DEFAULT)

    assert limit(WINNER) == 2
    for orders in ([], [{"missed": 2, "unmatched_waits": 0}], [{"missed": True, "unmatched_waits": 0}]*2,
                   [{"missed": 1, "unmatched_waits": 1}]*2):
        with pytest.raises(ValueError, match="pairing"):
            limit(dict(WINNER, pairing={"gather": 0, "orders": orders}))
    missing = copy.deepcopy(WINNER)
    missing["pairing"]["orders"][0] = {"missed": 0, "unmatched_waits": 0}
    assert limit(missing) == 0
    unmatched = dict(WINNER, status="veto", pairing={"gather": 2, "orders": [{"missed": 2, "unmatched_waits": 1}]*2})
    assert limit(WINNER, unmatched) == 4
    assert limit(WINNER, unmatched, dict(unmatched, status="revoked")) == 0
    with pytest.raises(ValueError, match="active"):
        limit(dict(WINNER, active="b"*64))


def readings(arm, plan=None, *, miss=False):
    plan = plan or {}
    before = arm["before"]
    if plan:
        before["strategy"] = plan
        before["admission"] = {"limit_ms": plan["gather"], "waits": 0, "joins": 0}
        before["prefill"].update(layout_start=10, layout_calls=10, stripe_calls=[0]*9)
        for flag, key in (("burst", "moe_bursts"), ("ordered", "moe_ordered_steps"), ("packed", "moe_column_calls")):
            if plan.get(flag):
                before["prefill"][key] = 0
    state = copy.deepcopy(before)
    waves = arm["result"]["copy_waves"] + arm["result"]["quality_waves"]
    for i, wave in enumerate(waves):
        width = wave["width"]
        for r in wave["requests"]:
            r.update(prompt_tokens=149, total_tokens=149+r["completion_tokens"])
        state["requests"]["completed"] += width
        if state["argmax_on_device"]:
            state["compact"] += 2*width
            pf = state["prefill"]
            pairs = width//2 - int(miss and i == 2)
            pf["calls"] += pairs
            pf["prompts"] += 2*pairs
            pf["rows"] += 298*pairs
            if plan:
                pf["layout_calls"] += pairs * 39
                if width in (4, 8):
                    pf["stripe_calls"][width] += 78
                if plan["packed"]:
                    pf["moe_column_calls"] += pairs
                if plan["ordered"] and i == 14:
                    pf["moe_ordered_steps"] += 1
                if plan["burst"] and width >= 8:
                    pf["moe_bursts"] += 1
                if plan["gather"] and width == 4:
                    state["admission"]["waits"] += 1
                    state["admission"]["joins"] += 1
        wave["worker"] = copy.deepcopy(state)
    arm["after"] = state


def test_wave_accounting_rejects_cross_wave_and_cross_worker_substitution(archive):  # noqa: F811
    archive["scope"]["runtime"].update(RUNTIME)
    data = _generation(archive, champion=False)
    for period in data["rounds"]:
        for arm in period["arms"]:
            readings(arm, miss=True)
    result = paired_watch.judge(data)
    assert result["passed"], result["reasons"]
    assert result["observation"]["pairing"] == WINNER["pairing"]
    for key in ("missing", "rows", "compact", "extra", "gate", "requests", "control", "wrong-end", "width"):
        bad = copy.deepcopy(data)
        arm = bad["rounds"][0]["arms"][0 if key == "control" else 1]
        wave = arm["result"]["copy_waves"][2]
        state = wave["worker"]
        if key == "missing":
            del wave["worker"]
        elif key == "rows":
            state["prefill"]["rows"] += 1
        elif key == "compact":
            state["compact"] -= 1
        elif key == "extra":
            state["compact"] += 1
        elif key == "gate":
            state["gate"]["ratio"] = True
        elif key == "requests":
            state["requests"]["completed"] += 1
        elif key == "control":
            state["prefill"]["calls"] = False
        elif key == "wrong-end":
            arm["after"]["compact"] += 1
        else:
            state["prefill"]["prompts"] += 2
        assert paired_watch.judge(bad)["status"] == "invalid", key


def test_wave_shape_validation_includes_mixed_prompts_and_typed_device_counts():
    assert wave_watch._feasible([26, 26, 26, 30, 30, 31], 2, 0, 112)
    assert not wave_watch._feasible([26, 26, 26, 30, 30, 31], 2, 0, 104)
    assert wave_watch._feasible([149]*3, 1, 1, 447)
    assert not wave_watch._feasible([26]*3, 1, 1, 78)
    for n, value in ((0, 1), (2, 1), (4, True), (8, 1), (4, 2**63)):
        vector = [0]*9
        vector[n] = value
        with pytest.raises(ValueError):
            wave_policy.dispatch_delta([0]*9, vector, {"stripe_map": [0, 8, 32]}, 4)


def test_delayed_request_accounting_refuses_unrelated_work(monkeypatch):
    def snapshot(count):
        return {"requests": {"completed": count, "failed": 0, "cancelled": 0}}

    iterator = iter([snapshot(4), snapshot(5), snapshot(6)])
    monkeypatch.setattr(trial_worker, "snapshot", lambda _: next(iterator))
    assert trial_worker.after_wave("local", 5, float("inf")) == snapshot(5)
    with pytest.raises(ValueError, match="competing"):
        trial_worker.after_wave("local", 5, float("inf"))


@pytest.mark.skipif(dream._lib() is None, reason="requires the Rust Dream implementation")
def test_verified_pairing_survives_restart_and_binds_the_next_search(
        archive, tmp_path, monkeypatch, original):  # noqa: F811
    base = {k: v for k, v in archive["scope"].items() if k not in ("shape", "generated_sha256", "binary")}
    base.update(runtime=RUNTIME, hardware={"cc": "8.6", "gpu": "synthetic", "device_sha256": "c"*64, "driver": "test", "vram_mib": 46000})
    origin = dict.fromkeys(paired_watch.NATIVE.values(), "a"*64)
    memory = Memory(tmp_path/"local")
    timings = [{"threads": t, "parts": p, "rows": width, "us": float(width)}
               for t, p in reduction_policy.ARMS for width in reduction_policy.WIDTHS]
    for i, digit in enumerate("bc"):
        h = journal.load(Memory(memory.root), base)
        calibration = memory.append(journal.CALIBRATION, base, {"timings": timings, "binary": origin, "at_ns": i})
        binary = {**origin, "libggml-cuda.so": digit*64}
        screen = None
        if i:
            check = _isolated(memory, base, h, monkeypatch)
            screen = _start(h.champion, h.state.active, h.watch)
            selected = _complete(screen, h.champion)
            assert selected["gather"] == 2 and selected["stripe_map"] == [0, 8, 32]
        proposal, model = journal.propose(memory, base, h, calibration, timings, screen=screen)
        data, source, canary = _comparison(archive, base, h, model["shape"], binary, 100, 111 if i else 88, origin)
        header, plan = None, model.get("strategy")
        if i:
            data["scope"]["strategy"] = plan
            data.update(screen=screen, confirmation=device_sample(plan, binary), layout_test=check)
            data["mmvq_test"] = mock_numerics(data["scope"], h.champion, origin)
            header = layout_codegen.generate(original[0]["src/ggml-cuda/mmq.cuh"], tuple(plan["layout"]["bits"]))
        for period in data["rounds"]:
            for arm in period["arms"]:
                readings(arm, plan if arm["name"] == "B" else None, miss=not i)
        verdict = reduction_session.watch(data)
        assert verdict["status"] == ("veto" if i else "passed"), verdict["reasons"]
        if i:
            missing = dict(data)
            del missing["mmvq_test"]
            assert paired_watch.judge(missing)["status"] == "invalid"
            # A 4-column dispatch only in the quality panel cannot prove
            # that width four actually exercised that kernel.
            hidden = copy.deepcopy(data)
            output = hidden["rounds"][0]["arms"][1]["result"]
            for wave in output["copy_waves"]:
                wave["worker"]["prefill"]["stripe_calls"][4] = 0
            assert "own HTTP load" in paired_watch.judge(hidden)["reasons"][0]
            for field in ("layout_calls", "stripe_calls", "joins"):
                altered = copy.deepcopy(data)
                wave = altered["rounds"][0]["arms"][1]["result"]["copy_waves"][2]["worker"]
                if field == "joins":
                    wave["admission"]["joins"] += 1
                elif field == "stripe_calls":
                    wave["prefill"]["stripe_calls"][8] = 1
                else:
                    wave["prefill"]["layout_calls"] -= 1
                assert paired_watch.judge(altered)["status"] == "invalid"
        journal.decide(memory, base, h, proposal, data, source, journal.ORACLE, verdict, None if i else canary,
                       .1, layout_header=header)
    reopened = journal.load(Memory(memory.root), base)
    assert reopened.state.active == h.state.active and reopened.state.generation == 1
    assert reopened.watch[-1]["pairing"]["orders"] == [{"missed": 0, "unmatched_waits": 0}]*2
    assert not journal.load(memory, dict(base, hardware={"cc": "8.9"})).watch
    remote = Memory(tmp_path/"remote")
    remote.import_file(memory.export(tmp_path/"report.zip"))
    assert not journal.load(remote, base).watch


def test_measured_waves_keep_warmup_offset_in_every_worker(archive, monkeypatch, tmp_path):  # noqa: F811
    from contextlib import contextmanager
    from types import SimpleNamespace

    from lab.portable_gpu import cuda_dream, generation_build, paired_35b

    archive["scope"]["runtime"].update(RUNTIME)
    example = _generation(archive, champion=True)
    args = SimpleNamespace(model=tmp_path / "mock", state=tmp_path, timeout=5)
    workers = {}
    for period in example["rounds"]:
        for arm in period["arms"]:
            readings(arm, miss=True)
            workers[len(workers)] = arm
    remaining = iter(workers)
    snapshots = []

    @contextmanager
    def launch(root, target, model, service, *, candidate, timeout):
        index = next(remaining)
        arm = workers[index]
        assert target == example["scope" if arm["name"] == "B" else "champion"] and candidate
        yield index

    def snapshot(index):
        snapshots.append(index)
        return next(states[index])

    states = {}
    for i, arm in workers.items():
        waves = arm["result"]["copy_waves"] + arm["result"]["quality_waves"]
        states[i] = iter([arm["before"], *(wave["worker"] for wave in waves), arm["after"]])

    def stream(index, seed, *, deadline, observe):
        sample = copy.deepcopy(workers[index]["result"])
        assert seed == sample["seed"]
        count = 0
        for wave in sample["copy_waves"] + sample["quality_waves"]:
            count += wave["width"]
            assert observe(count) == wave["worker"]
        return sample

    monkeypatch.setattr(generation_build, "worker", launch)
    monkeypatch.setattr(reduction_session, "warmup", lambda *args: None)
    monkeypatch.setattr(trial_worker, "snapshot", snapshot)
    monkeypatch.setattr(paired_35b, "run", stream)
    comparison = {key: example[key] for key in ("champion", "watch_history")}
    result = cuda_dream._measure(args, tmp_path, example["scope"], lambda: example["scope"], comparison=comparison)
    assert snapshots == [i for i in range(6) for _ in range(18)]
    assert result == example
    assert paired_watch.judge(result)["passed"]


def test_guarded_column_nomination_keeps_the_actual_winner_and_replays_both_probes():
    champion = {"runtime": RUNTIME, "hardware": {"cc": "8.6"}, "binary": dict.fromkeys(BINARY, "d"*64)}
    h = SimpleNamespace(champion=champion, state=SimpleNamespace(active=PARENT), watch=[WINNER], trials=[])
    screen = _start(champion, PARENT, h.watch)
    selected = _complete(screen, champion)
    assert journal.column_screen(h, screen) is None
    # A different routing label or parent cannot make a prior map novel.
    previous = copy.deepcopy(selected)
    previous["layout"].update(parent="e"*64, routing="b"*64)
    h.trials = [{"strategy": previous}]
    with pytest.raises(ValueError, match="history"):
        journal.column_screen(h, screen)
    replay = ttft_policy.start(champion, h.trials, protocol=layout_policy.PROTOCOL, routes=routes(),
                               parent=PARENT, screen_binary=BINARY, active=PARENT, history=h.watch)
    _complete(replay, champion)
    assert not any("stripe_map" in row["plan"] for row in replay["rows"])
    assert journal.column_screen(h, replay)["serving_authorized"] is False

    h.trials = []
    with pytest.raises(ValueError, match="no eligible"):
        journal.column_screen(h, dict(screen, rows=screen["rows"][:-1]))
    screen["rows"][-1]["sample"]["decode"] = [18.]*10
    winner = evolution.winner(screen)
    assert "stripe_map" not in winner
    receipt = journal.column_screen(h, screen)
    assert receipt["selected"] == winner and receipt["parent"] == PARENT
    assert not receipt["serving_authorized"] and receipt["reason"] == "no_mixed_column_winner"
    screen["rows"][-1]["sample"]["execution"]["stripe_calls"][3][4] = 0
    with pytest.raises(ValueError, match="inactive direct"):
        journal.column_screen(h, screen)


def test_local_stop_cannot_cross_devices_revisions_or_journals(tmp_path):
    from ironmule._experience_store import DB, encode

    base = {"runtime": RUNTIME, "hardware": {"cc": "8.6", "device_sha256": "c"*64}}
    champion = dict(base, binary=dict.fromkeys(BINARY, "d"*64))
    state = SimpleNamespace(active=PARENT, event=PARENT)
    h = SimpleNamespace(champion=champion, state=state, watch=[WINNER], trials=[])
    screen = _start(champion, PARENT, h.watch)
    _complete(screen, champion)
    memory = Memory(tmp_path / "home")
    memory.verify()
    assert journal.remember_stop(memory, base, h, screen) is None
    assert journal.recalled_stop(memory, base, h, routes()) is None
    screen["rows"][-1]["sample"]["decode"] = [18.]*10
    receipt = journal.remember_stop(memory, base, h, screen)
    assert receipt and not receipt["serving_authorized"]
    assert journal.recalled_stop(Memory(memory.root), base, h, routes()) == receipt
    assert not list(memory.entries())
    changed = dict(base, hardware=dict(base["hardware"], device_sha256="e"*64))
    assert journal.recalled_stop(memory, changed, h, routes()) is None
    state.event = "b"*64
    assert journal.recalled_stop(memory, base, h, routes()) is None
    state.event = PARENT

    cache = Memory(memory.root / "column-screens")
    transfer = cache.export(tmp_path / "screen.zip")
    foreign = Memory(tmp_path / "other")
    foreign.verify()
    other = Memory(foreign.root / "column-screens")
    assert other.import_file(transfer) == 1
    assert journal.recalled_stop(foreign, base, h, routes()) is None
    # Even a locally appended copy has the wrong parent-journal authentication.
    row, = cache.entries()
    other.append(journal.STOP, row["scope"], row["payload"], artifacts={"screen.json": encode(screen)})
    with pytest.raises(ValueError, match="untrusted local"):
        journal.recalled_stop(foreign, base, h, routes())

    with sqlite3.connect(cache.root / DB) as db:
        db.execute("UPDATE blobs SET data=?", (b'{}',))
    with pytest.raises(ValueError, match="damaged experience artifact"):
        journal.recalled_stop(memory, base, h, routes())
    assert not list(memory.entries())
