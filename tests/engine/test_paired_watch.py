import copy
import json
import subprocess
import sys

import pytest

from lab.portable_gpu import paired_35b, paired_watch


def _result(seed, timing):
    copy_tasks, quality_tasks = paired_35b._workload(seed)

    def waves(groups):
        return [
            {"width": len(group), "elapsed_s": timing / 1000, "requests": [
                {"key": task.key, "prompt_sha256": paired_35b._digest(task.prompt),
                 "answer_sha256": paired_35b._digest(task.expected), "answer": task.expected,
                 "finish_reason": "stop", "correct": True, "completion_tokens": 2,
                 "prompt_tokens": 100, "total_tokens": 102, "ttft_ms": timing / 2, "latency_ms": timing}
                for task in group]}
            for group in groups
        ]

    copy_waves, quality_waves = waves(copy_tasks), waves(quality_tasks)
    return {"seed": seed, "workload_sha256": paired_35b.workload_digest(seed), "passed": True,
            "copy_waves": copy_waves, "quality_waves": quality_waves,
            "metrics": paired_35b._summarize(copy_waves),
            "quality": paired_35b._scores(quality_tasks, quality_waves)}


@pytest.fixture
def archive():
    scope = {"model": paired_watch.MODEL, "gguf_sha256": paired_watch.MODEL_SHA256,
             "hardware": {"gpu": "synthetic"}, "runtime": {"build": "synthetic"},
             "workloads": [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS],
             "binary": {v: "d" * 64 for v in paired_watch.NATIVE.values()},
             "generated_sha256": "b" * 64}
    rounds = []
    for index, (order, seed) in enumerate(zip(paired_watch.ORDERS, paired_35b.SEEDS, strict=True)):
        arms = []
        for name in order:
            candidate = name == "B"
            before = {"gguf_sha256": scope["gguf_sha256"], "gpu_layers": -1,
                      "native": {k: "d" * 64 for k in paired_watch.NATIVE},
                      "gate": {"passes": True, "ratio": 1., "interval": [.999, 1.001]},
                      "requests": {"completed": 1, "failed": 0, "cancelled": 0},
                      "settings": {"flash_attn": True, "kv_unified": False, "kv_f32": False}, "argmax_on_device": candidate, "compact": 0, "fallback": 0}
            timing = {"A": 100, "AA": 95, "B": 85 + index * 5}[name]
            arms.append({"name": name, "before": before, "after": dict(copy.deepcopy(before), compact=212 * int(candidate),
                         requests={"completed": 107, "failed": 0, "cancelled": 0}),
                         "result": _result(seed, timing)})
        rounds.append({"seed": seed, "arms": arms})
    return {"scope": scope, "rounds": rounds}


@pytest.mark.parametrize(("ratio", "interval"), [
    (1., [.996, 1.005]), (1.002, [.996, 1.001]), (.995, [.996, 1.001]),
    (True, [.996, 1.001]), (1., {"low": .996, "high": 1.001}),
])
def test_quality_receipt_cannot_override_the_strict_bound_or_its_interval(archive, ratio, interval):
    candidate = archive["rounds"][0]["arms"][1]
    for field in ("before", "after"):
        candidate[field]["gate"].update(ratio=ratio, interval=interval)
    result = paired_watch.judge(archive)
    assert result["status"] == "invalid" and "records" not in result
    with pytest.raises(ValueError, match="likelihood"):
        paired_watch.check_worker(candidate["before"], archive["scope"], "B", 1)


def test_quality_receipt_allows_identical_chunk_ratios_below_the_bound(archive):
    candidate = archive["rounds"][1]["arms"][0]
    for field in ("before", "after"):
        candidate[field]["gate"].update(ratio=1.00499, interval=[1.00499, 1.00499])
    assert paired_watch.judge(archive)["passed"]


def test_both_orders_and_per_metric_records(archive):
    verdict = paired_watch.judge(archive)
    assert verdict["passed"]
    assert set(verdict["records"]) == {"aggregate", *(str(width) for width in paired_35b.WIDTHS)}
    record = verdict["records"]["16"]["latency_p95_ms"]
    assert record["best"]["order"] == "A,B,AA"
    assert record["conservative"]["order"] == "B,A,AA"
    assert record["best"]["stronger_control"] == 95


@pytest.mark.parametrize("kind", ["timing", "quality", "identity", "uninformative"])
def test_valid_veto_retains_records(archive, kind):
    result = archive["rounds"][1]["arms"][0]["result"]
    first = result["copy_waves"][0]["requests"][0]
    if kind == "identity":
        first["prompt_tokens"] += 1
        first["total_tokens"] += 1
    elif kind == "quality":
        result["quality_waves"] = copy.deepcopy(archive["rounds"][1]["arms"][1]["result"]["quality_waves"])
    else:
        replacement = 95 if kind == "uninformative" else 96
        result.update(_result(result["seed"], replacement))
    verdict = paired_watch.judge(archive)
    assert verdict["status"] == "veto"
    assert verdict["records"]
    expected = {"identity": "answer digests", "timing": "ttft_p95_ms regressed",
                "quality": "quality ttft_p95_ms regressed", "uninformative": "1%"}
    assert any(expected[kind] in reason for reason in verdict["reasons"])


@pytest.mark.parametrize("kind", ["order", "fork", "fallback", "counter", "summary", "binary", "gate", "traffic"])
def test_invalid_archive_cannot_qualify(archive, kind):
    arms = archive["rounds"][0]["arms"]
    candidate = arms[1]
    if kind == "order":
        arms.reverse()
    elif kind == "fork":
        candidate["after"]["gguf_sha256"] = "0" * 64
    elif kind == "fallback":
        candidate["after"]["fallback"] = 1
    elif kind == "binary":
        candidate["after"]["native"]["backend/CUDA"] = "0" * 64
    elif kind == "gate":
        for key in ("before", "after"):
            candidate[key]["gate"]["interval"][1] = 1.006
    elif kind == "traffic":
        candidate["after"]["requests"]["completed"] += 1
    elif kind == "counter":
        candidate["after"]["compact"] = True
    else:
        candidate["result"]["metrics"]["16"]["output_tps"] *= 2
    verdict = paired_watch.judge(archive)
    assert verdict["status"] == "invalid"
    assert not verdict["passed"]
    assert verdict["reasons"]
    assert "records" not in verdict


def test_cli_returns_json_for_duplicate_keys():
    child = subprocess.run([sys.executable, "-m", "lab.portable_gpu.paired_watch"],
                           input='{"scope":{},"scope":{}}', text=True, capture_output=True, check=True)
    assert json.loads(child.stdout)["status"] == "invalid"
    assert not child.stderr


def _admit(archive, memory):
    from ironmule import reduce_codegen
    from ironmule._experience_store import sha
    from lab.portable_gpu import cuda_dream, reduction_session

    scope = archive["scope"]
    shape = [512, 16]
    source = reduce_codegen.generate([shape], default=shape)
    scope.update(shape=shape, generated_sha256=sha(source))
    proposal = memory.append(cuda_dream.PROPOSAL, scope, {"shape": shape})
    key, verdict = reduction_session.decide(memory, archive, source=source, proposal=proposal, seconds=.5,
                                            oracle={"matched": 40, "fallback_batches": 3})
    assert verdict["passed"]
    return key


def test_replay_on_new_process_and_revoke_with_matching_identity(archive, tmp_path):
    from ironmule.experience import Memory
    from lab.portable_gpu import reduction_session

    memory = Memory(tmp_path / "live")
    key = _admit(archive, memory)
    scope = archive["scope"]
    code = """
import json,sys
from ironmule.experience import Memory
from lab.portable_gpu.reduction_session import selected
print(selected(Memory(sys.argv[1]), json.load(sys.stdin)))
"""

    def restart():
        return subprocess.check_output([sys.executable, "-c", code, str(memory.root)],
                                       input=json.dumps(scope), text=True, timeout=60).strip()

    assert restart() == key
    assert reduction_session.selected(memory, dict(scope, hardware={"gpu": "other"})) is None
    other = Memory(tmp_path / "other")
    other.import_file(memory.export(tmp_path / "observations.zip"))
    assert reduction_session.selected(other, scope) is None
    backup = memory.backup(tmp_path / "before-rollback.zip")
    reduction_session.rollback(memory, scope, key, "regression")
    assert restart() == "None"
    memory.restore(backup)
    assert restart() == "None"


def test_failed_canary_closes_candidate_before_reopening_reference(archive, tmp_path, monkeypatch):
    from contextlib import contextmanager

    from ironmule.experience import Memory
    from lab.portable_gpu import reduction_session, trial_worker

    memory = Memory(tmp_path / "store")
    _admit(archive, memory)
    scope = archive["scope"]
    events = []

    @contextmanager
    def worker(model, root, *, candidate, timeout):
        events.append(("start", candidate))
        try:
            yield "candidate" if candidate else "reference"
        finally:
            events.append(("end", candidate))

    monkeypatch.setattr(trial_worker, "worker", worker)
    monkeypatch.setattr(trial_worker, "snapshot", lambda url: {})
    def fail(*_):
        raise ValueError("wrong answer")

    monkeypatch.setattr(reduction_session, "warmup", fail)
    with reduction_session.serving(memory, scope, None, tmp_path, identity=lambda: scope) as selection:
        assert selection == ("reference", None)
        assert events == [("start", True), ("end", True), ("start", False)]
    assert reduction_session.selected(memory, scope) is None


def test_corrupt_bytes_cannot_authorize_selection(archive, tmp_path):
    import sqlite3

    from ironmule.experience import Memory
    from lab.portable_gpu import reduction_session

    memory = Memory(tmp_path / "store")
    _admit(archive, memory)
    with sqlite3.connect(memory.root / "experience.sqlite3") as db:
        db.execute("UPDATE blobs SET data = ?", (b"tamper",))
    assert reduction_session.selected(memory, archive["scope"]) is None


def test_persistent_records_cannot_promote_a_peak_from_veto_or_import(archive, tmp_path):
    from ironmule import reduce_codegen
    from ironmule.experience import Memory
    from lab.portable_gpu import cuda_dream, reduction_session, service_records

    memory = Memory(tmp_path / "session")
    winner = _admit(archive, memory)
    scope = archive["scope"]
    candidate = archive["rounds"][0]["arms"][1]
    # Improve throughput at the cost of the first token. The veto must preserve
    # the peak as a diagnostic without rewriting a passed latency record.
    result = _result(paired_35b.SEEDS[0], 80)
    for wave in result["copy_waves"]:
        for row in wave["requests"]:
            row["ttft_ms"] = 78.
    result["metrics"] = paired_35b._summarize(result["copy_waves"])
    candidate["result"] = result
    proposal = memory.append(cuda_dream.PROPOSAL, scope, {"shape": scope["shape"]})
    vetoed, verdict = reduction_session.decide(
        memory, archive, source=reduce_codegen.generate([scope["shape"]], default=scope["shape"]),
        proposal=proposal, seconds=.6, oracle={"matched": 40, "fallback_batches": 3})
    assert verdict["status"] == "veto"

    def first_order(mem):
        groups = service_records.report(mem)["groups"]
        assert len(groups) == 1
        return next(iter(groups.values()))["orders"]["A,B,AA"]

    records = first_order(Memory(memory.root))
    assert records["observed"]["16"]["output_tps"]["decision"] == vetoed
    assert records["observed"]["16"]["ttft_p95_ms"]["decision"] == winner
    assert records["passed"]["16"]["output_tps"]["decision"] == winner
    assert records["controls"]["16"]["output_tps"]["arm"] == "AA"
    assert reduction_session.selected(memory, scope) is None
    other = Memory(tmp_path / "import")
    other.import_file(memory.export(tmp_path / "portable.zip"))
    assert first_order(other)["passed"] == {}
    backup = memory.backup(tmp_path / "old.zip")
    reduction_session.rollback(memory, scope, winner, "withdrawn")
    assert first_order(memory)["passed"] == {}
    memory.restore(backup)
    assert first_order(memory)["passed"] == {}


def test_grouped_candidate_must_prove_its_gate_and_actual_dispatch(archive):
    archive["scope"]["runtime"].update(group_equal_prompts=True, prefill_pair_limit=2)
    for period in archive["rounds"]:
        for arm in period["arms"]:
            grouped = arm["name"] == "B"
            for phase in ("before", "after"):
                state = arm[phase]
                state["streams"] = {"passes": True}
                if grouped:
                    state["streams"].update(grouped_calls=1, grouped_greedy_match=True)
                active = grouped and phase == "after"
                state["prefill"] = {"enabled": grouped, "mode": "all" if grouped else "off",
                                    "calls": 2 if active else 0, "rows": 200 if active else 0,
                                    "prompts": 4 if active else 0}
    assert paired_watch.judge(archive)["passed"]
    arms = archive["rounds"][0]["arms"]
    arms[1]["after"]["streams"]["grouped_greedy_match"] = False
    assert paired_watch.judge(archive)["status"] == "invalid"
    arms[1]["after"]["streams"]["grouped_greedy_match"] = True
    arms[1]["after"]["prefill"]["calls"] = 0
    assert paired_watch.judge(archive)["status"] == "invalid"
    arms[1]["after"]["prefill"]["calls"] = 1  # same four prompts, one oversized group
    assert paired_watch.judge(archive)["status"] == "invalid"
    arms[1]["after"]["prefill"]["calls"] = 2
    arms[0]["after"]["prefill"]["enabled"] = True
    assert paired_watch.judge(archive)["status"] == "invalid"


def test_restart_audit_distinguishes_a_measured_pass_from_a_withdrawn_canary(archive, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ironmule import dream, reduction_policy
    from ironmule.experience import Memory
    from lab.portable_gpu import audit_session, cuda_dream, reduction_session

    if dream._lib() is None:
        pytest.skip("Rust Dream planner unavailable")
    monkeypatch.delenv("IRONMULE_EXPERIENCE_DIR", raising=False)
    run = tmp_path / "101"
    run.mkdir()
    memory = Memory(tmp_path / "experience")
    scope = archive["scope"]
    scope["hardware"]["device_sha256"] = "c" * 64
    identity = {k: v for k, v in scope.items() if k not in ("binary", "generated_sha256")}
    rows = [{"threads": t, "parts": p, "rows": width, "us": float(width)}
            for t, p in reduction_policy.ARMS for width in reduction_policy.WIDTHS]
    memory.append(cuda_dream.CALIBRATION, identity, {"timings": rows})
    key = _admit(archive, memory)
    (run / "archive.json").write_text(json.dumps(archive))
    (run / "verdict.json").write_text(json.dumps(paired_watch.judge(archive)))
    memory.export(run / "experience.zip")
    backup = memory.backup(tmp_path / "old.zip")
    reduction_session.rollback(memory, scope, key, "startup_or_canary")
    memory.restore(backup)
    original = memory.verify()
    monkeypatch.setattr(cuda_dream, "_scope", lambda args: identity)
    monkeypatch.setattr(cuda_dream, "_binary", lambda build: scope["binary"])
    report = audit_session.audit(SimpleNamespace(run=run, build=None))
    assert report["replayed"] == "passed" and report["withdrawn"]
    assert report["active_after_restart"] is False
    assert report["previous_arm"]["failures"] == 1
    assert memory.verify() == original


def _generation(archive, *, champion=True):
    import hashlib

    from ironmule import reduce_codegen

    def specialization(scope, shape):
        source = reduce_codegen.generate([shape], default=shape)
        scope.update(shape=shape, generated_sha256=hashlib.sha256(source).hexdigest())
        return scope

    scope = archive["scope"]
    scope["runtime"].update(group_equal_prompts=True, prefill_pair_limit=2)
    specialization(scope, [256, 32])
    previous = None
    if champion:
        previous = specialization(copy.deepcopy(scope), [512, 16])
        previous["binary"]["libggml-cuda.so"] = "e" * 64
    archive.update(champion=previous, watch_history=[])
    for period in archive["rounds"]:
        for arm in period["arms"]:
            candidate = arm["name"] == "B"
            merged = candidate or champion
            identity = scope if candidate or not champion else previous
            for key in ("before", "after"):
                state = arm[key]
                state.update(argmax_on_device=merged, compact=212 if merged and key == "after" else 0,
                             streams={"passes": True},
                             native={k: identity["binary"][v] for k, v in paired_watch.NATIVE.items()})
                if merged:
                    state["streams"].update(grouped_calls=1, grouped_greedy_match=True)
                active = merged and key == "after"
                state["prefill"] = {"enabled": merged, "mode": "all" if merged else "off",
                                    "calls": 2 if active else 0, "rows": 200 if active else 0,
                                    "prompts": 4 if active else 0}
    return archive


@pytest.mark.parametrize("champion", [False, True])
def test_generation_replays_stock_or_champion_controls(archive, champion):
    verdict = paired_watch.judge(_generation(archive, champion=champion))
    assert verdict["passed"]
    assert bool(verdict["champion"]) is champion
    assert verdict["observation"]["control_spread"] > 0
    assert not verdict["observation"]["performance_regression"]
    assert verdict["learning"]["minimum_gain"] >= .01


@pytest.mark.parametrize("issue", ["base", "image", "source", "shape", "wrong_worker", "fallback"])
def test_generation_rejects_mismatched_champion_proof(archive, issue):
    _generation(archive)
    champion = archive["champion"]
    control = archive["rounds"][0]["arms"][0]
    if issue == "base":
        champion["hardware"]["gpu"] = "another"
    elif issue == "image":
        champion["binary"]["libggml-cuda.so"] = archive["scope"]["binary"]["libggml-cuda.so"]
    elif issue == "source":
        champion["generated_sha256"] = "c" * 64
    elif issue == "shape":
        champion["shape"] = [12, 32]
    elif issue == "wrong_worker":
        control["after"]["native"]["backend/CUDA"] = archive["scope"]["binary"]["libggml-cuda.so"]
    else:
        control["before"]["fallback"] = control["after"]["fallback"] = 1
    assert paired_watch.judge(archive)["status"] == "invalid"


def test_generation_requires_aggregate_gain_even_when_some_metrics_improve(archive):
    _generation(archive)
    result = archive["rounds"][1]["arms"][0]["result"]
    result.update(_result(result["seed"], 94.5))
    for wave in result["copy_waves"]:
        for row in wave["requests"]:
            row["ttft_ms"] *= .9
    result["metrics"] = paired_35b._summarize(result["copy_waves"])
    verdict = paired_watch.judge(archive)
    assert verdict["status"] == "veto"
    assert verdict["reasons"] == ["B,A,AA: aggregate output_tps gain does not exceed 1%"]
    assert not verdict["observation"]["performance_regression"]


def test_generation_uses_learned_guard_without_rewriting_past_verdict(archive):
    legacy = paired_watch.judge(archive)
    assert legacy["passed"]
    assert not {"champion", "learning", "observation"}.intersection(legacy)
    _generation(archive)
    archive["watch_history"] = [{"status": "veto", "champion": "stock", "at_ns": 1,
                                 "shape": [128, 16], "control_spread": .15,
                                 "performance_regression": True}]
    verdict = paired_watch.judge(archive)
    assert verdict["status"] == "veto"
    assert verdict["learning"]["minimum_gain"] > .15
    assert len(verdict["reasons"]) == 2
    assert all("learned gain guard" in reason for reason in verdict["reasons"])


def test_generation_pins_frozen_stock_origin(archive):
    _generation(archive, champion=False)
    archive["origin_binary"] = dict(archive["scope"]["binary"], **{"libggml-cuda.so": "a" * 64})
    assert paired_watch.judge(archive)["status"] == "invalid"
    for period in archive["rounds"]:
        for arm in period["arms"]:
            if arm["name"] != "B":
                for phase in ("before", "after"):
                    arm[phase]["native"]["backend/CUDA"] = "a" * 64
    verdict = paired_watch.judge(archive)
    assert verdict["passed"]
    assert verdict["origin_binary"] == archive["origin_binary"]


def _strategy_trial(archive, monkeypatch):
    from types import SimpleNamespace

    import ironmule

    _generation(archive)
    scope, champion = archive["scope"], archive["champion"]
    scope["strategy"] = {"batch": False}
    champion["strategy"] = {"batch": True}
    champion["shape"] = scope["shape"]
    champion["generated_sha256"] = scope["generated_sha256"]
    archive["screen"] = {"qualified": True, "rows": [{"sample": {}}]}
    archive["confirmation"] = {}

    def validate(plan):
        if type(plan.get("batch")) is not bool:
            raise ValueError("invalid test strategy")

    def validate_screen(screen, plan, parent, *, history):
        assert history is archive["watch_history"]
        if screen.get("qualified") is not True or plan is not scope["strategy"] or parent is not champion:
            raise ValueError("invalid test screen")

    monkeypatch.setattr(ironmule, "evolution", SimpleNamespace(validate=validate, validate_screen=validate_screen,
                                                               check_sample=lambda *args: None),
                        raising=False)
    for period in archive["rounds"]:
        for arm in period["arms"]:
            strategy = scope["strategy"] if arm["name"] == "B" else champion["strategy"]
            for phase in ("before", "after"):
                arm[phase]["strategy"] = copy.deepcopy(strategy)


def test_generation_reuses_reduction_for_distinct_strategies(archive, monkeypatch):
    _strategy_trial(archive, monkeypatch)
    assert paired_watch.judge(archive)["passed"]
    archive["champion"]["strategy"] = copy.deepcopy(archive["scope"]["strategy"])
    assert paired_watch.judge(archive)["status"] == "invalid"


@pytest.mark.parametrize("issue", ["missing_screen", "unqualified_screen", "invalid_strategy", "wrong_worker", "image"])
def test_generation_rejects_unproven_strategy(archive, monkeypatch, issue):
    _strategy_trial(archive, monkeypatch)
    if issue == "missing_screen":
        del archive["screen"]
    elif issue == "unqualified_screen":
        archive["screen"]["qualified"] = False
    elif issue == "invalid_strategy":
        archive["scope"]["strategy"]["batch"] = 0
    elif issue == "wrong_worker":
        archive["rounds"][0]["arms"][1]["after"]["strategy"]["batch"] = 0
    else:
        archive["champion"]["binary"]["libggml-cuda.so"] = archive["scope"]["binary"]["libggml-cuda.so"]
    assert paired_watch.judge(archive)["status"] == "invalid"


def test_strategy_binding_rejects_stock_telemetry(archive):
    state = archive["rounds"][0]["arms"][0]["before"]
    state["strategy"] = {"batch": False}
    assert paired_watch.judge(archive)["status"] == "invalid"


def _ttft_strategy_trial(archive, monkeypatch):
    _strategy_trial(archive, monkeypatch)
    archive["scope"]["strategy"].update(triple=1, burst=1)
    for period in archive["rounds"]:
        for arm in period["arms"]:
            for section in ("copy_waves", "quality_waves"):
                for wave in arm["result"][section]:
                    for row in wave["requests"]:
                        row.update(prompt_tokens=149, total_tokens=151)
            if arm["name"] == "B":
                for phase in ("before", "after"):
                    arm[phase]["strategy"].update(triple=1, burst=1)
                arm["before"]["prefill"].update(moe_triples=0, moe_bursts=0)
                arm["after"]["prefill"].update(prompts=5, moe_triples=1, moe_bursts=1)


@pytest.mark.parametrize("issue", [None, "no_triples", "no_burst", "short", "wrong_sum", "confirmation"])
def test_ttft_strategy_binds_edits_and_confirmation(archive, monkeypatch, issue):
    import ironmule

    _ttft_strategy_trial(archive, monkeypatch)
    arm = archive["rounds"][0]["arms"][1]
    if issue == "no_triples":
        arm["after"]["prefill"].update(moe_triples=0, prompts=4)
    elif issue == "no_burst":
        arm["after"]["prefill"]["moe_bursts"] = 0
    elif issue == "short":
        for section in ("copy_waves", "quality_waves"):
            for wave in arm["result"][section]:
                for row in wave["requests"]:
                    row.update(prompt_tokens=127, total_tokens=129)
    elif issue == "wrong_sum":
        arm["after"]["prefill"]["prompts"] = 4
    elif issue == "confirmation":
        def reject(*_):
            raise ValueError("confirmation does not match")

        monkeypatch.setattr(ironmule.evolution, "check_sample", reject)
    verdict = paired_watch.judge(archive)
    assert verdict["status"] == ("invalid" if issue else "passed")


@pytest.mark.parametrize("metric", ["ttft", "output_tps"])
def test_ttft_strategy_requires_both_margins_in_both_orders(archive, monkeypatch, metric):
    _ttft_strategy_trial(archive, monkeypatch)
    period = archive["rounds"][1]
    for arm in period["arms"]:
        if metric == "output_tps" and arm["name"] == "B":
            arm["result"] = _result(period["seed"], 94)
        for section in ("copy_waves", "quality_waves"):
            for wave in arm["result"][section]:
                for row in wave["requests"]:
                    row.update(prompt_tokens=149, total_tokens=151)
                    if metric == "ttft" and arm["name"] == "B":
                        row["ttft_ms"] = 47.4
        arm["result"]["metrics"] = paired_35b._summarize(arm["result"]["copy_waves"])
    verdict = paired_watch.judge(archive)
    assert verdict["status"] == "veto"
    assert verdict["reasons"] == [
        "B,A,AA: aggregate median TTFT improvement does not exceed 1%" if metric == "ttft"
        else "B,A,AA: aggregate output_tps gain does not exceed the 2% TTFT trial floor"
    ]


@pytest.fixture
def real_ttft_archive(archive):
    from ironmule import ttft_policy

    _generation(archive)
    scope, champion = archive["scope"], archive["champion"]
    champion.update(shape=scope["shape"], generated_sha256=scope["generated_sha256"])
    screen = ttft_policy.start(champion, [])

    def sample(plan):
        scale = .94 ** bool(plan["stripe"]) * .87 ** plan["triple"] * .89 ** plan["burst"]
        return {"digest": "9" * 64, "compact": 120, "fallback": 0, "bursts": 4 * plan["burst"],
                "triples": 16 * plan["triple"], "pairs": 16 if plan["triple"] else 42,
                "prefill": [10 * scale] * 10, "p95": [12 * scale] * 10,
                "elapsed": [35 * scale] * 10, "decode": [2 * scale] * 10}

    while (plan := ttft_policy.next_plan(screen)) is not None:
        screen["rows"].append({"plan": plan, "sample": sample(plan)})
    strategy = ttft_policy.winner(screen)
    assert strategy["triple"] == strategy["burst"] == 1
    assert strategy["gather"] > 0
    scope["strategy"] = strategy
    archive.update(screen=screen, confirmation=sample(strategy))
    for period in archive["rounds"]:
        for arm in period["arms"]:
            for section in ("copy_waves", "quality_waves"):
                for wave in arm["result"][section]:
                    for row in wave["requests"]:
                        row.update(prompt_tokens=149, total_tokens=151)
            if arm["name"] != "B":
                continue
            for phase in ("before", "after"):
                state = arm[phase]
                timed = phase == "after"
                state["strategy"] = copy.deepcopy(strategy)
                state["admission"] = {"limit_ms": strategy["gather"], "waits": int(timed), "joins": int(timed)}
                state["prefill"].update(moe_triples=int(timed), moe_bursts=int(timed))
                if timed:
                    state["prefill"]["prompts"] = 5
                for field, switch in (("moe_column_calls", "packed"), ("moe_ordered_steps", "ordered")):
                    if strategy[switch]:
                        state["prefill"][field] = state["prefill"]["calls"]
    return archive


def test_replay_qualifies_real_ttft_policy_screen(real_ttft_archive):
    verdict = paired_watch.judge(real_ttft_archive)
    assert verdict["status"] == "passed", verdict
    assert verdict["scope"]["strategy"] == real_ttft_archive["scope"]["strategy"]


@pytest.mark.parametrize(("damage", "reason"), [
    ("order", "first-token search diverged"),
    ("later_parent", "latency probe changed output"),
    ("confirmation_output", "latency probe changed output"),
    ("confirmation_dispatch", "did not follow plan"),
    ("admission", "mismatched admission telemetry"),
    ("foreign_control", "worker strategy differs"),
])
def test_real_ttft_policy_replay_rejects_tampering(real_ttft_archive, damage, reason):
    archive = real_ttft_archive
    rows = archive["screen"]["rows"]
    if damage == "order":
        rows[1], rows[2] = rows[2], rows[1]
    elif damage == "later_parent":
        later = next(row for row in rows[1:] if row["plan"] == rows[0]["plan"])
        later["sample"]["digest"] = "a" * 64
    elif damage == "confirmation_output":
        archive["confirmation"]["digest"] = "a" * 64
    elif damage == "confirmation_dispatch":
        archive["confirmation"]["bursts"] = 0
    elif damage == "admission":
        archive["rounds"][0]["arms"][1]["after"]["admission"]["joins"] += 1
    else:
        archive["rounds"][0]["arms"][2]["after"]["strategy"] = archive["scope"]["strategy"]
    verdict = paired_watch.judge(archive)
    assert verdict["status"] == "invalid"
    assert reason in verdict["reasons"][0]
    assert "records" not in verdict


def test_real_ttft_policy_does_not_override_stricter_learned_floor(real_ttft_archive):
    archive = real_ttft_archive
    archive["watch_history"] = [{"status": "passed", "champion": "origin", "at_ns": 1,
                                 "shape": [128, 16], "control_spread": .20,
                                 "performance_regression": False}]
    verdict = paired_watch.judge(archive)
    assert verdict["status"] == "veto"
    assert verdict["learning"]["minimum_gain"] == .20
    assert verdict["reasons"] == [
        "A,B,AA: aggregate output_tps does not clear the learned gain guard",
        "B,A,AA: aggregate output_tps does not clear the learned gain guard",
    ]


@pytest.mark.parametrize("waits,joins,expected", [(0, 0, "invalid"), (1, 2, "invalid"), (1, 0, "passed")])
def test_gather_wait_must_be_exercised_after_warmup(real_ttft_archive, waits, joins, expected):
    arm = real_ttft_archive["rounds"][1]["arms"][0]
    assert arm["name"] == "B"
    arm["before"]["admission"].update(waits=1, joins=0)
    arm["after"]["admission"].update(waits=1 + waits, joins=joins)
    assert paired_watch.judge(real_ttft_archive)["status"] == expected
