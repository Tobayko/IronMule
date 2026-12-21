"""Loopback answers and simulated device counters. No GPU qualification."""
import copy
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from test_paired_35b import loopback  # noqa: F401
from test_paired_watch import _generation, archive  # noqa: F401

from ironmule import layout_codegen, ttft_policy, wave_policy
from lab.portable_gpu import (
    generation_build,
    generations,
    reduction_session,
    trial_worker,
)
from lab.portable_gpu import generation_history as journal


def _fixture(template, mapping):
    sample = _generation(template, champion=False)
    scope = sample["scope"]
    scope["runtime"]["wave_policy"] = wave_policy.VERSION
    layout = {"bits": [0, 1, 2], "sha256": layout_codegen.digest((0, 1, 2)),
              "parent": "a"*64, "routing": "b"*64}
    plan = dict(ttft_policy.DEFAULT, stripe_map=mapping, layout=layout)
    scope["strategy"] = plan
    initial = copy.deepcopy(sample["rounds"][0]["arms"][1]["before"])
    initial["requests"]["completed"] = 0
    state = copy.deepcopy(initial)
    state.update(strategy=plan, admission={"limit_ms": 0, "waits": 0, "joins": 0})
    # Startup qualification has already launched kernels. A nonzero value
    # on its own must never prove that a later request used that path.
    columns = dict(zip((2, 4, 8), mapping, strict=True))
    starts = [2**34 if columns.get(w) else 0 for w in range(9)]
    state["prefill"].update(layout_start=78, layout_calls=78, stripe_calls=starts)
    readings = [dict(copy.deepcopy(state), prefill=None)]
    for width in [2, *(w for w, stripe in columns.items() if stripe)]:
        state["requests"]["completed"] += width
        state["compact"] += 2 * width  # the loopback fixture reports two tokens per answer
        pf = state["prefill"]
        pf["calls"] += width // 2
        pf["prompts"] += width
        pf["rows"] += 149 * width
        pf["layout_calls"] += 39 * (width // 2)
        if columns[width]:
            pf["stripe_calls"][width] += 39
        readings.append(copy.deepcopy(state))
    return scope, initial, readings


def _worker(endpoint, monkeypatch, workers):
    url, server = endpoint
    server.tasks = {task.prompt: task for seed in (23, 24) for width in (2, 4, 8)
                    for task in reduction_session.warmup_tasks(width, seed)}
    pending, opened = [], []

    @contextmanager
    def worker(state, scope, model, root, *, candidate, timeout):
        assert candidate and not pending
        opened.append(scope)
        pending.extend(workers[len(opened) - 1])
        yield url

    def snapshot(address):
        assert address == url
        return pending.pop(0)

    monkeypatch.setattr(generations, "_current", lambda *args: None)
    monkeypatch.setattr(generation_build, "worker", worker)
    monkeypatch.setattr(trial_worker, "snapshot", snapshot)
    return pending, opened


@pytest.mark.parametrize(("mapping", "widths"), [([0, 8, 32], [2, 4, 8]), ([8, 0, 0], [2, 2])])
def test_canary_replays_each_selected_width_after_a_real_counter_origin(
        archive, loopback, monkeypatch, tmp_path, mapping, widths):  # noqa: F811
    scope, _, rows = _fixture(archive, mapping)
    # The final stream can finish a moment before the completion counter advances.
    rows.insert(1, copy.deepcopy(rows[0]))
    pending, opened = _worker(loopback, monkeypatch, [rows])
    args = SimpleNamespace(state=tmp_path, model=None, timeout=10)
    with generations._checked(args, None, {}, None, scope, True) as (_, snapshot):
        saved = json.dumps(snapshot)
    assert opened == [scope] and not pending
    assert snapshot["requests"]["completed"] == sum(widths)
    assert [w["width"] for w in snapshot["column_canary"]] == widths
    journal.check_canary(json.loads(saved), scope)

    for damage in ("missing", "pair", "stale", "answer", "changed count", "different worker", "final",
                   "no initial", "initial gate", "initial count"):
        edited = json.loads(saved)
        waves = edited["column_canary"]
        selected = waves[1]["worker"]
        if damage == "missing":
            del edited["column_canary"]
        elif damage == "no initial":
            del waves[0]["initial"]
        elif damage == "initial gate":
            waves[0]["initial"]["gate"]["ratio"] = 1.0001
        elif damage == "initial count":
            waves[0]["initial"]["compact"] += 1
        elif damage == "pair":
            waves[0]["worker"]["prefill"]["layout_calls"] = 79
        elif damage == "stale":
            selected["prefill"]["stripe_calls"][widths[1]] -= 39
        elif damage == "answer":
            waves[1]["requests"][0]["answer"] += " 99"
        elif damage == "changed count":
            selected["compact"] += 1
        elif damage == "different worker":
            selected["native"]["backend/CUDA"] = "f"*64
        else:
            edited["compact"] += 1
        with pytest.raises(ValueError):
            journal.check_canary(edited, scope)


def test_restart_stops_at_first_inactive_width_and_reopens_the_parent(
        archive, loopback, monkeypatch, tmp_path):  # noqa: F811
    scope, initial, rows = _fixture(archive, [0, 8, 32])
    rows[2]["prefill"]["stripe_calls"][4] = rows[1]["prefill"]["stripe_calls"][4]
    base = {k: v for k, v in scope.items() if k != "strategy"}
    pair = copy.deepcopy(initial)
    pair["requests"]["completed"] = 2
    pair["compact"] = 4
    pair["prefill"].update(calls=1, prompts=2, rows=298)
    pending, opened = _worker(loopback, monkeypatch, [rows[:3], [initial, pair]])
    child = SimpleNamespace(champion=scope, origin=scope["binary"], state=SimpleNamespace(active="child"))
    parent = SimpleNamespace(champion=base, origin=base["binary"], state=SimpleNamespace(active="parent"))
    withdrawn = []
    monkeypatch.setattr(journal, "load", lambda *args: parent if withdrawn else child)
    monkeypatch.setattr(journal, "withdraw", lambda mem, b, h, reason: withdrawn.append((h, reason)))
    args = SimpleNamespace(state=tmp_path, model=None, timeout=10)
    with generations.serving(args, None, base) as (_, active, snapshot):
        assert active is parent.state and snapshot == pair
    assert withdrawn == [(child, "startup")] and opened == [scope, base] and not pending
