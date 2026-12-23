"""Loopback HTTP with simulated counters. Never qualifies a GPU or a model."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_column_canary import _worker
from test_paired_35b import loopback  # noqa: F401
from test_profile_prefix_watch import _cases, archive, split, study  # noqa: F401
from test_short_wave_watch import _candidate

from lab.portable_gpu import generation_history as journal
from lab.portable_gpu import generations, paired_35b, profile_watch, reduction_session


def _readings(arm):
    pair = deepcopy(arm["before"])
    active = arm["name"] == "B"
    pair["requests"]["completed"] = 2
    pair["compact"] = 4
    pair["prefill"].update(calls=1, prompts=2, rows=298)
    pair["arrivals"]["covered"] = 2
    event, = pair["arrivals"]["events"]
    event["depth"] = 2
    if active:
        pair["prefill"][profile_watch.PAIR_FIELD] = 39
        event.update(scan_us=1, drain_us=1)
    initial = deepcopy(pair)
    initial.update(prefill=None, compact=0)
    initial["requests"]["completed"] = 0
    initial["arrivals"].update(covered=0, groups=0, events=[], drain_checks=0)
    readings = [initial, pair]
    if active:
        for i in (1, 2):
            row = deepcopy(readings[-1])
            row["compact"] += 4
            row["requests"]["completed"] += 2
            row["arrivals"].update(groups=i+1, covered=2*i+2, drain_checks=i+1)
            row["arrivals"]["events"].append(deepcopy(event))
            row["prefill"][profile_watch.FIELD] += 78
            row["prefill"].update(profile_pair_short=i, profile_pair_prefix=i)
            readings.append(row)
    return readings


def _setup(endpoint, monkeypatch, workers):
    pending, opened = _worker(endpoint, monkeypatch, workers)
    _, server = endpoint
    for seed in paired_35b.SEEDS:
        for task, length in zip(paired_35b._workload(seed)[1][-1], (55, 26), strict=True):
            server.tasks[task.prompt] = task
            server.lengths[task.prompt] = length
    return pending, opened


def test_reload_requires_each_prefix_and_regrades_every_answer(split, loopback, monkeypatch, tmp_path):  # noqa: F811
    data, _ = split
    scope = data["scope"]
    rows = _readings(_candidate(data, 0))
    journal.check_pair(rows[1], scope)
    with pytest.raises(ValueError, match="missing startup"):
        journal.check_canary(rows[1], scope)
    pending, opened = _setup(loopback, monkeypatch, [rows])
    args = SimpleNamespace(state=tmp_path, model=None, timeout=10)
    with generations._checked(args, None, {}, None, scope, True) as (_, snapshot):
        saved = json.dumps(snapshot)
    assert opened == [scope] and not pending
    assert snapshot["requests"]["completed"] == 6
    waves = snapshot["prefix_canary"]
    assert [w["worker"]["prefill"]["profile_pair_prefix"] for w in waves] == [0, 1, 2]
    assert [[r["key"] for r in w["requests"]] for w in waves] == [
        [task.key for task in group] for group in
        [reduction_session.warmup_tasks(2), *(paired_35b._workload(s)[1][-1] for s in paired_35b.SEEDS)]]
    journal.check_canary(json.loads(saved), scope)
    with pytest.raises(ValueError):
        journal.check_canary(snapshot, dict(scope, hardware=dict(scope["hardware"], device_sha256="7"*64)))

    for fault in ("serial", "extra", "bool", "j8", "j16", "short", "regroup", "missing", "seed", "length",
                  "fifo", "worker", "stale", "compact", "quality", "digest", "initial", "foreign", "nested"):
        edited = json.loads(saved)
        waves = edited["prefix_canary"]
        worker = waves[1]["worker"]
        pf = worker["prefill"]
        row = waves[2]["requests"][0]
        if fault == "serial":
            pf["profile_pair_prefix"] = 0
        elif fault == "extra":
            pf.update(profile_pair_prefix=2, profile_pair_short=2)
        elif fault == "bool":
            pf["profile_pair_prefix"] = True
        elif fault == "j8":
            pf["profile_mmq_calls"] -= 39
        elif fault == "j16":
            pf["profile_pair_calls"] += 39
        elif fault == "short":
            pf["profile_pair_short"] = 2
        elif fault == "regroup":
            pf["profile_pair_regroups"] = 1
        elif fault == "missing":
            waves.pop()
        elif fault == "seed":
            waves[2]["requests"] = waves[1]["requests"]
            waves[2]["elapsed_s"] = waves[1]["elapsed_s"]
        elif fault == "length":
            row.update(prompt_tokens=54, total_tokens=56)
        elif fault == "fifo":
            # Claim the same two prefix steps but place the first pair in disjoint groups.
            for w in waves[1:]:
                trace = w["worker"]["arrivals"]
                trace["events"][1]["depth"] = 1
                trace["events"].insert(2, deepcopy(trace["events"][1]))
                trace["groups"] += 1
                trace["drain_checks"] += 1
            edited["arrivals"] = deepcopy(waves[2]["worker"]["arrivals"])
        elif fault == "worker":
            worker["native"]["backend/CUDA"] = "f"*64
        elif fault == "stale":
            edited["compact"] += 1
        elif fault == "compact":
            worker["compact"] += 1
        elif fault == "quality":
            row.update(answer="999999", answer_sha256=paired_35b._digest("999999"))
        elif fault == "digest":
            waves[0]["requests"][1]["prompt_sha256"] = "a"*64
        elif fault == "initial":
            waves[0]["initial"]["compact"] += 1
        elif fault == "foreign":
            edited["column_canary"] = []
        else:
            worker["prefix_canary"] = []
        with pytest.raises(ValueError):
            journal.check_canary(edited, scope)


@pytest.mark.parametrize("inactive", [1, 2])
def test_inactive_prefix_withdraws_only_child_and_reopens_g1(
        split, loopback, monkeypatch, tmp_path, inactive):  # noqa: F811
    data, _ = split
    scope, parent = data["scope"], data["champion"]
    rows = _readings(_candidate(data, 1))
    rows[1 + inactive]["prefill"]["profile_pair_prefix"] -= 1
    original = _readings(next(a for a in data["rounds"][1]["arms"] if a["name"] == "A"))
    journal.check_canary(original[-1], parent)
    with pytest.raises(ValueError):
        journal.check_canary(dict(original[-1], prefix_canary=[]), parent)
    pending, opened = _setup(loopback, monkeypatch, [rows[:2+inactive], original])
    child = SimpleNamespace(champion=scope, origin=scope["binary"], state="G2")
    restored = SimpleNamespace(champion=parent, origin=child.origin, state="G1")
    withdrawn = []

    def withdraw(memory, base, history, reason):
        withdrawn.append((history, reason))
        return restored.state

    monkeypatch.setattr(journal, "load", lambda *args: restored if withdrawn else child)
    monkeypatch.setattr(journal, "withdraw", withdraw)
    args = SimpleNamespace(state=tmp_path, model=None, timeout=10)
    with generations.serving(args, None, {}) as (_, active, snapshot):
        assert active == "G1" and snapshot == original[-1]
    assert withdrawn == [(child, "startup")] and opened == [scope, parent] and not pending


def test_live_profile_cannot_change_or_reset_after_startup(split, monkeypatch):  # noqa: F811
    from lab.portable_gpu import champion_store, managed_worker, trial_worker

    data, _ = split
    parent = next(a for a in data["rounds"][0]["arms"] if a["name"] == "A")
    g1 = _readings(parent)[-1]
    boot = _readings(_candidate(data, 0))[-1]
    state = SimpleNamespace(active="local")
    monkeypatch.setattr(champion_store, "load", lambda *args: state)
    monkeypatch.setattr(managed_worker, "time", SimpleNamespace(sleep=lambda _: None))

    def monitor(start, samples):
        sentinel = TimeoutError("end of stream")
        queue = [*samples, sentinel]

        def snapshot(_):
            row = queue.pop(0)
            if row is sentinel:
                raise sentinel
            return row

        monkeypatch.setattr(trial_worker, "snapshot", snapshot)
        result = managed_worker._monitor("loopback", state, start, None, data["champion"])
        assert isinstance(result, (RuntimeError, ValueError)) and queue == [sentinel]

    # A poll during a partial GPU submission may precede the next completed
    # request. Cancellations are permitted, monotonic counters still apply.
    live = deepcopy(boot)
    live["requests"]["cancelled"] = 1
    fields = (profile_watch.FIELD, profile_watch.PAIR_FIELD, profile_watch.PREFIX_FIELD,
              profile_watch.SHORT_FIELD, profile_watch.REGROUP_FIELD)
    for name in fields:
        live["prefill"][name] += 1
    faults = {}
    for name in fields:
        faults[name] = live["prefill"][name] - 1
    faults.update({k: "3" * 64 for k in (profile_watch.PANEL_FIELD, profile_watch.PAIR_PANEL,
                                         profile_watch.DIGEST_FIELD)})
    for name, value in [*faults.items(), (profile_watch.PREFIX_FIELD, None),
                        (profile_watch.FIELD, True), (profile_watch.PAIR_FIELD, 2**63),
                        (profile_watch.PREFIX_FIELD, live["prefill"][profile_watch.SHORT_FIELD] + 1)]:
        bad = deepcopy(live)
        if value is None:
            del bad["prefill"][name]
        else:
            assert bad["prefill"][name] != value
            bad["prefill"][name] = value
        monitor(boot, [boot, live, live, bad])
    wrong = deepcopy(g1)
    wrong["prefill"][profile_watch.PREFIX_FIELD] = 0
    monitor(g1, [g1, wrong])
