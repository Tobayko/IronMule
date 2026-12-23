"""Synthetic challenges for the diagnostic planner, never performance evidence."""

import sqlite3
from itertools import product

import pytest

from ironmule import dream, experience
from ironmule._experience_store import DB, KEY, encode, sha
from lab.portable_gpu import profile_queue_dream as queue
from lab.portable_gpu import profile_queue_trace as trace

PLANNER = pytest.mark.skipif(dream._lib() is None, reason="experiment planner library not built")


def samples():
    cold = [
        {"seed": s, "run": r, "order": o, "arms": {"B": {"correct": 12, "elapsed_ns": 2_000_000_000}}}
        for r, s, o in product(range(2), trace.paired_35b.SEEDS, trace.paired_watch.ORDERS)
    ]
    admissions = [{"seed": s, "lead": n, "pairs": [6, 5]} for s, n in product(trace.paired_35b.SEEDS, trace.LEADS)]
    fused = []
    for order, seed, n in product(trace.ORDERS, trace.paired_35b.SEEDS, trace.LEADS):
        a = {"output_tps": 11, "long_first_ns": 100, "matched_native_ns": 40, "ttft_p95_ns": 150}
        aa = dict(a, output_tps=12, long_first_ns=103, matched_native_ns=38, ttft_p95_ns=160)
        # 26 and 31 have different loss patterns. A dispatch gap by itself cannot trigger advice.
        b = dict(
            a,
            correct=11,
            elapsed_ns=3_000_000_000,
            output_tps=11.5,
            long_first_ns=130,
            matched_native_ns=39 if n == 26 else 38,
            ttft_p95_ns=158,
            gap_ns=17,
            intervening=[35, 55],
        )
        fused.append({"seed": seed, "lead": n, "order": order, "arms": {"A": a, "AA": aa, "S": dict(a), "B": b}})
    return {"cold": cold, "admissions": admissions, "fused": fused}


def test_rank_uses_both_controls_and_distinguishes_the_placement_arm():
    data = samples()
    summary, advice = queue._diagnose(data)
    assert advice == {
        "route": "separate-placement-from-prefix",
        "lead": 26,
        "minimum_p95_loss_ns": 8,
        "execution_authorized": False,
    }
    assert summary[1]["median_ns"]["native_vs_placement_ns"] == -1
    assert summary[1]["median_ns"]["matched_native_ns"] == 1
    for row in data["fused"]:
        row["arms"]["S"]["matched_native_ns"] = 37
    assert queue._diagnose(data)[1]["route"] == "isolate-prefix-and-continuation"
    for row in data["fused"]:
        row["arms"]["B"]["matched_native_ns"] = 39
    assert queue._diagnose(data)[1] is None
    data["fused"][-1]["arms"]["B"]["ttft_p95_ns"] = 150
    assert queue._diagnose(data)[1]["lead"] == 31


@pytest.mark.parametrize(
    "key,tie", [("output_tps", 12), ("ttft_p95_ns", 150), ("matched_native_ns", 38), ("long_first_ns", 100)]
)
def test_one_missing_loss_in_reversed_order_stops_nomination(key, tie):
    data = samples()
    assert data["fused"][-1]["order"][0] == "B"
    data["fused"][-1]["arms"]["B"][key] = tie
    assert queue._diagnose(data)[1] is None


def test_incomplete_restart_and_missing_shape_are_not_observations():
    data = samples()
    data["admissions"][1]["pairs"] = [6, 6]
    with pytest.raises(ValueError, match="pair loss"):
        queue._diagnose(data)
    data = samples()
    data["fused"][-1] = data["fused"][1]
    with pytest.raises(ValueError, match="coverage"):
        queue._diagnose(data)
    data = samples()
    data["cold"].pop()
    with pytest.raises(ValueError, match="coverage"):
        list(queue._failures(data))


def test_changed_quality_cannot_be_a_failure_or_win():
    data = samples()
    data["fused"][1]["arms"]["B"]["correct"] = 16
    with pytest.raises(ValueError, match="failure"):
        list(queue._failures(data))
    with pytest.raises(ValueError, match="quality"):
        trace._metrics([{"correct": True}] * 16, 20, [10] * 16)


def test_native_clock_excludes_other_prompts_and_rejects_nonzero_status():
    lead = [1, "prepare", [0], [0], 31]
    second = [20, "prepare", [1], [1], 26]
    events = [
        lead,
        [2, "enter"],
        [3, "sending"],
        [4, "queued"],
        [8, "return", 0],
        second,
        [21, "enter"],
        [29, "return", 0],
    ]
    assert trace._calls(events) == [(lead, 2, 8), (second, 21, 29)]
    events[-1][-1] = 1
    with pytest.raises(ValueError, match="native execution"):
        trace._calls(events)


def test_reject_modified_zip_before_read_or_journal(tmp_path):
    store = tmp_path / "state"
    (tmp_path / "IronMule-V55-Nachweise.zip").write_bytes(b"PK forged")
    with pytest.raises(ValueError, match="archive"):
        queue.replay(tmp_path, store)
    assert not store.exists()


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    context = {"replay_host": "CPU-1"}
    raw = {"measurement_cpu": None, "model": "fixture", "native": "reference", "workload": "wave"}
    monkeypatch.setattr(queue, "_host", lambda: context.copy())
    monkeypatch.setattr(trace, "read", lambda folder: (raw.copy(), samples()))
    monkeypatch.setattr(dream, "STORE", tmp_path / "must-not-be-created")
    return tmp_path / "state", context, raw


@PLANNER
def test_failures_count_once_and_nothing_can_be_activated(isolated):
    store, _, _ = isolated
    report = queue.replay(None, store)
    assert report == queue.replay(None, store) == queue.replay(None, store, restart=True)
    assert [(s["observations"], s["failures"], s["cost_s"]) for s in report["planner"].values()] == [
        (0, 8, 2.0),
        (0, 4, 3.0),
        (0, 4, 3.0),
    ]
    assert report["retry"] is None and report["scope"]["measurement_cpu"] is None
    assert not any(report[k] for k in ("g2", "performance_evidence", "serving_authorized", "gpu_runs"))
    assert not dream.STORE.exists()
    memory = experience.Memory(store / "offline-queue" / sha(encode(report["scope"])))
    assert memory.verify()["entries"] == 1


@PLANNER
@pytest.mark.parametrize("field", ["replay_host", "model", "native", "workload"])
def test_restart_requires_same_context_and_leaves_prior_state_alone(isolated, field):
    store, host, raw = isolated
    with pytest.raises(ValueError, match="missing"):
        queue.replay(None, store, restart=True)
    assert not store.exists()
    old = queue.replay(None, store)
    fields = host if field in host else raw
    previous = fields[field]
    fields[field] = "switched"
    with pytest.raises(ValueError, match="missing"):
        queue.replay(None, store, restart=True)
    assert len(list((store / "offline-queue").iterdir())) == 1
    fields[field] = previous
    assert queue.replay(None, store, restart=True) == old


@PLANNER
def test_local_restore_and_foreign_import(isolated, tmp_path):
    store, _, _ = isolated
    expected = queue.replay(None, store)
    rel = "offline-queue/" + sha(encode(expected["scope"]))
    original = experience.Memory(store / rel)
    backup = original.backup(tmp_path / "local.zip")
    exchange = original.export(tmp_path / "exchange.zip")
    other = tmp_path / "other"
    experience.Memory(other / rel).import_file(exchange)
    with pytest.raises(ValueError, match="foreign"):
        queue.replay(None, other, restart=True)
    with sqlite3.connect(original.root / DB) as db:
        affected = db.execute("UPDATE blobs SET data=X'00' WHERE digest=?", (expected["planner_sha256"],))
        assert affected.rowcount == 1
    with pytest.raises(ValueError):
        queue.replay(None, store, restart=True)
    original.restore(backup)
    assert queue.replay(None, store, restart=True) == expected
    (original.root / KEY).unlink()
    with pytest.raises(ValueError, match="missing"):
        queue.replay(None, store, restart=True)
    assert not (original.root / KEY).exists()
