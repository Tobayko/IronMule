"""Synthetic negative controls for the group agent's on-machine replay review."""

import hashlib
import json

import pytest

from ironmule_product import agent as ag, learning_store, live_watcher


def _new(root):
    return ag.Agent(root / "agent", {"test": "review"}, capacity=8,
                    reference={"width": 8, "sjf": False, "gather_ms": 0})


@pytest.mark.parametrize("groups", [[[0, [0, 0]]], [[0, [0]]], [[0, [0, 2]]], [[0, [0, True]]],
                                    [[0, [0, 1]], [1, []]], [[2001, [0, 1]]]])
def test_dispatch_receipt_requires_complete_unique_membership(groups):
    assert live_watcher.dispatch_digest(groups, 2) is None


def _campaign(root):
    agent = _new(root)
    agent.traffic.extend([[10. * (i + 1), 24, False, 8, 8, None] for i in range(ag.TRACE * ag.MIN_TRIPLETS)])
    agent.candidate = {"policy": ag.fixed_policy(2, True), "plan": {}, "since": 0., "triplets": [], "used": 0}
    return agent


def _run(agent, change=None, count=ag.MIN_TRIPLETS):
    calls = []

    def replay(trace, choose, _preempted):
        trial, offset = divmod(len(calls), 3)
        decision = choose(len(trace), [], 0., 0)
        name = "B" if decision[2] else ("AA" if offset == 2 else "A")
        calls.append(name)
        first, end, span = (.46, 1.7, 8.) if name == "B" else (.5, 1.8, 10.)
        rows = [{"ttft_s": first, "e2e_s": end, "itl_s": (end - first) / 7, "tokens": 8, "outcome": "ok",
                 "token_stream_sha256": live_watcher.stream_digest([i] * 8, 24, 8, "length")}
                for i in range(len(trace))]
        texts = ["same synthetic response"] * len(trace)
        if change and trial == 1:  # exactly one bad trace among otherwise convincing gains
            if name == "B":
                if change == "different_ids":
                    rows[0]["token_stream_sha256"] = live_watcher.stream_digest([2] * 8, 24, 8, "length")
                elif change == "token_inflation":
                    rows[0]["tokens"] += 1
                elif change == "truncated":
                    rows.pop()
                elif change == "missing_digest":
                    rows[0].pop("token_stream_sha256")
                elif change == "empty_answer":
                    texts[0] = ""
                elif change == "no_span":
                    span = 0.
                elif change == "ttft_tail":
                    rows[0]["ttft_s"] = .9
                elif change == "latency_tail":
                    rows[0]["e2e_s"] = 2.4
                elif change == "rate":
                    span = 10.1
            if name == "AA" and change == "stronger_control":
                for row in rows:
                    row["ttft_s"] = .45
        width = 8 if change == "unchanged_dispatch" else decision[0]
        schedule = [[0, list(range(i, min(i + width, len(trace))))] for i in range(0, len(trace), width)]
        return {"rows": rows, "texts": texts, "span_s": span, "dispatch": schedule}

    for _ in range(count):
        agent._qualify(replay, lambda: False)
    return calls


@pytest.mark.parametrize("damage", ["different_ids", "token_inflation", "truncated", "missing_digest",
                                    "empty_answer", "no_span", "ttft_tail", "latency_tail", "rate",
                                    "stronger_control", "unchanged_dispatch"])
def test_one_bad_window_cannot_hide_behind_a_mean_gain(tmp_path, damage):
    agent = _campaign(tmp_path)
    _run(agent, damage)
    assert not agent.active and agent.candidate is None
    assert agent.counters["rejected"] == 1 and agent.counters["qualified"] == 0
    assert agent.history[-1]["event"] == "rejected" and agent.history[-1]["reason"]
    agent.close()


def test_both_orders_and_the_complete_receipt_survive_a_restart(tmp_path):
    agent = _campaign(tmp_path)
    calls = _run(agent, count=1)
    assert calls == ["A", "B", "AA"]
    agent.close()
    resumed = _new(tmp_path)
    calls += _run(resumed, count=ag.MIN_TRIPLETS - 1)
    assert calls == [arm for i in range(ag.MIN_TRIPLETS) for arm in live_watcher.order(i)]
    assert resumed.active and resumed.evidence["gain"] == pytest.approx(.2)
    resumed.close()
    receipt = resumed.evidence["triplets"]
    assert len({row["trace_sha256"] for row in receipt}) == ag.MIN_TRIPLETS
    assert all(row["order"] == live_watcher.order(i) for i, row in enumerate(receipt))
    assert b"same synthetic response" not in resumed.path.read_bytes()
    assert _new(tmp_path).evidence == resumed.evidence


@pytest.mark.parametrize("changed", ["A", "B", "AA"])
def test_audit_withdraws_only_when_two_controls_agree_and_the_policy_differs(tmp_path, changed):
    agent = _campaign(tmp_path)
    _run(agent)
    assert agent.active
    agent.traffic.extend([[5000. + 10 * i, 24, False, 8, 8, None] for i in range(ag.TRACE)])
    order = iter(live_watcher.order(0))

    def replay(trace, choose, _preempted):
        arm = next(order)
        assert bool(choose(len(trace), [], 0., 0)[2]) == (arm == "B")
        digest = live_watcher.stream_digest([int(changed == arm)] * 8, 24, 8, "length")
        rows = [{"ttft_s": .5, "e2e_s": 1.9, "itl_s": .2, "outcome": "ok",
                 "token_stream_sha256": digest, "tokens": 8} for _ in trace]
        width = 2 if arm == "B" else 8
        schedule = [[0, list(range(i, min(i + width, len(trace))))] for i in range(0, len(trace), width)]
        return {"rows": rows, "texts": ["same"] * len(rows), "span_s": 10., "dispatch": schedule}

    agent._audit(replay, lambda: False)
    assert agent.active == (changed != "B")
    assert agent.history[-1]["event"] == ("withdrawn" if changed == "B" else "audit_inconclusive")
    agent.close()
    assert _new(tmp_path).active == (changed != "B")


@pytest.mark.parametrize("damage", ["missing", "swapped", "duplicate", "changed_metric", "verdict"])
def test_restore_rejudges_even_locally_authenticated_group_evidence(tmp_path, damage):
    agent = _campaign(tmp_path)
    _run(agent)
    assert agent.active
    agent.close()
    path = agent.path
    state = json.loads(path.read_bytes())
    del state["_local_auth"]
    evidence = state["evidence"]
    evidence.pop("sha256")
    receipt = evidence["triplets"]
    if damage == "missing":
        receipt.clear()
    elif damage == "swapped":
        receipt[1]["order"] = ["A", "B", "AA"]
    elif damage == "duplicate":
        receipt[2] = receipt[0]
    elif damage == "changed_metric":
        receipt[1]["b"] *= .9
    else:
        evidence["gain"] = .7
    evidence["sha256"] = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
    learning_store.write(path, learning_store.seal(path, state))
    restored = _new(tmp_path)
    assert not restored.active and restored.evidence is None
    assert "set aside" in restored.reason and list(path.parent.glob(path.name + ".rejected-*"))
    restored.close()
