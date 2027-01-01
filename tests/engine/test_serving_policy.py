"""RSI4: the serving policy, its log, the dreamer's simulation, and the scheduler's use of it.
Model-free: no MLX, no timing claim."""
from __future__ import annotations

import json
import os

import pytest

from ironmule_product.serving_policy import (
    CostModel,
    ServingLog,
    ServingPolicy,
    dream,
    fit,
    load_policy,
    save_policy,
    simulate,
)
from tests.engine.test_product_group_scheduler import (
    _request,
    _service,
    _Session,
    _StreamingTransport,
    _watch,
)

COST = CostModel(prefill_s_per_token=0.002, round_s={1: 0.010, 2: 0.012, 4: 0.016, 8: 0.024})


def test_policy_round_trips_and_a_malformed_file_falls_back_to_serve8(tmp_path):
    assert load_policy(tmp_path) == ServingPolicy()
    save_policy(tmp_path, ServingPolicy(4, False, 150, "dream"), {"records": 9})
    assert load_policy(tmp_path) == ServingPolicy(4, False, 150, "dream")
    (tmp_path / "serving-policy.json").write_text(json.dumps({"max_width": 99, "join": True, "gather_ms": 0,
                                                             "source": "x"}))
    assert load_policy(tmp_path) == ServingPolicy()


def test_joining_cuts_the_late_arrivals_wait_in_the_simulation():
    arrivals = [(0.0, 50, 128), (0.5, 50, 128), (1.0, 50, 128), (1.5, 50, 128)]
    joined = simulate(arrivals, ServingPolicy(8, True, 0), COST)
    queued = simulate(arrivals, ServingPolicy(8, False, 0), COST)
    assert joined["max_ttft_s"] < queued["max_ttft_s"]
    assert joined["requests"] == queued["requests"] == 4


def test_width_one_serves_one_chat_at_a_time():
    arrivals = [(0.0, 10, 10), (0.0, 10, 10)]
    alone = simulate(arrivals, ServingPolicy(1, True, 0), COST)
    # second chat waits for the first's prefill and nine rounds, then its own prefill
    assert abs(alone["max_ttft_s"] - (0.02 + 9 * 0.010 + 0.02)) < 1e-9


def test_fit_reads_prefill_from_lone_requests_and_rounds_per_width():
    records = [{"arrive": 0, "start": 0, "first": 0.1, "end": 1.1, "prompt_tokens": 50, "new_tokens": 101, "width": 1},
               {"arrive": 0, "start": 0, "first": 0.3, "end": 2.3, "prompt_tokens": 50, "new_tokens": 101, "width": 4}]
    cost = fit(records)
    assert abs(cost.prefill_s_per_token - 0.002) < 1e-12
    assert abs(cost.round_s[1] - 0.01) < 1e-12 and abs(cost.round_s[4] - 0.02) < 1e-12


def test_dream_keeps_the_policy_without_enough_log_and_never_picks_a_worse_p95():
    current = ServingPolicy()
    assert dream([], current)[0] == current
    records = []
    for i in range(12):
        t = i * 0.7
        records.append({"arrive": t, "start": t, "first": t + 0.1, "end": t + 1.5, "prompt_tokens": 50,
                        "new_tokens": 128, "width": 1 + i % 4})
    policy, evidence = dream(records, current)
    assert policy.max_width <= 8 or policy == current
    assert evidence["chosen"]["p95_ttft_s"] <= evidence["current"]["p95_ttft_s"]
    assert evidence["chosen"]["tok_s"] >= evidence["current"]["tok_s"]


def test_the_log_skips_bad_lines(tmp_path):
    log = ServingLog(tmp_path)
    log.append({"arrive": 1, "start": 1, "first": 2, "end": 3, "prompt_tokens": 4, "new_tokens": 5, "width": 1})
    with (tmp_path / "serving-log.jsonl").open("a") as stream:
        stream.write("not json\n{\"arrive\": \"x\"}\n")
    assert len(log.read()) == 1


def test_the_log_stays_under_its_cap_and_keeps_the_newest_requests(tmp_path):
    log = ServingLog(tmp_path, max_bytes=2000)
    for i in range(200):
        log.append({"arrive": i, "start": i, "first": i, "end": i, "prompt_tokens": 1, "new_tokens": 1, "width": 1})
    assert (tmp_path / "serving-log.jsonl").stat().st_size <= 2000
    rows = log.read()
    assert rows[-1]["arrive"] == 199 and [r["arrive"] for r in rows] == sorted(r["arrive"] for r in rows)


_REQUEST = {"arrive": 1, "start": 2, "first": 3, "end": 4, "prompt_tokens": 2, "new_tokens": 5, "width": 1}


@pytest.mark.parametrize("kind", ["file", "hardlink", "directory"])
def test_learner_and_manual_policy_ignore_redirected_state(tmp_path, kind):
    from ironmule_product.errors import StateError

    dest, root = tmp_path / "outside", tmp_path / "state"
    dest.mkdir(mode=0o700)
    if kind == "directory":
        root.symlink_to(dest)
    else:
        root.mkdir(mode=0o700)
    log = ServingLog(root)
    private = ServingLog(dest)
    private.append(_REQUEST)
    external = save_policy(dest, ServingPolicy(2, order="sjf", source="manual"))
    originals = [p.read_bytes() for p in (private.path, external)]
    if kind != "directory":
        for path in private.path, external:
            if kind == "hardlink":
                os.link(path, root / path.name)
            else:
                (root / path.name).symlink_to(path)
    log.append({**_REQUEST, "new_tokens": 100})
    assert log.read() == [] and load_policy(root) == ServingPolicy()
    with pytest.raises(StateError):
        save_policy(root, ServingPolicy(3))
    assert [p.read_bytes() for p in (private.path, external)] == originals


def test_private_rotation_ignores_prepared_temporary_names_and_preserves_legacy_rows(tmp_path):
    log = ServingLog(tmp_path, max_bytes=640)
    old = save_policy(tmp_path, ServingPolicy(3))
    log.path.write_text(json.dumps(_REQUEST) + "\n")
    for path in (log.path, old):
        path.chmod(0o644)  # legacy files within the owner's private product root
        path.with_suffix(".tmp").symlink_to(tmp_path / "unrelated")
    assert log.read() == [_REQUEST] and load_policy(tmp_path).max_width == 3
    log.append({**_REQUEST, "new_tokens": 6})
    assert [r["new_tokens"] for r in log.read()] == [5, 6]
    for i in range(7, 37):
        log.append({**_REQUEST, "new_tokens": i})
    save_policy(tmp_path, ServingPolicy(4))
    assert not (tmp_path / "unrelated").exists()
    assert log.read()[-1]["new_tokens"] == 36 and load_policy(tmp_path).max_width == 4
    assert all(p.stat().st_mode & 0o077 == 0 for p in (log.path, old))


def test_torn_and_oversized_log_cannot_consume_the_next_request_or_exceed_the_cap(tmp_path):
    log = ServingLog(tmp_path, max_bytes=400)
    log.append(_REQUEST)
    with log.path.open("ab") as stream:
        stream.write(b'{"arrive":')
    log.append(_REQUEST)
    assert log.read() == [_REQUEST, _REQUEST]
    log.append({**_REQUEST, "data": "x" * 4096})
    assert log.path.stat().st_size <= 400 and log.read()[-1] == _REQUEST
    log.path.write_bytes(b"x" * 8192 + b"\n" + json.dumps(_REQUEST).encode() + b"\n")
    log.append({**_REQUEST, "new_tokens": 7})
    assert log.path.stat().st_size <= 400 and log.read()[-1]["new_tokens"] == 7
    with pytest.raises(ValueError):
        ServingLog(tmp_path, name="../other")


def test_the_scheduler_caps_width_and_turns_joining_off_when_the_policy_says_so():
    backend = _StreamingTransport()
    service = _service(backend)
    service.policy = ServingPolicy(2, True, 0)
    assert service._batch_capacity() == 2  # backend offers 4
    service.policy = ServingPolicy(1, True, 0)
    assert service._batch_capacity() == 1
    service.policy = ServingPolicy(8, False, 0)
    first, waiting = _Session(_request("a"), None), _Session(_request("c"), None)
    service._pending.put(waiting)
    backend.delivered_to = lambda _rid: _watch(service, first)
    service._perform_batch([first])
    assert backend.joined == []  # the newcomer stays queued for the next group
    assert not service._pending.empty()


def test_a_completed_request_is_logged_with_its_group_width(tmp_path):
    backend = _StreamingTransport()
    service = _service(backend)
    service.serving_log = ServingLog(tmp_path)
    first, second = _Session(_request("a"), None), _Session(_request("b"), None)
    first.width = second.width = 2
    backend.delivered_to = lambda _rid: _watch(service, first)
    service._perform_batch([first, second])
    rows = ServingLog(tmp_path).read()
    assert len(rows) == 2 and {r["width"] for r in rows} == {2}
    assert all(r["arrive"] <= r["start"] <= r["first"] <= r["end"] for r in rows)


def test_dream_is_advisory_and_ignores_legacy_file_when_serving(tmp_path, capsys, monkeypatch):
    from ironmule import experience
    from ironmule_product import cli
    from ironmule_product.serving_policy import serving_policy, stored_policy_exists

    monkeypatch.delenv("IRONMULE_EXPERIENCE_DIR", raising=False)
    legacy = ServingPolicy(2, True, 400, "dream")
    path = save_policy(tmp_path, legacy)
    original = path.read_bytes()
    assert load_policy(tmp_path) == legacy
    assert serving_policy(tmp_path) == ServingPolicy()
    assert not stored_policy_exists(tmp_path)
    log = ServingLog(tmp_path)
    for i in range(12):
        t = i * .5
        log.append({"arrive": t, "start": t, "first": t + .1, "end": t + 1,
                    "prompt_tokens": 40, "new_tokens": 10, "width": 1})
    recommended = ServingPolicy(3, False, 50, "dream")
    monkeypatch.setattr("ironmule_product.serving_policy.dream", lambda *args, **kwargs: (recommended, {}))
    args = ["--state-dir", str(tmp_path), "--capacity", "3"]
    assert cli.dream_cmd([*args, "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert not preview["stored"] and preview["proposal_id"] is None
    assert not experience.directory(tmp_path).exists()
    assert cli.dream_cmd(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["stored"] and not result["activation_allowed"]
    memory = experience.Memory(experience.directory(tmp_path))
    row, = memory.entries(kind="serving.dream.proposal")
    assert row["id"] == result["proposal_id"]
    assert row["payload"]["simulation"] and not row["payload"]["activation_allowed"]
    memory.verify()
    assert path.read_bytes() == original
    manual = ServingPolicy(2, False, 50, "manual")
    save_policy(tmp_path, manual)
    assert serving_policy(tmp_path) == manual


def test_dream_deduplicates_effective_widths_and_vetoes_tradeoffs(monkeypatch):
    calls = []

    def predicted(arrivals, policy, cost, capacity):
        calls.append((policy.max_width, policy.join, policy.gather_ms))
        if policy.source == "default":
            return {"tok_s": 100, "p95_ttft_s": 2, "max_ttft_s": 3}
        if policy.gather_ms == 50:
            return {"tok_s": 99, "p95_ttft_s": 1, "max_ttft_s": 2}
        if policy.gather_ms == 150:
            return {"tok_s": 120, "p95_ttft_s": 1, "max_ttft_s": 4}
        return {"tok_s": 120, "p95_ttft_s": 3, "max_ttft_s": 3}

    monkeypatch.setattr("ironmule_product.serving_policy.simulate", predicted)
    records = [{"arrive": i, "start": i, "first": i + .1, "end": i + 1,
                "prompt_tokens": 40, "new_tokens": 10, "width": 1} for i in range(8)]
    current = ServingPolicy()
    policy, evidence = dream(records, current, capacity=3)
    assert policy == current
    assert evidence["reason"] == "no simulated improvement"
    assert len(set(calls[1:])) == len(calls[1:]) == evidence["candidates"] == 17
    assert {width for width, *_ in calls[1:]} == {1, 2, 3}


def test_log_rejects_nonfinite_times_and_invalid_utf8_before_dream(tmp_path):
    log = ServingLog(tmp_path)
    row = {"arrive": 1, "start": 2, "first": 3, "end": 4, "prompt_tokens": 2, "new_tokens": 2, "width": 2}
    for defect in ({"arrive": float("nan")}, {"first": 5}, {"new_tokens": True}, {"width": 0}):
        log.append({**row, **defect})
    with log.path.open("ab") as stream:
        stream.write(b"null\n[]\n\xff\n")
    log.append(row)
    assert log.read() == [row]


def test_simulation_does_not_decode_an_already_completed_single_token():
    stats = simulate([(0., 10, 1)], ServingPolicy(1), COST)
    assert stats["tok_s"] == 50 and stats["max_ttft_s"] == .02
