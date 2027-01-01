"""Live monitor projection, privacy, and HTTP transport checks."""
import http.client
import json
import queue
import threading
from collections import deque
from contextlib import closing
from types import SimpleNamespace

import pytest

from ironmule_product.http_server import create_server
from ironmule_product.live_view import benchmark, progress_path, runtime
from ironmule_product.service import ProductService, _Session


def test_benchmark_progress_contains_metrics_without_raw_evidence(tmp_path):
    path = tmp_path / "progress.json"
    assert benchmark(path)["status"] == "idle"
    row = {"engine": "llama_cpp", "repeat": 0, "concurrency": 4, "tokens_per_second": 7.25, "ttft_median_ms": 54}
    report = {"schema": "ironmule.compare.v1", "status": "running", "stage": "quality",
              "model": "/private/model.gguf", "device": "GPU-1", "current": {"engine": "llama_cpp"},
              "updated_at": "2026-11-18T12:30:00Z",
              "arms": [{"identity": {"device": "GPU-1", "device_name": "GPU name", "args": ["private"]}}],
              "runs": [row | {"quality": {"passed": 4, "total": 5, "answers": {"private": False}}},
                       row | {"quality": None, "prompt": "private"}],
              "verdict": {"status": "pending", "reasons": ["private"]}, "error": "private"}
    path.write_text(json.dumps(report))
    data = benchmark(path)
    assert data["model"] == "model.gguf" and data["device"] == "GPU name"
    assert data["status"] == "running" and data["updated_at"] == "2026-11-18T12:30:00+00:00"
    assert data["run_count"] == 2 and data["runs"][-1]["quality"] is None
    assert data["runs"][0]["ttft_p95_ms"] is None
    assert data["runs"][0]["quality"] == {"passed": 4, "total": 5}
    assert data["runs"][0]["tokens_per_second"] == 7.25
    assert "private" not in json.dumps(data)
    report.update(status="error", error_code="launch_failed", updated_at="private",
                  verdict={"status": "incomplete", "reasons": ["failed_arm", "private"]},
                  failures=[{"engine": "vllm", "stage": "starting", "error": "private"}],
                  learning={"status": "retained_incumbent", "holdout": ["private"]})
    path.write_text(json.dumps(report))
    assert benchmark(path)["reasons"] == ["failed_arm"]
    assert benchmark(path)["failed_engine"] == "vllm" and benchmark(path)["failed_stage"] == "starting"
    assert benchmark(path)["learning"] == "retained_incumbent"
    assert "private" not in json.dumps(benchmark(path))
    assert benchmark(path)["error_code"] == "launch_failed"
    assert benchmark(path)["updated_at"] is None


def test_tpot_projects_only_aggregate_latency_and_coverage_for_known_protocol(tmp_path):
    from ironmule_product import compare

    path = tmp_path / "progress.json"
    samples = [{"visible_span_ms": span, "visible_ttft_ms": 5, "tokens": n, "prompt_tokens": 3,
                "finish_reason": "stop"} for span, n in [(20, 3), (60, 4), (None, 1)]]
    metrics = compare.performance_metrics(samples, 1, visible_only=True)
    row = {"engine": "ironmule", **metrics}
    report = {"schema": "ironmule.compare.v1", "status": "running", "runs": [
        row, {**row, "tpot_censored_requests": 3}, {**row, "tpot_median_ms": 25},
        {**row, "tpot_p95_ms": None}, {**row, "tpot_censored_requests": True}]}
    path.write_text(json.dumps(report))
    assert "tpot" not in json.dumps(benchmark(path))
    report["protocol"] = {"tpot_definition": compare.TPOT_DEFINITION, "repeats": 3}
    path.write_text(json.dumps(report))
    view = benchmark(path)
    assert view["tpot_definition"] == compare.TPOT_DEFINITION
    assert "paired_loads" not in view
    first, all_missing, *invalid = view["runs"]
    assert first["tpot_median_ms"] == 15 and first["tpot_p95_ms"] == 20
    assert first["tpot_observed_requests"] == 2 and first["requests"] == 3
    assert all_missing["tpot_observed_requests"] == 0
    assert all("tpot_median_ms" not in r and "tpot_p95_ms" not in r for r in [all_missing, *invalid])
    assert all(k not in json.dumps(view) for k in ("visible_span_ms", "tpot_ms", "generation"))


def test_monitor_reports_only_completed_paired_loads_and_verified_ratios(tmp_path):
    from ironmule_product.compare import GAP_DEFINITION, TPOT_DEFINITION

    path = tmp_path / "record"
    load = {"status": "does_not_qualify", "paired_cells": 3, "strict_reasons": ["median_tpot_not_lower"],
            "ratios": {"throughput_ratio": {"median": 0.9}, "tpot_median_ratio": {"median": 1.2},
                       "first_gap_p95_ratio": {"median": 0.7}, "max_gap_p95_ratio": {"median": 1.3},
                       "tpot_p95_ratio": {"median": 1.4}, "private": {"median": 7}}}
    loads = {"by_concurrency": {"1": load, "2": {**load, "status": "incomplete"}, "4": {**load, "paired_cells": 1},
                                "8": {**load, "strict_reasons": ["tpot_unverified", "gaps_unverified"]}}}
    report = {"schema": "ironmule.compare.v1", "status": "complete",
              "protocol": {"tpot_definition": TPOT_DEFINITION, "repeats": 3},
              "verdict": {"by_opponent": {"vllm": loads, "private": loads}}}
    path.write_text(json.dumps(report))
    assert benchmark(path)["paired_loads"] == [
        {"opponent": "vllm", "concurrency": 1, "throughput_ratio": 0.9,
         "tpot_median_ratio": 1.2, "tpot_p95_ratio": 1.4},
        {"opponent": "vllm", "concurrency": 8, "throughput_ratio": 0.9}]
    report["protocol"]["gap_definition"] = GAP_DEFINITION
    report["runs"] = [{"engine": "ironmule", "gaps": ["private"]}]
    path.write_text(json.dumps(report))
    view = benchmark(path)
    verified, missing = view["paired_loads"]
    assert verified["first_gap_p95_ratio"] == 0.7 and verified["max_gap_p95_ratio"] == 1.3
    assert "gap" not in json.dumps(missing) and "private" not in json.dumps(view)
    report["protocol"]["gap_definition"] = "per_token"
    path.write_text(json.dumps(report))
    assert "gap" not in json.dumps(benchmark(path)["paired_loads"])
    report["status"] = "timeout"
    path.write_text(json.dumps(report))
    assert "paired_loads" not in benchmark(path)


@pytest.mark.parametrize("value", [b'{', b'{"schema": "other"}', b'0' * ((4 << 20) + 1)])
def test_unreadable_report_has_no_live_claim(tmp_path, value):
    path = tmp_path / "progress.json"
    path.write_bytes(value)
    assert benchmark(path) == {"status": "unavailable", "runs": [], "run_count": 0}


def test_provider_setup_is_projected_without_operator_logs(tmp_path):
    path = tmp_path / "progress"
    base = {"schema": "ironmule.compare.v1", "status": "running", "stage": "preflight",
            "current": {"phase": "fetch_qwen3_32b", "error": "private"},
            "operator": {"provider": "Runpod", "last_remote_event": "container_boot",
                         "last_remote_event_at": "2026-11-18T12:30:00Z", "run_name": "private"},
            "runs": []}
    path.write_text(json.dumps(base))
    data = benchmark(path)
    assert data["provider"] == {"name": "Runpod", "phase": "Downloading Qwen3-32B",
                                "event": "Starting container", "updated_at": "2026-11-18T12:30:00+00:00"}
    assert "private" not in json.dumps(data)
    base["current"]["phase"] = base["operator"]["last_remote_event"] = "private"
    path.write_text(json.dumps(base))
    assert benchmark(path)["provider"]["phase"] is None
    assert benchmark(path)["provider"]["event"] is None


def test_width_recovery_view_excludes_free_form_checkpoint_and_error_fields():
    health = {"ready": True, "ggml": {"agent": {"serving": "w8-fa", "requests": 70, "config_path": "private",
              "persistence": "traffic_only", "save_error": True, "context": "recovering",
              "recovery": {"serving": "w8-fa", "since": 68, "reason": "private"},
              "last_decisions": [{"action": "rebuild_failed", "at": 3, "to": "private",
                                  "attempted": "w16", "fallback": "w8-fa"}]}}}
    service = SimpleNamespace(health=lambda: health)
    sample = runtime(service)
    assert "private" not in json.dumps(sample)
    assert sample["width_agent"] == {"context": "recovering", "persistence": "traffic_only",
                                     "save_error": True, "requests": 70}
    assert sample["decisions"] == [{"at": 3., "action": "rebuild_failed", "to": "w8-fa"}]
    health["ggml"]["agent"].update(context="private", serving="private", persistence="private",
                                   last_decisions=[1], requests=True)
    assert "private" not in json.dumps(runtime(service))


@pytest.mark.parametrize("raw", ["private worker log", {"path": "local"}])
def test_width_selection_never_forwards_unknown_diagnostics(raw):
    health = {"ready": True, "ggml": {"width_selection": raw}}
    assert runtime(SimpleNamespace(health=lambda: health))["width_selection"] is None


@pytest.mark.parametrize("slots,policy,expected", [(3, 32, 3), (16, 2, 2), (1, 8, 1)])
def test_monitor_distinguishes_the_scheduler_limit_from_an_actual_group_capacity(slots, policy, expected):
    health = {"ready": True, "schedule": {"max_width": policy}}
    worker = SimpleNamespace(health=lambda: health, backend=SimpleNamespace(batch_capacity=slots),
                             policy=SimpleNamespace(max_width=policy))
    worker._batch_capacity = lambda: ProductService._batch_capacity(worker)
    sample = runtime(worker)
    assert sample["schedule_width"] == policy and sample["group_capacity"] == expected
    health["ready"] = False
    assert runtime(worker)["group_capacity"] is None
    health["ready"] = True
    pool = SimpleNamespace(health=lambda: health, shards=[worker, worker])
    assert runtime(pool)["group_capacity"] is None
    for bad in [True, 0, "private", 33]:
        worker._batch_capacity = lambda: bad
        assert runtime(worker)["group_capacity"] is None


def test_runtime_projects_status_recent_requests_and_width_decisions():
    health = {"ready": True, "active_requests": 0, "queued_requests": 0, "completed_requests": 33,
              "ggml": {"gate": {"passes": True}, "agent": {"serving": "w4", "last_decisions": [
                  {"action": "switch", "to": "w4", "at": 15., "trace": "private"},
                  {"action": "private"}]}},
              "loaded_model": "model", "execution": "numeric@ggml", "device": "cpu"}
    make_samples = lambda start: [{"at": i, "completion_tokens": 2, "tokens_per_second": 3., "ttft_ms": 4,
                                    "request_id": "private"} for i in range(start, start + 32)]
    service = SimpleNamespace(health=lambda: health, shards=[SimpleNamespace(live_samples=lambda: make_samples(32)),
                                                             SimpleNamespace(live_samples=lambda: make_samples(0))])
    data = runtime(service)
    assert data["status"] == "idle" and data["completed"] == 33
    assert data["window"] is None  # legacy wall times alone cannot establish overlap
    assert [s["at"] for s in data["samples"]] == list(range(32, 64))
    assert data["config"] == "w4" and data["gate"] is True
    assert data["decisions"] == [{"action": "switch", "at": 15., "to": "w4"}]
    assert "private" not in json.dumps(data)
    health["queued_requests"] = 1
    assert runtime(service)["status"] == "running"
    health["ready"] = False
    assert runtime(service)["status"] == "not_ready"
    assert runtime(None)["status"] == "detached"


def test_live_placement_shows_routes_and_idle_progress_without_host_identifiers():
    health = {"placement": {"phase": "measuring", "method": "shortest_queue", "probing": True, "interruptions": 1,
                            "paired_trials": 3, "target_trials": 40, "remaining_idle_seconds": 51.7,
                            "trace": "/private/state/trace.json", "error": "private",
                            "last_decision": {"worker": "private-accelerator", "reason": "preferred_worker_full"}},
              "devices": [{"placement_target": "cpu", "device": "cpu"},
                          {"placement_target": "private-accelerator", "device": "gpu"}]}
    service = SimpleNamespace(health=lambda: health)
    data = runtime(service)
    assert data["placement"] == {"phase": "measuring", "method": "shortest_queue", "probing": True,
                                 "interruptions": 1, "paired_trials": 3, "target_trials": 40,
                                 "remaining_idle_seconds": 51.7, "last_worker": "GPU 2",
                                 "last_reason": "preferred_worker_full"}
    assert "private" not in json.dumps(data)
    health["placement"]["phase"] = "private"
    assert runtime(service)["placement"] is None


def test_scheduler_retirement_records_only_successful_delivery():
    service = object.__new__(ProductService)
    service._lock, service._pending = threading.RLock(), queue.Queue()
    service._active, service._sessions, service._live_samples = set(), {}, deque(maxlen=32)
    def check_terminal_record(event, **fields):
        assert event == "end"
        assert fields["id"] not in service._active and fields["id"] not in service._sessions
        assert service._pending.unfinished_tasks == 0

    service.note = check_terminal_record
    service._hardware_probes = 1
    for outcome, count in [("ok", 3)] * 33 + [("cancelled", 2), ("failed", 1), ("ok", 0), ("ok", 99)]:
        item = _Session(SimpleNamespace(request_id="private", hardware_probe=count == 99), None)
        item.submitted_ns, item.first_ns, item.end_ns = 0, 250_000_000, 2_000_000_000
        item.dispatched_ns, item.prompt_tokens = 100_000_000, 36
        item.outcome, item.tokens = outcome, count
        service._active.add(item.request.request_id)
        service._sessions[item.request.request_id] = item
        service._pending.put(item)
        service._retire(service._pending.get_nowait())
    samples = service.live_samples()
    assert len(samples) == 32 and service._pending.unfinished_tasks == service._hardware_probes == 0
    assert all(set(s) == {"at", "completion_tokens", "tokens_per_second", "ttft_ms", "prompt_tokens",
                          "queue_ms", "dispatch_to_first_ms", "first_to_end_ms"} for s in samples)
    assert all((s["prompt_tokens"], s["queue_ms"], s["dispatch_to_first_ms"], s["first_to_end_ms"]) ==
               (36, 100, 150, 1750) for s in samples)
    assert all(s["tokens_per_second"] == 1.5 and s["ttft_ms"] == 250 and s["completion_tokens"] == 3 for s in samples)
    samples[-1]["ttft_ms"] = 0
    assert service.live_samples()[-1]["ttft_ms"] == 250
    service.health = lambda: {"ready": True}
    window = runtime(service)["window"]
    assert window["requests"] == window["peak_outstanding"] == 32
    assert window["active_tokens_per_second"] == 48


def _completion(begin, end, tokens, first, queue):
    # Monotonic milliseconds, with a wall clock that goes backwards.
    clock = 8_100_000_000_000_000
    return {"at": 50000 - end, "completion_tokens": tokens, "tokens_per_second": tokens * 1000 / (end - begin),
            "_span_ns": (clock + begin * 10**6, clock + end * 10**6), "request_id": "private",
            "queue_ms": queue, "ttft_ms": first, "dispatch_to_first_ms": first - queue,
            "first_to_end_ms": end - begin - first}


def _monitor(*workers):
    return runtime(SimpleNamespace(health=lambda: {"ready": True},
                                   shards=[SimpleNamespace(_recent_completions=lambda rows=w: rows) for w in workers]))


def test_window_merges_nested_adjacent_and_overlapping_requests_across_workers():
    a = [_completion(0, 5000, 20, 3000, 1000), _completion(8000, 9000, 4, 300, 0)]
    b = [_completion(2000, 3000, 5, 300, 125), _completion(4000, 8000, 7, 1500, 1250),
         _completion(12000, 13000, 4, 500, 5)]
    data = _monitor(a, b)
    assert [row["completion_tokens"] for row in data["samples"]] == [5, 20, 7, 4, 4]
    assert data["window"] == {"requests": 5, "completion_tokens": 40, "peak_outstanding": 2,
                              "active_ms": 10000, "elapsed_ms": 13000, "active_tokens_per_second": 4,
                              "elapsed_tokens_per_second": 40 / 13, "ttft_median_ms": 500, "ttft_p95_ms": 3000,
                              "mean_ms": {"queue": 476, "dispatch_to_first": 644, "first_to_end": 1280}}
    assert not any(key in json.dumps(data) for key in ("private", "span_ns", "8100000000000000"))
    assert _monitor(b, a) == data


def test_window_selects_last_32_by_completion_and_uses_nearest_rank_p95():
    rows = [_completion(n * 100, n * 100 + 100, n, n, 0) for n in range(1, 65)]
    window = _monitor(rows[::2], rows[1::2])["window"]
    assert window["requests"] == 32 and window["completion_tokens"] == sum(range(33, 65))
    assert window["ttft_median_ms"] == 48.5 and window["ttft_p95_ms"] == 63
    assert window["active_ms"] == window["elapsed_ms"] == 3200 and window["peak_outstanding"] == 1


@pytest.mark.parametrize("bad", [{"_span_ns": None}, {"_span_ns": (4, 4)}, {"_span_ns": (6, 5)},
                                 {"_span_ns": (False, 100000000)}, {"completion_tokens": True},
                                 {"ttft_ms": None}, {"queue_ms": float("inf")}, {"queue_ms": 10**400},
                                 {"first_to_end_ms": -1},
                                 {"dispatch_to_first_ms": 41}, {"first_to_end_ms": 51}])
def test_partial_or_inconsistent_measurements_never_become_a_more_favourable_subset(bad):
    sample = _completion(0, 100, 2, 50, 10)
    data = _monitor([sample, sample | bad])
    assert len(data["samples"]) == 2 and data["window"] is None
    json.dumps(data, allow_nan=False)


def test_live_learner_only_exposes_known_states_and_bounded_counters():
    state = {"mode": "active", "strategy": "canary", "candidate": "qualifying", "transitions": 44,
             "dream": "waiting for new experience", "triplets": 3, "triplets_needed": 8, "withdrawals": 0}
    learner = SimpleNamespace(monitor_progress=lambda: state | {"error": "private", "promotions": True,
                                                                 "dream_steps_hour": -1})
    service = SimpleNamespace(health=lambda: {"ready": True}, learning=learner)
    assert runtime(service)["learning"] == state
    state.update(started_from="restored", save_error=True, journal_error=False, review_error=True,
                 waiting_for_observation=True)
    assert runtime(service)["learning"] == state
    state.update(started_from="private", save_error="private", journal_error=1, review_error="private",
                 waiting_for_observation="private")
    state.update(strategy="private", candidate="private", dream="private", transitions=2**53)
    assert "private" not in json.dumps(runtime(service))
    assert "transitions" not in runtime(service)["learning"]
    assert not ({"journal_error", "review_error", "save_error"} & runtime(service)["learning"].keys())
    state["mode"] = "unavailable"
    state.update(blocker="private", reason="private", save_error=True)
    assert runtime(service)["learning"] == {"mode": "unavailable"}
    state.update(blocker="library_missing")
    assert runtime(service)["learning"] == {"mode": "unavailable", "blocker": "library_missing"}
    state["mode"] = "private"
    assert runtime(service)["learning"] is None


def test_progress_file_precedence(tmp_path, monkeypatch):
    service = SimpleNamespace(store=SimpleNamespace(root=tmp_path))
    monkeypatch.delenv("IRONMULE_BENCH_PROGRESS", raising=False)
    assert progress_path(service) == tmp_path / "benchmark-progress.json"
    monkeypatch.setenv("IRONMULE_BENCH_PROGRESS", str(tmp_path / "env"))
    assert progress_path(service) == tmp_path / "env"
    assert progress_path(service, tmp_path / "override") == tmp_path / "override"


def test_standalone_exposes_only_authenticated_data_and_static_page(tmp_path):
    path = tmp_path / "report"
    with create_server(None, port=0, api_key="test-key", progress=path) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def get(method, route, auth=False):
            with closing(http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)) as conn:
                headers = {"Authorization": "Bearer test-key"} if auth else {}
                conn.request(method, route, headers=headers)
                response = conn.getresponse()
                return response, response.read()

        try:
            for route in ("/", "/live"):
                response, html = get("GET", route)
                assert response.status == 200 and b"Live monitor" in html
                assert "connect-src 'self'" in response.getheader("Content-Security-Policy")
            assert get("GET", "/v1/ironmule/live")[0].status == 401
            response, raw = get("GET", "/v1/ironmule/live", True)
            assert response.status == 200
            assert json.loads(raw)["runtime"]["status"] == "detached"
            assert get("GET", "/v1/models", True)[0].status == 404
            assert get("POST", "/v1/ironmule/learning", True)[0].status == 404
        finally:
            server.shutdown()
            thread.join(timeout=2)


def test_runtime_reports_local_admission_trial_without_request_content():
    learning = {'enabled': True, 'status': 'retained_incumbent', 'observations': 11, 'rules': 0,
                'remaining_cooldown_s': 19, 'binding': '/private/device',
                'last': {'status': 'retained_incumbent', 'incumbent_budget': 256, 'candidate_budget': 128,
                         'reasons': ['throughput_margin', 'private'], 'reason': '/private/path',
                         'selection': {'focus': 'admission', 'concurrency': 8, 'samples': 3, 'max_tokens': 16,
                                       'prompt_lengths': [1234], 'model_id': 'private'}}}
    health = {'ready': True, 'ggml': {'admission_learning': learning}}
    service = SimpleNamespace(health=lambda: health)
    result = runtime(service)['admission_learning']
    assert result == {'enabled': True, 'status': 'retained_incumbent', 'observations': 11, 'rules': 0,
        'remaining_cooldown_s': 19, 'last': {'status': 'retained_incumbent', 'incumbent_budget': 256,
         'candidate_budget': 128, 'reasons': ['throughput_margin'], 'selection': {'concurrency': 8, 'samples': 3, 'max_tokens': 16}}}
    assert 'private' not in json.dumps(result)
    learning.update(status='private', rules=-1, observations=float('nan'), last=[])
    assert runtime(service)['admission_learning'] == {'enabled': True, 'status': None, 'remaining_cooldown_s': 19}
    del health['ggml']['admission_learning']
    assert runtime(service)['admission_learning'] is None
