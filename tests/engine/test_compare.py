"""Regression coverage for controlled three-engine comparisons and fail-closed reports."""
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import ironmule_cli
from ironmule_product import compare, compare_servers, compare_tokenizer


def test_large_stream_report_round_trips_within_live_reader_limit(tmp_path):
    from ironmule_product import live_view, state

    sample = dict(tokens=2048, finish_reason="length", prompt_tokens=2000, visible_span_ms=4392.123456789124,
                  visible_ttft_ms=333.234897648342, first_gap_ms=238.4858571847585, max_gap_ms=918.2940395849583)
    stats = compare.performance_metrics([sample] * 128, 100, visible_only=True)
    runs = [dict(engine=engine, repeat=i, concurrency=w, **stats)
            for engine in compare.ENGINES for i in range(9) for w in range(1, 9)]
    report = {"schema": "ironmule.compare.v1", "status": "complete", "stage": "finished", "runs": runs,
              "protocol": {"repeats": 9, "tpot_definition": compare.TPOT_DEFINITION}}
    target = tmp_path / "progress.json"
    with pytest.raises(state.StateError, match="too large"):
        state._atomic_write(target, report)
    compare._write_report(target, report)
    assert 2 << 20 < target.stat().st_size <= 4 << 20
    assert json.loads(target.read_text()) == report
    assert len(live_view.benchmark(target)["runs"]) == 80  # latest runs shown by the monitor
    with pytest.raises(state.StateError, match="too large"):
        compare._write_report(target, {"runs": runs * 2})
    assert json.loads(target.read_text()) == report


def test_stream_measures_visible_token_and_requires_done_and_completion_usage():
    from time import monotonic

    requests = []
    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            self.send_response(200)
            self.end_headers()
            for chunk in ({"choices": [{"delta": {"role": "assistant"}}]},
                          {"choices": [{"delta": {"content": " "}}]},
                          {"choices": [{"delta": {"reasoning_content": "thinking"}}]},
                          {"choices": [{"delta": {"content": "Rome"}}]},
                          {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                          {"choices": [], "usage": {"prompt_tokens": 6, "completion_tokens": 1}}):
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            if body["messages"][0]["content"] != "cut":
                self.wfile.write(b"data: [DONE]\n\n")

    http = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = {"base_url": f"http://127.0.0.1:{http.server_port}", "model_id": "sample"}
        visible = []
        history = [{"role": "user", "content": "city"}, {"role": "assistant", "content": "LOOKUP"},
                   {"role": "user", "content": "Tool result: Rome"}]
        out = compare.stream("vllm", endpoint, history, 10, monotonic() + 1,
                             on_first_visible=lambda: visible.append(True))
        assert out["text"] == " Rome" and out["tokens"] == 1 and out["visible_ttft_ms"] >= out["ttft_ms"] > 0
        assert out["visible_span_ms"] is None
        assert visible == [True] and requests[-1]["messages"] == history
        assert requests[-1]["chat_template_kwargs"] == {"enable_thinking": False}
        with pytest.raises(RuntimeError, match="without"):
            compare.stream("ironmule", endpoint, "cut", 10, monotonic() + 1)
        assert "stream_options" not in requests[-1]
    finally:
        http.shutdown()
        http.server_close()
        thread.join()


@pytest.mark.parametrize(("tokens", "suffix", "reasoning", "expected"), [
    (5, "world", "", 125), (1, "world", "", None), (5, "", "", None), (5, "world", "hidden", None)])
def test_stream_tpot_uses_visible_receipt_times_and_server_counts(monkeypatch, tokens, suffix, reasoning, expected):
    clock = 0.0
    events = iter([
        (.125, {"choices": [{"delta": {"content": " "}}]}),
        (.250, {"choices": [{"delta": {"reasoning_content": reasoning}}]}),
        (.375, {"choices": [{"delta": {"content": "Hello"}}]}),
        (.4375, {"choices": [{"delta": {"content": " "}}]}),
        (.500, {"choices": [{"delta": {"content": suffix}}]}),
        (.875, {"choices": [{"delta": {"content": suffix}}]}),
        (1.5, {"choices": [{"delta": {"content": "\n"}}]}),
        (2, {"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        (4, {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": tokens}}),
        (9, None)])

    def readline(limit):
        nonlocal clock
        clock, event = next(events)
        return b"data: " + (json.dumps(event).encode() if event else b"[DONE]")

    response = SimpleNamespace(status=200, readline=readline)
    conn = SimpleNamespace(connect=lambda: None, close=lambda: None, request=lambda *args: None,
                           sock=SimpleNamespace(settimeout=lambda _: None), getresponse=lambda: response)
    monkeypatch.setattr(compare, "time", SimpleNamespace(perf_counter=lambda: clock, monotonic=lambda: clock))
    monkeypatch.setattr(compare.http.client, "HTTPConnection", lambda *args, **kwargs: conn)
    row = compare.stream("ironmule", {"base_url": "http://localhost", "model_id": "test"}, "hello", 8, 10)
    assert clock == 9 and row["visible_ttft_ms"] == 375
    metrics = compare.performance_metrics([row], clock, visible_only=True)
    assert metrics["tpot_median_ms"] == metrics["tpot_p95_ms"] == expected
    assert metrics["tpot_censored_requests"] == int(expected is None)
    assert metrics["first_gap_p95_ms"] == (125 if expected else None)
    assert metrics["max_gap_p95_ms"] == (375 if expected else None)
    assert metrics["gaps_censored_requests"] == int(expected is None)
    assert compare._complete_gaps(metrics) == (expected is not None)


def test_visible_gaps_have_one_vote_per_request_and_reject_invalid_coverage():
    data = {"first_gap_ms": list(range(1, 21)), "max_gap_ms": list(range(20, 40)),
            "visible_span_ms": [60] * 20, "generation": [[6, "length"]] * 20}
    data.update(compare._gap_metrics(data["first_gap_ms"], data["max_gap_ms"], data["visible_span_ms"]))
    assert compare._complete_gaps(data)
    assert data["first_gap_p95_ms"] == 19 and data["max_gap_p95_ms"] == 38
    for bad in ([], [1], None, [0] * 20, [float("nan")] * 20, [61] * 20, [True] * 20):
        assert not compare._complete_gaps({**data, "max_gap_ms": bad})
    assert not compare._complete_gaps({**data, "first_gap_p95_ms": 1})
    assert not compare._complete_gaps({**data, "first_gap_ms": [None, *range(2, 21)]})


def test_tpot_uses_one_sample_per_request_and_counts_censored_requests():
    rows = [{"visible_span_ms": span, "visible_ttft_ms": 5, "tokens": n, "prompt_tokens": 3, "finish_reason": "stop"}
            for span, n in [(20, 2), (60, 7), (150, 6), (None, 4), (None, 1)]]
    metrics = compare.performance_metrics(rows, 1, visible_only=True)
    assert metrics["tpot_ms"] == [20, 10, 30, None, None]
    assert metrics["tpot_median_ms"] == 20 and metrics["tpot_p95_ms"] == 30
    assert metrics["tpot_censored_requests"] == 2 and not compare._complete_tpot(metrics)


@pytest.mark.parametrize("stress,questions", [(False, 18), (True, 36)])
def test_controlled_cli_rotates_arms_and_keeps_real_partial_evidence(tmp_path, monkeypatch, capsys, stress, questions):
    calls = []
    artifact = {"gguf_sha256": "a"*64, "tokenizer_sha256": "b"*64}
    def prepare(args):
        vars(args).update(artifact)
        return artifact

    @contextmanager
    def server(engine, args, repeat, deadline):
        record = {**artifact, "version": "fixture", "device": "cpu:fixture", "baseline_stock": True, "placement_verified": True, "autonomous": engine == "ironmule"}
        calls.append((repeat, engine))
        yield record

    def preflight(engine, server, args, messages, deadline):
        return {"verified": True, "digest": "1"*64, "prompt_tokens": [10]*len(messages)}

    def batch(engine, server, prompts, width, limit, deadline):
        # The fixture returns equal correct answers, but the reference at width two is faster.
        refs = {q.prompt: q.expected for rep in range(3) for q in compare._holdout(123 + 1009 * rep + width, stress)}
        return [{"text": refs.get(prompt, "description"), "tokens": 2, "finish_reason": "length", "prompt_tokens": 10,
                 "ttft_ms": 1.0, "visible_ttft_ms": 5.0, "visible_span_ms": 8.0}
                for prompt in prompts], (2 if width == 2 and engine == "ironmule" else 1)

    monkeypatch.setattr(compare_servers, "prepare_artifacts", prepare)
    monkeypatch.setattr(compare_servers, "open_server", server)
    monkeypatch.setattr(compare_servers, "refresh_identity", lambda *args: None)
    monkeypatch.setattr(compare_tokenizer, "preflight", preflight)
    monkeypatch.setattr(compare, "batch", batch)
    monkeypatch.setattr(compare, "stream", lambda *args: {"prompt_tokens": 10})
    report_file = tmp_path / "progress.json"
    argv = ["compare", "--gguf", "sample.gguf", "--tokenizer", ".", "--vllm", "vllm", "--llama-server", "llama",
            "--seed", "123", "--concurrency", "1,2", "--repeats", "3", "--output", str(report_file)]
    if stress:
        argv.append("--stress")
    assert ironmule_cli.main(argv) == 0
    report = json.loads(report_file.read_text())
    assert [e for rep, e in calls if rep == 2] == ["vllm", "ironmule", "llama_cpp"]
    assert report["status"] == "complete" and len(report["runs"]) == 18
    assert report["protocol"]["id"] == ("chat-gguf-stress-v1" if stress else "chat-gguf-v1")
    assert report["verdict"]["status"] == "does_not_qualify"
    assert "throughput_margin" in report["verdict"]["reasons"]
    assert "vllm clients=2 pairs=3 does_not_qualify tok/s=0.500x" in capsys.readouterr().out
    assert report["protocol"]["ttft_definition"] == "first_non_whitespace_content"
    assert report["protocol"]["tpot_definition"] == compare.TPOT_DEFINITION
    assert report["protocol"]["gap_definition"] == compare.GAP_DEFINITION
    assert all(r["ttft_p95_ms"] == r["ttft_median_ms"] == 5 for r in report["runs"])
    load = report["verdict"]["by_opponent"]["vllm"]["by_concurrency"]["2"]
    assert load["paired_cells"] == 3 and load["correct_reference_answers"] == 3 * questions
    assert load["ratios"]["throughput_ratio"] == {"min": .5, "median": .5, "max": .5}
    assert not load["faster_on_all_metrics"]
    assert "p95_first_token_not_lower" in load["strict_reasons"]
    assert "p95_tpot_not_lower" in load["strict_reasons"]
    assert load["ratios"]["tpot_median_ratio"] == {"min": 1, "median": 1, "max": 1}
    for field, value in (("ttft_median_ms", 6), ("requests_per_second", 9),
                         ("wall_s", None), ("completion_tokens", 0), ("generation", [[2, "error"]] * 8)):
        row = dict(report["runs"][0], **{field: value})
        assert not compare._valid_measurement(row, report["protocol"])
    assert all(r["quality"]["passed"] == questions for r in report["runs"])
    # A server accepting the same weight file can still tokenize the actual request differently.
    def mismatch(engine, server, args, messages, deadline):
        row = preflight(engine, server, args, messages, deadline)
        if engine == "llama_cpp":
            row["digest"] = "2"*64
        return row
    monkeypatch.setattr(compare_tokenizer, "preflight", mismatch)
    assert ironmule_cli.main(argv) == 0
    partial = json.loads(report_file.read_text())
    assert partial["verdict"]["status"] == "incomplete"
    assert "prompt_ids_unmatched" in partial["verdict"]["reasons"]
    assert len(partial["runs"]) == 18

    @contextmanager
    def broken(engine, args, repeat, deadline):
        if engine == "llama_cpp":
            raise compare_servers.StartupError("/private/log", "model_loading", "gpu_out_of_memory", exit_code=1)
        with server(engine, args, repeat, deadline) as info:
            yield info
    monkeypatch.setattr(compare_servers, "open_server", broken)
    assert ironmule_cli.main(argv) == 1
    partial = json.loads(report_file.read_text())
    assert partial["error_code"] == "launch_failed" and len(partial["failures"]) == 3
    assert partial["failures"][0]["startup_reason"] == "gpu_out_of_memory"
    assert partial["failures"][0]["exit_code"] == 1 and "/private/log" not in str(partial["failures"])
    assert {r["engine"] for r in partial["runs"]} == {"ironmule", "vllm"}
    assert len(partial["runs"]) == 12
    assert partial["verdict"]["by_opponent"]["llama_cpp"]["status"] == "incomplete"
    assert partial["verdict"]["by_opponent"]["vllm"]["status"] == "does_not_qualify"
    empty = partial["verdict"]["by_opponent"]["llama_cpp"]["by_concurrency"]["1"]
    assert empty["paired_cells"] == 0 and not empty["ratios"] and not empty["faster_on_all_metrics"]
    assert ironmule_cli.main([*argv, "--stop-on-failure"]) == 1
    stopped = json.loads(report_file.read_text())
    assert len(stopped["failures"]) == 1 and stopped["verdict"]["status"] == "incomplete"
    assert stopped["error_code"] == "launch_failed" and stopped["stage"] == "starting"
    assert stopped["failures"][0]["startup_reason"] == "gpu_out_of_memory" and "/private/log" not in str(stopped)
    assert [(r["engine"], r["repeat"]) for r in stopped["runs"]] == [("ironmule", 0)] * 2

    with pytest.raises(compare.Unverified, match="expected"):
        compare.check_usage(["same prompt"], [{"prompt_tokens": 8}], {"same prompt": 7})


def _paired_report():
    protocol = {"engines": list(compare.ENGINES), "repeats": 3, "concurrency": [1, 4]}
    cases = {"1:facts-0": True, "1:arithmetic-0": True, "1:extraction-0": True}
    runs = []
    for engine in compare.ENGINES:
        for rep in range(3):
            for width in protocol["concurrency"]:
                runs.append({"engine": engine, "repeat": rep, "concurrency": width,
                             "tokens_per_second": 20 if engine == "ironmule" else 10,
                             "requests_per_second": 3, "ttft_p95_ms": 100, "performance_prompt_tokens": [8],
                             "generation": [[3, "stop"]],
                             "quality": {"answers": dict(cases), "prompt_tokens": [8]}})
    arms = [{"engine": e, "repeat": r, "identity": {"baseline_stock": True, "placement_verified": True},
             "tokenization": {"digest": "a" * 64}} for e in compare.ENGINES for r in range(3)]
    return {"protocol": protocol, "runs": runs, "arms": arms}


def test_gate_rejects_lost_answer_and_p95_even_if_tok_s_improve():
    report = _paired_report()
    protocol, runs, arms = report["protocol"], report["runs"], report["arms"]
    assert compare.evaluate(report)["status"] == "qualifies"
    protocol["vllm_mode"] = "enforce_eager"
    eager = compare.evaluate(report)["by_opponent"]
    assert eager["vllm"]["status"] == "incomplete" and eager["llama_cpp"]["status"] == "qualifies"
    protocol["vllm_mode"] = "default"
    for engine in ("vllm", "llama_cpp"):
        sample = next(a["identity"] for a in arms if a["engine"] == engine)
        sample["version"] = "changed"
        outcome = compare.evaluate(report)["by_opponent"]
        assert outcome[engine]["reasons"] == [f"mixed_{engine}_implementations"]
        sample.pop("version")
    for arm in arms:
        if arm["engine"] == "ironmule":
            arm["identity"]["ggml"] = {"implementation": "older" if arm["repeat"] == 0 else "current"}
    mixed = compare.evaluate(report)
    assert mixed["status"] == "incomplete" and "mixed_ironmule_implementations" in mixed["reasons"]
    assert mixed["by_opponent"]["llama_cpp"]["status"] == "incomplete" and mixed["comparisons"]
    for arm in arms:
        arm["identity"].pop("ggml", None)
    arms[0]["identity"]["placement_verified"] = False
    assert compare.evaluate(report)["status"] == "incomplete"
    arms[0]["identity"]["placement_verified"] = True
    runs[0]["ttft_p95_ms"] = 110
    runs[0]["quality"]["answers"]["1:extraction-0"] = False
    assert set(compare.evaluate(report)["reasons"]) == {"quality_regressed", "first_token_regressed"}


def test_visibility_requires_non_whitespace_and_preserves_original_lab_metric():
    rows = [{"tokens": 1, "finish_reason": "stop", "ttft_ms": 10, "visible_ttft_ms": None, "prompt_tokens": 8}]
    assert compare.performance_metrics(rows, 1)["ttft_p95_ms"] == 10
    with pytest.raises(compare.Unverified, match="visible"):
        compare.performance_metrics(rows, 1, visible_only=True)


def test_per_load_win_requires_every_pair_even_when_the_median_wins():
    report = _paired_report()
    assert not compare.evaluate(report)["faster_on_all_metrics"]
    for row in report["runs"]:
        row["ttft_median_ms"] = 70
        if row["engine"] == "ironmule":
            row.update(ttft_median_ms=50, ttft_p95_ms=60, requests_per_second=4)
    assert not compare.evaluate(report)["faster_on_all_metrics"]  # Legacy first-content TTFT.
    report["protocol"]["ttft_definition"] = compare.TTFT_DEFINITION
    for arm in report["arms"]:
        arm["tokenization"]["verified"] = True
    assert not compare.evaluate(report)["faster_on_all_metrics"]  # No streamed TPOT data.
    report["protocol"]["tpot_definition"] = compare.TPOT_DEFINITION
    for row in report["runs"]:
        spans = [20 if row["engine"] == "ironmule" else 40]
        row.update(visible_span_ms=spans, **compare._tpot_metrics(spans, row["generation"]))
        gaps = [spans[0] / 2]
        row.update(first_gap_ms=gaps, max_gap_ms=gaps, **compare._gap_metrics(gaps, gaps, spans))
    assert not compare.evaluate(report)["faster_on_all_metrics"]
    report["protocol"]["gap_definition"] = compare.GAP_DEFINITION
    assert compare.evaluate(report)["faster_on_all_metrics"]
    first = report["runs"][0]
    first.update(first_gap_ms=[20], max_gap_ms=[20], **compare._gap_metrics([20], [20], [20]))
    stall = compare.evaluate(report)["by_opponent"]["vllm"]["by_concurrency"]["1"]
    assert not stall["faster_on_all_metrics"] and stall["status"] == "qualifies"
    assert set(stall["strict_reasons"]) == {"p95_first_gap_not_lower", "p95_max_gap_not_lower"}
    assert stall["ratios"]["first_gap_p95_ratio"] == {"min": .5, "median": .5, "max": 1.0}
    first.update(first_gap_ms=[10.], max_gap_ms=[10.], **compare._gap_metrics([10.], [10.], [20]))
    first["tpot_p95_ms"] = 1  # stale summary
    stale = compare.evaluate(report)
    assert stale["status"] == "qualifies" and not stale["faster_on_all_metrics"]
    assert stale["by_opponent"]["vllm"]["by_concurrency"]["1"]["strict_reasons"] == ["tpot_unverified"]
    first["tpot_p95_ms"] = 10
    assert compare.evaluate(report)["faster_on_all_metrics"]
    first.update(visible_span_ms=[44], **compare._tpot_metrics([44], first["generation"]))
    slower = compare.evaluate(report)
    assert slower["status"] == "qualifies" and not slower["faster_on_all_metrics"]
    load = slower["by_opponent"]["vllm"]["by_concurrency"]["1"]
    assert load["ratios"]["tpot_p95_ratio"] == {"min": .5, "median": .5, "max": 1.1}
    assert set(load["strict_reasons"]) == {"median_tpot_not_lower", "p95_tpot_not_lower"}
    first.update(visible_span_ms=[20], **compare._tpot_metrics([20], first["generation"]))
    # One median regression alone invalidates strict wins but retains the original p95 gate.
    report["runs"][0]["ttft_median_ms"] = 72
    report["runs"][0]["ttft_p95_ms"] = 80
    verdict = compare.evaluate(report)
    assert verdict["status"] == "qualifies" and not verdict["faster_on_all_metrics"]
    by_load = verdict["by_opponent"]["vllm"]["by_concurrency"]
    assert by_load["4"]["faster_on_all_metrics"] and not by_load["1"]["faster_on_all_metrics"]
    assert by_load["1"]["strict_reasons"] == ["median_first_token_not_lower"]
    assert not by_load["4"]["strict_reasons"]
    assert by_load["1"]["ratios"]["ttft_median_ratio"]["median"] < 1
    assert by_load["1"]["ratios"]["ttft_median_ratio"]["max"] > 1
    report["runs"][0]["quality"]["answers"]["1:facts-0"] = False
    report["runs"][0]["tokens_per_second"] = 9
    verdict = compare.evaluate(report)
    bad = verdict["by_opponent"]["vllm"]["by_concurrency"]["1"]
    assert bad["status"] == "does_not_qualify" and bad["lost_answers"] == 1
    assert bad["ratios"]["throughput_ratio"] == {"min": .9, "median": 2, "max": 2}
    assert set(bad["reasons"]) == {"throughput_margin", "quality_regressed"}


@pytest.mark.parametrize("bad_rate", [0, None, float("inf"), float("nan"), True])
def test_invalid_pair_does_not_authorize_a_win_or_hide_other_loads(bad_rate):
    report = _paired_report()
    report["runs"][-1]["tokens_per_second"] = bad_rate
    verdict = compare.evaluate(report)
    assert verdict["status"] == "incomplete" and "invalid_measurement" in verdict["reasons"]
    assert verdict["by_opponent"]["llama_cpp"]["status"] == "qualifies"
    loads = verdict["by_opponent"]["vllm"]["by_concurrency"]
    assert loads["4"]["status"] == "incomplete" and loads["4"]["paired_cells"] == 2
    assert loads["1"]["status"] == "qualifies"


def test_duplicate_measurements_and_false_token_proof_are_incomplete():
    report = _paired_report()
    report["runs"].append(report["runs"][-1])
    assert "duplicate_measurement" in compare.evaluate(report)["reasons"]
    report["runs"].pop()
    report["arms"][-1]["tokenization"]["verified"] = False
    assert compare.evaluate(report)["by_opponent"]["vllm"]["status"] == "incomplete"


def test_pair_scope_does_not_require_omitted_vllm(tmp_path):
    opts = compare.arguments(["--engines", "ironmule,llama_cpp", "--gguf", "m.gguf", "--tokenizer", ".",
                              "--llama-server", "llama-server", "--state-dir", str(tmp_path)])
    assert opts.engines == ("ironmule", "llama_cpp") and opts.vllm is None


def test_ctrl_c_persists_report_and_stops_watcher(tmp_path, monkeypatch):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt()
    monkeypatch.setattr(compare, "run", interrupt)
    out = tmp_path / "interrupted.json"
    assert compare.main(["--engines", "ironmule,llama_cpp", "--gguf", "m.gguf", "--tokenizer", ".",
                         "--llama-server", "llama-server", "--output", str(out)]) == 130
    report = json.loads(out.read_text())
    assert report["error_code"] == "interrupted"
    assert report["verdict"]["status"] == "incomplete" and not report["verdict"]["faster_on_all_metrics"]
    assert report["verdict"]["by_opponent"]["llama_cpp"]["by_concurrency"]["1"]["paired_cells"] == 0


def test_external_audit_disables_new_admission_trials_in_its_own_server(tmp_path):
    args = compare.arguments(["--gguf", str(tmp_path / "example.gguf"), "--tokenizer", str(tmp_path),
                              "--engines", "ironmule,llama_cpp", "--llama-server", "stock",
                              "--agent-dir", str(tmp_path / "audit-state")])
    env = {"IRONMULE_ADMISSION_LEARN": "1"}
    argv = compare_servers._command("ironmule", args, 49152, env, False)
    assert argv[argv.index("--agent") + 1] == "on"
    assert env["IRONMULE_ADMISSION_LEARN"] == "0"
