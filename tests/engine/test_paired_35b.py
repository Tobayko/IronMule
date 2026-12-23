import json
import threading
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lab.portable_gpu import paired_35b


@pytest.fixture
def loopback():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"model"}]}')

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert payload["model"] == "model" and payload["stream"]
            assert payload["temperature"] == 0
            task = self.server.tasks[payload["messages"][0]["content"]]
            assert payload["max_tokens"] == task.limit
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            length = self.server.lengths.get(task.prompt, 149)
            usage = {"prompt_tokens": length, "completion_tokens": 2, "total_tokens": length + 2}

            def send(choice, **extra):
                chunk = json.dumps({"choices": [{"index": 0, **choice}], **extra})
                self.wfile.write(f"data: {chunk}\n\n".encode())

            answer = task.expected if task.key != self.server.wrong else task.expected + " 99"
            send({"delta": {"role": "assistant"}, "finish_reason": None})
            send({"delta": {"content": answer}, "finish_reason": None})
            send({"delta": {}, "finish_reason": "stop"}, usage=usage)
            if task.key != self.server.incomplete:
                self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *_):
            pass

    class Server(ThreadingHTTPServer):
        request_queue_size = 32

    with Server(("127.0.0.1", 0), Handler) as server:
        server.wrong = server.incomplete = None
        server.lengths = {}
        copy, quality = paired_35b._workload(paired_35b.SEEDS[0])
        server.tasks = {task.prompt: task for wave in copy + quality for task in wave}
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", server
        finally:
            server.shutdown()
            worker.join()


def test_benchmark_collects_every_load_and_separate_quality(loopback):
    url, _ = loopback
    seen = []

    def observe(count):
        seen.append(count)
        return {"completed": count}

    result = paired_35b.run(url, paired_35b.SEEDS[0], observe=observe)
    waves = result["copy_waves"] + result["quality_waves"]
    expected = [sum(row["width"] for row in waves[:i+1]) for i in range(len(waves))]
    assert seen == expected
    assert [w["worker"]["completed"] for w in waves] == expected
    assert result["passed"]
    assert set(result["metrics"]) == {"2", "4", "8", "16", "aggregate"}
    assert sum(wave["width"] for wave in result["copy_waves"]) == 88
    assert sum(wave["width"] for wave in result["quality_waves"]) == 18
    assert result["quality"] == {category: {"correct": 6, "total": 6}
                                 for category in ("facts", "extraction", "arithmetic")}
    assert paired_35b.replay(result) == result["metrics"]
    for metrics in result["metrics"].values():
        assert metrics["accuracy"] == 1
        assert metrics["output_tps"] == pytest.approx(metrics["requests_per_s"] * 2)
        assert 0 < metrics["ttft_p50_ms"] <= metrics["latency_p50_ms"]
        assert metrics["ttft_p50_ms"] <= metrics["ttft_p95_ms"]
        assert metrics["latency_p50_ms"] <= metrics["latency_p95_ms"]
        assert metrics["per_user_tps"] > 0

    changed = deepcopy(result)
    changed["metrics"]["2"]["output_tps"] *= 2
    with pytest.raises(ValueError, match="inconsistent benchmark summary"):
        paired_35b.replay(changed)

    changed = deepcopy(result)
    changed["copy_waves"][0]["requests"][0]["latency_ms"] = 4000 + changed["copy_waves"][0]["elapsed_s"] * 1000
    with pytest.raises(ValueError, match="invalid wave timing"):
        paired_35b.replay(changed)

    changed = deepcopy(result)
    row = changed["quality_waves"][0]["requests"][0]
    row["answer"] += " 99"
    row["answer_sha256"] = paired_35b._digest(row["answer"])
    with pytest.raises(ValueError, match="failed answer verification"):
        paired_35b.replay(changed)


def test_bad_answer_is_recorded_and_incomplete_stream_fails(loopback):
    url, server = loopback
    first = next(iter(server.tasks.values())).key
    server.wrong = first
    result = paired_35b.run(url, paired_35b.SEEDS[0])
    assert not result["passed"]
    assert result["metrics"]["2"]["accuracy"] == .875
    assert not result["copy_waves"][0]["requests"][0]["correct"]
    server.incomplete = first
    with pytest.raises(ValueError, match="incomplete chat stream"):
        paired_35b.run(url, paired_35b.SEEDS[0])


def test_workload_digests_are_pinned():
    assert [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS] == [
        "a899ea29998505ced0ca8a77d938b1cde4dfadb531b35651cad5983a4d294437",
        "fbe54e5c562fb0919e5c2c5a11eef9a64456b24a69cdad6702f05becbb83ee10",
    ]


def test_full_width_warmup_grades_every_request(loopback):
    import time

    from lab.portable_gpu import reduction_session

    url, server = loopback
    wave = next(w for w in paired_35b._workload(23)[0] if len(w) == 16)
    server.tasks = {task.prompt: task for task in wave}
    reduction_session.warmup(url, time.monotonic() + 10, 16)
    server.wrong = wave[-1].key
    with pytest.raises(ValueError, match="correctness"):
        reduction_session.warmup(url, time.monotonic() + 10, 16)
