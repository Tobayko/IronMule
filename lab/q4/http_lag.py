"""Q4 (2026-12-10): the HTTP layer's share of the time a burst takes to reach the engine, on this machine's CPU.

The real product HTTP server (ironmule_product.http_server) around a stand-in service whose stream() records when each
request reached it, waits until the whole burst is there (as the engine's gather window would) and then answers with
one token. The client is the benchmark's own (ironmule_product.compare.batch), so the send pattern is the benchmark's.
Prints, per wave: the client's send spread, when the service saw the first and last request, and each request's
send -> service lag.

  python lab/q4/http_lag.py [--width 32] [--repeats 5]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import statistics
import threading
import time

from ironmule_product import compare
from ironmule_product.http_server import create_server


class Stub:
    def __init__(self, width: int) -> None:
        self.width, self.seen, self.lock, self.all_here = width, {}, threading.Lock(), threading.Event()

    def health(self):
        return {"ready": True, "service": "lag-stub"}

    def models(self):
        return [{"id": "stub", "object": "model", "owned_by": "local"}]

    def stream(self, request):
        with self.lock:
            if self.all_here.is_set():  # a new wave
                self.seen, self.all_here = {}, threading.Event()
            self.seen[request.request_id] = time.monotonic()
            if len(self.seen) >= self.width:
                with open(self.out, "w") as fh:
                    json.dump(self.seen, fh)
                self.all_here.set()
        self.all_here.wait(5)
        yield {"type": "token", "text": "ok"}
        yield {"type": "done", "finish_reason": "length", "prompt_tokens": 1, "completion_tokens": 1}

    def cancel(self, request_id):
        return True

    def close(self):
        pass


def serve(width: int, out: str, port) -> None:
    stub = Stub(width)
    stub.out = out
    server = create_server(stub, port=0)
    port.value = server.server_address[1]
    server.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    out = f"/tmp/http_lag_{os.getpid()}.json"
    port = multiprocessing.Value("i", 0)
    proc = multiprocessing.Process(target=serve, args=(a.width, out, port), daemon=True)
    proc.start()
    while not port.value:
        time.sleep(0.05)
    url = f"http://127.0.0.1:{port.value}"
    deadline = time.monotonic() + 600
    for rep in range(a.repeats):
        prompts = compare.performance_prompts(100 + rep, a.width, a.width)
        rows, _ = compare.batch("ironmule", {"base_url": url, "model_id": "stub"}, prompts, a.width, 1, deadline,
                                timeline=True)
        t0 = min(r["t_send"] for r in rows)
        sends = {r["server_id"]: r["t_send"] for r in rows}
        got = json.load(open(out))
        lags = sorted((got[k] - sends[k]) * 1000 for k in sends if k in got)
        seen = sorted((v - t0) * 1000 for v in got.values())
        print(f"width {a.width} rep {rep}: sends over {(max(sends.values()) - t0) * 1000:.1f} ms; service saw the first "
              f"at {seen[0]:.1f}, the last at {seen[-1]:.1f} ms; send -> service median {statistics.median(lags):.1f}, "
              f"max {lags[-1]:.1f} ms")
    proc.terminate()


if __name__ == "__main__":
    main()
