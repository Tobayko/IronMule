"""Q4 (2026-12-10): how fast the product server hands a burst to its worker, measured without a GPU.

The real stack (ironmule_product.http_server + ProductService + MLXWorkerClient) runs in its own process with the
protocol-faithful stand-in worker of the stability tests (tests/engine/stab1_fake_worker.py), which answers each
request's first token as soon as it has it. The benchmark's client (ironmule_product.compare.batch) sends a burst of
`--width` requests with one output token each; per wave: the client's send spread and, per request, send -> first
token. The last request's first token is when the whole burst had reached the worker.

  python lab/q4/burst_lag.py [--width 32] [--repeats 6] [--join-poll-ms 2]
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAKE = ROOT / "tests" / "engine" / "stab1_fake_worker.py"


class TimedLock:
    """Wraps the service's lock: records every hold longer than 0.5 ms with the code that held it."""

    def __init__(self, inner, sink: list) -> None:
        self.inner, self.sink, self.local = inner, sink, __import__("threading").local()

    def acquire(self, *args, **kwargs):
        start = time.perf_counter()
        ok = self.inner.acquire(*args, **kwargs)
        if ok:
            depth = getattr(self.local, "depth", 0)
            if depth == 0:
                self.local.t, self.local.wait = time.perf_counter(), self.local.t if False else time.perf_counter() - start
            self.local.depth = depth + 1
        return ok

    def release(self):
        self.local.depth -= 1
        if self.local.depth == 0:
            held = time.perf_counter() - self.local.t
            if held > 0.0005:
                import traceback

                frame = traceback.extract_stack(limit=3)[0]
                self.sink.append((round(held * 1000, 2), f"{Path(frame.filename).name}:{frame.lineno} {frame.name}"))
        self.inner.release()

    __enter__ = acquire

    def __exit__(self, *exc):
        self.release()

    def __getattr__(self, name):
        return getattr(self.inner, name)


def serve(port, join_poll_ms: float, profile: str = "", locks: str = "") -> None:
    if os.environ.get("BL_SWITCH_MS"):  # the GIL switch interval of the server process (Python's default: 5 ms)
        sys.setswitchinterval(float(os.environ["BL_SWITCH_MS"]) / 1000)
    import ironmule_product.backend as backend_module
    from ironmule_product.backend import MLXWorkerClient
    from ironmule_product.http_server import create_server
    from ironmule_product.service import ProductService
    from ironmule_product.state import ProductStore
    from ironmule_product.types import ModelSpec

    real_popen = subprocess.Popen

    def fake_popen(args, *popen_args, **popen_kwargs):
        if len(args) > 3 and str(args[3]).endswith("worker.py"):
            args = [sys.executable, "-u", str(FAKE), *args[4:]]
        return real_popen(args, *popen_args, **popen_kwargs)

    backend_module.subprocess.Popen = fake_popen
    backend_module._JOIN_POLL_SECONDS = join_poll_ms / 1000
    tmp = Path(tempfile.mkdtemp())
    store = ProductStore(tmp / "state")
    store.setup("server")
    snapshot = tmp / "snapshot"
    snapshot.mkdir()
    spec = ModelSpec("local/test", "revision", str(snapshot.resolve()), 1)
    store.register_model(spec)
    backend = MLXWorkerClient(spec, execution_variant="current_engine")
    backend.start()
    service = ProductService(store, backend=backend, spec=spec)
    if locks:  # every hold of the service lock over 0.5 ms, written on SIGTERM
        import collections
        import signal

        holds: list = []
        service._lock = TimedLock(service._lock, holds)

        def dump_locks(*_):
            agg = collections.defaultdict(list)
            for ms, where in holds:
                agg[where].append(ms)
            with open(locks, "w") as fh:
                for where, xs in sorted(agg.items(), key=lambda kv: -sum(kv[1])):
                    fh.write(f"{sum(xs):8.1f} ms {len(xs):5d} holds max {max(xs):6.2f}  {where}\n")
            raise SystemExit(0)

        signal.signal(signal.SIGTERM, dump_locks)
    server = create_server(service, port=0)
    if os.environ.get("BL_POOL"):  # handlers on pre-started threads instead of one new thread per connection
        from concurrent.futures import ThreadPoolExecutor

        pool = ThreadPoolExecutor(max_workers=64)
        list(pool.map(lambda _: None, range(64)))
        import socketserver

        def process(request, client_address, _server=server):
            if not _server._worker_slots.acquire(blocking=False):
                request.close()
                return
            pool.submit(_server.process_request_thread, request, client_address)

        server.process_request = process
    port.value = server.server_address[1]
    if profile:  # yappi over every thread of the server process, written on SIGTERM
        import signal

        import yappi

        yappi.set_clock_type(os.environ.get("YAPPI_CLOCK", "wall"))
        yappi.start()

        def dump(*_):
            yappi.stop()
            with open(profile, "w") as fh:
                yappi.get_func_stats().sort("tsub").print_all(out=fh, columns={0: ("name", 80), 1: ("ncall", 8),
                                                                               2: ("tsub", 8), 3: ("ttot", 8)})
            raise SystemExit(0)

        signal.signal(signal.SIGTERM, dump)
    server.serve_forever()


def main() -> None:
    from ironmule_product import compare

    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--join-poll-ms", type=float, default=2.0)
    p.add_argument("--profile", default="", help="write a yappi profile of the server process here")
    p.add_argument("--locks", default="", help="write the service lock's long holds here")
    a = p.parse_args()
    port = multiprocessing.Value("i", 0)
    proc = multiprocessing.Process(target=serve, args=(port, a.join_poll_ms, a.profile, a.locks), daemon=True)
    proc.start()
    while not port.value:
        time.sleep(0.05)
    server = {"base_url": f"http://127.0.0.1:{port.value}", "model_id": "local/test"}
    deadline = time.monotonic() + 600
    compare.batch("ironmule", server, compare.performance_prompts(1, 8, 8), 8, 1, deadline)  # warm-up
    lasts = []
    for rep in range(a.repeats):
        prompts = compare.performance_prompts(200 + rep, a.width, a.width)
        rows, _ = compare.batch("ironmule", server, prompts, a.width, 1, deadline, timeline=True)
        t0 = min(r["t_send"] for r in rows)
        firsts = sorted((r["t_send"] - t0) * 1000 + r["ttft_ms"] for r in rows)
        lasts.append(firsts[-1])
        print(f"width {a.width} rep {rep}: sends over {(max(r['t_send'] for r in rows) - t0) * 1000:.1f} ms; first "
              f"tokens from {firsts[0]:.1f} to {firsts[-1]:.1f} ms after the first send (median "
              f"{statistics.median(firsts):.1f})")
    print(f"join poll {a.join_poll_ms} ms: last first token median {statistics.median(lasts):.1f} ms")
    proc.terminate()
    proc.join(10)


if __name__ == "__main__":
    main()
