"""Private, authenticated loopback probes with one monotonic clock per wave."""

import json
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ironmule._experience_store import sha
from ironmule_product.http_server import create_server
from ironmule_product.service import ProductService
from ironmule_product.state import ProductStore
from ironmule_product.types import ModelSpec

from . import dream_ready as p
from . import dream_wave_worker as prev
from .dream_ready_transport import MODEL, Trace, Transport

need = p.need


def request(server, secret, task, trace, barrier, late):
    data = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": task.prompt}],
            "max_tokens": task.limit,
            "temperature": 0,
            "top_p": 1,
            "stream": True,
        }
    )
    barrier.wait()
    if late:
        need(trace.ready.wait(20) and trace.started.wait(20), "first cohort")
    sent = trace.now()
    content = []
    first = last = reason = usage = rid = None
    with closing(HTTPConnection(*server.server_address, timeout=60)) as conn:
        conn.request(
            "POST",
            "/v1/chat/completions",
            data,
            {"Authorization": "Bearer " + secret, "Content-Type": "application/json"},
        )
        with conn.getresponse() as response:
            need(
                response.status == 200
                and response.headers.get_content_type() == "text/event-stream",
                f"HTTP status {response.status}",
            )
            while True:
                line = response.readline(65537)
                stamp = trace.now()
                need(0 < len(line) <= 65536 and stamp < 65_000_000_000, "HTTP stream")
                if not line.strip() or line.startswith(b":"):
                    continue
                need(line.startswith(b"data:"), "SSE framing")
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    break
                chunk = json.loads(raw)
                need(
                    "error" not in chunk
                    and chunk["model"] == MODEL
                    and len(chunk["choices"]) == 1
                    and reason is None,
                    "SSE event",
                )
                if rid is None:
                    rid = chunk["id"]
                need(
                    chunk["id"] == rid and trace.id_map[rid] == task.key, "SSE identity"
                )
                choice = chunk["choices"][0]
                need(choice["index"] == 0, "choice")
                piece = choice["delta"].get("content")
                if piece:
                    first = first or stamp
                    last = stamp
                    content.append(piece)
                reason = choice.get("finish_reason")
                if chunk.get("usage") is not None:
                    need(usage is None and reason is not None, "usage")
                    usage = chunk["usage"]
    need(
        first
        and reason in ("stop", "length")
        and usage
        and usage["prompt_tokens"] + usage["completion_tokens"]
        == usage["total_tokens"],
        "SSE completion",
    )
    return {
        "id": sha(rid.encode()),
        "sent": sent,
        "first": first,
        "last": last,
        "done": stamp,
        "reason": reason,
        "prompt": usage["prompt_tokens"],
        "tokens": usage["completion_tokens"],
        "answer": "".join(content),
    }


def wave(model, bridge, tok, tasks, lead, full):
    with TemporaryDirectory() as work:
        store = ProductStore(Path(work))
        store.setup("server")
        return _wave(model, bridge, tok, tasks, lead, full, store)


def _wave(model, bridge, tok, tasks, lead, full, store):
    engine = bridge._engine
    prev.check(engine)
    ids = {t.key: p.trace.render(tok, t) for t in tasks}
    need(
        len(set(map(tuple, ids.values()))) == len(ids) == len(tasks)
        and 1 <= lead <= len(tasks) <= 16,
        "panel",
    )
    obs = Trace(tasks, ids, lead, full)
    lab = Transport(obs, bridge, tok)
    spec = ModelSpec(
        MODEL, "sha256:" + bridge.gguf_sha256, str(model), model.stat().st_size
    )
    service = ProductService(store, backend=lab, spec=spec)
    pending = service._pending
    original = pending._put

    def enqueue(session):
        original(session)
        obs.enqueue(session)

    def start():
        obs.start = time.monotonic_ns()

    secret = secrets.token_urlsafe(32)
    try:
        need(service.health()["ready"], "lab worker unavailable")
        server = create_server(service, host="127.0.0.1", port=0, api_key=secret)
    except BaseException:
        service.close()
        raise
    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    try:
        with (
            patch.object(pending, "_put", enqueue),
            ThreadPoolExecutor(max_workers=len(tasks)) as pool,
        ):
            barrier = threading.Barrier(len(tasks), action=start, timeout=10)
            futures = [
                pool.submit(request, server, secret, t, obs, barrier, i >= lead)
                for i, t in enumerate(tasks)
            ]
            results = {
                t.key: f.result(timeout=72) for t, f in zip(tasks, futures, strict=True)
            }
            elapsed = obs.now()
        deadline = time.monotonic() + 3
        while service.outstanding() and time.monotonic() < deadline:
            time.sleep(0.001)
        need(
            not service.outstanding()
            and not service._failed
            and not service._cancelled
            and service._completed == len(tasks),
            "service accounting",
        )
    finally:
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()
        need(
            not lab.ready and not thread.is_alive() and not service._thread.is_alive(),
            "shutdown",
        )
        if lab.fault is not None:
            raise lab.fault
    prev.check(engine)
    for rid, key in obs.id_map.items():
        need(sha(rid.encode()) == results[key]["id"], "client binding")
        obs.jobs[key]["id"] = sha(rid.encode())
    return {
        "lead": lead,
        "full": full,
        "elapsed": elapsed,
        "arrival": obs.arrival,
        "signal": obs.signal,
        "jobs": obs.jobs,
        "calls": obs.calls,
        "clients": results,
        "batches": obs.batches,
    }
