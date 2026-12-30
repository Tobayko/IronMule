"""Exercise an installed IronMule command with a local Qwen3 0.6B CPU fixture.

Only an ephemeral state created here is deliberately damaged. A normal
restart, rejection of a broken tag, and a second normal restart must agree.
No model download, external service, saved credential or serving change.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14"
ADDR = "127.0.0.1"
LIMITS = (1350, 150, 450, 150)


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get(port, route, key, *, task=None, status=200):
    # A token must never follow a redirect or go through a proxy.
    peer = http.client.HTTPConnection(ADDR, port, timeout=90 if task else 10)
    headers = {"Authorization": "Bearer " + key} if key else {}
    try:
        if task:
            headers["Content-Type"] = "application/json"
            peer.request("POST", route, json.dumps(task), headers)
        else:
            peer.request("GET", route, headers=headers)
        reply = peer.getresponse()
        _require(reply.status == status, "unexpected HTTP response")
        raw = reply.read((1 << 20) + 1)
        _require(
            len(raw) <= 1 << 20 and (not key or key.encode() not in raw),
            "unsafe response",
        )
        if status == 200:
            return raw if route == "/live" else json.loads(raw)
    finally:
        peer.close()


def _check(port, key, expired):
    endpoint = "/v1/ironmule/live"
    for other in (None, expired):
        _get(port, endpoint, other, status=401)
    _require(endpoint.encode() in _get(port, "/live", key), "missing dashboard")
    model = _get(port, "/v1/models", key)["data"][0]["id"]

    def snapshot():
        event = _get(port, endpoint, key)
        _require(
            event["schema"] == "ironmule.live.v1"
            and "Only output" not in json.dumps(event),
            "unexpected live sample",
        )
        return event["runtime"]

    def ask(value):
        data = _get(
            port,
            "/v1/chat/completions",
            key,
            task={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": f"Only output the number {value}. /no_think",
                    }
                ],
                "temperature": 0,
                "max_tokens": 20,
                "stream": False,
            },
        )
        result = data["choices"][0]
        text = result["message"]["content"]
        usage = data["usage"]
        _require(
            text.strip() == str(value)
            and result["finish_reason"] == "stop"
            and 0 < usage["completion_tokens"] <= 20,
            "incorrect short answer",
        )
        return text, usage

    start = snapshot()
    _require(start["device"] == "cpu" and start["gate"] is True, "missing CPU gate")
    seen = False
    with ThreadPoolExecutor(2) as pool:
        replies = [pool.submit(ask, n) for n in (213, 214)]
        while not all(job.done() for job in replies):
            state = snapshot()
            seen = seen or state["active"] + state["queued"] > 0
            time.sleep(0.05)
        samples = [job.result() for job in replies]
    end = snapshot()
    _require(
        seen
        and end["completed"] - start["completed"] == 2
        and end["failed"] == end["queued"] == end["active"] == 0,
        "missing live updates",
    )
    observed = end["samples"][-2:]
    _require(
        all(r["ttft_ms"] > 0 and r["queue_ms"] >= 0 for r in observed),
        "invalid live clocks",
    )

    def counts(rows):
        return sorted((r["prompt_tokens"], r["completion_tokens"]) for r in rows)

    _require(counts(observed) == counts(u for _, u in samples), "token usage mismatch")
    return samples


def _launch(exe, model, root, number, key, expired):
    env = {
        k: os.environ[k]
        for k in (
            "PATH",
            "LD_LIBRARY_PATH",
            "LLAMA_CPP_LIB_PATH",
            "IRONMULE_GGML_BINDINGS",
        )
        if k in os.environ
    }
    env.update(
        HOME=str(root),
        TMPDIR=str(root),
        LC_ALL="C.UTF-8",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="-1",
        IRONMULE_GGML_SEQ_CTX="3072",
        IRONMULE_GGML_THREADS="2",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        IRONMULE_API_KEY=key,
    )
    args = [
        exe,
        "start",
        "--gguf",
        model,
        "--agent",
        "on",
        "--port",
        "0",
        "--no-browser",
        "--state-dir",
        root / "state",
    ]
    log = root / f"startup-{number}.log"
    started = time.monotonic()
    with log.open("xb") as output:
        child = subprocess.Popen(
            args,
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while time.monotonic() - started < LIMITS[number]:
                _require(child.poll() is None, "server exited before readiness")
                found = re.search(
                    rb"Chat ready at http://127[.]0[.]0[.]1:([0-9]{1,5})/",
                    log.read_bytes(),
                )
                if found:
                    elapsed = time.monotonic() - started
                    return _check(int(found[1]), key, expired), round(elapsed, 3)
                time.sleep(0.2)
            raise TimeoutError("CPU server startup")
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=5)
                    raise


def _snapshot(root):
    gate = root / "state" / "ggml-gate"
    key = gate.with_name(".ggml-gate.ggml-auth") / "local.key"
    (width,) = gate.glob("width-*.json")
    _require(
        key.stat().st_size == 67 and len(list(gate.glob("*.json"))) == 2,
        "missing qualification",
    )
    ids = {}
    for p in (key, *gate.rglob("*.json")):
        stat = p.lstat()
        _require(
            p.resolve() == p
            and p.is_file()
            and stat.st_nlink == 1
            and not stat.st_mode & 0o077,
            "unsafe file in test state",
        )
        if p != key:
            tag = json.loads(p.read_bytes())["_local_auth"]
            _require(re.fullmatch(r"[a-f0-9]{64}", tag), "invalid tag")
        ids[p] = (stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, _sha(p))
    return ids, width


def _break_tag(width):
    raw = width.read_bytes()
    tag = json.loads(raw)["_local_auth"].encode("ascii")
    _require(raw.count(tag) == 1, "ambiguous test tag")
    broken = (b"0" if tag[:1] != b"0" else b"1") + tag[1:]
    width.write_bytes(raw.replace(tag, broken))


def probe(model):
    exe = shutil.which("ironmule")
    _require(
        exe and model.is_file() and _sha(model) == MODEL,
        "installed CLI and exact CPU test fixture required",
    )
    keys = [secrets.token_urlsafe(27) for _ in LIMITS]
    times = []
    with tempfile.TemporaryDirectory(prefix="gguf-restart-") as tmp:
        root = Path(tmp).resolve()
        previous = answers = width = None
        for number, key in enumerate(keys):
            if number == 2:
                _require(width is not None, "missing startup choice")
                _break_tag(width)
                broken = _sha(width)
            observed, elapsed = _launch(
                str(Path(exe).absolute()),
                model.resolve(),
                root,
                number,
                key,
                keys[number - 1],
            )
            times.append(elapsed)
            if number == 0:
                answers = observed
            _require(observed == answers, "answer or token counts changed")
            current, width = _snapshot(root)
            if number == 2:
                _require(
                    previous.keys() == current.keys()
                    and current[width][-1] != broken
                    and {p for p in current if previous[p] != current[p]} == {width},
                    "cache repair did not isolate the damaged row",
                )
            elif previous is not None:
                _require(previous == current, "normal restart rewrote qualification")
            previous = current
        for item in root.rglob("*"):
            if item.is_file():
                raw = item.read_bytes()
                _require(
                    not any(t.encode() in raw for t in keys),
                    "credential persisted in test state",
                )
    return {
        "model_sha256": MODEL,
        "cpu": True,
        "dashboard": True,
        "exact_answers": 8,
        "rotations": 3,
        "repaired": "width",
        "startup_seconds": times,
        "g2": False,
        "admission": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    print(json.dumps(probe(parser.parse_args().gguf), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
