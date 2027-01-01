"""Opt-in Linux CPU check of an installed wheel, with a real local GGUF and no model download.

Run with the wheel environment's Python and -I. See docs/RELEASING.md for the fixture.
This checks the user journey and persistence. It cannot grant a performance qualification.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import http.client
from importlib import metadata, util
import io
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
import zipfile

# Qwen3.5-0.8B Q4_K_M. Keep the arithmetic check tied to an exact tokenizer and model.
MODEL = "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517"
LIVE = "/v1/ironmule/live"
LEARNING = "/v1/ironmule/learning"
READY = re.compile(rb"Chat ready at http://127\.0\.0\.1:(\d+)/")


class CheckFailed(RuntimeError):
    """Only these fixed messages can be included in the public report."""


def require(ok, message):
    if not ok:
        raise CheckFailed(message)


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def installed_build(wheel: Path) -> tuple[str, str]:
    """Bind the result to one exact wheel. Installers rewrite RECORD, scripts and bytecode."""
    package = metadata.distribution("ironmule")
    spec = util.find_spec("ironmule_cli")
    files = {str(f) for f in package.files or ()}
    require("ironmule_cli.py" in files and spec is not None and spec.origin
            and package.locate_file("ironmule_cli.py").samefile(spec.origin),
            "Use the Python environment containing the installed wheel.")
    info = f"ironmule-{package.version}.dist-info/"
    installed = {name for name in files if not name.startswith(info) and not name.endswith(".pyc")
                 and ".." not in Path(name).parts}
    data = wheel.read_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) and info + "RECORD" in names
                and {name for name in names if not name.startswith(info)} == installed,
                "The installed files differ from the selected wheel.")
        for name in names:
            if name == info + "RECORD":
                continue
            require(name in files and not Path(name).is_absolute() and ".." not in Path(name).parts
                    and archive.read(name) == package.locate_file(name).read_bytes(),
                    "The installed package does not match the wheel contents.")
    return package.version, hashlib.sha256(data).hexdigest()


def groups(restart: bool) -> list[list[int]]:
    # Requested concurrency only. The scheduler decides how many actual groups run.
    sizes = [3, 1, 2, 1, 2, 3] * 2 if restart else [1, 2, 3, 2, 1, 3] * 9
    return [[(1 + i * 3 + j) % 7 + (8 if restart else 1) for j in range(width)]
            for i, width in enumerate(sizes)]


def client(port, key, deadline):
    def request(route, data=None, *, reject=False):
        remaining = deadline - time.monotonic()
        require(remaining > 0, "Session deadline exceeded.")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=min(remaining, 120))
        try:
            auth = secrets.token_hex(24) if reject else key
            headers = {"Authorization": "Bearer " + auth, "Content-Type": "application/json"}
            conn.request("GET" if data is None else "POST", route,
                         body=None if data is None else json.dumps(data), headers=headers)
            response = conn.getresponse()
            raw = response.read((2 << 20) + 1)
            require(response.status == (401 if reject else 200), f"Unexpected HTTP {response.status} for {route}.")
            require(len(raw) <= 2 << 20 and key.encode() not in raw, "Invalid or unsafe response.")
            if reject:
                return None
            if route == "/live":
                return raw
            if route in (LIVE, LEARNING):
                require(b"Answer with only" not in raw, "Prompt text reached a diagnostic endpoint.")
            return json.loads(raw)
        finally:
            conn.close()
    return request


@contextmanager
def chat(home, args):
    key = secrets.token_hex(24)
    env = {"HOME": str(home), "TMPDIR": str(home), "PATH": os.defpath, "LC_ALL": "C.UTF-8",
           "IRONMULE_API_KEY": key, "IRONMULE_NATIVE_DIR": str(args.native_dir),
           "CUDA_VISIBLE_DEVICES": "-1", "IRONMULE_GGML_GPU_LAYERS": "0", "IRONMULE_GGML_THREADS": "2",
           "IRONMULE_GGML_SEQS": "3", "IRONMULE_GGML_SEQ_CTX": "2048",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    cmd = [sys.executable, "-I", "-B", "-m", "ironmule_cli", "start", "--learning", "active",
           "--gguf", str(args.gguf), "--ggml-dir", str(args.ggml_dir), "--state-dir", str(home / "state"),
           "--port", "0", "--no-browser"]
    log = home / "server.log"
    with log.open("wb") as stream:
        proc = subprocess.Popen(cmd, cwd=home, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=env, start_new_session=True)
        try:
            deadline = time.monotonic() + 2700
            while True:
                require(proc.poll() is None, "Startup failed. Check the model, native and GGML builds.")
                require(time.monotonic() < deadline, "Startup exceeded 45 minutes.")
                match = READY.search(log.read_bytes())
                if match:
                    break
                time.sleep(0.25)
            yield client(int(match[1]), key, time.monotonic() + 600)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    raise
            require(key.encode() not in log.read_bytes(), "The server logged its bearer token.")
    require(proc.returncode == 0, "The server did not stop cleanly.")


def progress(data):
    require(data["eligible"] and data["mode"] in ("paused", "active"), "Live learning unavailable.")
    saved = data["persistence"]
    require(not any(saved[k] for k in ("review_error", "save_error", "journal_error", "quarantined")),
            "Learning state could not be saved or restored.")
    result = {"real_updates": data["learning"]["real_updates"], "observations": data["model"]["observations"],
              "dream_steps": data["dreaming"]["synthetic_updates"]}
    require(all(type(n) is int and n >= 0 for n in result.values()), "Invalid learning counters.")
    return result


def check_start(data, version, previous):
    counts = progress(data)
    saved = data["persistence"]
    require(data["mode"] == "active" and saved["binding"]["runtime"]["ironmule"] == version,
            "The running version or learning mode does not match the wheel.")
    if previous is None:
        require(saved["restored"] is False and not any(counts.values()), "Unexpected prior learning state.")
    else:
        identity, last = previous
        require(saved["restored"] is True and saved["binding_sha256"] == identity,
                "The second process did not restore the same learner.")
        require(counts["real_updates"] == last["real_updates"] and counts["observations"] == last["observations"]
                and counts["dream_steps"] >= last["dream_steps"], "A restart changed or lost measured learning.")
    return counts


def dream_sample(status):
    """Keep the functional check independent of whether the simulator found usable actions."""
    data = status["dreaming"]
    waiting = data["waiting_for_observation"]
    require(type(waiting) is bool, "Invalid Dream wait status.")
    counts = {key: data[key] for key in ("rollouts", "synthetic_updates", "empty_slices")}
    require(all(type(v) is int and v >= 0 for v in counts.values()), "Invalid Dream counters.")
    require(counts["empty_slices"] <= 3 and waiting == (counts["empty_slices"] == 3),
            "The idle simulator did not respect its empty-slice limit.")
    return {**counts, "waiting_for_observation": waiting}


def check_idle(first, last):
    if first["waiting_for_observation"]:
        require(first == last, "Dream restarted without new traffic.")
    return {"at_five_seconds": first, "at_seven_seconds": last}


def exercise(request, version, previous):
    require(LIVE.encode() in request("/live"), "Missing live monitor.")
    request(LIVE, reject=True)
    request(LEARNING, reject=True)
    model = request("/v1/models")["data"][0]["id"]
    initial = request(LEARNING)
    before = check_start(initial, version, previous)

    def arithmetic(n):
        payload = {"model": model, "messages": [{"role": "user",
                   "content": f"Answer with only the result in digits. {n} + 2 ="}],
                   "temperature": 0, "max_tokens": 20, "stream": False}
        result = request("/v1/chat/completions", payload)
        choice = result["choices"][0]
        require(choice["finish_reason"] == "stop" and result["usage"]["completion_tokens"] > 0
                and choice["message"]["content"].strip() == str(n + 2), "Arithmetic answer check failed.")

    require(request(LEARNING, {"action": "pause"})["mode"] == "paused", "Pause failed.")
    arithmetic(3)
    paused = progress(request(LEARNING))
    require(paused["real_updates"] == before["real_updates"] and paused["observations"] == before["observations"],
            "A paused request updated the model.")
    require(request(LEARNING, {"action": "resume"})["mode"] == "active", "Resume failed.")
    total = 1
    with ThreadPoolExecutor(max_workers=3) as pool:
        for group in groups(previous is not None):
            list(pool.map(arithmetic, group))
            total += len(group)
    time.sleep(5)
    idle = dream_sample(request(LEARNING))
    time.sleep(2)  # fixed idle opportunity, no minimum synthetic step count or assumed speedup
    live = request(LIVE)["runtime"]
    require(live["device"] == "cpu" and live["gate"] is True and live["workers"] == 1
            and live["group_capacity"] == 3,
            "Expected one qualified CPU worker with three slots.")
    require(live["completed"] == total and live["failed"] == live["active"] == live["queued"] == 0,
            "The monitor count disagrees with the client.")
    require(len(live["samples"]) == min(total, 32) and all(s["ttft_ms"] > 0 for s in live["samples"]),
            "The rolling timing window is incomplete.")
    final = request(LEARNING)
    counts = progress(final)
    require(initial["persistence"]["binding_sha256"] == final["persistence"]["binding_sha256"],
            "The learning identity changed during the session.")
    require(final["mode"] == "active" and counts["real_updates"] > before["real_updates"]
            and counts["observations"] > before["observations"], "No real training progress.")
    strategy = final["strategy"]["active"]
    require(strategy in ("reference", "learned"), "Unexpected serving policy.")
    return (initial["persistence"]["binding_sha256"], counts), {
        "correct_requests": total, "initial": before, "final": counts, "idle": check_idle(idle, dream_sample(final)),
        "restored": initial["persistence"]["restored"], "serving": strategy}


def main():
    parser = argparse.ArgumentParser(description="Check a local CPU wheel and its learning state across two starts.")
    for name in ("wheel", "gguf", "ggml-dir", "native-dir"):
        parser.add_argument("--" + name, type=lambda s: Path(s).resolve(strict=True), required=True)
    args = parser.parse_args()
    require(sys.platform == "linux" and sys.flags.isolated, "Use python -I on Linux.")
    version, wheel_digest = installed_build(args.wheel)
    require(digest(args.gguf) == MODEL, "Use the exact Qwen3.5-0.8B fixture in docs/RELEASING.md.")
    previous, runs = None, []
    with tempfile.TemporaryDirectory(prefix="ironmule-check-") as root:
        for phase in ("first start", "restart"):
            print(f"Checking {phase} with the installed wheel", file=sys.stderr, flush=True)
            with chat(Path(root), args) as request:
                previous, report = exercise(request, version, previous)
            runs.append(report)
    require(digest(args.gguf) == MODEL, "The model changed during the check.")
    require(installed_build(args.wheel) == (version, wheel_digest), "The installation changed during the check.")
    print(json.dumps({"schema": "ironmule.installed-chat.v1", "version": version, "model_sha256": MODEL,
                      "wheel_sha256": wheel_digest, "device": "cpu", "qualification": "functional check only",
                      "sessions": runs}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, IndexError, subprocess.SubprocessError,
            http.client.HTTPException, metadata.PackageNotFoundError, zipfile.BadZipFile) as error:
        # Never echo HTTP payloads, local paths or captured process output.
        reason = str(error) if isinstance(error, CheckFailed) else type(error).__name__
        sys.exit(f"Installed chat check failed. {reason}")
