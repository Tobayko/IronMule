"""A protocol-faithful stand-in for the grouped engine worker (STAB1 fault scenarios; no model).

Speaks the real JSON-lines protocol of `ironmule_product.worker` for `current_engine`: the ready
handshake, `generate_batch` with tokens streamed round-robin across the group, `join_batch` adding
requests to the running group, `cancel` honoured at the next token, and `batch_done`. Like the real
worker (`_BatchStream`, since H9), each token is sent as it is produced and a request's `done` follows
its last token at once, so a short member does not wait for its run's end. A request's last user
message selects a fault:

    crash      the worker writes one stderr line and exits (status 9) after this request's first token
    hang       the worker stops emitting and ignores cancellation (alive, no progress)
    error      the worker reports a generation error for the group
    slow:S     S seconds per token for the whole group
    gate:PATH  the first token at once, every later one only once the file PATH exists (STAB4: a blocker
               the test holds until the requests it checks are queued, then releases)

Anything else is served normally: max_tokens tokens whose text derives only from the message, so
outputs are comparable across workers. `FAKE_STAB1_CONTROL` names a JSON file read at start:
{"fail_start": true} exits before the handshake, {"start_delay": S} waits S seconds first (STAB3),
{"digest": "<64 hex>"} changes the source identity, {"allocation": "<64 hex>"} the device assignment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import sys
import threading
import time

OUT = sys.stdout


def emit(value: dict) -> None:
    OUT.write(json.dumps(value, separators=(",", ":")) + "\n")
    OUT.flush()


def _slots(args) -> int:
    return int(os.environ.get("FAKE_DENSE_SLOTS", "8192"))


def _too_long(args, request) -> int | None:
    """Protocol 2: the limit a request exceeds, counting about five characters a token as the real tokenizer
    does for the harness's background notes; None when it fits."""
    limit = min(8192, _slots(args)) if args.engine_configuration == "dense_stacked" else 8192
    return limit if len(request["messages"][-1]["content"]) // 5 + request["max_tokens"] > limit else None


def _engine_metadata(args) -> dict:
    """The real worker's knob fields (KP1): requested class-A knobs; the baseline only when FAKE_REPORT_KNOBS
    asks, since reading it imports MLX and slows every start the STAB1 timing tests rely on."""
    metadata = {"configuration": args.engine_configuration}
    if args.engine_configuration == "dense_stacked":  # KB1: the slot size the plan installed with
        metadata["dense_plan"] = {"capacity": _slots(args)}
    if args.engine_knobs is not None:
        requested = json.loads(args.engine_knobs)
        return {**metadata, "selected_knobs": requested["knobs"], "profile_source": f"class_a:{requested['source']}"}
    if not os.environ.get("FAKE_REPORT_KNOBS"):
        return metadata
    from ironmule.runtime import BASELINE

    return {**metadata, "selected_knobs": BASELINE.as_dict(), "profile_source": "baseline_no_compatible_profile"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    parser.add_argument("--engine-configuration", default="current_profile")
    parser.add_argument("--engine-knobs", default=None)
    args, _ = parser.parse_known_args()
    spec = json.loads(args.spec)
    control = {}
    if os.environ.get("FAKE_STAB1_CONTROL"):
        try:
            with open(os.environ["FAKE_STAB1_CONTROL"]) as stream:
                control = json.load(stream)
        except (OSError, ValueError):
            control = {}
    if control.get("start_delay"):  # STAB3: a start that takes this long before it succeeds or fails
        time.sleep(float(control["start_delay"]))
    if control.get("fail_start"):
        sys.stderr.write("fake worker: start refused by control file\n")
        return 4
    emit({"type": "ready", "protocol_version": 2, "model_id": spec["model_id"], "revision": spec["revision"],
          "device": "gpu", "stop_handling": "parent", "context_limit": 8192, "execution_variant": "current_engine",
          "engine": control.get("engine", _engine_metadata(args)),
          "allocation_sha256": control.get("allocation", "f" * 64),
          "sources_sha256": control.get("digest", "a" * 64)})
    commands: queue.Queue = queue.Queue()
    joins: queue.Queue = queue.Queue()
    cancelled: set[str] = set()
    lock = threading.Lock()

    def read() -> None:
        for line in sys.stdin.buffer:
            command = json.loads(line)
            if command.get("type") == "cancel":
                with lock:
                    cancelled.add(command["request_id"])
            elif command.get("type") == "join_batch":
                joins.put(command)
            else:
                commands.put(command)
        commands.put(None)

    threading.Thread(target=read, daemon=True).start()
    while True:
        command = commands.get()
        if command is None or command.get("type") == "shutdown":
            # os._exit: a normal interpreter exit while the daemon reader holds stdin's buffer aborts
            # with "_enter_buffered_busy" (SIGABRT, a macOS crash report); the real worker avoids it too.
            OUT.flush()
            os._exit(0)
        if command.get("type") != "generate_batch":
            emit({"type": "error", "code": "protocol_error"})
            continue
        batch_id, requests = command["batch_id"], command["requests"]
        faults = [request["messages"][-1]["content"] for request in requests]
        if "error" in faults:
            emit({"type": "error", "code": "generation_error", "batch_id": batch_id})
            continue
        delay = max([float(f.split(":", 1)[1]) for f in faults if f.startswith("slow:")] or [0.01])
        def fits(request) -> bool:
            limit = _too_long(args, request)
            if limit is not None:
                emit({"type": "rejected", "batch_id": batch_id, "request_id": request["request_id"],
                      "code": "invalid_request", "reason": "context_limit" if limit == 8192 else "engine_limit",
                      "limit": limit})
            return limit is None

        sent = {request["request_id"]: 0 for request in requests}
        open_ids = [request["request_id"] for request in requests if fits(request)]
        by_id = {request["request_id"]: request for request in requests}
        requests = list(requests)

        def finish(request_id: str, reason: str) -> None:
            emit({"type": "done", "batch_id": batch_id, "request_id": request_id, "finish_reason": reason,
                  "prompt_tokens": 3, "completion_tokens": sent[request_id], "variant": "current_engine",
                  "metrics": {}, "engine": {"configuration": "current_profile"}})
            open_ids.remove(request_id)

        while open_ids:
            while True:  # requests the client sent to join this run take part from the next round
                try:
                    join = joins.get_nowait()
                except queue.Empty:
                    break
                for request in join["requests"] if join.get("batch_id") == batch_id else ():
                    sent[request["request_id"]] = 0
                    by_id[request["request_id"]] = request
                    requests.append(request)
                    if fits(request):
                        open_ids.append(request["request_id"])
            for request_id in list(open_ids):
                request = by_id[request_id]
                with lock:
                    stop = request_id in cancelled
                if stop:
                    finish(request_id, "cancelled")
                    continue
                content = request["messages"][-1]["content"]
                if content == "hang":
                    while True:
                        time.sleep(3600)
                if content.startswith("gate:") and sent[request_id] >= 1:
                    while not os.path.exists(content.split(":", 1)[1]):
                        time.sleep(0.01)
                index = sent[request_id]
                text = hashlib.sha256(f"{content}/{index}".encode()).hexdigest()[:4] + " "
                sent[request_id] += 1
                emit({"type": "token", "batch_id": batch_id, "request_id": request_id, "text": text,
                      "token_id": index + 1, "prompt_tokens": 3, "completion_tokens": index + 1})
                if content == "crash":
                    sys.stderr.write("fake worker: fatal out of memory during decode\n")
                    sys.stderr.flush()
                    os._exit(9)
                if sent[request_id] >= request["max_tokens"]:
                    finish(request_id, "length")  # its done goes out with its last token
            if open_ids:
                time.sleep(delay)
        emit({"type": "batch_done", "batch_id": batch_id, "request_ids": [r["request_id"] for r in requests],
              "memory": {"active": 1, "cache": 2, "peak": 3}})


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
