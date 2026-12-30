"""Isolated CPU falsification with a real worker and the 0.8B recurrent fixture.

No HTTP, CUDA, policy installation or promotion. Each invocation performs
one complete seed/order block. The supervisor owns the single-sweep limit.
"""

from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from ironmule._experience_store import encode
from ironmule_product import worker
from ironmule_product.ggml_bridge import GgmlBridge

from . import dream_take as experiment
from . import pair_first_worker as probe
from . import paired_35b

require = probe.require
NAME = "private-take"
BATCH = "isolated"


def prompts(tokenizer, seed, single):
    # Wave 14 from the new veto and wave 1 from the earlier veto. Cross
    # these locations with the two seeds without looking up any outcomes.
    index = 13 if seed == paired_35b.SEEDS[0] else 0
    tasks = paired_35b._workload(seed)[0][index][: 1 if single else 2]
    requests = [
        {
            "model": NAME,
            "request_id": str(i),
            "stream": True,
            "max_tokens": t.limit,
            "messages": [{"role": "user", "content": t.prompt}],
        }
        for i, t in enumerate(tasks)
    ]
    ids = [list(worker._render(tokenizer, r["messages"])) for r in requests]
    require(
        len(ids) == (1 if single else 2) and all(len(x) == 149 for x in ids),
        "prompt shape",
    )
    return requests, ids


class Trace(probe.Trace):
    def __init__(self, requests, ids, arm, stops, inbox):
        super().__init__(requests, ids, arm, 1, "external", stops)
        # Release is controlled solely by the producer thread.
        self.released = True
        self.joined = len(ids) == 1
        self.signal = threading.Event()
        self.inbox = inbox
        self.first = {}
        self.done = {}
        self.rendered = None
        self.poll = None

    def emit(self, frame):
        key = frame.get("request_id")
        if frame["type"] == "token" and key not in self.first:
            self.first[key] = time.monotonic_ns()
        if frame["type"] == "done":
            self.done[key] = time.monotonic_ns()
        super().emit(frame)

    def render(self, original):
        def call(*args, **kwargs):
            result = original(*args, **kwargs)
            if result[0] == "1":
                require(
                    self.rendered is None and result[1] == self.inputs[1],
                    "join rendering",
                )
                self.rendered = time.monotonic_ns()
            return result

        return call


class Bridge(GgmlBridge):
    trace = None

    def _run_jobs(self, jobs, admit):
        t = self.trace
        require(
            t is not None
            and not t.started
            and admit is not None
            and self._pair_counts is None
            and self._engine.gpu_layers == 0
            and len(jobs) == 1
            and jobs[0].ids == t.inputs[0]
            and not jobs[0].hardware_probe,
            "private prefix",
        )
        t.started = True

        def stopped():
            return self._stop.is_set() or (
                jobs[0].cancelled is not None and jobs[0].cancelled()
            )

        t.poll = experiment.FirstTake(
            enabled=t.arm == "B", inbox=t.inbox, stopped=stopped, on_empty=t.signal.set
        )
        with patch.object(
            self._engine, "_decode_batch", t.decode(self._engine._decode_batch)
        ):
            served = super()._run_jobs(jobs, t.admit(t.poll.wrap(admit)))
        require(
            [j.ids for j in served] == t.inputs
            and [j.tokens for j in served] == t.native,
            "served identities",
        )
        return served


def wave(bridge, tokenizer, seed, delay, arm):
    requests, ids = prompts(tokenizer, seed, delay is None)
    inbox = experiment.Inbox()
    t = Trace(requests, ids, arm, set(bridge.eos_ids()), inbox)
    failures = []

    def producer():
        try:
            require(t.signal.wait(10), "no empty take")
            deadline = t.poll.events["empty"] + delay * 1000
            remaining = deadline - time.monotonic_ns()
            if remaining > 0:
                time.sleep(remaining / 1e9)
            inbox.put_nowait(
                {"type": "join_batch", "batch_id": BATCH, "requests": requests[1:]}
            )
        except (ValueError, RuntimeError, OverflowError) as exc:
            failures.append(type(exc).__name__)

    command = {
        "type": "generate_batch",
        "batch_id": BATCH,
        "variant": "current_engine",
        "trace_prompt_identity": True,
        "requests": requests[:1],
    }
    cancellations, pending = {}, set()
    engine = bridge._engine
    probe._clean(engine)
    before = probe._counts(engine)
    sender = threading.Thread(target=producer) if delay is not None else None
    with (
        patch.object(bridge, "trace", t),
        patch.object(worker, "JOINS", inbox),
        patch.object(worker, "_emit", t.emit),
        patch.object(
            worker, "_render_engine_request", t.render(worker._render_engine_request)
        ),
    ):
        if sender:
            sender.start()
        try:
            start = time.monotonic_ns()
            worker._run_engine_batch(
                command,
                NAME,
                tokenizer,
                bridge,
                cancellations,
                pending,
                threading.Lock(),
            )
        finally:
            if sender:
                sender.join(12)
        require(
            not failures
            and (not sender or not sender.is_alive())
            and not cancellations
            and not pending,
            "worker cleanup",
        )
        probe._clean(engine)
    record = t.report({k: v - before[k] for k, v in probe._counts(engine).items()})
    events = {
        **t.poll.events,
        "inserted": inbox.inserted,
        "removed": inbox.removed,
        "rendered": t.rendered,
    }
    record.update(
        delay_us=delay,
        elapsed_ns={k: v - start for k, v in events.items() if v is not None},
        first_ns=[t.first[str(i)] - start for i in range(len(ids))],
        done_ns=[t.done[str(i)] - start for i in range(len(ids))],
        tokens=t.sent,
    )
    return record


def run(model, seed, order):
    from ironmule import ggml_binary, ggml_engine
    from ironmule.gguf_tokenizer import GgufTokenizer

    require(
        os.getenv("CUDA_VISIBLE_DEVICES") == "-1"
        and ggml_engine.GPU_LAYERS == "0"
        and os.getenv("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
        and not any(k.startswith("IRONMULE_MOE_") for k in os.environ)
        and seed in paired_35b.SEEDS
        and order in experiment.PLAN["orders"],
        "CPU only",
    )
    with Path(model).open("rb") as f:
        require(
            hashlib.file_digest(f, "sha256").hexdigest() == probe.MODEL, "model drift"
        )
    native = ggml_binary.identity()["sha256"]
    require(native.keys() == probe.CPU_LIBS, "non-CPU backend")
    gate = {
        "sequences": {"sequences": 16},
        "settings": {"flash_attn": True, "kv_unified": False},
    }
    with (
        closing(GgufTokenizer(str(model))) as tokenizer,
        patch.object(worker, "THINKING", False),
        closing(Bridge(str(model), tokenizer, speculate=False, gate=gate)) as bridge,
    ):
        engine = bridge._engine
        require(
            bridge.gguf_sha256 == probe.MODEL
            and engine.gpu_layers == 0
            and not engine.prefill_batch
            and not bridge._idle_thread
            and engine.recurrent
            and engine.seqs == 16,
            "private CPU engine",
        )
        worker._detokenizer_pool(tokenizer).prepare(2)
        engine.prefill_batch = True
        try:
            rows = []
            for s, o, delay, arm in experiment.schedule():
                if s == seed and o == order:
                    print(
                        "trial", seed, order[0], delay, arm, flush=True, file=sys.stderr
                    )
                    rows.append(wave(bridge, tokenizer, seed, delay, arm))
            require(
                native
                == bridge.metadata()["ggml"]["trial_native"]
                == ggml_binary.identity()["sha256"],
                "native drift",
            )
            return dict(
                model=probe.MODEL,
                native=native,
                seed=seed,
                order=order,
                rows=rows,
                **experiment.DENY,
            )
        finally:
            engine.prefill_batch = False


if __name__ == "__main__":
    print(encode(run(sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","))).decode())
