"""Private in-process lab transport between the actual service and batch worker.

There is no product client, subprocess pipe, deployment or serving gate here.
Poll queued joins when the bridge asks for more jobs. Preserve the real worker
writer, id routing, rendering and streaming. Accept only the enrolled inputs.
"""

import threading
import time
from unittest.mock import patch

from ironmule._experience_store import encode, sha
from ironmule_product import worker

from . import dream_ready as p

MODEL = "lab/ready"
need = p.need


class Trace:
    def __init__(self, tasks, ids, lead, full):
        self.full = full
        self.ids = ids
        self.prompts = {t.prompt: t.key for t in tasks}
        self.lead = lead
        self.ready = threading.Event()
        self.started = threading.Event()
        self.id_map = {}
        self.jobs = {}
        self.calls = []
        self.batches = 0
        self.arrival = []
        self.release = None
        self.start = 0

    def now(self):
        return time.monotonic_ns() - self.start

    def enqueue(self, session):
        # Inside Queue._put, before the consumer can observe the item.
        stamp = self.now()
        req = session.request
        key = self.prompts[req.messages[0][1]]
        need(
            key not in self.jobs and req.request_id not in self.id_map,
            "duplicate arrival",
        )
        self.id_map[req.request_id] = key
        self.jobs[key] = {
            "submitted": session.submitted_ns - self.start,
            "queued": stamp,
            "ticks": [],
            "worker": [],
        }
        self.arrival.append(key)
        if len(self.jobs) == self.lead:
            self.ready.set()

    def observe(self, engine, launch, jobs, admit, joins, batch):
        slots = {}
        active = {}

        def register(items):
            now = self.now()
            for job in items:
                emit = job.emit
                stream = emit.__self__
                key = self.id_map[stream.request_id]
                r = self.jobs[key]
                need(
                    isinstance(stream, worker._BatchStream)
                    and stream.batch_id == str(batch)
                    and job.ids == self.ids[key]
                    and "admit" not in r,
                    "admission",
                )
                r.update(batch=batch, admit=now)
                active[id(job.ids)] = key

                def notify(token, out=emit, record=r):
                    record["ticks"].append(self.now())
                    return out(token)

                job.emit = notify
            return items

        def more(free):
            joins()
            return register(admit(free))

        take = engine._take_sequence
        decode = engine._decode_batch

        def choose(ids):
            slot, held = take(ids)
            key = active[id(ids)]
            need(not held and "slot" not in self.jobs[key], "slot or prefix")
            slots[slot] = key
            self.jobs[key]["slot"] = slot
            return slot, held

        def call(b, outputs, **options):
            if not self.started.is_set():
                self.signal = self.now()
                self.started.set()
            if not self.full:
                return decode(b, outputs, **options)
            begin = self.now()
            picks = decode(b, outputs, **options)
            end = self.now()
            rows = [
                [int(b.token[i]), int(b.pos[i]), int(b.seq_id[i][0]), bool(b.logits[i])]
                for i in range(b.n_tokens)
            ]
            need(
                all(b.n_seq_id[i] == 1 for i in range(len(rows)))
                and list(outputs) == [i for i, r in enumerate(rows) if r[3]],
                "native shape",
            )
            self.calls.append(
                [
                    batch,
                    begin,
                    end,
                    sha(encode(rows)),
                    [slots[rows[i][2]] for i in outputs],
                    list(picks),
                ]
            )
            return picks

        with (
            patch.object(engine, "_take_sequence", choose),
            patch.object(engine, "_decode_batch", call),
        ):
            served = launch(register(jobs), more)
        for job in served:
            key = active[id(job.ids)]
            need(
                not job.reused and job.reason in ("eos", "length"), "native completion"
            )
            self.jobs[key].update(
                tokens=job.tokens,
                reason=job.reason,
                first=job.first_ns - self.start,
                finished=job.finished_ns - self.start,
            )
        return served


class Transport:
    ready = True
    streams_batches = True
    reuses_slots = True
    engine_configuration = "ggml"
    batch_capacity = 16

    def __init__(self, observer, bridge, tok):
        self.trace = observer
        self.bridge = bridge
        self.tok = tok
        self.fault = None

    def close(self):
        self.ready = False

    def can_batch_requests(self, requests):
        return 0 < len(requests) <= 16 and all(
            q.model == MODEL
            and len(q.messages) == 1
            and q.messages[0][0] == "user"
            and q.messages[0][1] in self.trace.prompts
            and not q.stop
            and q.stream
            and q.max_tokens == p.LIMIT
            for q in requests
        )

    def complete_batch(self, requests, *, cancels, timeout, on_event, joins):
        obs = self.trace
        batch = obs.batches
        obs.batches += 1
        members = []
        finished = set()
        lock = threading.Lock()
        cancelled = {}
        pending = set()
        ended = False

        def transfer(group, events):
            need(
                self.can_batch_requests(group)
                and not any(ev.is_set() for ev in events),
                "ineligible task",
            )
            for q in group:
                need(q.request_id not in members, "duplicate dispatch")
                members.append(q.request_id)
                obs.jobs[obs.id_map[q.request_id]]["dispatch"] = obs.now()
            return [q.worker_payload() for q in group]

        def poll():
            added = joins()
            if added:
                group, events = zip(*added, strict=True)
                worker.JOINS.put(
                    {
                        "type": "join_batch",
                        "batch_id": str(batch),
                        "requests": transfer(group, events),
                    }
                )

        def send(frame):
            nonlocal ended
            stamp = obs.now()
            kind = frame["type"]
            need(not ended and frame.get("batch_id") == str(batch), "bad batch")
            if kind == "batch_done":
                need(
                    frame["request_ids"] == members and finished == set(members),
                    "missing terminal",
                )
                ended = True
                return
            rid = frame.get("request_id")
            need(
                kind in ("token", "done") and rid in members and rid not in finished,
                "unroutable event",
            )
            key = obs.id_map[rid]
            r = obs.jobs[key]
            need(frame["prompt_tokens"] == len(obs.ids[key]), "prompt count")
            if kind == "token":
                r["worker"].append([stamp, frame["token_id"]])
            else:
                need(
                    frame["prompt_ids_sha256"] == sha(encode(obs.ids[key]))
                    and frame["engine"]["delivery"] == "streamed",
                    "worker identity",
                )
                r.update(
                    terminal=stamp,
                    digest=frame["prompt_ids_sha256"],
                    finish=frame["finish_reason"],
                )
                finished.add(rid)
            need(frame["completion_tokens"] == len(r["worker"]), "emitted count")
            on_event(rid, frame)

        original = self.bridge._run_jobs

        def run(jobs, admit):
            need(admit is not None, "batch joins unavailable")
            return obs.observe(self.bridge._engine, original, jobs, admit, poll, batch)

        command = {
            "type": "generate_batch",
            "variant": "current_engine",
            "batch_id": str(batch),
            "requests": transfer(requests, cancels),
            "trace_prompt_identity": True,
        }
        try:
            with (
                patch.object(worker, "_write", send),
                patch.object(self.bridge, "_run_jobs", run),
            ):
                worker._run_engine_batch(
                    command, MODEL, self.tok, self.bridge, cancelled, pending, lock
                )
                worker._drain()
            need(
                ended and not cancelled and not pending and worker.JOINS.empty(),
                "worker failed",
            )
        except Exception as exc:
            self.fault = exc
            raise
        return [{"request_id": rid} for rid in members]
