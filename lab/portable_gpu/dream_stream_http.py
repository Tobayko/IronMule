"""Private per-request measurements. All four arms retain common dispatch receipts."""

from contextlib import ExitStack
from unittest.mock import patch

from ironmule._experience_store import encode, sha
from ironmule_product import worker

from . import dream_ready_http as http
from . import dream_ready_transport as transport
from . import dream_stream as p

need = p.need


class Adapter(transport.Transport):
    def can_batch_requests(self, requests):
        return 0 < len(requests) <= 2 and all(
            q.model == transport.MODEL
            and len(q.messages) == 1
            and q.messages[0][0] == "user"
            and q.messages[0][1] in self.trace.prompts
            and not q.stop
            and q.stream
            and q.max_tokens == self.trace.limits[q.messages[0][1]]
            for q in requests
        )


class Trace(transport.Trace):
    """Add clocks at boundaries. Never block or intentionally delay a request."""

    def __init__(self, tasks, ids, lead, full, *, arm):
        super().__init__(tasks, ids, lead, full)
        need(
            arm in "ACFX" and len(arm) == 1 and len(tasks) == lead == 2 and not full,
            "probe arm",
        )
        self.arm = arm
        self.limits = {t.prompt: t.limit for t in tasks}
        self.kinds = {}
        self.events = {}
        self.detached = {}
        self.route = []
        self.polls = []
        self.takes = {}
        self.timed = arm in "CF"
        self.keep = arm == "F"

    def stamp(self):
        if self.timed:
            value = self.now()
            if self.keep:
                return value
        return None

    def event(self, rid, name, stamp):
        if self.keep:
            row = self.events.setdefault(rid, {})
            need(name not in row, "repeated stage")
            row[name] = stamp

    def take(self, requests, kind):
        stamp = self.stamp()
        for q in requests:
            rid = q["request_id"]
            need(rid in self.id_map and rid not in self.kinds, "worker take")
            self.kinds[rid] = kind
            self.takes[self.id_map[rid]] = len(self.route)
            self.event(rid, "take", stamp)

    def bind(self, server, service, stack):
        if not self.timed:
            return
        obs = self
        accept = server.get_request
        get = service._pending._get

        def accepted():
            sock, address = accept()
            obs.detached[sock] = obs.stamp()
            return sock, address

        class Handler(server.RequestHandlerClass):
            def _request(self):
                start = obs.stamp()
                q = super()._request()
                end = obs.stamp()
                obs.event(q.request_id, "accepted", obs.detached.pop(self.connection))
                obs.event(q.request_id, "read", start)
                obs.event(q.request_id, "parsed", end)
                return q

        def dequeue():
            session = get()
            if hasattr(session, "request"):
                obs.event(session.request.request_id, "dequeued", obs.stamp())
            return session

        for obj, name, hook in (
            (server, "get_request", accepted),
            (server, "RequestHandlerClass", Handler),
            (service._pending, "_get", dequeue),
        ):
            stack.enter_context(patch.object(obj, name, hook))

    def observe(self, engine, launch, jobs, admit, joins, batch):
        # The inherited observer records engine admission, actual emitted tokens
        # and completion in all arms. Snapshot every batch before buffer reuse.
        original = engine._decode_batch

        def call(b, outputs, **options):
            begin = self.stamp()
            picks = original(b, outputs, **options)
            end = self.stamp()
            rows = [
                [int(b.token[i]), int(b.pos[i]), int(b.seq_id[i][0]), bool(b.logits[i])]
                for i in range(b.n_tokens)
            ]
            need(
                all(b.n_seq_id[i] == 1 for i in range(len(rows)))
                and [i for i, r in enumerate(rows) if r[3]] == list(outputs)
                and len(picks) == len(outputs),
                "native batch",
            )
            slots = {
                j["slot"]: k
                for k, j in self.jobs.items()
                if j.get("batch") == batch and "slot" in j
            }
            keys = [slots[rows[i][2]] for i in outputs]
            receipt = [batch, sha(encode(rows)), keys, list(picks)]
            self.route.append(receipt)
            if self.keep:
                self.calls.append([batch, begin, end, *receipt[1:]])
            return picks

        def poll():
            start = self.stamp()
            joins()
            end = self.stamp()
            self.polls.append([batch, len(self.route), start, end])

        with patch.object(engine, "_decode_batch", call):
            return super().observe(engine, launch, jobs, admit, poll, batch)


def wave(model, bridge, tok, tasks, arm):
    enrolled = []
    create = http.create_server
    rows = worker._render_rows
    render = worker._render_engine_request
    take = worker.JOINS._get
    e = bridge._engine
    counts = p.ready.trace.probe._counts
    before = counts(e)
    with ExitStack() as stack:

        def make(*args):
            need(not enrolled, "duplicate probe")
            enrolled.append(Trace(*args, arm=arm))
            return enrolled[0]

        def server(service, **opts):
            obj = create(service, **opts)
            enrolled[0].bind(obj, service, stack)
            return obj

        def initial(requests, *args, **kwargs):
            enrolled[0].take(requests, "initial")
            return rows(requests, *args, **kwargs)

        def joined():
            command = take()
            enrolled[0].take(command["requests"], "join")
            return command

        def tokenize(q, *args, **kwargs):
            obs = enrolled[0]
            need(kwargs.get("ids") is None, "pre-rendered batch")
            obs.event(q["request_id"], "render", obs.stamp())
            result = render(q, *args, **kwargs)
            obs.event(result[0], "ready", obs.stamp())
            return result

        for obj, name, hook in (
            (http, "Trace", make),
            (http, "Transport", Adapter),
            (http, "create_server", server),
            (worker, "_render_rows", initial),
            (worker.JOINS, "_get", joined),
            (worker, "_render_engine_request", tokenize),
        ):
            stack.enter_context(patch.object(obj, name, hook))
        result = http.wave(model, bridge, tok, tasks, 2, False)
    (obs,) = enrolled
    need(
        not obs.detached and obs.kinds.keys() == obs.id_map.keys(), "unmatched requests"
    )
    return {
        **result,
        "arm": arm,
        "route": obs.route,
        "polls": obs.polls,
        "takes": obs.takes,
        "full": obs.keep,
        "kinds": {obs.id_map[rid]: v for rid, v in obs.kinds.items()},
        "events": {obs.id_map[rid]: v for rid, v in obs.events.items()},
        "counts": {k: v - before[k] for k, v in counts(e).items()},
    }
