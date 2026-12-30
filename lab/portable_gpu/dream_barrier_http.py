"""Authenticated local HTTP observations in a dedicated CPU process only.

Keep the common V80 row and token receipts in every arm. The 16-way
adapter accepts the strict fixed-length V74 enrollment only. No waiting
or reordering inside the service, worker or engine.
"""

from contextlib import ExitStack
from unittest.mock import patch

from ironmule_product import worker

from . import dream_barrier_setup as setup
from . import dream_ready_http as http
from . import dream_ready_transport as base
from . import dream_stream_http as stream

need = setup.need


class Trace(stream.Trace):
    """Reuse the two-way observer hooks with a separate 16-task enrollment."""

    def __init__(self, tasks, ids, lead, full, *, arm):
        need(
            len(tasks) == len(ids) == 16
            and lead in (7, 16)
            and full is False
            and arm in tuple("ACFX")
            and all(t.limit == setup.cross.p.LIMIT for t in tasks),
            "barrier enrollment",
        )
        base.Trace.__init__(self, tasks, ids, lead, full)
        self.arm = arm
        self.kinds = {}
        self.events = {}
        self.detached = {}
        self.route = []
        self.polls = []
        self.takes = {}
        self.timed = arm in "CF"
        self.keep = arm == "F"


def wave(model, bridge, tok, panel, lead, arm):
    tasks = setup.tasks(panel)
    observed = Trace(
        tasks,
        {t.key: setup.cross.p.render(tok, t) for t in tasks},
        lead,
        False,
        arm=arm,
    )
    create = http.create_server
    rows = worker._render_rows
    render = worker._render_engine_request
    take = worker.JOINS._get
    e = bridge._engine
    counts = setup.p.ready.trace.probe._counts
    before = counts(e)
    with ExitStack() as stack:

        def make(group, ids, n, full):
            need(
                group == tasks and observed.ids == ids and n == lead and not full,
                "changed tasks",
            )
            return observed

        def server(service, **opts):
            obj = create(service, **opts)
            observed.bind(obj, service, stack)
            return obj

        def initial(requests, *args, **kwargs):
            observed.take(requests, "initial")
            return rows(requests, *args, **kwargs)

        def joined():
            command = take()
            observed.take(command["requests"], "join")
            return command

        def tokenize(q, *args, **kwargs):
            need(kwargs.get("ids") is None, "pre-rendered batch")
            observed.event(q["request_id"], "render", observed.stamp())
            result = render(q, *args, **kwargs)
            observed.event(result[0], "ready", observed.stamp())
            return result

        for obj, name, hook in (
            (http, "Trace", make),
            (http, "create_server", server),
            (worker, "_render_rows", initial),
            (worker.JOINS, "_get", joined),
            (worker, "_render_engine_request", tokenize),
        ):
            stack.enter_context(patch.object(obj, name, hook))
        result = http.wave(model, bridge, tok, tasks, lead, False)
    need(
        not observed.detached and observed.kinds.keys() == observed.id_map.keys(),
        "unmatched requests",
    )
    return {
        **result,
        "arm": arm,
        "panel": panel,
        "route": observed.route,
        "polls": observed.polls,
        "takes": observed.takes,
        "full": observed.keep,
        "kinds": {observed.id_map[rid]: v for rid, v in observed.kinds.items()},
        "events": {observed.id_map[rid]: v for rid, v in observed.events.items()},
        "counts": {k: v - before[k] for k, v in counts(e).items()},
    }
