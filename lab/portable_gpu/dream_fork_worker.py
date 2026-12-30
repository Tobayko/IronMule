"""Private GGML worker instrument. No tensor or pointer may leave a single decode."""

from types import SimpleNamespace
from unittest.mock import patch

from ironmule import ggml_selection as reader
from ironmule._experience_store import encode

from . import dream_fork_fit as model

plan, need = model.plan, model.need
audit = plan.prior.previous
play = audit.play


def admission(panel, lead):
    need(lead in (7, 16), "unexpected lead")
    keys = [t.key for t in plan.tasks(panel)]
    return {
        "arm": "F",
        "arrival": keys,
        "batches": 1,
        "kinds": {k: "initial" if i == 0 else "join" for i, k in enumerate(keys)},
        "takes": {k: 0 if i < lead else 4 for i, k in enumerate(keys)},
    }


def fixture():
    return patch.object(
        play,
        "setup",
        SimpleNamespace(tasks=plan.tasks, cross=plan.base.cross, ref=plan.base.ref),
    )


class NativeClock:
    """Observe return from the same llama_decode in stock and experimental arms."""

    def __init__(self, lib, clock):
        self.lib = lib
        self.clock = clock
        self.stop = None
        self.llama_get_logits = lib.llama_get_logits
        self.llama_get_logits_ith = lib.llama_get_logits_ith

    def __getattr__(self, key):
        return getattr(self.lib, key)

    def llama_decode(self, ctx, batch):
        need(self.stop is None, "second decode for the same read")
        status = self.lib.llama_decode(ctx, batch)
        self.stop = self.clock()
        return status


def challenge(engine, n, picks, now):
    need(reader.validate(engine, n) == picks, "untrusted storage")
    records = []
    for order in model.ORDERS:
        times = []
        for method in order:
            begin = now()
            result = reader.read(engine, n, method)
            end = now()
            need(end > begin and result == picks, "changed selector result")
            times.append(end - begin)
        records.append([order, times])
    return records


def measure(bridge, tok, panel, lead, arm, weights):
    engine = bridge._engine
    plan.base.ref.clean(engine)
    original, trace = engine._decode_batch, play.base.Trace
    observed = []
    events = []

    def start(*args, **kw):
        need(not observed, "duplicate worker clock")
        observed.append(trace(*args, **kw))
        return observed[0]

    clock = NativeClock(engine.L, lambda: observed[0].now())

    def call(batch, outputs, **options):
        clock.stop = None
        n = batch.n_tokens
        allowed = reader.eligible(engine, batch, outputs, notify=options.get("notify"))
        method = model.choose(arm, n, weights) if allowed else "P"
        if method in ("P", "S"):
            picks = original(batch, outputs, **options)
        else:
            need(clock.llama_decode(engine.ctx, batch) == 0, "native decode failed")
            picks = reader.read(engine, n, method)
        end = clock.clock()
        need(clock.stop is not None and end > clock.stop, "missing native call")
        probes = (
            challenge(engine, n, picks, clock.clock) if arm == "Q" and allowed else []
        )
        events.append([n, method, clock.stop, end, probes])
        return picks

    source = {**admission(panel, lead), "panel": panel, "lead": lead}
    with (
        fixture(),
        patch.object(play.base, "Trace", start),
        patch.object(engine, "L", clock),
        patch.object(engine, "_decode_batch", call),
    ):
        wave = play.wave(bridge, tok, source, "F")
    need(engine.L is clock.lib and engine._decode_batch == original, "leaked treatment")
    return {"panel": panel, "lead": lead, "arm": arm, "events": events, "wave": wave}


def verify(r, spec, serial, weights, ref):
    panel, lead, arm = spec
    w = r["wave"]
    origin = admission(panel, lead)
    jobs = plan.tasks(panel)
    ids = {j.key: serial["ids"][j.key] for j in jobs}
    need(
        set(r) == {"panel", "lead", "arm", "wave", "events"}
        and encode([r[k] for k in ("panel", "lead", "arm")]) == encode(list(spec))
        and w["elapsed"] <= plan.prior.CAP
        and all(encode(w[k]) == encode(v) for k, v in origin.items())
        and all(
            encode(w["jobs"][k]["tokens"]) == encode(serial["reference"][k][2])
            for k in ids
        ),
        "changed worker output or identity",
    )
    source = {
        **ref,
        **origin,
        "panel": panel,
        "lead": lead,
        "clients": {j.key: {"answer": j.expected} for j in jobs},
    }
    with fixture():
        metrics = audit.metrics(w, source, ids, "F")
    first = audit.stream.route(w, ids)
    eligible = 0
    for i, (entry, call) in enumerate(zip(r["events"], w["calls"], strict=True)):
        n, method, decoded, end, samples = entry
        _, begin, finish, _, members, _ = call
        fresh = [k for k in members if first[k] == i]
        count = len(members) + sum(len(ids[k]) - 1 for k in fresh)
        expected = "P"
        if not fresh and count >= 2:
            eligible += 1
            expected = model.choose(arm, count, weights)
        need(
            type(n) is int
            and n == count
            and expected == method
            and type(decoded) is int
            and type(end) is int
            and begin < decoded < end <= finish,
            "changed selector clock or shape",
        )
        if method == "S" and arm == "Q":
            model.target(samples)
            need(
                sum(sum(v) for _, v in samples) <= finish - end,
                "unaccounted sample time",
            )
        else:
            need(samples == [], "shadow leaked into candidate")
    need(
        metrics["tokens"] == 47 and eligible > 0,
        "unexpected visible total or inactive study",
    )
    return metrics
